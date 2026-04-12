#include "npu_compiler.h"

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace ml {
namespace npu_compiler {
namespace {

void set_err(std::string* err, const std::string& msg) {
  if (err)
    *err = msg;
}

bool is_leaf(const Variable* v) {
  return v && v->prev.empty();
}

bool tensor_ok_const(const Tensor& t) {
  return !t.transposed_;
}

struct RawFwdOp {
  enum class Kind { MatMul, MatMulRelu, Bias, Relu } kind;
  const Variable* param = nullptr;
};

bool extract_chain(const Variable* root, const Variable* input_leaf, std::vector<RawFwdOp>& forward,
                   std::string* err) {
  forward.clear();
  if (!root || !input_leaf) {
    set_err(err, "npu_export: null root or input_leaf");
    return false;
  }
  if (!is_leaf(input_leaf)) {
    set_err(err, "npu_export: input_leaf must be a leaf (no producers)");
    return false;
  }
  if (root->value.dims.size() != 2 || !tensor_ok_const(root->value)) {
    set_err(err, "npu_export: root must be 2D row-major non-transposed [batch, n_out]");
    return false;
  }
  if (input_leaf->value.dims.size() != 2 || !tensor_ok_const(input_leaf->value)) {
    set_err(err, "npu_export: input_leaf must be 2D row-major non-transposed [batch, n_in]");
    return false;
  }

  std::vector<RawFwdOp> rev;
  const Variable* cur = root;
  while (cur != input_leaf) {
    switch (cur->op_kind) {
      case VariableOpKind::Relu:
        rev.push_back({RawFwdOp::Kind::Relu, nullptr});
        if (cur->prev.size() != 1) {
          set_err(err, "npu_export: relu must have one input");
          return false;
        }
        cur = cur->prev[0].get();
        break;
      case VariableOpKind::BiasAdd:
        if (cur->prev.size() != 2) {
          set_err(err, "npu_export: bias_add must have two inputs");
          return false;
        }
        if (!is_leaf(cur->prev[1].get()) || !tensor_ok_const(cur->prev[1]->value)) {
          set_err(err, "npu_export: bias_add bias must be a non-transposed leaf");
          return false;
        }
        rev.push_back({RawFwdOp::Kind::Bias, cur->prev[1].get()});
        cur = cur->prev[0].get();
        break;
      case VariableOpKind::Matmul:
        if (cur->prev.size() != 2) {
          set_err(err, "npu_export: matmul must have two inputs");
          return false;
        }
        if (!is_leaf(cur->prev[1].get()) || !tensor_ok_const(cur->prev[1]->value)) {
          set_err(err, "npu_export: matmul right operand must be a non-transposed weight leaf");
          return false;
        }
        rev.push_back({RawFwdOp::Kind::MatMul, cur->prev[1].get()});
        cur = cur->prev[0].get();
        break;
      case VariableOpKind::MatmulRelu:
        if (cur->prev.size() != 2) {
          set_err(err, "npu_export: matmul_relu must have two inputs");
          return false;
        }
        if (!is_leaf(cur->prev[1].get()) || !tensor_ok_const(cur->prev[1]->value)) {
          set_err(err, "npu_export: matmul_relu right operand must be a non-transposed weight leaf");
          return false;
        }
        rev.push_back({RawFwdOp::Kind::MatMulRelu, cur->prev[1].get()});
        cur = cur->prev[0].get();
        break;
      default:
        set_err(err, "npu_export: unsupported op on chain (need matmul/matmul_relu/bias_add/relu only)");
        return false;
    }
  }

  forward.assign(rev.rbegin(), rev.rend());
  return true;
}

bool validate_and_shape(const std::vector<RawFwdOp>& forward, const Variable* input_leaf, const Variable* root,
                        std::vector<std::size_t>& channel_dims, std::string* err) {
  channel_dims.clear();
  std::size_t d = input_leaf->value.dims[1];
  for (const RawFwdOp& op : forward) {
    switch (op.kind) {
      case RawFwdOp::Kind::MatMul:
      case RawFwdOp::Kind::MatMulRelu: {
        const Tensor& w = op.param->value;
        if (w.dims.size() != 2) {
          set_err(err, "npu_export: weight must be 2D");
          return false;
        }
        if (w.dims[0] != d) {
          set_err(err, "npu_export: weight row count does not match activation width");
          return false;
        }
        channel_dims.push_back(d);
        d = w.dims[1];
        break;
      }
      case RawFwdOp::Kind::Bias: {
        const Tensor& b = op.param->value;
        if (b.dims.size() != 2 || b.dims[0] != 1 || b.dims[1] != d) {
          set_err(err, "npu_export: bias must be shape [1, H] matching current width");
          return false;
        }
        channel_dims.push_back(d);
        break;
      }
      case RawFwdOp::Kind::Relu:
        channel_dims.push_back(d);
        break;
    }
  }

  if (root->value.dims[1] != d) {
    set_err(err, "npu_export: root last dim does not match chain output width");
    return false;
  }
  return true;
}

static void json_escape(std::ostream& o, std::string_view s) {
  for (char c : s) {
    switch (c) {
      case '"':
        o << "\\\"";
        break;
      case '\\':
        o << "\\\\";
        break;
      case '\n':
        o << "\\n";
        break;
      case '\r':
        o << "\\r";
        break;
      case '\t':
        o << "\\t";
        break;
      default:
        o << c;
        break;
    }
  }
}

static void compute_stream_widths(const std::vector<RawFwdOp>& forward, std::size_t n_in, std::vector<std::size_t>& enter) {
  enter.clear();
  enter.reserve(forward.size() + 1);
  enter.push_back(n_in);
  std::size_t d = n_in;
  for (const RawFwdOp& op : forward) {
    switch (op.kind) {
      case RawFwdOp::Kind::MatMul:
      case RawFwdOp::Kind::MatMulRelu:
        d = op.param->value.dims[1];
        break;
      case RawFwdOp::Kind::Bias:
      case RawFwdOp::Kind::Relu:
        break;
    }
    enter.push_back(d);
  }
}

static void emit_feedforward_graph_viz_json(std::ostream& j, const std::vector<RawFwdOp>& forward,
                                            std::size_t n_in, std::size_t n_out, std::size_t fifo) {
  std::vector<std::size_t> enter;
  compute_stream_widths(forward, n_in, enter);

  j << "{\n";
  j << "  \"schema\": \"ml_proj.npu_graph\",\n";
  j << "  \"version\": 1,\n";
  j << "  \"note\": \"";
  json_escape(j,
              "Logical graph from ml::npu_compiler (K_* kernels). Same connect() wiring as generated C++; "
              "GtStreamTransferKernel nodes omitted.");
  j << "\",\n";
  j << "  \"mode\": \"feedforward\",\n";
  j << "  \"dims\": { \"n_in\": " << n_in << ", \"n_out\": " << n_out << ", \"num_kernels\": " << forward.size()
    << ", \"fifo_depth\": " << fifo << " },\n";
  j << "  \"nodes\": [\n";
  j << "    { \"id\": \"src\", \"role\": \"host\", \"label\": \"GtMemStreamSource<double>\", \"detail\": \"flattened "
       "input; "
    << n_in << " doubles per sample\" },\n";
  if (forward.empty()) {
    j << "    { \"id\": \"k0\", \"role\": \"kernel\", \"label\": \"K_0 Passthrough\", \"detail\": \"identity pass-through; "
      << n_in << " doubles per sample\" },\n";
  } else {
    for (std::size_t oi = 0; oi < forward.size(); ++oi) {
      const RawFwdOp& op = forward[oi];
      std::string detail;
      std::string label;
      switch (op.kind) {
        case RawFwdOp::Kind::MatMul: {
          const Tensor& w = op.param->value;
          label = "K_" + std::to_string(oi) + " MatMul";
          detail = "linear x@W; " + std::to_string(w.dims[0]) + " -> " + std::to_string(w.dims[1]);
          break;
        }
        case RawFwdOp::Kind::MatMulRelu: {
          const Tensor& w = op.param->value;
          label = "K_" + std::to_string(oi) + " MatMul+ReLU";
          detail = "ReLU(x@W); " + std::to_string(w.dims[0]) + " -> " + std::to_string(w.dims[1]);
          break;
        }
        case RawFwdOp::Kind::Bias: {
          label = "K_" + std::to_string(oi) + " Bias";
          detail = "add bias; width " + std::to_string(enter[oi]);
          break;
        }
        case RawFwdOp::Kind::Relu: {
          label = "K_" + std::to_string(oi) + " ReLU";
          detail = "ReLU per channel; width " + std::to_string(enter[oi]);
          break;
        }
      }
      j << "    { \"id\": \"k" << oi << "\", \"role\": \"kernel\", \"label\": \"";
      json_escape(j, label);
      j << "\", \"detail\": \"";
      json_escape(j, detail);
      j << "\" },\n";
    }
  }
  j << "    { \"id\": \"snk\", \"role\": \"host\", \"label\": \"GtMemStreamSink<double>\", \"detail\": "
       "\"flattened output; "
    << n_out << " doubles per sample\" }\n";
  j << "  ],\n";
  j << "  \"edges\": [\n";
  if (forward.empty()) {
    j << "    { \"from\": \"src\", \"to\": \"k0\", \"label\": \"FIFO<double> depth " << fifo << "; " << n_in
      << " doubles / sample\" },\n";
    j << "    { \"from\": \"k0\", \"to\": \"snk\", \"label\": \"FIFO<double> depth " << fifo << "; " << n_out
      << " doubles / sample\" }\n";
  } else {
    for (std::size_t oi = 0; oi <= forward.size(); ++oi) {
      j << "    { \"from\": \"" << (oi == 0 ? "src" : "k" + std::to_string(oi - 1)) << "\", \"to\": \""
        << (oi == forward.size() ? "snk" : "k" + std::to_string(oi)) << "\", \"label\": \"FIFO<double> depth "
        << fifo << "; " << enter[oi] << " doubles / sample\" }";
      if (oi < forward.size())
        j << ",";
      j << "\n";
    }
  }
  j << "  ]\n";
  j << "}\n";
}

void write_float_array(std::ostream& os, const char* name, const std::vector<double>& data) {
  os << "static constexpr double " << name << "[] = {\n";
  for (std::size_t i = 0; i < data.size(); ++i) {
    os << "  " << std::setprecision(17) << data[i];
    if (i + 1 < data.size())
      os << ",";
    os << "\n";
  }
  os << "};\n";
  os << "static constexpr size_t " << name << "_len = " << data.size() << ";\n\n";
}

static void emit_generated_banner(std::ostream& os, std::size_t n_in, std::size_t n_out, std::size_t n_ops) {
  os << "// Generated by npu_compiler.cpp\n";
  os << "// n_in=" << n_in << " n_out=" << n_out << " ops=" << n_ops << "\n\n";
}

static void emit_weights_file_banner(std::ostream& os, std::size_t n_in, std::size_t n_out, std::size_t n_ops) {
  os << "// Generated by npu_compiler.cpp (weight tensors)\n";
  os << "// n_in=" << n_in << " n_out=" << n_out << " ops=" << n_ops << "\n";
  os << "#pragma once\n";
  os << "#include <cstddef>\n\n";
}

static void emit_cpp_includes(std::ostream& os, bool mnist_cli) {
  os << "#include <graphtoy.hpp>\n\n";
  os << "#include <algorithm>\n";
  os << "#include <cstddef>\n";
  os << "#include <iostream>\n";
  if (mnist_cli) {
    os << "#include <cstdio>\n";
    os << "#include <cstdint>\n";
    os << "#include <cstring>\n";
    os << "#include <cstdlib>\n";
    os << "#include <string>\n";
  }
  os << "#include <span>\n";
  os << "#include <vector>\n\n";
  os << "using namespace graphtoy;\n\n";
}

static void emit_kernel_chain(std::ostream& struct_os, std::ostream& array_os, const std::vector<RawFwdOp>& forward,
                              const std::vector<std::size_t>& channel_dims, std::size_t fifo, std::size_t n_in) {
  std::size_t param_ix = 0;
  if (forward.empty()) {
    struct_os << "struct K_0 final : GtKernelBase {\n";
    struct_os << "  explicit K_0(GtContext* ctx): GtKernelBase(ctx),\n";
    struct_os << "    m_input(addIoStream<double>(" << fifo << ")),\n";
    struct_os << "    m_output(addIoStream<double>(" << fifo << ")) {}\n";
    struct_os << "  GtKernelIoStream<double>* m_input;\n";
    struct_os << "  GtKernelIoStream<double>* m_output;\n";
    struct_os << "private:\n";
    struct_os << "  static constexpr size_t n_ = " << n_in << ";\n";
    struct_os << "  GtKernelCoro kernelMain() override {\n";
    struct_os << "    while (true) {\n";
    struct_os << "      for (size_t i = 0; i < n_; ++i) {\n";
    struct_os << "        double v = co_await m_input->read();\n";
    struct_os << "        co_await m_output->write(v);\n";
    struct_os << "      }\n";
    struct_os << "    }\n";
    struct_os << "  }\n";
    struct_os << "};\n\n";
    return;
  }

  for (std::size_t oi = 0; oi < forward.size(); ++oi) {
    const RawFwdOp& op = forward[oi];
    if (op.kind == RawFwdOp::Kind::MatMul || op.kind == RawFwdOp::Kind::MatMulRelu) {
      const Tensor& w = op.param->value;
      const std::size_t rin = w.dims[0];
      const std::size_t rout = w.dims[1];
      write_float_array(array_os, ("k_w_" + std::to_string(param_ix)).c_str(), w.data_ref());
      std::string kid = "K_" + std::to_string(oi);
      const bool relu = (op.kind == RawFwdOp::Kind::MatMulRelu);
      struct_os << "struct " << kid << " final : GtKernelBase {\n";
      struct_os << "  explicit " << kid << "(GtContext* ctx): GtKernelBase(ctx),\n";
      struct_os << "    m_input(addIoStream<double>(" << fifo << ")),\n";
      struct_os << "    m_output(addIoStream<double>(" << fifo << ")) {}\n";
      struct_os << "  GtKernelIoStream<double>* m_input;\n";
      struct_os << "  GtKernelIoStream<double>* m_output;\n";
      struct_os << "private:\n";
      struct_os << "  static constexpr size_t n_in_ = " << rin << ";\n";
      struct_os << "  static constexpr size_t n_out_ = " << rout << ";\n";
      struct_os << "  GtKernelCoro kernelMain() override {\n";
      struct_os << "    while (true) {\n";
      struct_os << "      std::vector<double> x(n_in_);\n";
      struct_os << "      for (size_t i = 0; i < n_in_; ++i)\n";
      struct_os << "        x[i] = co_await m_input->read();\n";
      struct_os << "      for (size_t j = 0; j < n_out_; ++j) {\n";
      struct_os << "        double s = 0;\n";
      struct_os << "        for (size_t i = 0; i < n_in_; ++i)\n";
      struct_os << "          s += x[i] * k_w_" << param_ix << "[i * n_out_ + j];\n";
      if (relu)
        struct_os << "        s = std::max(0.0, s);\n";
      struct_os << "        co_await m_output->write(s);\n";
      struct_os << "      }\n";
      struct_os << "    }\n";
      struct_os << "  }\n";
      struct_os << "};\n\n";
      ++param_ix;
    } else if (op.kind == RawFwdOp::Kind::Bias) {
      const Tensor& b = op.param->value;
      const std::size_t h = b.dims[1];
      std::vector<double> bias_row(h);
      for (std::size_t j = 0; j < h; ++j)
        bias_row[j] = b.data_ref()[j];
      write_float_array(array_os, ("k_b_" + std::to_string(param_ix)).c_str(), bias_row);
      std::string kid = "K_" + std::to_string(oi);
      struct_os << "struct " << kid << " final : GtKernelBase {\n";
      struct_os << "  explicit " << kid << "(GtContext* ctx): GtKernelBase(ctx),\n";
      struct_os << "    m_input(addIoStream<double>(" << fifo << ")),\n";
      struct_os << "    m_output(addIoStream<double>(" << fifo << ")) {}\n";
      struct_os << "  GtKernelIoStream<double>* m_input;\n";
      struct_os << "  GtKernelIoStream<double>* m_output;\n";
      struct_os << "private:\n";
      struct_os << "  static constexpr size_t n_h_ = " << h << ";\n";
      struct_os << "  GtKernelCoro kernelMain() override {\n";
      struct_os << "    while (true) {\n";
      struct_os << "      for (size_t j = 0; j < n_h_; ++j) {\n";
      struct_os << "        double v = co_await m_input->read();\n";
      struct_os << "        co_await m_output->write(v + k_b_" << param_ix << "[j]);\n";
      struct_os << "      }\n";
      struct_os << "    }\n";
      struct_os << "  }\n";
      struct_os << "};\n\n";
      ++param_ix;
    } else if (op.kind == RawFwdOp::Kind::Relu) {
      const std::size_t n = channel_dims[oi];
      std::string kid = "K_" + std::to_string(oi);
      struct_os << "struct " << kid << " final : GtKernelBase {\n";
      struct_os << "  explicit " << kid << "(GtContext* ctx): GtKernelBase(ctx),\n";
      struct_os << "    m_input(addIoStream<double>(" << fifo << ")),\n";
      struct_os << "    m_output(addIoStream<double>(" << fifo << ")) {}\n";
      struct_os << "  GtKernelIoStream<double>* m_input;\n";
      struct_os << "  GtKernelIoStream<double>* m_output;\n";
      struct_os << "private:\n";
      struct_os << "  static constexpr size_t n_ = " << n << ";\n";
      struct_os << "  GtKernelCoro kernelMain() override {\n";
      struct_os << "    while (true) {\n";
      struct_os << "      for (size_t j = 0; j < n_; ++j) {\n";
      struct_os << "        double v = co_await m_input->read();\n";
      struct_os << "        co_await m_output->write(std::max(0.0, v));\n";
      struct_os << "      }\n";
      struct_os << "    }\n";
      struct_os << "  }\n";
      struct_os << "};\n\n";
    }
  }
}

static void emit_mnist_main_prologue(std::ostream& os, std::size_t n_in) {
  os << "int main(int argc, char** argv) {\n";
  os << "  const size_t n_expect = " << n_in << ";\n";
  os << "  std::string mnist_dir;\n";
  os << "  size_t image_index = 0;\n";
  os << "  for (int i = 1; i < argc; ++i) {\n";
  os << "    if (std::strcmp(argv[i], \"--mnist-bin-dir\") == 0 && i + 1 < argc) {\n";
  os << "      mnist_dir = argv[++i];\n";
  os << "    } else if (std::strcmp(argv[i], \"--image-index\") == 0 && i + 1 < argc) {\n";
  os << "      image_index = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));\n";
  os << "    }\n";
  os << "  }\n";
  os << "  if (mnist_dir.empty()) {\n";
  os << "    std::cerr << \"usage: \" << (argc > 0 ? argv[0] : \"npu_gen\") << \" --mnist-bin-dir DIR "
        "--image-index N\\n\";\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  std::string img_path = mnist_dir;\n";
  os << "  if (!img_path.empty() && img_path.back() != '/') img_path.push_back('/');\n";
  os << "  img_path += \"test_images.bin\";\n";
  os << "  FILE* fp = std::fopen(img_path.c_str(), \"rb\");\n";
  os << "  if (!fp) {\n";
  os << "    std::cerr << \"cannot open \" << img_path << \"\\n\";\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  char magic[4];\n";
  os << "  if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, \"MIDX\", 4) != 0) {\n";
  os << "    std::cerr << \"bad MIDX magic in \" << img_path << \"\\n\";\n";
  os << "    std::fclose(fp);\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  uint32_t ver = 0, n = 0, d = 0, res = 0;\n";
  os << "  if (std::fread(&ver, 4, 1, fp) != 1 || std::fread(&n, 4, 1, fp) != 1 || std::fread(&d, 4, 1, fp) != 1 || "
        "std::fread(&res, 4, 1, fp) != 1) {\n";
  os << "    std::cerr << \"truncated MIDX header\\n\";\n";
  os << "    std::fclose(fp);\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  if (ver != 1u) {\n";
  os << "    std::cerr << \"unsupported MIDX version \" << ver << \"\\n\";\n";
  os << "    std::fclose(fp);\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  if (static_cast<size_t>(d) != n_expect) {\n";
  os << "    std::cerr << \"MIDX feature dim \" << d << \" != model n_in \" << n_expect << \"\\n\";\n";
  os << "    std::fclose(fp);\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  if (image_index >= static_cast<size_t>(n)) {\n";
  os << "    std::cerr << \"image_index out of range (n=\" << n << \")\\n\";\n";
  os << "    std::fclose(fp);\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  const long header_bytes = 20;  // MIDX: magic(4) + ver,n,d,res (4*4)\n";
  os << "  const long row_off = header_bytes + static_cast<long>(image_index) * static_cast<long>(d) * "
        "static_cast<long>(sizeof(double));\n";
  os << "  if (std::fseek(fp, row_off, SEEK_SET) != 0) {\n";
  os << "    std::cerr << \"fseek failed\\n\";\n";
  os << "    std::fclose(fp);\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  std::vector<double> stream_in(n_expect);\n";
  os << "  if (std::fread(stream_in.data(), sizeof(double), n_expect, fp) != n_expect) {\n";
  os << "    std::cerr << \"truncated pixel row\\n\";\n";
  os << "    std::fclose(fp);\n";
  os << "    return 1;\n";
  os << "  }\n";
  os << "  std::fclose(fp);\n";
  os << "  int ground_truth = -1;\n";
  os << "  {\n";
  os << "    std::string lbl_path = mnist_dir;\n";
  os << "    if (!lbl_path.empty() && lbl_path.back() != '/') lbl_path.push_back('/');\n";
  os << "    lbl_path += \"test_labels.bin\";\n";
  os << "    FILE* fl = std::fopen(lbl_path.c_str(), \"rb\");\n";
  os << "    if (!fl) {\n";
  os << "      std::cerr << \"warning: cannot open \" << lbl_path << \" (ground truth skipped)\\n\";\n";
  os << "    } else {\n";
  os << "      char lmagic[4];\n";
  os << "      if (std::fread(lmagic, 1, 4, fl) != 4 || std::memcmp(lmagic, \"MIDY\", 4) != 0) {\n";
  os << "        std::cerr << \"bad MIDY magic in \" << lbl_path << \"\\n\";\n";
  os << "        std::fclose(fl);\n";
  os << "        return 1;\n";
  os << "      }\n";
  os << "      uint32_t lv = 0, ln = 0, lr0 = 0, lr1 = 0;\n";
  os << "      if (std::fread(&lv, 4, 1, fl) != 1 || std::fread(&ln, 4, 1, fl) != 1 || std::fread(&lr0, 4, 1, fl) != "
        "1 || std::fread(&lr1, 4, 1, fl) != 1) {\n";
  os << "        std::cerr << \"truncated MIDY header\\n\";\n";
  os << "        std::fclose(fl);\n";
  os << "        return 1;\n";
  os << "      }\n";
  os << "      if (lv != 1u) {\n";
  os << "        std::cerr << \"unsupported MIDY version \" << lv << \"\\n\";\n";
  os << "        std::fclose(fl);\n";
  os << "        return 1;\n";
  os << "      }\n";
  os << "      if (image_index >= static_cast<size_t>(ln)) {\n";
  os << "        std::cerr << \"image_index out of range for labels (n=\" << ln << \")\\n\";\n";
  os << "        std::fclose(fl);\n";
  os << "        return 1;\n";
  os << "      }\n";
  os << "      const long lbl_off = 20 + static_cast<long>(image_index);  // MIDY: header 20 bytes, then uint8 "
        "labels\n";
  os << "      if (std::fseek(fl, lbl_off, SEEK_SET) != 0) {\n";
  os << "        std::cerr << \"fseek labels failed\\n\";\n";
  os << "        std::fclose(fl);\n";
  os << "        return 1;\n";
  os << "      }\n";
  os << "      unsigned char lb = 0;\n";
  os << "      if (std::fread(&lb, 1, 1, fl) != 1) {\n";
  os << "        std::cerr << \"truncated label byte\\n\";\n";
  os << "        std::fclose(fl);\n";
  os << "        return 1;\n";
  os << "      }\n";
  os << "      std::fclose(fl);\n";
  os << "      ground_truth = static_cast<int>(lb);\n";
  os << "    }\n";
  os << "  }\n";
}

static void emit_demo_main_prologue(std::ostream& os, std::size_t n_in) {
  os << "int main() {\n";
  os << "  const size_t batch = 1;\n";
  os << "  const size_t n_in = " << n_in << ";\n";
  os << "  std::vector<double> stream_in;\n";
  os << "  stream_in.reserve(batch * n_in);\n";
  os << "  for (size_t b = 0; b < batch; ++b)\n";
  os << "    for (size_t i = 0; i < n_in; ++i)\n";
  os << "      stream_in.push_back(0.01 * static_cast<double>(static_cast<int>((b + i) % 97)));\n";
}

static void emit_npu_main_tail(std::ostream& os, const std::vector<RawFwdOp>& forward, std::size_t n_out,
                                    std::size_t fifo, bool mnist_cli) {
  os << "  GtContext ctx{};\n";
  os << "  auto& source = ctx.addKernel<GtMemStreamSource<double>>(std::span<const double>(stream_in));\n";
  for (std::size_t oi = 0; oi < forward.size(); ++oi)
    os << "  auto& k" << oi << " = ctx.addKernel<K_" << oi << ">();\n";
  if (forward.empty())
    os << "  auto& k0 = ctx.addKernel<K_0>();\n";
  os << "  auto& sink = ctx.addKernel<GtMemStreamSink<double>>(" << fifo << ");\n";
  if (forward.empty()) {
    os << "  ctx.connect(source.output(), k0.m_input);\n";
    os << "  ctx.connect(k0.m_output, sink.input());\n";
  } else {
    os << "  ctx.connect(source.output(), k0.m_input);\n";
    for (std::size_t oi = 0; oi + 1 < forward.size(); ++oi)
      os << "  ctx.connect(k" << oi << ".m_output, k" << (oi + 1) << ".m_input);\n";
    os << "  ctx.connect(k" << (forward.size() - 1) << ".m_output, sink.input());\n";
  }
  os << "  ctx.runToCompletion();\n";
  os << "  std::cout << \"ok logits\"\n";
  os << "    << \" n_out=\" << " << n_out << "\n";
  os << "    << \" vals=\" << sink.data().size() << \"\\n\";\n";
  os << "  for (double v : sink.data())\n";
  os << "    std::cout << v << \" \";\n";
  os << "  std::cout << \"\\n\";\n";
  if (mnist_cli) {
    os << "  {\n";
    os << "    const auto& __out = sink.data();\n";
    os << "    size_t __pred = 0;\n";
    os << "    for (size_t __k = 1; __k < __out.size(); ++__k)\n";
    os << "      if (__out[__k] > __out[__pred]) __pred = __k;\n";
    os << "    std::cout << \"predicted_label \" << __pred << \"\\n\";\n";
    os << "  }\n";
    os << "  if (ground_truth >= 0)\n";
    os << "    std::cout << \"ground_truth_label \" << ground_truth << \"\\n\";\n";
  }
  os << "  return 0;\n";
  os << "}\n";
}

}  // namespace

bool export_feedforward_cpp(const Variable* root, const Variable* input_leaf, std::ostream& os, std::string* err,
                            const ExportOptions& opt) {
  std::vector<RawFwdOp> forward;
  if (!extract_chain(root, input_leaf, forward, err))
    return false;

  std::vector<std::size_t> channel_dims;
  if (!validate_and_shape(forward, input_leaf, root, channel_dims, err))
    return false;

  const std::size_t n_in = input_leaf->value.dims[1];
  const std::size_t n_out = root->value.dims[1];
  const std::size_t fifo = opt.fifo_depth;

  if (forward.empty() && n_in != n_out) {
    set_err(err, "npu_export: identity graph requires n_in == n_out on root");
    return false;
  }

  bool has_weight_tensors = false;
  for (const RawFwdOp& op : forward) {
    if (op.kind == RawFwdOp::Kind::MatMul || op.kind == RawFwdOp::Kind::MatMulRelu ||
        op.kind == RawFwdOp::Kind::Bias) {
      has_weight_tensors = true;
      break;
    }
  }

  const bool split_weights_file = !opt.embed_weights_in_main && has_weight_tensors;
  if (split_weights_file) {
    if (!opt.weights_stream) {
      set_err(err, "npu_export: embed_weights_in_main=false requires weights_stream when graph has weights");
      return false;
    }
    if (!opt.weights_include_filename || !opt.weights_include_filename[0]) {
      set_err(err, "npu_export: embed_weights_in_main=false requires weights_include_filename for #include");
      return false;
    }
  }

  emit_generated_banner(os, n_in, n_out, forward.size());
  emit_cpp_includes(os, opt.export_main_mnist_cli);
  os << "namespace {\n\n";

  std::ostream* array_target = &os;
  if (split_weights_file) {
    emit_weights_file_banner(*opt.weights_stream, n_in, n_out, forward.size());
    array_target = opt.weights_stream;
    os << "#include \"" << opt.weights_include_filename << "\"\n\n";
  }

  emit_kernel_chain(os, *array_target, forward, channel_dims, fifo, n_in);
  os << "}  // namespace\n\n";

  if (opt.graph_viz_json_os)
    emit_feedforward_graph_viz_json(*opt.graph_viz_json_os, forward, n_in, n_out, fifo);

  if (!opt.emit_main) {
    os << "// emit_main=false: no driver; link your own run with the K_* kernels above.\n";
    return true;
  }

  if (opt.export_main_mnist_cli)
    emit_mnist_main_prologue(os, n_in);
  else
    emit_demo_main_prologue(os, n_in);

  emit_npu_main_tail(os, forward, n_out, fifo, opt.export_main_mnist_cli);
  return true;
}

bool export_feedforward_graph_viz_json(const Variable* root, const Variable* input_leaf, std::ostream& json_os,
                                       std::string* err, std::size_t fifo_depth) {
  std::vector<RawFwdOp> forward;
  if (!extract_chain(root, input_leaf, forward, err))
    return false;
  std::vector<std::size_t> channel_dims;
  if (!validate_and_shape(forward, input_leaf, root, channel_dims, err))
    return false;
  const std::size_t n_in = input_leaf->value.dims[1];
  const std::size_t n_out = root->value.dims[1];
  if (forward.empty() && n_in != n_out) {
    set_err(err, "npu_export: identity graph requires n_in == n_out on root");
    return false;
  }
  emit_feedforward_graph_viz_json(json_os, forward, n_in, n_out, fifo_depth);
  return true;
}

}  // namespace npu_compiler
}  // namespace ml
