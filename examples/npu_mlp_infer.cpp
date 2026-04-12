#include <graphtoy.hpp>

#include <ml/mlp2_model.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace graphtoy;

namespace {

constexpr double kTol = 1e-9;

void mlp2_v1_forward_cpu(const std::vector<double>& x, const std::vector<double>& w1,
                         const std::vector<double>& b1, const std::vector<double>& w2,
                         const std::vector<double>& b2, size_t n_in, size_t n_h1, size_t n_out,
                         std::vector<double>& logits) {
  std::vector<double> h(n_h1);
  for (size_t j = 0; j < n_h1; ++j) {
    double s = b1[j];
    for (size_t i = 0; i < n_in; ++i)
      s += x[i] * w1[i * n_h1 + j];
    h[j] = std::max(0.0, s);
  }
  logits.resize(n_out);
  for (size_t k = 0; k < n_out; ++k) {
    double s = b2[k];
    for (size_t j = 0; j < n_h1; ++j)
      s += h[j] * w2[j * n_out + k];
    logits[k] = s;
  }
}

static constexpr size_t kFifo = 64;

struct Mlp2V1FusedKernel final : GtKernelBase {
  explicit Mlp2V1FusedKernel(GtContext* ctx, size_t n_in, size_t n_h1, size_t n_out,
                             const std::vector<double>& w1, const std::vector<double>& b1,
                             const std::vector<double>& w2, const std::vector<double>& b2):
      GtKernelBase(ctx),
      n_in_(n_in),
      n_h1_(n_h1),
      n_out_(n_out),
      w1_(w1),
      b1_(b1),
      w2_(w2),
      b2_(b2),
      m_input(addIoStream<double>(kFifo)),
      m_output(addIoStream<double>(kFifo)) {}

  GtKernelIoStream<double>* m_input;
  GtKernelIoStream<double>* m_output;

private:
  size_t n_in_, n_h1_, n_out_;
  const std::vector<double>& w1_;
  const std::vector<double>& b1_;
  const std::vector<double>& w2_;
  const std::vector<double>& b2_;

  GtKernelCoro kernelMain() override {
    while (true) {
      std::vector<double> x(n_in_);
      for (size_t i = 0; i < n_in_; ++i)
        x[i] = co_await m_input->read();
      std::vector<double> h(n_h1_);
      for (size_t j = 0; j < n_h1_; ++j) {
        double s = b1_[j];
        for (size_t i = 0; i < n_in_; ++i)
          s += x[i] * w1_[i * n_h1_ + j];
        h[j] = std::max(0.0, s);
      }
      for (size_t k = 0; k < n_out_; ++k) {
        double s = b2_[k];
        for (size_t j = 0; j < n_h1_; ++j)
          s += h[j] * w2_[j * n_out_ + k];
        co_await m_output->write(s);
      }
    }
  }
};

struct Linear1Kernel final : GtKernelBase {
  explicit Linear1Kernel(GtContext* ctx, size_t n_in, size_t n_h1, const std::vector<double>& w1,
                         const std::vector<double>& b1):
      GtKernelBase(ctx),
      n_in_(n_in),
      n_h1_(n_h1),
      w1_(w1),
      b1_(b1),
      m_input(addIoStream<double>(kFifo)),
      m_output(addIoStream<double>(kFifo)) {}

  GtKernelIoStream<double>* m_input;
  GtKernelIoStream<double>* m_output;

private:
  size_t n_in_, n_h1_;
  const std::vector<double>& w1_;
  const std::vector<double>& b1_;

  GtKernelCoro kernelMain() override {
    while (true) {
      std::vector<double> x(n_in_);
      for (size_t i = 0; i < n_in_; ++i)
        x[i] = co_await m_input->read();
      for (size_t j = 0; j < n_h1_; ++j) {
        double s = b1_[j];
        for (size_t i = 0; i < n_in_; ++i)
          s += x[i] * w1_[i * n_h1_ + j];
        co_await m_output->write(s);
      }
    }
  }
};

struct ReluKernel final : GtKernelBase {
  explicit ReluKernel(GtContext* ctx, size_t n_h1):
      GtKernelBase(ctx), n_h1_(n_h1), m_input(addIoStream<double>(kFifo)), m_output(addIoStream<double>(kFifo)) {}

  GtKernelIoStream<double>* m_input;
  GtKernelIoStream<double>* m_output;

private:
  size_t n_h1_;

  GtKernelCoro kernelMain() override {
    while (true) {
      for (size_t j = 0; j < n_h1_; ++j) {
        double v = co_await m_input->read();
        co_await m_output->write(std::max(0.0, v));
      }
    }
  }
};

struct Linear2Kernel final : GtKernelBase {
  explicit Linear2Kernel(GtContext* ctx, size_t n_h1, size_t n_out, const std::vector<double>& w2,
                         const std::vector<double>& b2):
      GtKernelBase(ctx),
      n_h1_(n_h1),
      n_out_(n_out),
      w2_(w2),
      b2_(b2),
      m_input(addIoStream<double>(kFifo)),
      m_output(addIoStream<double>(kFifo)) {}

  GtKernelIoStream<double>* m_input;
  GtKernelIoStream<double>* m_output;

private:
  size_t n_h1_, n_out_;
  const std::vector<double>& w2_;
  const std::vector<double>& b2_;

  GtKernelCoro kernelMain() override {
    while (true) {
      std::vector<double> h(n_h1_);
      for (size_t j = 0; j < n_h1_; ++j)
        h[j] = co_await m_input->read();
      for (size_t k = 0; k < n_out_; ++k) {
        double s = b2_[k];
        for (size_t j = 0; j < n_h1_; ++j)
          s += h[j] * w2_[j * n_out_ + k];
        co_await m_output->write(s);
      }
    }
  }
};

static void run_fused(const std::vector<double>& w1, const std::vector<double>& b1, const std::vector<double>& w2,
                      const std::vector<double>& b2, size_t n_in, size_t n_h1, size_t n_out,
                      const std::vector<double>& stream_in, std::vector<double>& graph_out) {
  GtContext ctx{};
  auto& source = ctx.addKernel<GtMemStreamSource<double>>(std::span<const double>(stream_in));
  auto& infer = ctx.addKernel<Mlp2V1FusedKernel>(n_in, n_h1, n_out, w1, b1, w2, b2);
  auto& sink = ctx.addKernel<GtMemStreamSink<double>>(kFifo);
  ctx.connect(source.output(), infer.m_input);
  ctx.connect(infer.m_output, sink.input());
  ctx.runToCompletion();
  graph_out = std::move(sink.data());
}

static void run_split(const std::vector<double>& w1, const std::vector<double>& b1, const std::vector<double>& w2,
                      const std::vector<double>& b2, size_t n_in, size_t n_h1, size_t n_out,
                      const std::vector<double>& stream_in, std::vector<double>& graph_out) {
  GtContext ctx{};
  auto& source = ctx.addKernel<GtMemStreamSource<double>>(std::span<const double>(stream_in));
  auto& lin1 = ctx.addKernel<Linear1Kernel>(n_in, n_h1, w1, b1);
  auto& relu = ctx.addKernel<ReluKernel>(n_h1);
  auto& lin2 = ctx.addKernel<Linear2Kernel>(n_h1, n_out, w2, b2);
  auto& sink = ctx.addKernel<GtMemStreamSink<double>>(kFifo);
  ctx.connect(source.output(), lin1.m_input);
  ctx.connect(lin1.m_output, relu.m_input);
  ctx.connect(relu.m_output, lin2.m_input);
  ctx.connect(lin2.m_output, sink.input());
  ctx.runToCompletion();
  graph_out = std::move(sink.data());
}

static std::string json_escape(std::string_view s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"':
        o += "\\\"";
        break;
      case '\\':
        o += "\\\\";
        break;
      case '\n':
        o += "\\n";
        break;
      case '\r':
        o += "\\r";
        break;
      case '\t':
        o += "\\t";
        break;
      default:
        o += c;
        break;
    }
  }
  return o;
}

static int dump_graph_json(const char* out_path, const std::string& mode, size_t n_in, size_t n_h1, size_t n_out,
                           std::string* err) {
  std::ostringstream j;
  j << "{\n";
  j << "  \"schema\": \"ml_proj.npu_graph\",\n";
  j << "  \"version\": 1,\n";
  j << "  \"note\": \"Logical graph from npu_mlp_infer (same as connect() wiring). "
       "Graphtoy does not report physical AIE tile coordinates; placement in the visualizer is auto layout. "
       "GtStreamTransferKernel nodes inserted by connect() are omitted.\",\n";
  j << "  \"mode\": \"" << json_escape(mode) << "\",\n";
  j << "  \"dims\": { \"n_in\": " << n_in << ", \"n_h1\": " << n_h1 << ", \"n_out\": " << n_out << " },\n";
  if (mode == "split") {
    j << "  \"nodes\": [\n";
    j << "    { \"id\": \"src\", \"role\": \"host\", \"label\": \"GtMemStreamSource<double>\", \"detail\": "
         "\"flattened input; "
      << n_in << " doubles per sample\" },\n";
    j << "    { \"id\": \"lin1\", \"role\": \"kernel\", \"label\": \"Linear1Kernel\", \"detail\": \"x W1 + b1 → "
      << n_h1 << " channels\" },\n";
    j << "    { \"id\": \"relu\", \"role\": \"kernel\", \"label\": \"ReluKernel\", \"detail\": \"ReLU per channel\" "
         "},\n";
    j << "    { \"id\": \"lin2\", \"role\": \"kernel\", \"label\": \"Linear2Kernel\", \"detail\": \"h W2 + b2 → "
      << n_out << " logits\" },\n";
    j << "    { \"id\": \"snk\", \"role\": \"host\", \"label\": \"GtMemStreamSink<double>\", \"detail\": "
         "\"flattened output\" }\n";
    j << "  ],\n";
    j << "  \"edges\": [\n";
    j << "    { \"from\": \"src\", \"to\": \"lin1\", \"label\": \"FIFO<double> depth 64\" },\n";
    j << "    { \"from\": \"lin1\", \"to\": \"relu\", \"label\": \"n_h1 doubles / sample\" },\n";
    j << "    { \"from\": \"relu\", \"to\": \"lin2\", \"label\": \"n_h1 doubles / sample\" },\n";
    j << "    { \"from\": \"lin2\", \"to\": \"snk\", \"label\": \"n_out doubles / sample\" }\n";
    j << "  ]\n";
  } else {
    j << "  \"nodes\": [\n";
    j << "    { \"id\": \"src\", \"role\": \"host\", \"label\": \"GtMemStreamSource<double>\", \"detail\": "
         "\"host → graph\" },\n";
    j << "    { \"id\": \"fused\", \"role\": \"kernel\", \"label\": \"Mlp2V1FusedKernel\", \"detail\": \"ReLU(x W1 "
         "+ b1); W2 h + b2\" },\n";
    j << "    { \"id\": \"snk\", \"role\": \"host\", \"label\": \"GtMemStreamSink<double>\", \"detail\": "
         "\"graph → host\" }\n";
    j << "  ],\n";
    j << "  \"edges\": [\n";
    j << "    { \"from\": \"src\", \"to\": \"fused\", \"label\": \"FIFO<double> depth 64\" },\n";
    j << "    { \"from\": \"fused\", \"to\": \"snk\", \"label\": \"FIFO<double> depth 64\" }\n";
    j << "  ]\n";
  }
  j << "}\n";
  std::ofstream f(out_path);
  if (!f) {
    if (err)
      *err = "cannot open --dump-graph output file";
    return -1;
  }
  f << j.str();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: npu_mlp_infer MODEL.mlp2 [--mode fused|split] [--batch N] [--dump-graph OUT.json] "
                 "[--no-infer]\n";
    return 1;
  }
  const char* path = argv[1];
  std::string mode = "fused";
  size_t batch = 1;
  const char* dump_graph = nullptr;
  bool no_infer = false;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      mode = argv[++i];
    } else if (std::strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
      batch = static_cast<size_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--dump-graph") == 0 && i + 1 < argc) {
      dump_graph = argv[++i];
    } else if (std::strcmp(argv[i], "--no-infer") == 0) {
      no_infer = true;
    }
  }

  ml::mlp2::Dims dims{};
  std::vector<double> w1, b1, w2, b2, w3, b3;
  std::string err;
  if (!ml::mlp2::load(path, dims, w1, b1, w2, b2, w3, b3, &err)) {
    std::cerr << "load failed: " << err << "\n";
    return 1;
  }
  if (dims.n_h2 != 0) {
    std::cerr << "npu_mlp_infer: only MLP2 v1 (one hidden) is supported; n_h2 must be 0.\n";
    return 1;
  }

  const size_t n_in = dims.n_in;
  const size_t n_h1 = dims.n_h1;
  const size_t n_out = dims.n_out;

  if (dump_graph) {
    std::string derr;
    if (dump_graph_json(dump_graph, mode, n_in, n_h1, n_out, &derr) != 0) {
      std::cerr << "dump-graph: " << derr << "\n";
      return 1;
    }
    if (no_infer)
      return 0;
  }

  std::vector<double> stream_in;
  stream_in.reserve(batch * n_in);
  for (size_t b = 0; b < batch; ++b) {
    for (size_t i = 0; i < n_in; ++i)
      stream_in.push_back(static_cast<double>((b + i) % 17) * 0.1);
  }

  std::vector<double> graph_out;
  if (mode == "split")
    run_split(w1, b1, w2, b2, n_in, n_h1, n_out, stream_in, graph_out);
  else
    run_fused(w1, b1, w2, b2, n_in, n_h1, n_out, stream_in, graph_out);

  if (graph_out.size() != batch * n_out) {
    std::cerr << "unexpected output size: got " << graph_out.size() << " expected " << (batch * n_out) << "\n";
    return 1;
  }

  std::vector<double> logits;
  for (size_t b = 0; b < batch; ++b) {
    std::vector<double> x(n_in);
    for (size_t i = 0; i < n_in; ++i)
      x[i] = stream_in[b * n_in + i];
    mlp2_v1_forward_cpu(x, w1, b1, w2, b2, n_in, n_h1, n_out, logits);
    for (size_t k = 0; k < n_out; ++k) {
      if (std::abs(logits[k] - graph_out[b * n_out + k]) > kTol) {
        std::cerr << "mismatch batch " << b << " out " << k << " ref " << logits[k] << " graph " << graph_out[b * n_out + k]
                  << "\n";
        return 1;
      }
    }
  }

  std::cout << "ok: " << mode << " mode, batch=" << batch << ", n_in=" << n_in << ", n_h1=" << n_h1 << ", n_out=" << n_out
            << "\n";
  return 0;
}
