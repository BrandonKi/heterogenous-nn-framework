#include <cstring>
#include <fstream>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <filesystem>

#include "autograd.h"
#include "npu_compiler.h"
#include "mlp2_model.h"
#include "tensor.h"

namespace py = pybind11;

namespace {

py::array_t<double> tensor_to_numpy_copy(const Tensor& t) {
  std::vector<ssize_t> shape;
  shape.reserve(t.dims.size());
  for (size_t d : t.dims)
    shape.push_back(static_cast<ssize_t>(d));
  py::array_t<double> arr(shape);
  std::memcpy(arr.mutable_data(), t.data_ref().data(), t.data_ref().size() * sizeof(double));
  return arr;
}

Tensor tensor_from_numpy_contiguous(const py::array_t<double>& arr) {
  py::buffer_info buf = arr.request();
  if (buf.ndim < 0)
    throw std::runtime_error("invalid array");
  if (buf.itemsize != static_cast<ssize_t>(sizeof(double)))
    throw std::runtime_error("expected float64 array");
  if (buf.strides.size() != static_cast<size_t>(buf.ndim))
    throw std::runtime_error("invalid strides");
  ssize_t expected = static_cast<ssize_t>(sizeof(double));
  for (ssize_t i = buf.ndim - 1; i >= 0; --i) {
    if (buf.strides[static_cast<size_t>(i)] != expected)
      throw std::runtime_error("array must be C-contiguous float64");
    expected *= buf.shape[static_cast<size_t>(i)];
  }
  std::vector<size_t> dims;
  for (ssize_t i = 0; i < buf.ndim; ++i)
    dims.push_back(static_cast<size_t>(buf.shape[static_cast<size_t>(i)]));
  Tensor t(dims);
  std::memcpy(t.data_ref().data(), buf.ptr, t.data_ref().size() * sizeof(double));
  return t;
}

static void require_c_contig_f64(const py::buffer_info& buf, const char* name) {
  if (buf.itemsize != static_cast<ssize_t>(sizeof(double)))
    throw std::runtime_error(std::string(name) + ": expected float64");
  if (buf.ndim < 1)
    throw std::runtime_error(std::string(name) + ": invalid ndim");
  ssize_t expected = static_cast<ssize_t>(sizeof(double));
  for (ssize_t i = buf.ndim - 1; i >= 0; --i) {
    if (buf.strides[static_cast<size_t>(i)] != expected)
      throw std::runtime_error(std::string(name) + ": array must be C-contiguous float64");
    expected *= buf.shape[static_cast<size_t>(i)];
  }
}

}

PYBIND11_MODULE(nn, m) {
  py::class_<Tensor>(m, "Tensor")
      .def(py::init<std::vector<size_t>>())
      .def(py::init<std::vector<size_t>, std::vector<std::vector<size_t>>, std::vector<double>>())
      .def_static("ones", &Tensor::ones)
      .def("index", &Tensor::index)
      .def("reshape", &Tensor::reshape)
      .def("transpose", &Tensor::transpose)
      .def("neg", &Tensor::neg)
      .def("reciprocal", &Tensor::reciprocal)
      .def("add", &Tensor::add)
      .def("subtract", &Tensor::subtract)
      .def("mult", &Tensor::mult)
      .def("elementwise_mult", &Tensor::elementwise_mult)
      .def("pow", &Tensor::pow)
      .def("relu", &Tensor::relu)
      .def("binarilize", &Tensor::binarilize)
      .def("exp", &Tensor::exp)
      .def("matmul", &Tensor::matmul)
      .def("matmul_relu", &Tensor::matmul_relu)
      .def("bias_add", &Tensor::bias_add)
      .def("print", &Tensor::print)
      .def("get_data", &Tensor::get_data)
      .def("get_dims", &Tensor::get_dims);

  py::class_<Variable, std::shared_ptr<Variable>>(m, "Variable")
      .def_static(
          "from_numpy",
          [](py::array_t<double> arr, bool requires_grad) {
            return Variable::from_tensor(tensor_from_numpy_contiguous(arr), requires_grad);
          },
          py::arg("array"), py::arg("requires_grad") = false)
      .def_property_readonly("requires_grad", [](const Variable& v) { return v.requires_grad; })
      .def("numpy", [](const Variable& v) { return tensor_to_numpy_copy(v.value); })
      .def("grad_numpy", [](const Variable& v) { return tensor_to_numpy_copy(v.grad); })
      .def("apply_grad_sgd", &Variable::apply_grad_sgd, py::arg("lr"))
      .def(
          "param_sgd",
          [](Variable& v, double lr, py::array_t<double> arr) {
            if (!v.requires_grad)
              throw std::runtime_error("param_sgd: requires_grad must be true");
            py::buffer_info buf = arr.request();
            if (buf.format != py::format_descriptor<double>::format())
              throw std::runtime_error("param_sgd: expected float64 array");
            const size_t n = v.value.data_ref().size();
            if (static_cast<size_t>(buf.size) != n)
              throw std::runtime_error("param_sgd: array numel must match variable");
            double* val = v.value.data_ref().data();
            const double* gr = v.grad.data_ref().data();
            double* dst = static_cast<double*>(buf.ptr);
            for (size_t i = 0; i < n; ++i) {
              double nv = val[i] - lr * gr[i];
              val[i] = nv;
              dst[i] = nv;
            }
          },
          py::arg("lr"),
          py::arg("out"))
      .def("zero_grad", &Variable::zero_grad_graph)
      .def(
          "backward",
          [](Variable& v, py::object grad) {
            if (grad.is_none()) {
              v.backward();
            } else {
              py::array_t<double> g = grad.cast<py::array_t<double>>();
              py::buffer_info buf = g.request();
              std::vector<double> vec(static_cast<size_t>(buf.size));
              std::memcpy(vec.data(), buf.ptr, vec.size() * sizeof(double));
              v.backward(vec);
            }
          },
          py::arg("gradient") = py::none())
      .def("__add__", [](std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) { return Variable::add(a, b); })
      .def("__sub__", [](std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) { return Variable::subtract(a, b); })
      .def("__neg__", [](std::shared_ptr<Variable> a) { return Variable::neg(a); })
      .def("mul", [](std::shared_ptr<Variable> a, double s) { return Variable::mul_scalar(a, s); })
      .def("ewm", [](std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) { return Variable::elementwise_mult(a, b); })
      .def("pow", [](std::shared_ptr<Variable> a, double e) { return Variable::pow(a, e); })
      .def("relu", [](std::shared_ptr<Variable> a) { return Variable::relu(a); })
      .def("exp", [](std::shared_ptr<Variable> a) { return Variable::exp(a); })
      .def("bias_add",
           [](std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) { return Variable::bias_add(a, b); })
      .def("matmul", [](std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) { return Variable::matmul(a, b); })
      .def("matmul_relu",
           [](std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) { return Variable::matmul_relu(a, b); })
      .def("sum", [](std::shared_ptr<Variable> a) { return Variable::sum_all(a); })
      .def("reshape", [](std::shared_ptr<Variable> a, std::vector<size_t> d) { return Variable::reshape(a, std::move(d)); })
      .def("transpose", [](std::shared_ptr<Variable> a) { return Variable::transpose(a); });

  m.def("add", &Variable::add);
  m.def("sub", &Variable::subtract);
  m.def("bias_add", &Variable::bias_add);
  m.def("matmul", &Variable::matmul);
  m.def("matmul_relu", &Variable::matmul_relu);

  m.def(
      "mlp2_save",
      [](const std::string& path, py::array_t<double> aw1, py::array_t<double> ab1, py::array_t<double> aw2,
         py::array_t<double> ab2, py::object aw3, py::object ab3) {
        py::buffer_info w1 = aw1.request();
        py::buffer_info b1 = ab1.request();
        py::buffer_info w2 = aw2.request();
        py::buffer_info b2 = ab2.request();
        require_c_contig_f64(w1, "w1");
        require_c_contig_f64(b1, "b1");
        require_c_contig_f64(w2, "w2");
        require_c_contig_f64(b2, "b2");
        if (w1.ndim != 2)
          throw std::runtime_error("w1: expected shape (n_in, n_h1)");
        const uint32_t n_in = static_cast<uint32_t>(w1.shape[0]);
        const uint32_t n_h1 = static_cast<uint32_t>(w1.shape[1]);
        const bool two_hidden = !aw3.is_none() && !ab3.is_none();
        py::array_t<double> aw3a = two_hidden ? aw3.cast<py::array_t<double>>() : py::array_t<double>();
        py::array_t<double> ab3a = two_hidden ? ab3.cast<py::array_t<double>>() : py::array_t<double>();
        py::buffer_info w3{};
        py::buffer_info b3{};
        uint32_t n_h2 = 0;
        uint32_t n_out = 0;
        if (two_hidden) {
          w3 = aw3a.request();
          b3 = ab3a.request();
          require_c_contig_f64(w3, "w3");
          require_c_contig_f64(b3, "b3");
          if (w2.ndim != 2 || w3.ndim != 2)
            throw std::runtime_error("w2/w3: expected 2D arrays");
          if (static_cast<uint32_t>(w2.shape[0]) != n_h1)
            throw std::runtime_error("w2 shape[0] must match w1 shape[1]");
          n_h2 = static_cast<uint32_t>(w2.shape[1]);
          if (static_cast<uint32_t>(w3.shape[0]) != n_h2)
            throw std::runtime_error("w3 shape[0] must match w2 shape[1]");
          n_out = static_cast<uint32_t>(w3.shape[1]);
        } else {
          if (w2.ndim != 2)
            throw std::runtime_error("w2: expected shape (n_h1, n_out)");
          if (static_cast<uint32_t>(w2.shape[0]) != n_h1)
            throw std::runtime_error("w2 shape[0] must match w1 shape[1]");
          n_out = static_cast<uint32_t>(w2.shape[1]);
        }
        auto bias_len = [](const py::buffer_info& buf) {
          size_t n = 1;
          for (ssize_t i = 0; i < buf.ndim; ++i)
            n *= static_cast<size_t>(buf.shape[static_cast<size_t>(i)]);
          return n;
        };
        if (bias_len(b1) != static_cast<size_t>(n_h1))
          throw std::runtime_error("b1: expected n_h1 elements");
        if (two_hidden) {
          if (bias_len(b2) != static_cast<size_t>(n_h2))
            throw std::runtime_error("b2: expected n_h2 elements");
          if (bias_len(b3) != static_cast<size_t>(n_out))
            throw std::runtime_error("b3: expected n_out elements");
        } else {
          if (bias_len(b2) != static_cast<size_t>(n_out))
            throw std::runtime_error("b2: expected n_out elements");
        }
        mlp2_model_dims_t d{n_in, n_h1, n_h2, n_out};
        char ebuf[256];
        const double* pw3 = two_hidden ? static_cast<const double*>(w3.ptr) : nullptr;
        const double* pb3 = two_hidden ? static_cast<const double*>(b3.ptr) : nullptr;
        if (mlp2_model_save(path.c_str(), &d, static_cast<const double*>(w1.ptr), static_cast<const double*>(b1.ptr),
                            static_cast<const double*>(w2.ptr), static_cast<const double*>(b2.ptr), pw3, pb3, ebuf,
                            sizeof(ebuf)) != 0)
          throw std::runtime_error(ebuf);
      },
      py::arg("path"), py::arg("w1"), py::arg("b1"), py::arg("w2"), py::arg("b2"), py::arg("w3") = py::none(),
      py::arg("b3") = py::none());

  m.def("mlp2_load", [](const std::string& path) {
    mlp2_model_dims_t hd{};
    char ebuf[256];
    if (mlp2_model_read_header(path.c_str(), &hd, ebuf, sizeof(ebuf)) != 0)
      throw std::runtime_error(ebuf);
    const size_t nw1 = static_cast<size_t>(hd.n_in) * static_cast<size_t>(hd.n_h1);
    const size_t nb1 = static_cast<size_t>(hd.n_h1);
    size_t nw2, nb2, nw3 = 0, nb3 = 0;
    if (hd.n_h2 == 0) {
      nw2 = static_cast<size_t>(hd.n_h1) * static_cast<size_t>(hd.n_out);
      nb2 = static_cast<size_t>(hd.n_out);
    } else {
      nw2 = static_cast<size_t>(hd.n_h1) * static_cast<size_t>(hd.n_h2);
      nb2 = static_cast<size_t>(hd.n_h2);
      nw3 = static_cast<size_t>(hd.n_h2) * static_cast<size_t>(hd.n_out);
      nb3 = static_cast<size_t>(hd.n_out);
    }
    std::vector<double> w1(nw1), b1(nb1), w2(nw2), b2(nb2), w3(nw3), b3(nb3);
    mlp2_model_dims_t out{};
    double* pw3 = hd.n_h2 ? w3.data() : nullptr;
    double* pb3 = hd.n_h2 ? b3.data() : nullptr;
    if (mlp2_model_load(path.c_str(), w1.data(), w1.size(), b1.data(), b1.size(), w2.data(), w2.size(), b2.data(),
                        b2.size(), pw3, hd.n_h2 ? w3.size() : 0, pb3, hd.n_h2 ? b3.size() : 0, &out, ebuf,
                        sizeof(ebuf)) != 0)
      throw std::runtime_error(ebuf);
    std::vector<ssize_t> sh1 = {static_cast<ssize_t>(out.n_in), static_cast<ssize_t>(out.n_h1)};
    py::array_t<double> arr_w1(sh1);
    std::memcpy(arr_w1.mutable_data(), w1.data(), nw1 * sizeof(double));
    std::vector<ssize_t> shb1 = {1, static_cast<ssize_t>(out.n_h1)};
    py::array_t<double> arr_b1(shb1);
    std::memcpy(arr_b1.mutable_data(), b1.data(), nb1 * sizeof(double));
    std::vector<ssize_t> sh2 = out.n_h2 == 0
                                   ? std::vector<ssize_t>{static_cast<ssize_t>(out.n_h1), static_cast<ssize_t>(out.n_out)}
                                   : std::vector<ssize_t>{static_cast<ssize_t>(out.n_h1), static_cast<ssize_t>(out.n_h2)};
    py::array_t<double> arr_w2(sh2);
    std::memcpy(arr_w2.mutable_data(), w2.data(), nw2 * sizeof(double));
    std::vector<ssize_t> shb2 = {1, static_cast<ssize_t>(out.n_h2 == 0 ? out.n_out : out.n_h2)};
    py::array_t<double> arr_b2(shb2);
    std::memcpy(arr_b2.mutable_data(), b2.data(), nb2 * sizeof(double));
    py::object ow3 = py::none();
    py::object ob3 = py::none();
    if (out.n_h2 != 0) {
      std::vector<ssize_t> sh3 = {static_cast<ssize_t>(out.n_h2), static_cast<ssize_t>(out.n_out)};
      py::array_t<double> arr_w3(sh3);
      std::memcpy(arr_w3.mutable_data(), w3.data(), nw3 * sizeof(double));
      std::vector<ssize_t> shb3 = {1, static_cast<ssize_t>(out.n_out)};
      py::array_t<double> arr_b3(shb3);
      std::memcpy(arr_b3.mutable_data(), b3.data(), nb3 * sizeof(double));
      ow3 = std::move(arr_w3);
      ob3 = std::move(arr_b3);
    }
    return py::make_tuple(arr_w1, arr_b1, arr_w2, arr_b2, ow3, ob3, out.n_in, out.n_h1, out.n_h2, out.n_out);
  });

  m.def(
      "graphtoy_export_feedforward_cpp",
      [](std::shared_ptr<Variable> root, std::shared_ptr<Variable> input_leaf, const std::string& path,
         bool emit_main, py::object graph_json_path, bool export_main_mnist_cli, bool embed_weights_in_main) {
        if (!root || !input_leaf)
          throw std::runtime_error("graphtoy_export_feedforward_cpp: root and input_leaf required");
        std::ofstream f(path);
        if (!f)
          throw std::runtime_error("graphtoy_export_feedforward_cpp: cannot open " + path);
        std::ofstream jf;
        std::ofstream* jp = nullptr;
        if (!graph_json_path.is_none()) {
          std::string jp_str = graph_json_path.cast<std::string>();
          if (!jp_str.empty()) {
            jf.open(jp_str);
            if (!jf)
              throw std::runtime_error("graphtoy_export_feedforward_cpp: cannot open graph json " + jp_str);
            jp = &jf;
          }
        }
        std::string weights_path;
        std::string weights_inc_basename;
        std::ofstream wf;
        if (!embed_weights_in_main) {
          const std::size_t dot = path.rfind('.');
          if (dot != std::string::npos && dot > 0)
            weights_path = path.substr(0, dot) + "_weights.inc";
          else
            weights_path = path + "_weights.inc";
          const std::size_t slash = weights_path.find_last_of("/\\");
          weights_inc_basename = slash == std::string::npos ? weights_path : weights_path.substr(slash + 1);
          wf.open(weights_path);
          if (!wf)
            throw std::runtime_error("graphtoy_export_feedforward_cpp: cannot open " + weights_path);
        }
        std::string err;
        ml::npu_compiler::ExportOptions opt;
        opt.emit_main = emit_main;
        opt.export_main_mnist_cli = export_main_mnist_cli;
        opt.graph_viz_json_os = jp;
        opt.embed_weights_in_main = embed_weights_in_main;
        if (!embed_weights_in_main) {
          opt.weights_stream = &wf;
          opt.weights_include_filename = weights_inc_basename.c_str();
        }
        if (!ml::npu_compiler::export_feedforward_cpp(root.get(), input_leaf.get(), f, &err, opt))
          throw std::runtime_error(err.empty() ? "graphtoy_export_feedforward_cpp: export failed" : err);
        if (!embed_weights_in_main) {
          wf.close();
          std::error_code ec;
          if (std::filesystem::exists(weights_path, ec) && std::filesystem::file_size(weights_path, ec) == 0)
            std::filesystem::remove(weights_path, ec);
        }
      },
      py::arg("root"), py::arg("input_leaf"), py::arg("path"), py::arg("emit_main") = true,
      py::arg("graph_json_path") = py::none(), py::arg("export_main_mnist_cli") = false,
      py::arg("embed_weights_in_main") = false);

  m.def(
      "graphtoy_export_feedforward_graph_json",
      [](std::shared_ptr<Variable> root, std::shared_ptr<Variable> input_leaf, const std::string& path) {
        if (!root || !input_leaf)
          throw std::runtime_error("graphtoy_export_feedforward_graph_json: root and input_leaf required");
        std::ofstream j(path);
        if (!j)
          throw std::runtime_error("graphtoy_export_feedforward_graph_json: cannot open " + path);
        std::string err;
        if (!ml::npu_compiler::export_feedforward_graph_viz_json(root.get(), input_leaf.get(), j, &err, 64))
          throw std::runtime_error(err.empty() ? "graphtoy_export_feedforward_graph_json: export failed" : err);
      },
      py::arg("root"), py::arg("input_leaf"), py::arg("path"));
}
