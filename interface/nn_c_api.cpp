#include "nn/c_api.h"

#include "autograd.h"
#include "npu_compiler.h"
#include "mlp2_model.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

struct nn_variable {
  std::shared_ptr<Variable> impl;
};

namespace {

thread_local std::string g_err;

void set_err(std::string s) {
  g_err = std::move(s);
}

nn_variable_t* wrap(std::shared_ptr<Variable> p) {
  if (!p) {
    set_err("internal: null Variable");
    return nullptr;
  }
  return new nn_variable{std::move(p)};
}

const Variable* impl_ptr(const nn_variable_t* v) {
  return v ? v->impl.get() : nullptr;
}

}  // namespace

extern "C" {

void nn_error_clear(void) {
  g_err.clear();
}

const char* nn_last_error(void) {
  return g_err.empty() ? nullptr : g_err.c_str();
}

nn_variable_t* nn_variable_from_data(const size_t* dims, size_t ndim, const double* data, int requires_grad) {
  nn_error_clear();
  if (!dims || !data || ndim == 0) {
    set_err("nn_variable_from_data: invalid arguments");
    return nullptr;
  }
  try {
    std::vector<size_t> d(dims, dims + ndim);
    size_t n = 1;
    for (size_t x : d)
      n *= x;
    Tensor t(std::move(d));
    std::memcpy(t.data_ref().data(), data, n * sizeof(double));
    return wrap(Variable::from_tensor(std::move(t), requires_grad != 0));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

void nn_variable_free(nn_variable_t* v) {
  delete v;
}

nn_variable_t* nn_variable_add(nn_variable_t* a, nn_variable_t* b) {
  nn_error_clear();
  if (!a || !b || !a->impl || !b->impl) {
    set_err("nn_variable_add: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::add(a->impl, b->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_sub(nn_variable_t* a, nn_variable_t* b) {
  nn_error_clear();
  if (!a || !b || !a->impl || !b->impl) {
    set_err("nn_variable_sub: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::subtract(a->impl, b->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_mul_scalar(nn_variable_t* a, double s) {
  nn_error_clear();
  if (!a || !a->impl) {
    set_err("nn_variable_mul_scalar: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::mul_scalar(a->impl, s));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_ewm(nn_variable_t* a, nn_variable_t* b) {
  nn_error_clear();
  if (!a || !b || !a->impl || !b->impl) {
    set_err("nn_variable_ewm: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::elementwise_mult(a->impl, b->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_neg(nn_variable_t* a) {
  nn_error_clear();
  if (!a || !a->impl) {
    set_err("nn_variable_neg: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::neg(a->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_pow(nn_variable_t* a, double exponent) {
  nn_error_clear();
  if (!a || !a->impl) {
    set_err("nn_variable_pow: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::pow(a->impl, exponent));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_relu(nn_variable_t* a) {
  nn_error_clear();
  if (!a || !a->impl) {
    set_err("nn_variable_relu: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::relu(a->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_exp(nn_variable_t* a) {
  nn_error_clear();
  if (!a || !a->impl) {
    set_err("nn_variable_exp: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::exp(a->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_bias_add(nn_variable_t* a, nn_variable_t* b) {
  nn_error_clear();
  if (!a || !b || !a->impl || !b->impl) {
    set_err("nn_variable_bias_add: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::bias_add(a->impl, b->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_matmul(nn_variable_t* a, nn_variable_t* b) {
  nn_error_clear();
  if (!a || !b || !a->impl || !b->impl) {
    set_err("nn_variable_matmul: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::matmul(a->impl, b->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_matmul_relu(nn_variable_t* a, nn_variable_t* b) {
  nn_error_clear();
  if (!a || !b || !a->impl || !b->impl) {
    set_err("nn_variable_matmul_relu: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::matmul_relu(a->impl, b->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_sum_all(nn_variable_t* a) {
  nn_error_clear();
  if (!a || !a->impl) {
    set_err("nn_variable_sum_all: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::sum_all(a->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_reshape(nn_variable_t* a, const size_t* new_dims, size_t new_ndim) {
  nn_error_clear();
  if (!a || !a->impl || !new_dims || new_ndim == 0) {
    set_err("nn_variable_reshape: invalid arguments");
    return nullptr;
  }
  try {
    std::vector<size_t> d(new_dims, new_dims + new_ndim);
    return wrap(Variable::reshape(a->impl, std::move(d)));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

nn_variable_t* nn_variable_transpose(nn_variable_t* a) {
  nn_error_clear();
  if (!a || !a->impl) {
    set_err("nn_variable_transpose: null argument");
    return nullptr;
  }
  try {
    return wrap(Variable::transpose(a->impl));
  } catch (const std::exception& e) {
    set_err(e.what());
    return nullptr;
  }
}

void nn_variable_zero_grad(nn_variable_t* v) {
  nn_error_clear();
  if (!v || !v->impl) {
    set_err("nn_variable_zero_grad: null argument");
    return;
  }
  try {
    v->impl->zero_grad_graph();
  } catch (const std::exception& e) {
    set_err(e.what());
  }
}

int nn_variable_backward(nn_variable_t* root, const double* grad, size_t grad_len) {
  nn_error_clear();
  if (!root || !root->impl) {
    set_err("nn_variable_backward: null argument");
    return -1;
  }
  try {
    if (grad == nullptr) {
      if (root->impl->grad.data_ref().size() != 1) {
        set_err("nn_variable_backward: scalar root required when grad is NULL");
        return -1;
      }
      root->impl->backward();
      return 0;
    }
    if (grad_len != root->impl->grad.data_ref().size()) {
      set_err("nn_variable_backward: grad_len mismatch");
      return -1;
    }
    std::vector<double> g(grad, grad + grad_len);
    root->impl->backward(g);
    return 0;
  } catch (const std::exception& e) {
    set_err(e.what());
    return -1;
  }
}

int nn_variable_requires_grad(const nn_variable_t* v) {
  const Variable* p = impl_ptr(v);
  return (p && p->requires_grad) ? 1 : 0;
}

size_t nn_variable_ndim(const nn_variable_t* v) {
  const Variable* p = impl_ptr(v);
  return p ? p->value.dims.size() : 0;
}

size_t nn_variable_numel(const nn_variable_t* v) {
  const Variable* p = impl_ptr(v);
  return p ? p->value.data_ref().size() : 0;
}

int nn_variable_copy_dims(const nn_variable_t* v, size_t* dims_out, size_t dims_cap, size_t* ndim_out) {
  nn_error_clear();
  const Variable* p = impl_ptr(v);
  if (!p || !ndim_out) {
    set_err("nn_variable_copy_dims: invalid arguments");
    return -1;
  }
  const auto& d = p->value.dims;
  *ndim_out = d.size();
  if (!dims_out || dims_cap < d.size()) {
    set_err("nn_variable_copy_dims: buffer too small");
    return -1;
  }
  for (size_t i = 0; i < d.size(); ++i)
    dims_out[i] = d[i];
  return 0;
}

int nn_variable_copy_value(const nn_variable_t* v, double* buf, size_t buf_cap) {
  nn_error_clear();
  const Variable* p = impl_ptr(v);
  if (!p || !buf) {
    set_err("nn_variable_copy_value: invalid arguments");
    return -1;
  }
  const auto& data = p->value.data_ref();
  if (buf_cap < data.size()) {
    set_err("nn_variable_copy_value: buffer too small");
    return -1;
  }
  std::memcpy(buf, data.data(), data.size() * sizeof(double));
  return 0;
}

int nn_variable_copy_grad(const nn_variable_t* v, double* buf, size_t buf_cap) {
  nn_error_clear();
  const Variable* p = impl_ptr(v);
  if (!p || !buf) {
    set_err("nn_variable_copy_grad: invalid arguments");
    return -1;
  }
  const auto& data = p->grad.data_ref();
  if (buf_cap < data.size()) {
    set_err("nn_variable_copy_grad: buffer too small");
    return -1;
  }
  std::memcpy(buf, data.data(), data.size() * sizeof(double));
  return 0;
}

int nn_mlp2_read_dims(const char* path, uint32_t* n_in_out, uint32_t* n_h1_out, uint32_t* n_h2_out,
                      uint32_t* n_out_out) {
  nn_error_clear();
  if (!path || !n_in_out || !n_h1_out || !n_h2_out || !n_out_out) {
    set_err("nn_mlp2_read_dims: invalid arguments");
    return -1;
  }
  mlp2_model_dims_t d{};
  char ebuf[256];
  if (mlp2_model_read_header(path, &d, ebuf, sizeof(ebuf)) != 0) {
    set_err(ebuf);
    return -1;
  }
  *n_in_out = d.n_in;
  *n_h1_out = d.n_h1;
  *n_h2_out = d.n_h2;
  *n_out_out = d.n_out;
  return 0;
}

int nn_mlp2_save(const char* path, uint32_t n_in, uint32_t n_h1, uint32_t n_h2, uint32_t n_out, const double* w1,
                 const double* b1, const double* w2, const double* b2, const double* w3, const double* b3) {
  nn_error_clear();
  if (!path || !w1 || !b1 || !w2 || !b2) {
    set_err("nn_mlp2_save: invalid arguments");
    return -1;
  }
  mlp2_model_dims_t d{n_in, n_h1, n_h2, n_out};
  char ebuf[256];
  if (mlp2_model_save(path, &d, w1, b1, w2, b2, n_h2 ? w3 : nullptr, n_h2 ? b3 : nullptr, ebuf, sizeof(ebuf)) !=
      0) {
    set_err(ebuf);
    return -1;
  }
  return 0;
}

int nn_mlp2_load(const char* path, double* w1, size_t cap_w1, double* b1, size_t cap_b1, double* w2,
                 size_t cap_w2, double* b2, size_t cap_b2, double* w3, size_t cap_w3, double* b3, size_t cap_b3,
                 uint32_t* n_in_out, uint32_t* n_h1_out, uint32_t* n_h2_out, uint32_t* n_out_out) {
  nn_error_clear();
  if (!path || !w1 || !b1 || !w2 || !b2 || !n_in_out || !n_h1_out || !n_h2_out || !n_out_out) {
    set_err("nn_mlp2_load: invalid arguments");
    return -1;
  }
  mlp2_model_dims_t out{};
  char ebuf[256];
  if (mlp2_model_load(path, w1, cap_w1, b1, cap_b1, w2, cap_w2, b2, cap_b2, w3, cap_w3, b3, cap_b3, &out, ebuf,
                      sizeof(ebuf)) != 0) {
    set_err(ebuf);
    return -1;
  }
  *n_in_out = out.n_in;
  *n_h1_out = out.n_h1;
  *n_h2_out = out.n_h2;
  *n_out_out = out.n_out;
  return 0;
}

int nn_graphtoy_export_feedforward_cpp(nn_variable_t* root, nn_variable_t* input_leaf, const char* path,
                                       int emit_main, const char* graph_json_path) {
  return nn_graphtoy_export_feedforward_cpp_ex(root, input_leaf, path, emit_main, 0, graph_json_path);
}

int nn_graphtoy_export_feedforward_cpp_ex(nn_variable_t* root, nn_variable_t* input_leaf, const char* path,
                                          int emit_main, int export_main_mnist_cli, const char* graph_json_path) {
  nn_error_clear();
  if (!root || !root->impl || !input_leaf || !input_leaf->impl || !path) {
    set_err("nn_graphtoy_export_feedforward_cpp_ex: invalid arguments");
    return -1;
  }
  try {
    std::ofstream f(path);
    if (!f) {
      set_err("nn_graphtoy_export_feedforward_cpp_ex: cannot open output path");
      return -1;
    }
    std::string cpp_path(path);
    std::string weights_path;
    const std::size_t dot = cpp_path.rfind('.');
    if (dot != std::string::npos && dot > 0)
      weights_path = cpp_path.substr(0, dot) + "_weights.inc";
    else
      weights_path = cpp_path + "_weights.inc";
    const std::size_t slash = weights_path.find_last_of("/\\");
    std::string weights_inc_basename =
        slash == std::string::npos ? weights_path : weights_path.substr(slash + 1);
    std::ofstream wf(weights_path);
    if (!wf) {
      set_err("nn_graphtoy_export_feedforward_cpp_ex: cannot open companion weights .inc path");
      return -1;
    }
    std::ofstream jout;
    std::ofstream* jp = nullptr;
    if (graph_json_path && graph_json_path[0]) {
      jout.open(graph_json_path);
      if (!jout) {
        set_err("nn_graphtoy_export_feedforward_cpp_ex: cannot open graph_json_path");
        return -1;
      }
      jp = &jout;
    }
    ml::npu_compiler::ExportOptions opt;
    opt.emit_main = emit_main != 0;
    opt.export_main_mnist_cli = export_main_mnist_cli != 0;
    opt.graph_viz_json_os = jp;
    opt.embed_weights_in_main = false;
    opt.weights_stream = &wf;
    opt.weights_include_filename = weights_inc_basename.c_str();
    std::string err;
    if (!ml::npu_compiler::export_feedforward_cpp(root->impl.get(), input_leaf->impl.get(), f, &err, opt)) {
      set_err(err.empty() ? "nn_graphtoy_export_feedforward_cpp_ex: export failed" : err);
      return -1;
    }
    wf.close();
    std::error_code ec;
    if (std::filesystem::exists(weights_path, ec) && std::filesystem::file_size(weights_path, ec) == 0)
      std::filesystem::remove(weights_path, ec);
    return 0;
  } catch (const std::exception& e) {
    set_err(e.what());
    return -1;
  }
}

int nn_graphtoy_export_feedforward_graph_json(nn_variable_t* root, nn_variable_t* input_leaf,
                                              const char* graph_json_path) {
  nn_error_clear();
  if (!root || !root->impl || !input_leaf || !input_leaf->impl || !graph_json_path || !graph_json_path[0]) {
    set_err("nn_graphtoy_export_feedforward_graph_json: invalid arguments");
    return -1;
  }
  try {
    std::ofstream j(graph_json_path);
    if (!j) {
      set_err("nn_graphtoy_export_feedforward_graph_json: cannot open graph_json_path");
      return -1;
    }
    std::string err;
    if (!ml::npu_compiler::export_feedforward_graph_viz_json(root->impl.get(), input_leaf->impl.get(), j, &err,
                                                                  64)) {
      set_err(err.empty() ? "nn_graphtoy_export_feedforward_graph_json: export failed" : err);
      return -1;
    }
    return 0;
  } catch (const std::exception& e) {
    set_err(e.what());
    return -1;
  }
}

}  // extern "C"
