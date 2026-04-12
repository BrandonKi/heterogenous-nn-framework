#include "autograd.h"

#include <stdexcept>

namespace {

Tensor zeros_same_shape(const Tensor& ref) {
  Tensor g(ref.dims);
  return g;
}

}  // namespace

void Variable::accum_grad(Tensor& acc, const Tensor& delta) {
  for (size_t i = 0; i < acc.data_ref().size(); ++i)
    acc.data_ref()[i] += delta.data_ref()[i];
}

bool Variable::any_requires_grad(const std::shared_ptr<Variable>& a, const std::shared_ptr<Variable>& b) {
  return (a && a->requires_grad) || (b && b->requires_grad);
}

void Variable::build_topo(Variable* root, std::vector<Variable*>& topo) {
  std::unordered_set<Variable*> seen;
  std::function<void(Variable*)> visit = [&](Variable* v) {
    if (!v || seen.count(v))
      return;
    seen.insert(v);
    for (auto& p : v->prev)
      visit(p.get());
    topo.push_back(v);
  };
  visit(root);
}

void Variable::graph_topo(Variable* root, std::vector<Variable*>& out) {
  out.clear();
  build_topo(root, out);
}

Variable::Variable(Tensor val, bool req_grad)
    : value(std::move(val)), grad(zeros_same_shape(value)), requires_grad(req_grad) {}

std::shared_ptr<Variable> Variable::from_tensor(Tensor t, bool requires_grad) {
  return std::make_shared<Variable>(std::move(t), requires_grad);
}

void Variable::zero_grad_graph() {
  std::vector<Variable*> topo;
  build_topo(this, topo);
  for (Variable* v : topo) {
    for (size_t i = 0; i < v->grad.data_ref().size(); ++i)
      v->grad.data_ref()[i] = 0;
  }
}

void Variable::backward(const std::vector<double>& grad_output) {
  std::vector<Variable*> topo;
  build_topo(this, topo);
  for (Variable* v : topo) {
    for (size_t i = 0; i < v->grad.data_ref().size(); ++i)
      v->grad.data_ref()[i] = 0;
  }

  if (!grad_output.empty()) {
    if (grad_output.size() != grad.data_ref().size())
      throw std::runtime_error("backward: gradient shape does not match variable");
    for (size_t i = 0; i < grad_output.size(); ++i)
      grad.data_ref()[i] = grad_output[i];
  } else {
    if (grad.data_ref().size() != 1)
      throw std::runtime_error(
          "backward: omit gradient only for scalar (size-1) outputs; pass explicit gradient otherwise");
    grad.data_ref()[0] = 1.0;
  }

  for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
    Variable* v = *it;
    if (v->backward_fn)
      v->backward_fn();
  }
}

void Variable::apply_grad_sgd(double lr) {
  if (!requires_grad)
    throw std::runtime_error("apply_grad_sgd: requires_grad must be true");
  auto& val = value.data_ref();
  auto& g = grad.data_ref();
  if (val.size() != g.size())
    throw std::runtime_error("apply_grad_sgd: value/grad size mismatch");
  for (size_t i = 0; i < val.size(); ++i)
    val[i] -= lr * g[i];
}

std::shared_ptr<Variable> Variable::add(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) {
  Tensor out_val = a->value.add(b->value);
  bool track = any_requires_grad(a, b);
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Add;
  out->prev = {std::move(a), std::move(b)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, a = self->prev[0].get(), b = self->prev[1].get()]() {
      if (a->requires_grad)
        accum_grad(a->grad, self->grad);
      if (b->requires_grad)
        accum_grad(b->grad, self->grad);
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::subtract(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) {
  Tensor out_val = a->value.subtract(b->value);
  bool track = any_requires_grad(a, b);
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Subtract;
  out->prev = {std::move(a), std::move(b)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, a = self->prev[0].get(), b = self->prev[1].get()]() {
      if (a->requires_grad)
        accum_grad(a->grad, self->grad);
      if (b->requires_grad) {
        Tensor neg_g(self->grad.dims);
        for (size_t i = 0; i < neg_g.data_ref().size(); ++i)
          neg_g.data_ref()[i] = -self->grad.data_ref()[i];
        accum_grad(b->grad, neg_g);
      }
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::mul_scalar(std::shared_ptr<Variable> a, double s) {
  Tensor out_val = a->value.mult(s);
  bool track = a && a->requires_grad;
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::MulScalar;
  out->op_scalar = s;
  out->prev = {std::move(a)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get(), s]() {
      if (pa->requires_grad)
        accum_grad(pa->grad, self->grad.mult(s));
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::elementwise_mult(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) {
  Tensor out_val = a->value.elementwise_mult(b->value);
  bool track = any_requires_grad(a, b);
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::ElementwiseMult;
  out->prev = {std::move(a), std::move(b)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, a = self->prev[0].get(), b = self->prev[1].get()]() {
      if (a->requires_grad)
        accum_grad(a->grad, self->grad.elementwise_mult(b->value));
      if (b->requires_grad)
        accum_grad(b->grad, self->grad.elementwise_mult(a->value));
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::neg(std::shared_ptr<Variable> a) {
  Tensor out_val = a->value.neg();
  bool track = a && a->requires_grad;
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Neg;
  out->prev = {std::move(a)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get()]() {
      if (pa->requires_grad) {
        Tensor ng = self->grad.neg();
        accum_grad(pa->grad, ng);
      }
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::pow(std::shared_ptr<Variable> a, double exponent) {
  Tensor out_val = a->value.pow(exponent);
  bool track = a && a->requires_grad;
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Pow;
  out->prev = {std::move(a)};
  out->op_scalar = exponent;
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get(), exponent]() {
      if (!pa->requires_grad)
        return;
      Tensor chain(pa->value.dims);
      if (exponent == 0.0) {
        for (size_t i = 0; i < chain.data_ref().size(); ++i)
          chain.data_ref()[i] = 0;
      } else {
        Tensor d = pa->value.pow(exponent - 1.0);
        for (size_t i = 0; i < chain.data_ref().size(); ++i)
          chain.data_ref()[i] = exponent * d.data_ref()[i];
      }
      accum_grad(pa->grad, self->grad.elementwise_mult(chain));
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::relu(std::shared_ptr<Variable> a) {
  Tensor out_val = a->value.relu();
  bool track = a && a->requires_grad;
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Relu;
  out->prev = {std::move(a)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get()]() {
      if (!pa->requires_grad)
        return;
      Tensor mask(pa->value.dims);
      for (size_t i = 0; i < mask.data_ref().size(); ++i)
        mask.data_ref()[i] = pa->value.data_ref()[i] > 0 ? 1.0 : 0.0;
      accum_grad(pa->grad, self->grad.elementwise_mult(mask));
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::exp(std::shared_ptr<Variable> a) {
  Tensor out_val = a->value.exp();
  bool track = a && a->requires_grad;
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Exp;
  out->prev = {std::move(a)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get()]() {
      if (pa->requires_grad)
        accum_grad(pa->grad, self->grad.elementwise_mult(self->value));
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::bias_add(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) {
  Tensor out_val = a->value.bias_add(b->value);
  bool track = any_requires_grad(a, b);
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::BiasAdd;
  out->prev = {std::move(a), std::move(b)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get(), pb = self->prev[1].get()]() {
      if (pa->requires_grad)
        accum_grad(pa->grad, self->grad);
      if (pb->requires_grad) {
        if (self->grad.dims.size() != 2 || pb->grad.dims.size() != 2 || pb->grad.dims[0] != 1 ||
            self->grad.dims[1] != pb->grad.dims[1]) {
          throw std::runtime_error("bias_add backward: shape mismatch");
        }
        size_t B = self->grad.dims[0];
        size_t H = self->grad.dims[1];
        for (size_t j = 0; j < H; ++j) {
          double s = 0;
          for (size_t i = 0; i < B; ++i)
            s += self->grad.data_ref()[i * H + j];
          pb->grad.data_ref()[j] += s;
        }
      }
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::matmul(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) {
  if (a->value.transposed_ || b->value.transposed_)
    throw std::runtime_error("autograd matmul: transposed tensor views are not supported; use contiguous tensors");
  if (b->value.dims.size() != 2)
    throw std::runtime_error("autograd matmul: right operand must be 2D");

  Tensor out_val = a->value.matmul(b->value);
  bool track = any_requires_grad(a, b);
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Matmul;
  out->prev = {std::move(a), std::move(b)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get(), pb = self->prev[1].get()]() {
    if (pa->value.dims.size() == 2) {
      if (pa->requires_grad) {
        Tensor bt = pb->value.transpose();
        Tensor ga = self->grad.matmul(bt);
        accum_grad(pa->grad, ga);
      }
      if (pb->requires_grad) {
        Tensor at = pa->value.transpose();
        Tensor gb = at.matmul(self->grad);
        accum_grad(pb->grad, gb);
      }
    } else if (pa->value.dims.size() == 3) {
      size_t B = pa->value.dims[0];
      size_t M = pa->value.dims[1];
      size_t K = pa->value.dims[2];
      size_t N = pb->value.dims[1];
      if (pb->requires_grad) {
        Tensor gb({K, N});
        for (size_t bb = 0; bb < B; ++bb) {
          Tensor a_slice({M, K});
          for (size_t i = 0; i < M; ++i)
            for (size_t k = 0; k < K; ++k)
              a_slice.data_ref()[a_slice.index({i, k})] =
                  pa->value.data_ref()[pa->value.index({bb, i, k})];
          Tensor g_slice({M, N});
          for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
              g_slice.data_ref()[g_slice.index({i, j})] =
                  self->grad.data_ref()[self->grad.index({bb, i, j})];
          Tensor at = a_slice.transpose();
          Tensor contrib = at.matmul(g_slice);
          accum_grad(gb, contrib);
        }
        accum_grad(pb->grad, gb);
      }
      if (pa->requires_grad) {
        Tensor bt = pb->value.transpose();
        for (size_t bb = 0; bb < B; ++bb) {
          Tensor g_slice({M, N});
          for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
              g_slice.data_ref()[g_slice.index({i, j})] =
                  self->grad.data_ref()[self->grad.index({bb, i, j})];
          Tensor ga_slice = g_slice.matmul(bt);
          for (size_t i = 0; i < M; ++i)
            for (size_t k = 0; k < K; ++k)
              pa->grad.data_ref()[pa->grad.index({bb, i, k})] +=
                  ga_slice.data_ref()[ga_slice.index({i, k})];
        }
      }
    } else {
      throw std::runtime_error("autograd matmul: unsupported left operand rank");
    }
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::matmul_relu(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b) {
  if (a->value.transposed_ || b->value.transposed_)
    throw std::runtime_error("autograd matmul_relu: transposed tensor views are not supported; use contiguous tensors");
  if (b->value.dims.size() != 2)
    throw std::runtime_error("autograd matmul_relu: right operand must be 2D");

  Tensor out_val = a->value.matmul_relu(b->value);
  bool track = any_requires_grad(a, b);
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::MatmulRelu;
  out->prev = {std::move(a), std::move(b)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get(), pb = self->prev[1].get()]() {
    Tensor dz(self->grad.dims);
    for (size_t i = 0; i < dz.data_ref().size(); ++i)
      dz.data_ref()[i] = self->value.data_ref()[i] > 0 ? self->grad.data_ref()[i] : 0.0;
    if (pa->value.dims.size() == 2) {
      if (pa->requires_grad) {
        Tensor bt = pb->value.transpose();
        Tensor ga = dz.matmul(bt);
        accum_grad(pa->grad, ga);
      }
      if (pb->requires_grad) {
        Tensor at = pa->value.transpose();
        Tensor gb = at.matmul(dz);
        accum_grad(pb->grad, gb);
      }
    } else if (pa->value.dims.size() == 3) {
      size_t B = pa->value.dims[0];
      size_t M = pa->value.dims[1];
      size_t K = pa->value.dims[2];
      size_t N = pb->value.dims[1];
      if (pb->requires_grad) {
        Tensor gb({K, N});
        for (size_t bb = 0; bb < B; ++bb) {
          Tensor a_slice({M, K});
          for (size_t i = 0; i < M; ++i)
            for (size_t k = 0; k < K; ++k)
              a_slice.data_ref()[a_slice.index({i, k})] =
                  pa->value.data_ref()[pa->value.index({bb, i, k})];
          Tensor g_slice({M, N});
          for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
              g_slice.data_ref()[g_slice.index({i, j})] =
                  dz.data_ref()[dz.index({bb, i, j})];
          Tensor at = a_slice.transpose();
          Tensor contrib = at.matmul(g_slice);
          accum_grad(gb, contrib);
        }
        accum_grad(pb->grad, gb);
      }
      if (pa->requires_grad) {
        Tensor bt = pb->value.transpose();
        for (size_t bb = 0; bb < B; ++bb) {
          Tensor g_slice({M, N});
          for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j)
              g_slice.data_ref()[g_slice.index({i, j})] =
                  dz.data_ref()[dz.index({bb, i, j})];
          Tensor ga_slice = g_slice.matmul(bt);
          for (size_t i = 0; i < M; ++i)
            for (size_t k = 0; k < K; ++k)
              pa->grad.data_ref()[pa->grad.index({bb, i, k})] +=
                  ga_slice.data_ref()[ga_slice.index({i, k})];
        }
      }
    } else {
      throw std::runtime_error("autograd matmul_relu: unsupported left operand rank");
    }
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::sum_all(std::shared_ptr<Variable> a) {
  double s = 0;
  for (double v : a->value.data_ref())
    s += v;
  Tensor one({1});
  one.data_ref()[0] = s;
  bool track = a && a->requires_grad;
  auto out = std::make_shared<Variable>(one, track);
  out->op_kind = VariableOpKind::SumAll;
  out->prev = {std::move(a)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get()]() {
      if (!pa->requires_grad)
        return;
      double g = self->grad.data_ref()[0];
      for (size_t i = 0; i < pa->grad.data_ref().size(); ++i)
        pa->grad.data_ref()[i] += g;
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::reshape(std::shared_ptr<Variable> a, std::vector<size_t> new_dims) {
  Tensor out_val = a->value.reshape(new_dims);
  bool track = a && a->requires_grad;
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Reshape;
  out->prev = {std::move(a)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get()]() {
      if (pa->requires_grad) {
        Tensor g_reshaped = self->grad.reshape(pa->value.dims);
        accum_grad(pa->grad, g_reshaped);
      }
    };
  }
  return out;
}

std::shared_ptr<Variable> Variable::transpose(std::shared_ptr<Variable> a) {
  Tensor out_val = a->value.transpose();
  bool track = a && a->requires_grad;
  auto out = std::make_shared<Variable>(out_val, track);
  out->op_kind = VariableOpKind::Transpose;
  out->prev = {std::move(a)};
  if (track) {
    Variable* self = out.get();
    out->backward_fn = [self, pa = self->prev[0].get()]() {
      if (!pa->requires_grad)
        return;
      if (pa->value.dims.size() == 2) {
        size_t M = pa->value.dims[0];
        size_t N = pa->value.dims[1];
        for (size_t i = 0; i < M; ++i)
          for (size_t j = 0; j < N; ++j)
            pa->grad.data_ref()[pa->grad.index({i, j})] += self->grad.data_ref()[self->grad.index({j, i})];
      } else if (pa->value.dims.size() == 3) {
        size_t B = pa->value.dims[0];
        size_t M = pa->value.dims[1];
        size_t N = pa->value.dims[2];
        for (size_t b = 0; b < B; ++b)
          for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j) {
              size_t gi = self->grad.index({b, j, i});
              size_t pi = pa->grad.index({b, i, j});
              pa->grad.data_ref()[pi] += self->grad.data_ref()[gi];
            }
      }
    };
  }
  return out;
}
