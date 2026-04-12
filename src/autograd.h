#ifndef AUTOGRAD_H
#define AUTOGRAD_H

#include <functional>
#include <memory>
#include <unordered_set>
#include <vector>

#include "tensor.h"

#include <cstdint>

enum class VariableOpKind : std::uint8_t {
  Leaf = 0,
  Add,
  Subtract,
  MulScalar,
  ElementwiseMult,
  Neg,
  Pow,
  Relu,
  Exp,
  BiasAdd,
  Matmul,
  MatmulRelu,
  SumAll,
  Reshape,
  Transpose,
};

class Variable : public std::enable_shared_from_this<Variable> {
 public:
  Tensor value;
  Tensor grad;
  bool requires_grad = false;
  std::vector<std::shared_ptr<Variable>> prev;
  std::function<void()> backward_fn;
  double op_scalar = 0;
  VariableOpKind op_kind = VariableOpKind::Leaf;

  Variable(Tensor val, bool req_grad);

  void zero_grad_graph();
  void backward(const std::vector<double>& grad_output = {});
  void apply_grad_sgd(double lr);

  static std::shared_ptr<Variable> from_tensor(Tensor t, bool requires_grad = false);

  static std::shared_ptr<Variable> add(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b);
  static std::shared_ptr<Variable> subtract(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b);
  static std::shared_ptr<Variable> mul_scalar(std::shared_ptr<Variable> a, double s);
  static std::shared_ptr<Variable> elementwise_mult(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b);
  static std::shared_ptr<Variable> neg(std::shared_ptr<Variable> a);
  static std::shared_ptr<Variable> pow(std::shared_ptr<Variable> a, double exponent);
  static std::shared_ptr<Variable> relu(std::shared_ptr<Variable> a);
  static std::shared_ptr<Variable> exp(std::shared_ptr<Variable> a);
  static std::shared_ptr<Variable> bias_add(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b);
  static std::shared_ptr<Variable> matmul(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b);
  static std::shared_ptr<Variable> matmul_relu(std::shared_ptr<Variable> a, std::shared_ptr<Variable> b);
  static std::shared_ptr<Variable> sum_all(std::shared_ptr<Variable> a);
  static std::shared_ptr<Variable> reshape(std::shared_ptr<Variable> a, std::vector<size_t> new_dims);
  static std::shared_ptr<Variable> transpose(std::shared_ptr<Variable> a);

  static void graph_topo(Variable* root, std::vector<Variable*>& out);

 private:
  static void accum_grad(Tensor& acc, const Tensor& delta);
  static bool any_requires_grad(const std::shared_ptr<Variable>& a, const std::shared_ptr<Variable>& b);
  static void build_topo(Variable* root, std::vector<Variable*>& topo);
};

#endif
