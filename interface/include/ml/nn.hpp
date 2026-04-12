#pragma once

#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "tensor.h"
#include "autograd.h"
#include "npu_compiler.h"

namespace ml {

using Tensor = ::Tensor;
using Variable = ::Variable;

inline std::shared_ptr<Variable> make_variable(std::vector<size_t> dims, std::vector<double> data,
                                                 bool requires_grad = false) {
  size_t n = 1;
  for (size_t d : dims)
    n *= d;
  if (data.size() != n)
    throw std::runtime_error("ml::make_variable: data length does not match product(dims)");
  Tensor t(std::move(dims));
  std::memcpy(t.data_ref().data(), data.data(), n * sizeof(double));
  return Variable::from_tensor(std::move(t), requires_grad);
}

}  // namespace ml
