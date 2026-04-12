#ifndef TENSOR_H
#define TENSOR_H

#include <cmath>
#include <vector>
#include <memory>
#include <stdexcept>
#include <sstream>
#include "kernels.h"
#include "node_type.h"

class Node;

class Tensor{
public:
  std::shared_ptr<std::vector<double>> data_;
  std::vector<size_t> dims;
  bool transposed_ = false;

  std::vector<double>& data_ref() { return *data_; }
  const std::vector<double>& data_ref() const { return *data_; }
  
  Tensor(std::vector<size_t> dims) : dims(dims){
    size_t len = 1;
    for(auto d : dims)
      len *= d;
    data_ = std::make_shared<std::vector<double>>(len);
  }

  Tensor(std::vector<size_t> dims, std::shared_ptr<std::vector<double>> data) : data_(std::move(data)), dims(std::move(dims)) {}

  Tensor(std::vector<size_t> dims,std::vector<std::vector<size_t>> idx,std::vector<double> val) : dims(dims){
    size_t len = 1;
    for(auto d : dims)
      len *= d;
    data_ = std::make_shared<std::vector<double>>(len);
    for(size_t i = 0;i < idx.size();++i){
      data_ref()[index(idx[i])] = val[i];
    }
  }

  static Tensor* ones(std::vector<size_t> dims){
    Tensor *ret = new Tensor(dims);
    #pragma omp simd
    for(size_t i = 0;i < ret->data_ref().size();++i)
      ret->data_ref()[i] = 1;
    return ret;
  }

  size_t index(std::vector<size_t> x){
    if(transposed_ && dims.size() == 2){
      return x[1] * dims[0] + x[0];
    }
    size_t ret = 0;
    size_t prod = 1;
    for(int i = dims.size() - 1;i >= 0;--i){
      ret += x[i] * prod;
      prod *= dims[i];
    } 
    return ret;
  }

  Tensor reshape(std::vector<size_t> new_dims){
    size_t len = 1;
    for(auto d : new_dims)
      len *= d;
    return Tensor(new_dims, data_);
  }

  Tensor transpose(){
    if(dims.size() == 2){
      Tensor ret({dims[1], dims[0]}, data_);
      ret.transposed_ = true;
      return ret;
    }else if(dims.size() == 3){
      Tensor ret({dims[0],dims[2],dims[1]});
      for(size_t b = 0;b < dims[0];++b){
        for(size_t i = 0;i < dims[1];++i){
          for(size_t j = 0;j < dims[2];++j){
            ret.data_ref()[ret.index({b,j,i})] = data_ref()[index({b,i,j})];
          }
        }
      }
      return ret;
    }else{
      throw std::runtime_error("The tensor must be 2D or batched 2D tensors");
    }
  }

  Tensor neg(){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = -data_ref()[i];
    return ret;
  }
  
  Tensor reciprocal(){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = 1.0 / data_ref()[i];
    return ret;
  }

  Tensor add(Tensor x){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = data_ref()[i] + x.data_ref()[i];
    return ret;
  }
  
  Tensor subtract(Tensor x){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = data_ref()[i] - x.data_ref()[i];
    return ret;
  }

  Tensor mult(double x){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = data_ref()[i] * x;
    return ret;
  }
  
  Tensor elementwise_mult(Tensor x){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = data_ref()[i] * x.data_ref()[i];
    return ret;
  }
  
  Tensor pow(double x){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = std::pow(data_ref()[i],x);
    return ret;
  }
  
  Tensor relu(){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = data_ref()[i] > 0 ? data_ref()[i] : 0;
    return ret;
  }

  Tensor binarilize(){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = data_ref()[i] > 0 ? 1 : 0;
    return ret;
  }

  Tensor exp(){
    Tensor ret(dims);
    #pragma omp simd
    for(size_t i = 0;i < data_ref().size();++i)
      ret.data_ref()[i] = std::exp(data_ref()[i]);
    return ret;

  }

  Tensor matmul(Tensor x){
    if(x.dims.size() != 2){
      throw std::runtime_error("The right operand of matmul must be 2D tensors");
    }
    if(dims.size() != 2 && dims.size() != 3){
      throw std::runtime_error("The left operand of matmul must be 2D tensors or batched 2D tensors");
    }
    if(dims[dims.size() - 1] != x.dims[0]){
      throw std::runtime_error("Mismatched matmul matrix dimentions");
    }
    if(dims.size() == 2){
      Tensor ret({dims[0],x.dims[1]});
      #ifdef CPU
      #pragma omp parallel for collapse(2) schedule(static)
      for(size_t i = 0;i < dims[0];++i){
        for(size_t j = 0;j < x.dims[1];++j){
          for(size_t k = 0;k < dims[1];++k){
            ret.data_ref()[ret.index({i,j})] += data_ref()[index({i,k})] * x.data_ref()[x.index({k,j})];
          }
        }
      }
      #else
      size_t M = dims[0];
      size_t K = dims[1];
      size_t N = x.dims[1];
      unsigned long long flops = (unsigned long long)M * N * K;
      const unsigned long long FLOP_THRESHOLD_CPU = (unsigned long long)64 * 64 * 32;
      auto matmul_indexed = [&]() {
        for (size_t i = 0; i < dims[0]; ++i) {
          for (size_t j = 0; j < x.dims[1]; ++j) {
            for (size_t k = 0; k < dims[1]; ++k) {
              ret.data_ref()[ret.index({i, j})] +=
                  data_ref()[index({i, k})] * x.data_ref()[x.index({k, j})];
            }
          }
        }
      };
      if (transposed_ || x.transposed_) {
        if (flops <= FLOP_THRESHOLD_CPU) {
          matmul_indexed();
        } else if (transposed_ && !x.transposed_) {
          kernels::matmul_At_B(data_ref().data(), x.data_ref().data(), ret.data_ref().data(), dims[1], dims[0],
                               x.dims[1]);
        } else if (!transposed_ && x.transposed_) {
          kernels::matmul_A_Bt(data_ref().data(), x.data_ref().data(), ret.data_ref().data(), dims[0], dims[1],
                               x.dims[1]);
        } else {
          matmul_indexed();
        }
      } else if (flops <= FLOP_THRESHOLD_CPU) {
        double* retp = ret.data_ref().data();
        const double* ap = data_ref().data();
        const double* xp = x.data_ref().data();
        for (size_t i = 0; i < M; ++i) {
          double* ret_row = retp + i * N;
          const double* a_row = ap + i * K;
          for (size_t k = 0; k < K; ++k) {
            double a_ik = a_row[k];
            const double* x_row = xp + k * N;
            for (size_t j = 0; j < N; ++j) {
              ret_row[j] += a_ik * x_row[j];
            }
          }
        }
      } else {
        kernels::matmul(data_ref().data(), x.data_ref().data(), ret.data_ref().data(), dims[0], dims[1], x.dims[1],
                        NodeType::MATMUL);
      }
      #endif
      return ret;
    }else{
      Tensor ret({dims[0],dims[1],x.dims[1]});
      #pragma omp parallel for collapse(3) schedule(static)
      for(size_t b = 0;b < dims[0];++b){
        for(size_t i = 0;i < dims[1];++i){
          for(size_t j = 0;j < x.dims[1];++j){
            for(size_t k = 0;k < dims[2];++k){
              ret.data_ref()[ret.index({b,i,j})] += data_ref()[index({b,i,k})] * x.data_ref()[x.index({k,j})];
            }
          }
        }
      }
      return ret;
    }
  }

  Tensor bias_add(Tensor b){
    if (transposed_ || b.transposed_) {
      throw std::runtime_error("bias_add: transposed tensor views are not supported");
    }
    if (dims.size() != 2 || b.dims.size() != 2 || b.dims[0] != 1 || b.dims[1] != dims[1]) {
      throw std::runtime_error("bias_add: expected left (B,H) and right (1,H)");
    }
    Tensor ret(dims);
    size_t B = dims[0];
    size_t H = dims[1];
    const double* ap = data_ref().data();
    const double* bp = b.data_ref().data();
    double* rp = ret.data_ref().data();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < B; ++i) {
      size_t row = i * H;
      for (size_t j = 0; j < H; ++j) {
        rp[row + j] = ap[row + j] + bp[j];
      }
    }
    return ret;
  }

  Tensor matmul_relu(Tensor x){
    if(x.dims.size() != 2){
      throw std::runtime_error("The right operand of matmul_relu must be 2D tensors");
    }
    if(dims.size() != 2 && dims.size() != 3){
      throw std::runtime_error("The left operand of matmul_relu must be 2D tensors or batched 2D tensors");
    }
    if(dims[dims.size() - 1] != x.dims[0]){
      throw std::runtime_error("Mismatched matmul_relu matrix dimensions");
    }
    if(dims.size() == 2){
      Tensor ret({dims[0],x.dims[1]});
      #ifdef CPU
      #pragma omp parallel for collapse(2) schedule(static)
      for(size_t i = 0;i < dims[0];++i){
        for(size_t j = 0;j < x.dims[1];++j){
          double sum = 0;
          for(size_t k = 0;k < dims[1];++k){
            sum += data_ref()[index({i,k})] * x.data_ref()[x.index({k,j})];
          }
          ret.data_ref()[ret.index({i,j})] = sum > 0 ? sum : 0;
        }
      }
      #else
      size_t M = dims[0];
      size_t K = dims[1];
      size_t N = x.dims[1];
      unsigned long long flops = (unsigned long long)M * N * K;
      const unsigned long long FLOP_THRESHOLD_CPU = (unsigned long long)64 * 64 * 32;
      auto matmul_relu_indexed = [&]() {
        for (size_t i = 0; i < dims[0]; ++i) {
          for (size_t j = 0; j < x.dims[1]; ++j) {
            double sum = 0;
            for (size_t k = 0; k < dims[1]; ++k) {
              sum += data_ref()[index({i, k})] * x.data_ref()[x.index({k, j})];
            }
            ret.data_ref()[ret.index({i, j})] = sum > 0 ? sum : 0;
          }
        }
      };
      if (transposed_ || x.transposed_) {
        if (flops <= FLOP_THRESHOLD_CPU) {
          matmul_relu_indexed();
        } else if (transposed_ && !x.transposed_) {
          kernels::matmul_At_B(data_ref().data(), x.data_ref().data(), ret.data_ref().data(), dims[1], dims[0],
                               x.dims[1]);
          #pragma omp simd
          for (size_t i = 0; i < ret.data_ref().size(); ++i)
            ret.data_ref()[i] = ret.data_ref()[i] > 0 ? ret.data_ref()[i] : 0;
        } else if (!transposed_ && x.transposed_) {
          kernels::matmul_A_Bt(data_ref().data(), x.data_ref().data(), ret.data_ref().data(), dims[0], dims[1],
                               x.dims[1]);
          #pragma omp simd
          for (size_t i = 0; i < ret.data_ref().size(); ++i)
            ret.data_ref()[i] = ret.data_ref()[i] > 0 ? ret.data_ref()[i] : 0;
        } else {
          matmul_relu_indexed();
        }
      } else if (flops <= FLOP_THRESHOLD_CPU) {
        double* retp = ret.data_ref().data();
        const double* ap = data_ref().data();
        const double* xp = x.data_ref().data();
        for (size_t i = 0; i < M; ++i) {
          double* ret_row = retp + i * N;
          const double* a_row = ap + i * K;
          for (size_t k = 0; k < K; ++k) {
            double a_ik = a_row[k];
            const double* x_row = xp + k * N;
            for (size_t j = 0; j < N; ++j) {
              ret_row[j] += a_ik * x_row[j];
            }
          }
          for (size_t j = 0; j < N; ++j) {
            ret_row[j] = ret_row[j] > 0 ? ret_row[j] : 0;
          }
        }
      } else {
        kernels::matmul(data_ref().data(), x.data_ref().data(), ret.data_ref().data(), dims[0], dims[1], x.dims[1],
                        NodeType::MATMUL_RELU);
      }
      #endif
      return ret;
    }else{
      Tensor ret({dims[0],dims[1],x.dims[1]});
      #pragma omp parallel for collapse(3) schedule(static)
      for(size_t b = 0;b < dims[0];++b){
        for(size_t i = 0;i < dims[1];++i){
          for(size_t j = 0;j < x.dims[1];++j){
            double sum = 0;
            for(size_t k = 0;k < dims[2];++k){
              sum += data_ref()[index({b,i,k})] * x.data_ref()[x.index({k,j})];
            }
            ret.data_ref()[ret.index({b,i,j})] = sum > 0 ? sum : 0;
          }
        }
      }
      return ret;
    }
  }

  void print(){
    std::ostringstream oss;
    for(size_t i = 0;i < data_ref().size();++i)
      oss << data_ref()[i] << '\n';
    fwrite(oss.str().data(), 1, oss.str().size(), stdout);
  }

  std::vector<double> get_data(){
    return data_ref();
  }

  std::vector<size_t> get_dims(){
    return dims;
  }
  
};

#endif
