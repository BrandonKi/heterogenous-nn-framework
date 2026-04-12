#include "node_type.h"

#include <cstddef>

namespace kernels{

void matmul(double* __restrict__ in1, double* __restrict__ in2, double* __restrict__ out, size_t ldim, size_t mdim, size_t odim, NodeType type);

void matmul_At_B(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ out, size_t ldim, size_t mdim, size_t odim);

void matmul_A_Bt(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ out, size_t ldim, size_t mdim, size_t odim);

}
