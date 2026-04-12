#include "kernels.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace kernels {

namespace {

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

}  // namespace

static double* gpu_matmul_buffer = nullptr;
static size_t gpu_matmul_buffer_capacity = 0;

static void maybe_resize_buffer(size_t need_elements) {
    if (need_elements <= gpu_matmul_buffer_capacity)
        return;
    if (gpu_matmul_buffer) {
        cuda_check(cudaFree(gpu_matmul_buffer), "cudaFree(matmul buffer)");
        gpu_matmul_buffer = nullptr;
        gpu_matmul_buffer_capacity = 0;
    }
    cuda_check(cudaMalloc(&gpu_matmul_buffer, need_elements * sizeof(double)), "cudaMalloc(matmul buffer)");
    gpu_matmul_buffer_capacity = need_elements;
}

template<NodeType type = NodeType::MATMUL>
__global__ void matmul_kernel(double* __restrict__ in1, double* __restrict__ in2,
                              double* __restrict__ out, size_t ldim, size_t mdim, size_t odim) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t total = ldim * odim;
    if (index >= total)
        return;

    size_t idx = index / odim;
    size_t idy = index % odim;

    double sum = 0.0;
#pragma unroll 8
    for (size_t i = 0; i < mdim; ++i) {
        double a = in1[idx * mdim + i];
        double b = in2[i * odim + idy];
        sum += a * b;
    }
    switch (type) {
        case NodeType::MATMUL_RELU:
            out[idx * odim + idy] = sum > 0 ? sum : 0;
            break;
        case NodeType::MATMUL:
        default:
            out[idx * odim + idy] = sum;
            break;
    }
}

void matmul(double* __restrict__ in1, double* __restrict__ in2, double* __restrict__ out,
            size_t ldim, size_t mdim, size_t odim, NodeType type) {
    size_t s1_elems = ldim * mdim;
    size_t s2_elems = mdim * odim;
    size_t s3_elems = ldim * odim;
    size_t total_elems = s1_elems + s2_elems + s3_elems;
    maybe_resize_buffer(total_elems);

    double* gpu_in1 = gpu_matmul_buffer;
    double* gpu_in2 = gpu_matmul_buffer + s1_elems;
    double* gpu_out = gpu_matmul_buffer + s1_elems + s2_elems;
    size_t s1_bytes = s1_elems * sizeof(double);
    size_t s2_bytes = s2_elems * sizeof(double);
    size_t s3_bytes = s3_elems * sizeof(double);
    cuda_check(cudaMemcpy(gpu_in1, in1, s1_bytes, cudaMemcpyHostToDevice), "matmul H2D in1");
    cuda_check(cudaMemcpy(gpu_in2, in2, s2_bytes, cudaMemcpyHostToDevice), "matmul H2D in2");
    size_t total = ldim * odim;
    unsigned block_sz = 256;
    unsigned grid_sz = (unsigned)((total + block_sz - 1) / block_sz);
    switch (type) {
        case NodeType::MATMUL_RELU:
            matmul_kernel<NodeType::MATMUL_RELU>
                <<<grid_sz, block_sz>>>(gpu_in1, gpu_in2, gpu_out, ldim, mdim, odim);
            break;
        case NodeType::MATMUL:
        default:
            matmul_kernel<NodeType::MATMUL>
                <<<grid_sz, block_sz>>>(gpu_in1, gpu_in2, gpu_out, ldim, mdim, odim);
            break;
    }
    cuda_check(cudaGetLastError(), "matmul_kernel launch");
    cuda_check(cudaDeviceSynchronize(), "matmul_kernel sync");
    cuda_check(cudaMemcpy(out, gpu_out, s3_bytes, cudaMemcpyDeviceToHost), "matmul D2H out");
}

__global__ void matmul_At_B_kernel(const double* __restrict__ A, const double* __restrict__ B,
                                   double* __restrict__ out, size_t ldim, size_t mdim, size_t odim) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t total = mdim * odim;
    if (index >= total)
        return;
    size_t idx = index / odim;
    size_t idy = index % odim;
    double sum = 0.0;
#pragma unroll 8
    for (size_t k = 0; k < ldim; ++k) {
        sum += A[k * mdim + idx] * B[k * odim + idy];
    }
    out[idx * odim + idy] = sum;
}

void matmul_At_B(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ out,
                 size_t ldim, size_t mdim, size_t odim) {
    size_t a_elems = ldim * mdim;
    size_t b_elems = ldim * odim;
    size_t out_elems = mdim * odim;
    maybe_resize_buffer(a_elems + b_elems + out_elems);
    double* gpu_A = gpu_matmul_buffer;
    double* gpu_B = gpu_matmul_buffer + a_elems;
    double* gpu_out = gpu_matmul_buffer + a_elems + b_elems;
    cuda_check(cudaMemcpy(gpu_A, A, a_elems * sizeof(double), cudaMemcpyHostToDevice), "matmul_At_B H2D A");
    cuda_check(cudaMemcpy(gpu_B, B, b_elems * sizeof(double), cudaMemcpyHostToDevice), "matmul_At_B H2D B");
    size_t total = mdim * odim;
    unsigned block_sz = 256;
    unsigned grid_sz = (unsigned)((total + block_sz - 1) / block_sz);
    matmul_At_B_kernel<<<grid_sz, block_sz>>>(gpu_A, gpu_B, gpu_out, ldim, mdim, odim);
    cuda_check(cudaGetLastError(), "matmul_At_B launch");
    cuda_check(cudaDeviceSynchronize(), "matmul_At_B sync");
    cuda_check(cudaMemcpy(out, gpu_out, out_elems * sizeof(double), cudaMemcpyDeviceToHost), "matmul_At_B D2H");
}

// A is ldim×mdim row-major. B is the raw buffer of the *right* operand W (odim×mdim row-major),
// while the matmul is A @ W^T → out[i,j] = sum_k A[i,k] * W[j,k] = sum_k A[i,k] * B[j*mdim+k].
__global__ void matmul_A_Bt_kernel(const double* __restrict__ A, const double* __restrict__ B,
                                   double* __restrict__ out, size_t ldim, size_t mdim, size_t odim) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t total = ldim * odim;
    if (index >= total)
        return;
    size_t idx = index / odim;
    size_t idy = index % odim;
    double sum = 0.0;
#pragma unroll 8
    for (size_t k = 0; k < mdim; ++k) {
        sum += A[idx * mdim + k] * B[idy * mdim + k];
    }
    out[idx * odim + idy] = sum;
}

void matmul_A_Bt(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ out,
                 size_t ldim, size_t mdim, size_t odim) {
    size_t a_elems = ldim * mdim;
    size_t b_elems = odim * mdim;
    size_t out_elems = ldim * odim;
    maybe_resize_buffer(a_elems + b_elems + out_elems);

    double* gpu_A = gpu_matmul_buffer;
    double* gpu_B = gpu_matmul_buffer + a_elems;
    double* gpu_out = gpu_matmul_buffer + a_elems + b_elems;

    cuda_check(cudaMemcpy(gpu_A, A, a_elems * sizeof(double), cudaMemcpyHostToDevice), "matmul_A_Bt H2D A");
    cuda_check(cudaMemcpy(gpu_B, B, b_elems * sizeof(double), cudaMemcpyHostToDevice), "matmul_A_Bt H2D B");
    size_t total = ldim * odim;
    unsigned block_sz = 256;
    unsigned grid_sz = (unsigned)((total + block_sz - 1) / block_sz);
    matmul_A_Bt_kernel<<<grid_sz, block_sz>>>(gpu_A, gpu_B, gpu_out, ldim, mdim, odim);
    cuda_check(cudaGetLastError(), "matmul_A_Bt launch");
    cuda_check(cudaDeviceSynchronize(), "matmul_A_Bt sync");
    cuda_check(cudaMemcpy(out, gpu_out, out_elems * sizeof(double), cudaMemcpyDeviceToHost), "matmul_A_Bt D2H");
}

}  // namespace kernels
