#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlp2_model_dims {
  uint32_t n_in, n_h1, n_h2, n_out;
} mlp2_model_dims_t;

#define MLP2_MODEL_HEADER_BYTES 32

int mlp2_model_read_header(const char* path, mlp2_model_dims_t* dims, char* errbuf, size_t errcap);

int mlp2_model_save(const char* path, const mlp2_model_dims_t* dims, const double* w1, const double* b1,
                    const double* w2, const double* b2, const double* w3, const double* b3, char* errbuf,
                    size_t errcap);

int mlp2_model_load(const char* path, double* w1, size_t cap_w1, double* b1, size_t cap_b1, double* w2,
                    size_t cap_w2, double* b2, size_t cap_b2, double* w3, size_t cap_w3, double* b3, size_t cap_b3,
                    mlp2_model_dims_t* dims_out, char* errbuf, size_t errcap);

#ifdef __cplusplus
}
#endif
