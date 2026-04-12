#ifndef NN_C_API_H
#define NN_C_API_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

typedef struct nn_variable nn_variable_t;

#ifndef NN_API
#if defined(NN_C_STATIC)
#define NN_API
#elif defined(_WIN32)
#if defined(NN_C_BUILDING)
#define NN_API __declspec(dllexport)
#else
#define NN_API __declspec(dllimport)
#endif
#else
#define NN_API __attribute__((visibility("default")))
#endif
#endif

NN_API void nn_error_clear(void);
NN_API const char* nn_last_error(void);

NN_API nn_variable_t* nn_variable_from_data(const size_t* dims, size_t ndim, const double* data, int requires_grad);
NN_API void nn_variable_free(nn_variable_t* v);

NN_API nn_variable_t* nn_variable_add(nn_variable_t* a, nn_variable_t* b);
NN_API nn_variable_t* nn_variable_sub(nn_variable_t* a, nn_variable_t* b);
NN_API nn_variable_t* nn_variable_mul_scalar(nn_variable_t* a, double s);
NN_API nn_variable_t* nn_variable_ewm(nn_variable_t* a, nn_variable_t* b);
NN_API nn_variable_t* nn_variable_neg(nn_variable_t* a);
NN_API nn_variable_t* nn_variable_pow(nn_variable_t* a, double exponent);
NN_API nn_variable_t* nn_variable_relu(nn_variable_t* a);
NN_API nn_variable_t* nn_variable_exp(nn_variable_t* a);
NN_API nn_variable_t* nn_variable_bias_add(nn_variable_t* a, nn_variable_t* b);
NN_API nn_variable_t* nn_variable_matmul(nn_variable_t* a, nn_variable_t* b);
NN_API nn_variable_t* nn_variable_matmul_relu(nn_variable_t* a, nn_variable_t* b);
NN_API nn_variable_t* nn_variable_sum_all(nn_variable_t* a);
NN_API nn_variable_t* nn_variable_reshape(nn_variable_t* a, const size_t* new_dims, size_t new_ndim);
NN_API nn_variable_t* nn_variable_transpose(nn_variable_t* a);

NN_API void nn_variable_zero_grad(nn_variable_t* v);
NN_API int nn_variable_backward(nn_variable_t* root, const double* grad, size_t grad_len);

NN_API int nn_variable_requires_grad(const nn_variable_t* v);
NN_API size_t nn_variable_ndim(const nn_variable_t* v);
NN_API size_t nn_variable_numel(const nn_variable_t* v);
NN_API int nn_variable_copy_dims(const nn_variable_t* v, size_t* dims_out, size_t dims_cap, size_t* ndim_out);
NN_API int nn_variable_copy_value(const nn_variable_t* v, double* buf, size_t buf_cap);
NN_API int nn_variable_copy_grad(const nn_variable_t* v, double* buf, size_t buf_cap);

NN_API int nn_mlp2_read_dims(const char* path, uint32_t* n_in_out, uint32_t* n_h1_out, uint32_t* n_h2_out,
                             uint32_t* n_out_out);
NN_API int nn_mlp2_save(const char* path, uint32_t n_in, uint32_t n_h1, uint32_t n_h2, uint32_t n_out,
                        const double* w1, const double* b1, const double* w2, const double* b2, const double* w3,
                        const double* b3);
NN_API int nn_mlp2_load(const char* path, double* w1, size_t cap_w1, double* b1, size_t cap_b1, double* w2,
                        size_t cap_w2, double* b2, size_t cap_b2, double* w3, size_t cap_w3, double* b3,
                        size_t cap_b3, uint32_t* n_in_out, uint32_t* n_h1_out, uint32_t* n_h2_out,
                        uint32_t* n_out_out);

NN_API int nn_graphtoy_export_feedforward_cpp(nn_variable_t* root, nn_variable_t* input_leaf, const char* path,
                                              int emit_main, const char* graph_json_path);
NN_API int nn_graphtoy_export_feedforward_cpp_ex(nn_variable_t* root, nn_variable_t* input_leaf, const char* path,
                                                 int emit_main, int export_main_mnist_cli, const char* graph_json_path);
NN_API int nn_graphtoy_export_feedforward_graph_json(nn_variable_t* root, nn_variable_t* input_leaf,
                                                     const char* graph_json_path);

#ifdef __cplusplus
}
#endif

#endif
