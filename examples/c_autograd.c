#include <math.h>
#include <nn/c_api.h>
#include <stdio.h>
#include <stdlib.h>

static double max_abs_diff(const double* a, const double* b, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = fabs(a[i] - b[i]);
    if (d > m)
      m = d;
  }
  return m;
}

int main(void) {
  const double x_data[] = {
      0.1257302210933933,  -0.1321048632913019, 0.6404226504432821,  0.10490011715303971,
      -0.535669373161111,  0.36159505490948474, 1.3040000451301372,  0.9470809631292422,
      -0.7037352358069926, -1.2654214710460525, -0.6232744625373522, 0.0413259793472436,
  };
  const double w_data[] = {-2.3250307746388343, -0.21879166393254573, -1.2459109472530652,
                           -0.7322673547034516, -0.5442589828573099, -0.31630015636915454};
  const double gw_ref[] = {-1.1605213538930128, -1.1605213538930128, -1.1589438356984632,
                           -1.1589438356984632, 0.4029210342567283,  0.4029210342567283};
  const double gx_ref[] = {
      0.0, 0.0, 0.0,        -2.54382243857138, -1.978178301956517, -0.8605591392264644,
      0.0, 0.0, 0.0,        -2.54382243857138, -1.978178301956517, -0.8605591392264644,
  };

  const size_t xd[] = {4, 3};
  const size_t wd[] = {3, 2};

  nn_variable_t* x = nn_variable_from_data(xd, 2, x_data, 1);
  nn_variable_t* w = nn_variable_from_data(wd, 2, w_data, 1);
  if (!x || !w) {
    fprintf(stderr, "%s\n", nn_last_error() ? nn_last_error() : "alloc failed");
    return 1;
  }

  nn_variable_t* h = nn_variable_matmul(x, w);
  nn_variable_t* r = nn_variable_relu(h);
  nn_variable_t* loss = nn_variable_sum_all(r);
  if (!h || !r || !loss) {
    fprintf(stderr, "%s\n", nn_last_error() ? nn_last_error() : "graph failed");
    nn_variable_free(loss);
    nn_variable_free(r);
    nn_variable_free(h);
    nn_variable_free(w);
    nn_variable_free(x);
    return 1;
  }

  if (nn_variable_backward(loss, NULL, 0) != 0) {
    fprintf(stderr, "%s\n", nn_last_error() ? nn_last_error() : "backward failed");
    nn_variable_free(loss);
    nn_variable_free(r);
    nn_variable_free(h);
    nn_variable_free(w);
    nn_variable_free(x);
    return 1;
  }

  double gx[12], gw[6];
  if (nn_variable_copy_grad(x, gx, 12) != 0 || nn_variable_copy_grad(w, gw, 6) != 0) {
    fprintf(stderr, "%s\n", nn_last_error() ? nn_last_error() : "copy grad failed");
    nn_variable_free(loss);
    nn_variable_free(r);
    nn_variable_free(h);
    nn_variable_free(w);
    nn_variable_free(x);
    return 1;
  }

  const double tol = 1e-9;
  if (max_abs_diff(gw, gw_ref, 6) >= tol || max_abs_diff(gx, gx_ref, 12) >= tol) {
    fprintf(stderr, "gradient mismatch\n");
    nn_variable_free(loss);
    nn_variable_free(r);
    nn_variable_free(h);
    nn_variable_free(w);
    nn_variable_free(x);
    return 1;
  }

  printf("autograd matches reference\n");

  nn_variable_free(loss);
  nn_variable_free(r);
  nn_variable_free(h);
  nn_variable_free(w);
  nn_variable_free(x);
  return 0;
}
