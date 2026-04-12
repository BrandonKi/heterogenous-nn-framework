#include "mnist_bin_loader.h"
#include <nn/c_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t g_rng = 42ULL;
static double urand01(void) {
  g_rng = g_rng * 6364136223846793005ULL + 1ULL;
  return (g_rng >> 11) * (1.0 / 9007199254740992.0);
}

static double nrand(void) {
  double u = urand01() + 1e-12;
  double v = urand01();
  return sqrt(-2.0 * log(u)) * cos(2.0 * M_PI * v);
}

static void path_join(char* out, size_t cap, const char* a, const char* b) {
  if (a[0] == '\0')
    snprintf(out, cap, "%s", b);
  else if (a[strlen(a) - 1] == '/')
    snprintf(out, cap, "%s%s", a, b);
  else
    snprintf(out, cap, "%s/%s", a, b);
}

static nn_variable_t* linear_bias(nn_variable_t* ones, nn_variable_t* xw, nn_variable_t* bias_row) {
  nn_variable_t* p = nn_variable_matmul(ones, bias_row);
  if (!p)
    return NULL;
  nn_variable_t* s = nn_variable_add(xw, p);
  nn_variable_free(p);
  return s;
}

static nn_variable_t* mse_mean(nn_variable_t* pred, nn_variable_t* target, double scale) {
  nn_variable_t* d = nn_variable_sub(pred, target);
  if (!d)
    return NULL;
  nn_variable_t* sq = nn_variable_ewm(d, d);
  nn_variable_free(d);
  if (!sq)
    return NULL;
  nn_variable_t* s = nn_variable_sum_all(sq);
  nn_variable_free(sq);
  if (!s)
    return NULL;
  nn_variable_t* out = nn_variable_mul_scalar(s, scale);
  nn_variable_free(s);
  return out;
}

static void free_train_batch(nn_variable_t* loss, nn_variable_t* logits, nn_variable_t* h, nn_variable_t* b2v,
                             nn_variable_t* w2v, nn_variable_t* b1v, nn_variable_t* w1v, nn_variable_t* ones_v,
                             nn_variable_t* yv, nn_variable_t* xv) {
  if (loss)
    nn_variable_free(loss);
  if (logits)
    nn_variable_free(logits);
  if (h)
    nn_variable_free(h);
  if (b2v)
    nn_variable_free(b2v);
  if (w2v)
    nn_variable_free(w2v);
  if (b1v)
    nn_variable_free(b1v);
  if (w1v)
    nn_variable_free(w1v);
  if (ones_v)
    nn_variable_free(ones_v);
  if (yv)
    nn_variable_free(yv);
  if (xv)
    nn_variable_free(xv);
}

static void free_train_batch3(nn_variable_t* loss, nn_variable_t* logits, nn_variable_t* h2, nn_variable_t* h1,
                              nn_variable_t* b3v, nn_variable_t* w3v, nn_variable_t* b2v, nn_variable_t* w2v,
                              nn_variable_t* b1v, nn_variable_t* w1v, nn_variable_t* ones_v, nn_variable_t* yv,
                              nn_variable_t* xv) {
  if (loss)
    nn_variable_free(loss);
  if (logits)
    nn_variable_free(logits);
  if (h2)
    nn_variable_free(h2);
  if (h1)
    nn_variable_free(h1);
  if (b3v)
    nn_variable_free(b3v);
  if (w3v)
    nn_variable_free(w3v);
  if (b2v)
    nn_variable_free(b2v);
  if (w2v)
    nn_variable_free(w2v);
  if (b1v)
    nn_variable_free(b1v);
  if (w1v)
    nn_variable_free(w1v);
  if (ones_v)
    nn_variable_free(ones_v);
  if (yv)
    nn_variable_free(yv);
  if (xv)
    nn_variable_free(xv);
}

static double run_test_accuracy_c(const MnistImages* x_test, const MnistLabels* y_test, size_t n_in, size_t n_h1,
                                  size_t n_h2, size_t n_out, size_t test_bs, const double* w1, const double* b1,
                                  const double* w2, const double* b2, const double* w3, const double* b3, double* xb,
                                  double* onesd) {
  size_t dw1[2] = {n_in, n_h1};
  size_t db1[2] = {1, n_h1};
  size_t dw2[2], db2[2], dw3[2], db3[2];
  nn_variable_t* w1e = nn_variable_from_data(dw1, 2, w1, 0);
  nn_variable_t* b1e = nn_variable_from_data(db1, 2, b1, 0);
  nn_variable_t* w2e = NULL;
  nn_variable_t* b2e = NULL;
  nn_variable_t* w3e = NULL;
  nn_variable_t* b3e = NULL;
  if (n_h2 == 0) {
    dw2[0] = n_h1;
    dw2[1] = n_out;
    db2[0] = 1;
    db2[1] = n_out;
    w2e = nn_variable_from_data(dw2, 2, w2, 0);
    b2e = nn_variable_from_data(db2, 2, b2, 0);
  } else {
    dw2[0] = n_h1;
    dw2[1] = n_h2;
    db2[0] = 1;
    db2[1] = n_h2;
    dw3[0] = n_h2;
    dw3[1] = n_out;
    db3[0] = 1;
    db3[1] = n_out;
    w2e = nn_variable_from_data(dw2, 2, w2, 0);
    b2e = nn_variable_from_data(db2, 2, b2, 0);
    w3e = nn_variable_from_data(dw3, 2, w3, 0);
    b3e = nn_variable_from_data(db3, 2, b3, 0);
  }
  size_t correct = 0, total = 0;
  for (size_t s = 0; s < x_test->n; s += test_bs) {
    size_t bsz = test_bs;
    if (s + bsz > x_test->n)
      bsz = x_test->n - s;
    for (size_t r = 0; r < bsz; ++r)
      memcpy(xb + r * n_in, x_test->pixels + (s + r) * n_in, n_in * sizeof(double));
    size_t dx2[2] = {bsz, n_in};
    size_t d12[2] = {bsz, 1};
    nn_variable_t* xv = nn_variable_from_data(dx2, 2, xb, 0);
    nn_variable_t* ones_v = nn_variable_from_data(d12, 2, onesd, 0);
    nn_variable_t* xw = nn_variable_matmul(xv, w1e);
    nn_variable_t* h1p = linear_bias(ones_v, xw, b1e);
    nn_variable_free(xw);
    nn_variable_t* h1 = nn_variable_relu(h1p);
    nn_variable_free(h1p);
    nn_variable_t* logits = NULL;
    if (n_h2 == 0) {
      xw = nn_variable_matmul(h1, w2e);
      logits = linear_bias(ones_v, xw, b2e);
      nn_variable_free(xw);
    } else {
      xw = nn_variable_matmul(h1, w2e);
      nn_variable_t* h2p = linear_bias(ones_v, xw, b2e);
      nn_variable_free(xw);
      nn_variable_t* h2 = nn_variable_relu(h2p);
      nn_variable_free(h2p);
      xw = nn_variable_matmul(h2, w3e);
      logits = linear_bias(ones_v, xw, b3e);
      nn_variable_free(xw);
      nn_variable_free(h2);
    }
    nn_variable_free(h1);
    size_t nlog = bsz * n_out;
    double* outb = (double*)malloc(nlog * sizeof(double));
    nn_variable_copy_value(logits, outb, nlog);
    for (size_t r = 0; r < bsz; ++r) {
      int best = 0;
      double mv = outb[r * n_out];
      for (size_t c = 1; c < n_out; ++c) {
        if (outb[r * n_out + c] > mv) {
          mv = outb[r * n_out + c];
          best = (int)c;
        }
      }
      if ((int)y_test->labels[s + r] == best)
        correct++;
      total++;
    }
    free(outb);
    nn_variable_free(logits);
    nn_variable_free(ones_v);
    nn_variable_free(xv);
  }
  if (b3e)
    nn_variable_free(b3e);
  if (w3e)
    nn_variable_free(w3e);
  nn_variable_free(b2e);
  nn_variable_free(w2e);
  nn_variable_free(b1e);
  nn_variable_free(w1e);
  return 100.0 * (double)correct / (double)total;
}

int main(int argc, char** argv) {
  const char* model_path = NULL;
  const char* save_path = NULL;
  const char* envroot = getenv("MNIST_BIN_DIR");
  char rootbuf[512];
  rootbuf[0] = '\0';
  if (envroot)
    snprintf(rootbuf, sizeof(rootbuf), "%s", envroot);
  else
    snprintf(rootbuf, sizeof(rootbuf), "data/mnist_bin");
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
      model_path = argv[++i];
      continue;
    }
    if (strcmp(argv[i], "--save") == 0 && i + 1 < argc) {
      save_path = argv[++i];
      continue;
    }
    if (argv[i][0] != '-')
      snprintf(rootbuf, sizeof(rootbuf), "%s", argv[i]);
  }

  char path[600];
  char err[256];
  MnistImages x_train = {0}, x_test = {0};
  MnistLabels y_train = {0}, y_test = {0};

  path_join(path, sizeof(path), rootbuf, "train_images.bin");
  if (mnist_load_images(path, &x_train, err, sizeof(err)) != 0) {
    fprintf(stderr, "train_images: %s\nRun: python3 scripts/prepare_mnist_bin.py\n", err);
    return 1;
  }
  path_join(path, sizeof(path), rootbuf, "train_labels.bin");
  if (mnist_load_labels(path, &y_train, err, sizeof(err)) != 0) {
    fprintf(stderr, "train_labels: %s\n", err);
    mnist_free_images(&x_train);
    return 1;
  }
  path_join(path, sizeof(path), rootbuf, "test_images.bin");
  if (mnist_load_images(path, &x_test, err, sizeof(err)) != 0) {
    fprintf(stderr, "test_images: %s\n", err);
    mnist_free_images(&x_train);
    mnist_free_labels(&y_train);
    return 1;
  }
  path_join(path, sizeof(path), rootbuf, "test_labels.bin");
  if (mnist_load_labels(path, &y_test, err, sizeof(err)) != 0) {
    fprintf(stderr, "test_labels: %s\n", err);
    mnist_free_images(&x_train);
    mnist_free_labels(&y_train);
    mnist_free_images(&x_test);
    return 1;
  }

  const size_t batch_size = 256;
  const size_t test_bs = 512;

  if (model_path) {
    uint32_t ni = 0, nh1 = 0, nh2 = 0, no = 0;
    nn_error_clear();
    if (nn_mlp2_read_dims(model_path, &ni, &nh1, &nh2, &no) != 0) {
      fprintf(stderr, "mlp2: %s\n", nn_last_error() ? nn_last_error() : "?");
      mnist_free_images(&x_train);
      mnist_free_labels(&y_train);
      mnist_free_images(&x_test);
      mnist_free_labels(&y_test);
      return 1;
    }
    if ((size_t)ni != x_train.d) {
      fprintf(stderr, "model n_in=%u but data has %zu features\n", (unsigned)ni, (size_t)x_train.d);
      mnist_free_images(&x_train);
      mnist_free_labels(&y_train);
      mnist_free_images(&x_test);
      mnist_free_labels(&y_test);
      return 1;
    }
    size_t nw1 = (size_t)ni * (size_t)nh1;
    size_t nb1 = (size_t)nh1;
    size_t nw2, nb2, nw3 = 0, nb3 = 0;
    if (nh2 == 0) {
      nw2 = (size_t)nh1 * (size_t)no;
      nb2 = (size_t)no;
    } else {
      nw2 = (size_t)nh1 * (size_t)nh2;
      nb2 = (size_t)nh2;
      nw3 = (size_t)nh2 * (size_t)no;
      nb3 = (size_t)no;
    }
    double* w1 = (double*)malloc(nw1 * sizeof(double));
    double* b1 = (double*)malloc(nb1 * sizeof(double));
    double* w2 = (double*)malloc(nw2 * sizeof(double));
    double* b2 = (double*)malloc(nb2 * sizeof(double));
    double* w3 = nh2 ? (double*)malloc(nw3 * sizeof(double)) : NULL;
    double* b3 = nh2 ? (double*)malloc(nb3 * sizeof(double)) : NULL;
    uint32_t oi = 0, oh1 = 0, oh2 = 0, oo = 0;
    if (!w1 || !b1 || !w2 || !b2 || (nh2 && (!w3 || !b3)) ||
        nn_mlp2_load(model_path, w1, nw1, b1, nb1, w2, nw2, b2, nb2, w3, nw3, b3, nb3, &oi, &oh1, &oh2, &oo) != 0) {
      fprintf(stderr, "mlp2 load: %s\n", nn_last_error() ? nn_last_error() : "?");
      free(w1);
      free(b1);
      free(w2);
      free(b2);
      free(w3);
      free(b3);
      mnist_free_images(&x_train);
      mnist_free_labels(&y_train);
      mnist_free_images(&x_test);
      mnist_free_labels(&y_test);
      return 1;
    }
    double* xb = (double*)malloc(test_bs * (size_t)ni * sizeof(double));
    double* onesd = (double*)malloc(test_bs * sizeof(double));
    for (size_t i = 0; i < test_bs; ++i)
      onesd[i] = 1.0;
    double acc = run_test_accuracy_c(&x_test, &y_test, (size_t)oi, (size_t)oh1, (size_t)oh2, (size_t)oo, test_bs, w1,
                                     b1, w2, b2, nh2 ? w3 : NULL, nh2 ? b3 : NULL, xb, onesd);
    printf("loaded %s  (n_in=%u, n_h1=%u, n_h2=%u, n_out=%u)\n", model_path, oi, oh1, oh2, oo);
    printf("test accuracy %.2f%%\n", acc);
    free(onesd);
    free(xb);
    free(b3);
    free(w3);
    free(b2);
    free(w2);
    free(b1);
    free(w1);
    mnist_free_images(&x_train);
    mnist_free_labels(&y_train);
    mnist_free_images(&x_test);
    mnist_free_labels(&y_test);
    return 0;
  }

  const size_t n_in = x_train.d;
  const size_t n_h1 = 256;
  const size_t n_h2 = 128;
  const size_t n_out = 10;
  const int epochs = 1;
  const double lr = 0.1;

  size_t nw1 = n_in * n_h1, nw2 = n_h1 * n_h2, nw3 = n_h2 * n_out;
  double* w1 = (double*)malloc(nw1 * sizeof(double));
  double* b1 = (double*)calloc(n_h1, sizeof(double));
  double* w2 = (double*)malloc(nw2 * sizeof(double));
  double* b2 = (double*)calloc(n_h2, sizeof(double));
  double* w3 = (double*)malloc(nw3 * sizeof(double));
  double* b3 = (double*)calloc(n_out, sizeof(double));
  for (size_t i = 0; i < nw1; ++i)
    w1[i] = nrand() * sqrt(2.0 / (double)n_in);
  for (size_t i = 0; i < nw2; ++i)
    w2[i] = nrand() * sqrt(2.0 / (double)n_h1);
  for (size_t i = 0; i < nw3; ++i)
    w3[i] = nrand() * sqrt(2.0 / (double)n_h2);

  size_t xb_rows = batch_size > test_bs ? batch_size : test_bs;
  double* xb = (double*)malloc(xb_rows * n_in * sizeof(double));
  double* yb = (double*)malloc(batch_size * n_out * sizeof(double));
  double* onesd = (double*)malloc(xb_rows * sizeof(double));
  for (size_t i = 0; i < xb_rows; ++i)
    onesd[i] = 1.0;

  size_t* perm = (size_t*)malloc(x_train.n * sizeof(size_t));
  double* gw1 = (double*)malloc(nw1 * sizeof(double));
  double* gb1 = (double*)malloc(n_h1 * sizeof(double));
  double* gw2 = (double*)malloc(nw2 * sizeof(double));
  double* gb2 = (double*)malloc(n_h2 * sizeof(double));
  double* gw3 = (double*)malloc(nw3 * sizeof(double));
  double* gb3 = (double*)malloc(n_out * sizeof(double));

  const size_t n_train = x_train.n;
  size_t max_train_batches = (size_t)-1;
  {
    const char* mb = getenv("MNIST_MAX_BATCHES");
    if (mb) {
      long v = strtol(mb, NULL, 10);
      if (v > 0)
        max_train_batches = (size_t)v;
    }
  }

  size_t dw1[2], db1[2], dw2[2], db2[2], dw3[2], db3[2];
  dw1[0] = n_in;
  dw1[1] = n_h1;
  db1[0] = 1;
  db1[1] = n_h1;
  dw2[0] = n_h1;
  dw2[1] = n_h2;
  db2[0] = 1;
  db2[1] = n_h2;
  dw3[0] = n_h2;
  dw3[1] = n_out;
  db3[0] = 1;
  db3[1] = n_out;

  for (int epoch = 0; epoch < epochs; ++epoch) {
    for (size_t i = 0; i < n_train; ++i)
      perm[i] = i;
    for (size_t i = n_train - 1; i > 0; --i) {
      size_t j = (size_t)((urand01() * (double)(i + 1)));
      size_t t = perm[i];
      perm[i] = perm[j];
      perm[j] = t;
    }

    double loss_sum = 0;
    size_t n_batches = 0;

    for (size_t start = 0; start < n_train; start += batch_size) {
      if (n_batches >= max_train_batches)
        break;
      size_t bsz = batch_size;
      if (start + bsz > n_train)
        bsz = n_train - start;

      for (size_t r = 0; r < bsz; ++r) {
        size_t idx = perm[start + r];
        memcpy(xb + r * n_in, x_train.pixels + idx * n_in, n_in * sizeof(double));
        for (size_t c = 0; c < n_out; ++c)
          yb[r * n_out + c] = 0.0;
        yb[r * n_out + y_train.labels[idx]] = 1.0;
      }

      size_t dx[2] = {bsz, n_in};
      size_t dy[2] = {bsz, n_out};
      size_t d1[2] = {bsz, 1};

      nn_variable_t* xv = nn_variable_from_data(dx, 2, xb, 0);
      nn_variable_t* yv = nn_variable_from_data(dy, 2, yb, 0);
      nn_variable_t* ones_v = nn_variable_from_data(d1, 2, onesd, 0);
      nn_variable_t* w1v = nn_variable_from_data(dw1, 2, w1, 1);
      nn_variable_t* b1v = nn_variable_from_data(db1, 2, b1, 1);
      nn_variable_t* w2v = nn_variable_from_data(dw2, 2, w2, 1);
      nn_variable_t* b2v = nn_variable_from_data(db2, 2, b2, 1);
      nn_variable_t* w3v = nn_variable_from_data(dw3, 2, w3, 1);
      nn_variable_t* b3v = nn_variable_from_data(db3, 2, b3, 1);

      nn_variable_t* xw = nn_variable_matmul(xv, w1v);
      nn_variable_t* h1_pre = linear_bias(ones_v, xw, b1v);
      nn_variable_free(xw);
      nn_variable_t* h1 = nn_variable_relu(h1_pre);
      nn_variable_free(h1_pre);
      xw = nn_variable_matmul(h1, w2v);
      nn_variable_t* h2_pre = linear_bias(ones_v, xw, b2v);
      nn_variable_free(xw);
      nn_variable_t* h2 = nn_variable_relu(h2_pre);
      nn_variable_free(h2_pre);
      xw = nn_variable_matmul(h2, w3v);
      nn_variable_t* logits = linear_bias(ones_v, xw, b3v);
      nn_variable_free(xw);

      double scale = 1.0 / (double)(bsz * n_out);
      nn_variable_t* loss = mse_mean(logits, yv, scale);
      if (!loss || nn_variable_backward(loss, NULL, 0) != 0) {
        fprintf(stderr, "backward failed: %s\n", nn_last_error() ? nn_last_error() : "?");
        free_train_batch3(loss, logits, h2, h1, b3v, w3v, b2v, w2v, b1v, w1v, ones_v, yv, xv);
        goto cleanup;
      }

      if (nn_variable_copy_grad(w1v, gw1, nw1) != 0 || nn_variable_copy_grad(b1v, gb1, n_h1) != 0 ||
          nn_variable_copy_grad(w2v, gw2, nw2) != 0 || nn_variable_copy_grad(b2v, gb2, n_h2) != 0 ||
          nn_variable_copy_grad(w3v, gw3, nw3) != 0 || nn_variable_copy_grad(b3v, gb3, n_out) != 0) {
        fprintf(stderr, "grad copy failed\n");
        free_train_batch3(loss, logits, h2, h1, b3v, w3v, b2v, w2v, b1v, w1v, ones_v, yv, xv);
        goto cleanup;
      }

      for (size_t i = 0; i < nw1; ++i)
        w1[i] -= lr * gw1[i];
      for (size_t i = 0; i < n_h1; ++i)
        b1[i] -= lr * gb1[i];
      for (size_t i = 0; i < nw2; ++i)
        w2[i] -= lr * gw2[i];
      for (size_t i = 0; i < n_h2; ++i)
        b2[i] -= lr * gb2[i];
      for (size_t i = 0; i < nw3; ++i)
        w3[i] -= lr * gw3[i];
      for (size_t i = 0; i < n_out; ++i)
        b3[i] -= lr * gb3[i];

      {
        double buf[1];
        nn_variable_copy_value(loss, buf, 1);
        loss_sum += buf[0];
      }
      n_batches++;

      free_train_batch3(loss, logits, h2, h1, b3v, w3v, b2v, w2v, b1v, w1v, ones_v, yv, xv);
    }

    printf("epoch %d/%d  train mse %f\n", epoch + 1, epochs, loss_sum / (double)(n_batches ? n_batches : 1));

    double acc = run_test_accuracy_c(&x_test, &y_test, n_in, n_h1, n_h2, n_out, test_bs, w1, b1, w2, b2, w3, b3, xb,
                                       onesd);
    printf("           test accuracy %.2f%%\n", acc);
  }

  if (save_path) {
    nn_error_clear();
    if (nn_mlp2_save(save_path, (uint32_t)n_in, (uint32_t)n_h1, (uint32_t)n_h2, (uint32_t)n_out, w1, b1, w2, b2, w3,
                     b3) != 0)
      fprintf(stderr, "mlp2 save: %s\n", nn_last_error() ? nn_last_error() : "?");
    else
      printf("saved %s\n", save_path);
  }

  printf("done.\n");

cleanup:
  free(gb3);
  free(gw3);
  free(gb2);
  free(gw2);
  free(gb1);
  free(gw1);
  free(perm);
  free(onesd);
  free(yb);
  free(xb);
  free(b3);
  free(w3);
  free(b2);
  free(w2);
  free(b1);
  free(w1);
  mnist_free_images(&x_train);
  mnist_free_labels(&y_train);
  mnist_free_images(&x_test);
  mnist_free_labels(&y_test);
  return 0;
}
