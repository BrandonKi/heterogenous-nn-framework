#include <ml/mlp2_model.hpp>
#include <ml/nn.hpp>

#include "mnist_bin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

static std::string join_path(const std::string& a, const char* b) {
  if (a.empty())
    return b;
  if (a.back() == '/')
    return a + b;
  return a + "/" + b;
}

static std::shared_ptr<ml::Variable> linear_bias(std::shared_ptr<ml::Variable> ones,
                                                 std::shared_ptr<ml::Variable> xw,
                                                 std::shared_ptr<ml::Variable> bias_row) {
  return ml::Variable::add(xw, ml::Variable::matmul(ones, bias_row));
}

static std::shared_ptr<ml::Variable> mse_mean(std::shared_ptr<ml::Variable> pred,
                                                std::shared_ptr<ml::Variable> target, double scale) {
  auto d = ml::Variable::subtract(pred, target);
  auto sq = ml::Variable::elementwise_mult(d, d);
  return ml::Variable::mul_scalar(ml::Variable::sum_all(sq), scale);
}

static double run_test_accuracy(const MnistImages& x_test, const MnistLabels& y_test, size_t n_in, size_t n_h1,
                                size_t n_h2, size_t n_out, size_t test_bs, const std::vector<double>& w1,
                                const std::vector<double>& b1, const std::vector<double>& w2,
                                const std::vector<double>& b2, const std::vector<double>& w3,
                                const std::vector<double>& b3, std::vector<double>& xb, std::vector<double>& ones_col) {
  size_t correct = 0;
  size_t total = 0;
  auto w1v = ml::make_variable({n_in, n_h1}, w1, false);
  auto b1v = ml::make_variable({1, n_h1}, b1, false);
  std::shared_ptr<ml::Variable> w2v, b2v, w3v, b3v;
  if (n_h2 == 0) {
    w2v = ml::make_variable({n_h1, n_out}, w2, false);
    b2v = ml::make_variable({1, n_out}, b2, false);
  } else {
    w2v = ml::make_variable({n_h1, n_h2}, w2, false);
    b2v = ml::make_variable({1, n_h2}, b2, false);
    w3v = ml::make_variable({n_h2, n_out}, w3, false);
    b3v = ml::make_variable({1, n_out}, b3, false);
  }

  for (size_t s = 0; s < x_test.n; s += test_bs) {
    size_t bsz = std::min(test_bs, x_test.n - s);
    for (size_t r = 0; r < bsz; ++r)
      std::memcpy(xb.data() + r * n_in, x_test.pixels + (s + r) * n_in, n_in * sizeof(double));
    auto xv = ml::make_variable({bsz, n_in}, std::vector<double>(xb.begin(), xb.begin() + static_cast<std::ptrdiff_t>(bsz * n_in)), false);
    auto ones_v = ml::make_variable({bsz, 1}, std::vector<double>(ones_col.begin(), ones_col.begin() + static_cast<std::ptrdiff_t>(bsz)), false);
    auto h1_pre = linear_bias(ones_v, ml::Variable::matmul(xv, w1v), b1v);
    auto h1 = ml::Variable::relu(h1_pre);
    std::shared_ptr<ml::Variable> logits;
    if (n_h2 == 0) {
      logits = linear_bias(ones_v, ml::Variable::matmul(h1, w2v), b2v);
    } else {
      auto h2_pre = linear_bias(ones_v, ml::Variable::matmul(h1, w2v), b2v);
      auto h2 = ml::Variable::relu(h2_pre);
      logits = linear_bias(ones_v, ml::Variable::matmul(h2, w3v), b3v);
    }
    const auto& out = logits->value.data_ref();
    for (size_t r = 0; r < bsz; ++r) {
      int best = 0;
      double mv = out[r * n_out];
      for (size_t c = 1; c < n_out; ++c) {
        if (out[r * n_out + c] > mv) {
          mv = out[r * n_out + c];
          best = static_cast<int>(c);
        }
      }
      if (static_cast<int>(y_test.labels[s + r]) == best)
        ++correct;
      ++total;
    }
  }
  return 100.0 * static_cast<double>(correct) / static_cast<double>(total);
}

int main(int argc, char** argv) {
  const char* env = std::getenv("MNIST_BIN_DIR");
  std::string root = env ? env : "data/mnist_bin";
  std::optional<std::string> model_path;
  std::optional<std::string> save_path;
  int epochs = 1;
  size_t batch_size = 256;
  double lr = 0.1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) {
      model_path = argv[++i];
      continue;
    }
    if (a == "--save" && i + 1 < argc) {
      save_path = argv[++i];
      continue;
    }
    if (a == "--epochs" && i + 1 < argc) {
      int e = std::atoi(argv[++i]);
      epochs = e > 0 ? e : 1;
      continue;
    }
    if (a == "--batch-size" && i + 1 < argc) {
      unsigned long bs = std::strtoul(argv[++i], nullptr, 10);
      batch_size = bs > 0 ? static_cast<size_t>(bs) : 1;
      continue;
    }
    if (a == "--lr" && i + 1 < argc) {
      lr = std::strtod(argv[++i], nullptr);
      continue;
    }
    if (!a.empty() && a[0] != '-')
      root = a;
  }

  char err[256];
  MnistImages x_train{}, x_test{};
  MnistLabels y_train{}, y_test{};
  if (mnist_load_images(join_path(root, "train_images.bin").c_str(), &x_train, err, sizeof(err)) != 0) {
    std::cerr << "train_images: " << err << "\nRun: python3 scripts/prepare_mnist_bin.py\n";
    return 1;
  }
  if (mnist_load_labels(join_path(root, "train_labels.bin").c_str(), &y_train, err, sizeof(err)) != 0) {
    std::cerr << "train_labels: " << err << "\n";
    mnist_free_images(&x_train);
    return 1;
  }
  if (mnist_load_images(join_path(root, "test_images.bin").c_str(), &x_test, err, sizeof(err)) != 0) {
    std::cerr << "test_images: " << err << "\n";
    mnist_free_images(&x_train);
    mnist_free_labels(&y_train);
    return 1;
  }
  if (mnist_load_labels(join_path(root, "test_labels.bin").c_str(), &y_test, err, sizeof(err)) != 0) {
    std::cerr << "test_labels: " << err << "\n";
    mnist_free_images(&x_train);
    mnist_free_labels(&y_train);
    mnist_free_images(&x_test);
    return 1;
  }

  const size_t data_n_in = x_train.d;
  const size_t test_bs = 512;

  if (model_path) {
    ml::mlp2::Dims d{};
    std::vector<double> w1, b1, w2, b2, w3, b3;
    std::string emsg;
    if (!ml::mlp2::load(*model_path, d, w1, b1, w2, b2, w3, b3, &emsg)) {
      std::cerr << "mlp2 load: " << emsg << "\n";
      mnist_free_images(&x_train);
      mnist_free_labels(&y_train);
      mnist_free_images(&x_test);
      mnist_free_labels(&y_test);
      return 1;
    }
    if (static_cast<size_t>(d.n_in) != data_n_in) {
      std::cerr << "model n_in=" << d.n_in << " but data has " << data_n_in << " features\n";
      mnist_free_images(&x_train);
      mnist_free_labels(&y_train);
      mnist_free_images(&x_test);
      mnist_free_labels(&y_test);
      return 1;
    }
    const size_t n_in = static_cast<size_t>(d.n_in);
    const size_t n_h1 = static_cast<size_t>(d.n_h1);
    const size_t n_h2 = static_cast<size_t>(d.n_h2);
    const size_t n_out = static_cast<size_t>(d.n_out);
    std::vector<double> xb(test_bs * n_in);
    std::vector<double> ones_col(test_bs, 1.0);
    double acc = run_test_accuracy(x_test, y_test, n_in, n_h1, n_h2, n_out, test_bs, w1, b1, w2, b2, w3, b3, xb, ones_col);
    std::cout << "loaded " << *model_path << "  (n_in=" << n_in << ", n_h1=" << n_h1 << ", n_h2=" << (n_h2 ? std::to_string(n_h2) : "—")
              << ", n_out=" << n_out << ")\n";
    std::cout << "test accuracy " << acc << "%\n";
    mnist_free_images(&x_train);
    mnist_free_labels(&y_train);
    mnist_free_images(&x_test);
    mnist_free_labels(&y_test);
    return 0;
  }

  const size_t n_in = data_n_in;
  const size_t n_h1 = 256;
  const size_t n_h2 = 128;
  const size_t n_out = 10;

  std::mt19937_64 rng(42);
  std::normal_distribution<double> gauss(0.0, 1.0);

  std::vector<double> w1(n_in * n_h1);
  std::vector<double> b1(n_h1, 0.0);
  std::vector<double> w2(n_h1 * n_h2);
  std::vector<double> b2(n_h2, 0.0);
  std::vector<double> w3(n_h2 * n_out);
  std::vector<double> b3(n_out, 0.0);
  for (double& x : w1)
    x = gauss(rng) * std::sqrt(2.0 / static_cast<double>(n_in));
  for (double& x : w2)
    x = gauss(rng) * std::sqrt(2.0 / static_cast<double>(n_h1));
  for (double& x : w3)
    x = gauss(rng) * std::sqrt(2.0 / static_cast<double>(n_h2));

  std::vector<size_t> perm(x_train.n);
  std::vector<double> xb(std::max(batch_size, test_bs) * n_in);
  std::vector<double> yb(batch_size * n_out);
  std::vector<double> ones_col(std::max(batch_size, test_bs), 1.0);

  const size_t n_train = x_train.n;
  size_t max_train_batches = SIZE_MAX;
  if (const char* mb = std::getenv("MNIST_MAX_BATCHES")) {
    long v = std::strtol(mb, nullptr, 10);
    if (v > 0)
      max_train_batches = static_cast<size_t>(v);
  }

  for (int epoch = 0; epoch < epochs; ++epoch) {
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    double loss_sum = 0;
    size_t n_batches = 0;

    for (size_t start = 0; start < n_train; start += batch_size) {
      if (n_batches >= max_train_batches)
        break;
      size_t bsz = std::min(batch_size, n_train - start);
      for (size_t r = 0; r < bsz; ++r) {
        size_t idx = perm[start + r];
        std::memcpy(xb.data() + r * n_in, x_train.pixels + idx * n_in, n_in * sizeof(double));
        for (size_t c = 0; c < n_out; ++c)
          yb[r * n_out + c] = 0.0;
        yb[r * n_out + y_train.labels[idx]] = 1.0;
      }

      auto xv = ml::make_variable({bsz, n_in}, std::vector<double>(xb.begin(), xb.begin() + static_cast<std::ptrdiff_t>(bsz * n_in)), false);
      auto yv = ml::make_variable({bsz, n_out}, std::vector<double>(yb.begin(), yb.begin() + static_cast<std::ptrdiff_t>(bsz * n_out)), false);
      auto ones_v = ml::make_variable({bsz, 1}, std::vector<double>(ones_col.begin(), ones_col.begin() + static_cast<std::ptrdiff_t>(bsz)), false);

      auto w1v = ml::make_variable({n_in, n_h1}, w1, true);
      auto b1v = ml::make_variable({1, n_h1}, b1, true);
      auto w2v = ml::make_variable({n_h1, n_h2}, w2, true);
      auto b2v = ml::make_variable({1, n_h2}, b2, true);
      auto w3v = ml::make_variable({n_h2, n_out}, w3, true);
      auto b3v = ml::make_variable({1, n_out}, b3, true);

      auto h1_pre = linear_bias(ones_v, ml::Variable::matmul(xv, w1v), b1v);
      auto h1 = ml::Variable::relu(h1_pre);
      auto h2_pre = linear_bias(ones_v, ml::Variable::matmul(h1, w2v), b2v);
      auto h2 = ml::Variable::relu(h2_pre);
      auto logits = linear_bias(ones_v, ml::Variable::matmul(h2, w3v), b3v);
      double scale = 1.0 / static_cast<double>(bsz * n_out);
      auto loss = mse_mean(logits, yv, scale);
      loss->backward();

      const auto& gw1 = w1v->grad.data_ref();
      const auto& gb1 = b1v->grad.data_ref();
      const auto& gw2 = w2v->grad.data_ref();
      const auto& gb2 = b2v->grad.data_ref();
      const auto& gw3 = w3v->grad.data_ref();
      const auto& gb3 = b3v->grad.data_ref();
      for (size_t i = 0; i < w1.size(); ++i)
        w1[i] -= lr * gw1[i];
      for (size_t i = 0; i < b1.size(); ++i)
        b1[i] -= lr * gb1[i];
      for (size_t i = 0; i < w2.size(); ++i)
        w2[i] -= lr * gw2[i];
      for (size_t i = 0; i < b2.size(); ++i)
        b2[i] -= lr * gb2[i];
      for (size_t i = 0; i < w3.size(); ++i)
        w3[i] -= lr * gw3[i];
      for (size_t i = 0; i < b3.size(); ++i)
        b3[i] -= lr * gb3[i];

      loss_sum += loss->value.data_ref()[0];
      ++n_batches;
    }

    std::cout << "epoch " << (epoch + 1) << "/" << epochs << "  train mse " << (loss_sum / std::max(n_batches, size_t(1))) << "\n";
    double acc = run_test_accuracy(x_test, y_test, n_in, n_h1, n_h2, n_out, test_bs, w1, b1, w2, b2, w3, b3, xb, ones_col);
    std::cout << "           test accuracy " << acc << "%\n";
  }

  if (save_path) {
    ml::mlp2::Dims d{static_cast<std::uint32_t>(n_in), static_cast<std::uint32_t>(n_h1), static_cast<std::uint32_t>(n_h2),
                     static_cast<std::uint32_t>(n_out)};
    std::string emsg;
    if (!ml::mlp2::save(*save_path, d, w1, b1, w2, b2, &w3, &b3, &emsg)) {
      std::cerr << "mlp2 save: " << emsg << "\n";
      mnist_free_images(&x_train);
      mnist_free_labels(&y_train);
      mnist_free_images(&x_test);
      mnist_free_labels(&y_test);
      return 1;
    }
    std::cout << "saved " << *save_path << "\n";
  }

  std::cout << "done.\n";
  mnist_free_images(&x_train);
  mnist_free_labels(&y_train);
  mnist_free_images(&x_test);
  mnist_free_labels(&y_test);
  return 0;
}
