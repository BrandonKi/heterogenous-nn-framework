#include <ml/nn.hpp>

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static int fail(const char* msg) {
  std::cerr << "FAIL: " << msg << "\n";
  return 1;
}

static void fill_iota(std::vector<double>& v) {
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = 0.01 * static_cast<double>(static_cast<int>(i % 31));
}

int main() {
  using ml::Variable;

  const std::size_t B = 1, n0 = 4, n1 = 7, n2 = 5, n3 = 3;
  std::vector<double> x0(B * n0);
  fill_iota(x0);
  auto x = ml::make_variable({B, n0}, std::move(x0), false);

  std::vector<double> w1v(n0 * n1);
  fill_iota(w1v);
  auto w1 = ml::make_variable({n0, n1}, std::move(w1v), false);
  std::vector<double> b1v(1 * n1);
  fill_iota(b1v);
  auto b1 = ml::make_variable({1, n1}, std::move(b1v), false);

  std::vector<double> w2v(n1 * n2);
  fill_iota(w2v);
  auto w2 = ml::make_variable({n1, n2}, std::move(w2v), false);
  std::vector<double> b2v(1 * n2);
  fill_iota(b2v);
  auto b2 = ml::make_variable({1, n2}, std::move(b2v), false);

  std::vector<double> w3v(n2 * n3);
  fill_iota(w3v);
  auto w3 = ml::make_variable({n2, n3}, std::move(w3v), false);
  std::vector<double> b3v(1 * n3);
  fill_iota(b3v);
  auto b3 = ml::make_variable({1, n3}, std::move(b3v), false);

  auto h1 = Variable::bias_add(Variable::matmul_relu(x, w1), b1);
  auto h2 = Variable::bias_add(Variable::matmul_relu(h1, w2), b2);
  auto logits = Variable::bias_add(Variable::matmul(h2, w3), b3);

  std::ostringstream oss;
  std::ostringstream ojson;
  std::string err;
  ml::npu_compiler::ExportOptions xopt;
  xopt.graph_viz_json_os = &ojson;
  if (!ml::npu_compiler::export_feedforward_cpp(logits.get(), x.get(), oss, &err, xopt))
    return fail(err.c_str());
  const std::string cpp = oss.str();
  const std::string json = ojson.str();
  if (json.find("ml_proj.npu_graph") == std::string::npos)
    return fail("graph viz JSON missing schema");
  if (json.find("\"k0\"") == std::string::npos)
    return fail("graph viz JSON missing k0 node");
  if (cpp.find("GtContext") == std::string::npos)
    return fail("generated source missing GtContext");
  if (cpp.find("struct K_0") == std::string::npos)
    return fail("generated source missing K_0");
  if (cpp.find("k_w_0") == std::string::npos)
    return fail("generated source missing weights");

  // --- Negative: unsupported op (elementwise add merges two inputs) ---
  std::vector<double> y0(B * n0);
  fill_iota(y0);
  auto y = ml::make_variable({B, n0}, std::move(y0), false);
  auto bad = Variable::add(x, y);
  std::string err2;
  std::ostringstream dead;
  if (ml::npu_compiler::export_feedforward_cpp(bad.get(), x.get(), dead, &err2, {}))
    return fail("expected export failure for add()");
  if (err2.empty())
    return fail("expected error message");

  std::ostringstream oj2;
  if (!ml::npu_compiler::export_feedforward_graph_viz_json(logits.get(), x.get(), oj2, &err))
    return fail(err.c_str());
  if (oj2.str().find("\"mode\": \"feedforward\"") == std::string::npos)
    return fail("standalone graph json export mismatch");

  // MNIST CLI main: generated source must reference MIDX reader and flags
  std::ostringstream omnist;
  ml::npu_compiler::ExportOptions mnist_opt;
  mnist_opt.export_main_mnist_cli = true;
  mnist_opt.emit_main = true;
  std::string err_mnist;
  if (!ml::npu_compiler::export_feedforward_cpp(logits.get(), x.get(), omnist, &err_mnist, mnist_opt))
    return fail(err_mnist.c_str());
  const std::string cpp_mnist = omnist.str();
  if (cpp_mnist.find("--mnist-bin-dir") == std::string::npos)
    return fail("MNIST main missing --mnist-bin-dir");
  if (cpp_mnist.find("test_images.bin") == std::string::npos)
    return fail("MNIST main missing test_images.bin");
  if (cpp_mnist.find("MIDX") == std::string::npos)
    return fail("MNIST main missing MIDX");
  if (cpp_mnist.find("test_labels.bin") == std::string::npos)
    return fail("MNIST main missing test_labels.bin");
  if (cpp_mnist.find("ground_truth_label") == std::string::npos)
    return fail("MNIST main missing ground_truth_label");
  if (cpp_mnist.find("predicted_label") == std::string::npos)
    return fail("MNIST main missing predicted_label");

  // Split weights: main references include; arrays live in second stream
  std::ostringstream omain;
  std::ostringstream oweights;
  const std::string split_inc = "split_demo_weights.inc";
  ml::npu_compiler::ExportOptions split_opt;
  split_opt.graph_viz_json_os = nullptr;
  split_opt.embed_weights_in_main = false;
  split_opt.weights_stream = &oweights;
  split_opt.weights_include_filename = split_inc.c_str();
  std::string err_split;
  if (!ml::npu_compiler::export_feedforward_cpp(logits.get(), x.get(), omain, &err_split, split_opt))
    return fail(err_split.c_str());
  const std::string main_s = omain.str();
  const std::string w_s = oweights.str();
  if (main_s.find("#include \"" + split_inc + "\"") == std::string::npos)
    return fail("split export: main missing #include for weights");
  if (main_s.find("static constexpr double k_w_0") != std::string::npos)
    return fail("split export: weight array should not appear in main");
  if (w_s.find("static constexpr double k_w_0") == std::string::npos)
    return fail("split export: weights stream missing k_w_0");

  std::cout << "ok npu_compiler_test\n";
  return 0;
}
