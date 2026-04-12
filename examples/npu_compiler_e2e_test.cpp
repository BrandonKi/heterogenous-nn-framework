#include <ml/nn.hpp>

#include <sys/types.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

static std::string repo_root(const char* this_file) {
  std::string s(this_file);
  auto pos = s.rfind("/examples/");
  return pos == std::string::npos ? "." : s.substr(0, pos);
}

static int fail(const std::string& msg) {
  std::cerr << "FAIL: " << msg << "\n";
  return 1;
}

int main() {
  const std::string repo = repo_root(__FILE__);
  using ml::Variable;

  auto x = ml::make_variable({1, 3}, std::vector<double>{0.1, 0.2, 0.3}, false);
  auto w1 = ml::make_variable({3, 5}, std::vector<double>(15, 0.05), false);
  auto b1 = ml::make_variable({1, 5}, std::vector<double>(5, 0.01), false);
  auto w2 = ml::make_variable({5, 2}, std::vector<double>(10, 0.07), false);
  auto b2 = ml::make_variable({1, 2}, std::vector<double>(2, -0.02), false);
  auto logits = Variable::bias_add(Variable::matmul_relu(Variable::bias_add(Variable::matmul_relu(x, w1), b1), w2), b2);

  const std::string base = "/tmp/npu_e2e_" + std::to_string(static_cast<long long>(getpid()));
  const std::string cpp_path = base + ".cpp";
  const std::string weights_path = base + "_weights.inc";
  const std::string exe_path = base + "_exe";

  {
    std::ofstream f(cpp_path);
    std::ofstream w(weights_path);
    std::string err;
    ml::npu_compiler::ExportOptions opt;
    opt.embed_weights_in_main = false;
    opt.weights_stream = &w;
    const std::size_t wslash = weights_path.find_last_of("/\\");
    const std::string inc = wslash == std::string::npos ? weights_path : weights_path.substr(wslash + 1);
    opt.weights_include_filename = inc.c_str();
    if (!ml::npu_compiler::export_feedforward_cpp(logits.get(), x.get(), f, &err, opt))
      return fail(err);
  }

  std::ostringstream cmd;
  cmd << "bash \"" << repo << "/scripts/compile_npu_generated.sh\" \"" << cpp_path << "\" \"" << exe_path << "\"";
  if (std::system(cmd.str().c_str()) != 0)
    return fail("compile script failed (Boost + g++ -std=c++20)");

  if (std::system(exe_path.c_str()) != 0)
    return fail("generated executable failed");

  std::cout << "ok npu_compiler_e2e_test\n";
  return 0;
}
