#pragma once

#include "autograd.h"

#include <cstddef>
#include <iosfwd>
#include <string>

namespace ml {
namespace npu_compiler {

struct ExportOptions {
  std::size_t fifo_depth = 64;
  bool emit_main = true;
  bool export_main_mnist_cli = false;
  std::ostream* graph_viz_json_os = nullptr;
  bool embed_weights_in_main = true;
  std::ostream* weights_stream = nullptr;
  const char* weights_include_filename = nullptr;
};

bool export_feedforward_cpp(const Variable* root, const Variable* input_leaf, std::ostream& os,
                            std::string* err = nullptr, const ExportOptions& opt = {});

bool export_feedforward_graph_viz_json(const Variable* root, const Variable* input_leaf, std::ostream& json_os,
                                       std::string* err = nullptr, std::size_t fifo_depth = 64);

}  // namespace npu_compiler
}  // namespace ml
