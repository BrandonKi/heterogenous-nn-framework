#pragma once

#include "mlp2_model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ml {
namespace mlp2 {

struct Dims {
  std::uint32_t n_in = 0, n_h1 = 0, n_h2 = 0, n_out = 0;
};

inline bool save(const std::string& path, Dims d, const std::vector<double>& w1, const std::vector<double>& b1,
                 const std::vector<double>& w2, const std::vector<double>& b2, const std::vector<double>* w3,
                 const std::vector<double>* b3, std::string* err = nullptr) {
  mlp2_model_dims_t md{d.n_in, d.n_h1, d.n_h2, d.n_out};
  char ebuf[256];
  const double* pw = (d.n_h2 != 0 && w3) ? w3->data() : nullptr;
  const double* pb = (d.n_h2 != 0 && b3) ? b3->data() : nullptr;
  int rc = mlp2_model_save(path.c_str(), &md, w1.data(), b1.data(), w2.data(), b2.data(), pw, pb, ebuf, sizeof(ebuf));
  if (rc != 0 && err)
    *err = ebuf;
  return rc == 0;
}

inline bool load(const std::string& path, Dims& d, std::vector<double>& w1, std::vector<double>& b1,
                 std::vector<double>& w2, std::vector<double>& b2, std::vector<double>& w3,
                 std::vector<double>& b3, std::string* err = nullptr) {
  mlp2_model_dims_t hd{};
  char ebuf[256];
  if (mlp2_model_read_header(path.c_str(), &hd, ebuf, sizeof(ebuf)) != 0) {
    if (err)
      *err = ebuf;
    return false;
  }
  const size_t nw1 = static_cast<size_t>(hd.n_in) * static_cast<size_t>(hd.n_h1);
  const size_t nb1 = static_cast<size_t>(hd.n_h1);
  size_t nw2, nb2, nw3 = 0, nb3 = 0;
  if (hd.n_h2 == 0) {
    nw2 = static_cast<size_t>(hd.n_h1) * static_cast<size_t>(hd.n_out);
    nb2 = static_cast<size_t>(hd.n_out);
  } else {
    nw2 = static_cast<size_t>(hd.n_h1) * static_cast<size_t>(hd.n_h2);
    nb2 = static_cast<size_t>(hd.n_h2);
    nw3 = static_cast<size_t>(hd.n_h2) * static_cast<size_t>(hd.n_out);
    nb3 = static_cast<size_t>(hd.n_out);
  }
  w1.resize(nw1);
  b1.resize(nb1);
  w2.resize(nw2);
  b2.resize(nb2);
  w3.resize(nw3);
  b3.resize(nb3);
  mlp2_model_dims_t out{};
  double* pw3 = hd.n_h2 ? w3.data() : nullptr;
  double* pb3 = hd.n_h2 ? b3.data() : nullptr;
  int rc = mlp2_model_load(path.c_str(), w1.data(), w1.size(), b1.data(), b1.size(), w2.data(), w2.size(), b2.data(),
                           b2.size(), pw3, hd.n_h2 ? w3.size() : 0, pb3, hd.n_h2 ? b3.size() : 0, &out, ebuf,
                           sizeof(ebuf));
  if (rc != 0) {
    if (err)
      *err = ebuf;
    return false;
  }
  if (out.n_h2 == 0) {
    w3.clear();
    b3.clear();
  }
  d = {out.n_in, out.n_h1, out.n_h2, out.n_out};
  return true;
}

}  // namespace mlp2
}  // namespace ml
