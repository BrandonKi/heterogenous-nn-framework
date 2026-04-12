#include "mlp2_model.h"

#include <cstdio>
#include <cstring>

namespace {

void set_err(char* errbuf, size_t errcap, const char* msg) {
  if (errbuf && errcap > 0) {
    std::snprintf(errbuf, errcap, "%s", msg);
    errbuf[errcap - 1] = '\0';
  }
}

int read_exact(FILE* f, void* p, size_t n, char* errbuf, size_t errcap) {
  if (n == 0)
    return 0;
  if (std::fread(p, 1, n, f) != n) {
    set_err(errbuf, errcap, "mlp2: unexpected EOF or read error");
    return -1;
  }
  return 0;
}

int write_exact(FILE* f, const void* p, size_t n, char* errbuf, size_t errcap) {
  if (n == 0)
    return 0;
  if (std::fwrite(p, 1, n, f) != n) {
    set_err(errbuf, errcap, "mlp2: write error");
    return -1;
  }
  return 0;
}

int read_u32_le(FILE* f, uint32_t* out, char* errbuf, size_t errcap) {
  unsigned char b[4];
  if (read_exact(f, b, 4, errbuf, errcap) != 0)
    return -1;
  *out = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
         (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
  return 0;
}

int write_u32_le(FILE* f, uint32_t v, char* errbuf, size_t errcap) {
  unsigned char b[4] = {static_cast<unsigned char>(v & 0xff), static_cast<unsigned char>((v >> 8) & 0xff),
                        static_cast<unsigned char>((v >> 16) & 0xff), static_cast<unsigned char>((v >> 24) & 0xff)};
  return write_exact(f, b, 4, errbuf, errcap);
}

int read_header_stream(FILE* f, mlp2_model_dims_t* dims, char* errbuf, size_t errcap) {
  char magic[4];
  if (read_exact(f, magic, 4, errbuf, errcap) != 0)
    return -1;
  if (std::memcmp(magic, "MLP2", 4) != 0) {
    set_err(errbuf, errcap, "mlp2: bad magic (expected MLP2)");
    return -1;
  }
  uint32_t ver = 0;
  if (read_u32_le(f, &ver, errbuf, errcap) != 0)
    return -1;
  if (ver == 1) {
    if (read_u32_le(f, &dims->n_in, errbuf, errcap) != 0)
      return -1;
    if (read_u32_le(f, &dims->n_h1, errbuf, errcap) != 0)
      return -1;
    if (read_u32_le(f, &dims->n_out, errbuf, errcap) != 0)
      return -1;
    dims->n_h2 = 0;
    uint32_t r0 = 0, r1 = 0, r2 = 0;
    if (read_u32_le(f, &r0, errbuf, errcap) != 0)
      return -1;
    if (read_u32_le(f, &r1, errbuf, errcap) != 0)
      return -1;
    if (read_u32_le(f, &r2, errbuf, errcap) != 0)
      return -1;
    (void)r0;
    (void)r1;
    (void)r2;
    return 0;
  }
  if (ver == 2) {
    if (read_u32_le(f, &dims->n_in, errbuf, errcap) != 0)
      return -1;
    if (read_u32_le(f, &dims->n_h1, errbuf, errcap) != 0)
      return -1;
    if (read_u32_le(f, &dims->n_h2, errbuf, errcap) != 0)
      return -1;
    if (read_u32_le(f, &dims->n_out, errbuf, errcap) != 0)
      return -1;
    if (dims->n_h2 == 0) {
      set_err(errbuf, errcap, "mlp2: v2 requires n_h2 > 0");
      return -1;
    }
    uint32_t r0 = 0, r1 = 0;
    if (read_u32_le(f, &r0, errbuf, errcap) != 0)
      return -1;
    if (read_u32_le(f, &r1, errbuf, errcap) != 0)
      return -1;
    (void)r0;
    (void)r1;
    return 0;
  }
  set_err(errbuf, errcap, "mlp2: unsupported version");
  return -1;
}

int write_header_v1(FILE* f, const mlp2_model_dims_t* dims, char* errbuf, size_t errcap) {
  if (write_exact(f, "MLP2", 4, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, 1, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, dims->n_in, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, dims->n_h1, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, dims->n_out, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, 0, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, 0, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, 0, errbuf, errcap) != 0)
    return -1;
  return 0;
}

int write_header_v2(FILE* f, const mlp2_model_dims_t* dims, char* errbuf, size_t errcap) {
  if (write_exact(f, "MLP2", 4, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, 2, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, dims->n_in, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, dims->n_h1, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, dims->n_h2, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, dims->n_out, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, 0, errbuf, errcap) != 0)
    return -1;
  if (write_u32_le(f, 0, errbuf, errcap) != 0)
    return -1;
  return 0;
}

void tensor_counts(const mlp2_model_dims_t& d, size_t* nw1, size_t* nb1, size_t* nw2, size_t* nb2, size_t* nw3,
                   size_t* nb3) {
  *nw1 = static_cast<size_t>(d.n_in) * static_cast<size_t>(d.n_h1);
  *nb1 = static_cast<size_t>(d.n_h1);
  if (d.n_h2 == 0) {
    *nw2 = static_cast<size_t>(d.n_h1) * static_cast<size_t>(d.n_out);
    *nb2 = static_cast<size_t>(d.n_out);
    *nw3 = 0;
    *nb3 = 0;
  } else {
    *nw2 = static_cast<size_t>(d.n_h1) * static_cast<size_t>(d.n_h2);
    *nb2 = static_cast<size_t>(d.n_h2);
    *nw3 = static_cast<size_t>(d.n_h2) * static_cast<size_t>(d.n_out);
    *nb3 = static_cast<size_t>(d.n_out);
  }
}

}  // namespace

extern "C" {

int mlp2_model_read_header(const char* path, mlp2_model_dims_t* dims, char* errbuf, size_t errcap) {
  if (!path || !dims) {
    set_err(errbuf, errcap, "mlp2: null argument");
    return -1;
  }
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    set_err(errbuf, errcap, "mlp2: cannot open file for read");
    return -1;
  }
  int rc = read_header_stream(f, dims, errbuf, errcap);
  std::fclose(f);
  return rc;
}

int mlp2_model_save(const char* path, const mlp2_model_dims_t* dims, const double* w1, const double* b1,
                    const double* w2, const double* b2, const double* w3, const double* b3, char* errbuf,
                    size_t errcap) {
  if (!path || !dims || !w1 || !b1 || !w2 || !b2) {
    set_err(errbuf, errcap, "mlp2: null argument");
    return -1;
  }
  if (dims->n_h2 != 0 && (!w3 || !b3)) {
    set_err(errbuf, errcap, "mlp2: w3/b3 required when n_h2 > 0");
    return -1;
  }
  size_t nw1, nb1, nw2, nb2, nw3, nb3;
  tensor_counts(*dims, &nw1, &nb1, &nw2, &nb2, &nw3, &nb3);

  FILE* f = std::fopen(path, "wb");
  if (!f) {
    set_err(errbuf, errcap, "mlp2: cannot open file for write");
    return -1;
  }
  int rc = 0;
  if (dims->n_h2 == 0)
    rc = write_header_v1(f, dims, errbuf, errcap);
  else
    rc = write_header_v2(f, dims, errbuf, errcap);
  if (rc == 0)
    rc = write_exact(f, w1, nw1 * sizeof(double), errbuf, errcap);
  if (rc == 0)
    rc = write_exact(f, b1, nb1 * sizeof(double), errbuf, errcap);
  if (rc == 0)
    rc = write_exact(f, w2, nw2 * sizeof(double), errbuf, errcap);
  if (rc == 0)
    rc = write_exact(f, b2, nb2 * sizeof(double), errbuf, errcap);
  if (rc == 0 && dims->n_h2 != 0) {
    rc = write_exact(f, w3, nw3 * sizeof(double), errbuf, errcap);
    if (rc == 0)
      rc = write_exact(f, b3, nb3 * sizeof(double), errbuf, errcap);
  }
  std::fclose(f);
  return rc;
}

int mlp2_model_load(const char* path, double* w1, size_t cap_w1, double* b1, size_t cap_b1, double* w2,
                    size_t cap_w2, double* b2, size_t cap_b2, double* w3, size_t cap_w3, double* b3, size_t cap_b3,
                    mlp2_model_dims_t* dims_out, char* errbuf, size_t errcap) {
  if (!path || !w1 || !b1 || !w2 || !b2 || !dims_out) {
    set_err(errbuf, errcap, "mlp2: null argument");
    return -1;
  }
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    set_err(errbuf, errcap, "mlp2: cannot open file for read");
    return -1;
  }
  mlp2_model_dims_t d{};
  int rc = read_header_stream(f, &d, errbuf, errcap);
  size_t nw1, nb1, nw2, nb2, nw3, nb3;
  tensor_counts(d, &nw1, &nb1, &nw2, &nb2, &nw3, &nb3);

  if (rc == 0 && cap_w1 < nw1) {
    set_err(errbuf, errcap, "mlp2: w1 buffer too small");
    rc = -1;
  }
  if (rc == 0 && cap_b1 < nb1) {
    set_err(errbuf, errcap, "mlp2: b1 buffer too small");
    rc = -1;
  }
  if (rc == 0 && cap_w2 < nw2) {
    set_err(errbuf, errcap, "mlp2: w2 buffer too small");
    rc = -1;
  }
  if (rc == 0 && cap_b2 < nb2) {
    set_err(errbuf, errcap, "mlp2: b2 buffer too small");
    rc = -1;
  }
  if (rc == 0 && d.n_h2 != 0) {
    if (!w3 || !b3) {
      set_err(errbuf, errcap, "mlp2: w3/b3 required for v2 file");
      rc = -1;
    } else if (cap_w3 < nw3 || cap_b3 < nb3) {
      set_err(errbuf, errcap, "mlp2: w3/b3 buffer too small");
      rc = -1;
    }
  } else if (rc == 0 && d.n_h2 == 0 && ((w3 != nullptr && cap_w3 != 0) || (b3 != nullptr && cap_b3 != 0))) {
    (void)cap_w3;
    (void)cap_b3;
  }

  if (rc == 0)
    rc = read_exact(f, w1, nw1 * sizeof(double), errbuf, errcap);
  if (rc == 0)
    rc = read_exact(f, b1, nb1 * sizeof(double), errbuf, errcap);
  if (rc == 0)
    rc = read_exact(f, w2, nw2 * sizeof(double), errbuf, errcap);
  if (rc == 0)
    rc = read_exact(f, b2, nb2 * sizeof(double), errbuf, errcap);
  if (rc == 0 && d.n_h2 != 0) {
    rc = read_exact(f, w3, nw3 * sizeof(double), errbuf, errcap);
    if (rc == 0)
      rc = read_exact(f, b3, nb3 * sizeof(double), errbuf, errcap);
  }
  if (rc == 0) {
    unsigned char trailer[1];
    if (std::fread(trailer, 1, 1, f) != 0) {
      set_err(errbuf, errcap, "mlp2: trailing garbage in file");
      rc = -1;
    }
  }
  std::fclose(f);
  if (rc == 0)
    *dims_out = d;
  return rc;
}

}  // extern "C"
