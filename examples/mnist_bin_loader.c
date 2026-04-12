#include "mnist_bin_loader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int read_u32_le(FILE* f, uint32_t* o) {
  unsigned char b[4];
  if (fread(b, 1, 4, f) != 4)
    return -1;
  *o = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
  return 0;
}

void mnist_free_images(MnistImages* m) {
  free(m->pixels);
  m->pixels = NULL;
  m->n = m->d = 0;
}

void mnist_free_labels(MnistLabels* m) {
  free(m->labels);
  m->labels = NULL;
  m->n = 0;
}

int mnist_load_images(const char* path, MnistImages* out, char* errbuf, size_t errbufsz) {
  memset(out, 0, sizeof(*out));
  FILE* f = fopen(path, "rb");
  if (!f) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "cannot open %s", path);
    return -1;
  }
  char magic[4];
  if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "MIDX", 4) != 0) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "bad magic (expected MIDX)");
    fclose(f);
    return -1;
  }
  uint32_t ver, n, d, res;
  if (read_u32_le(f, &ver) || read_u32_le(f, &n) || read_u32_le(f, &d) || read_u32_le(f, &res)) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "truncated header");
    fclose(f);
    return -1;
  }
  if (ver != 1) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "unsupported version %u", (unsigned)ver);
    fclose(f);
    return -1;
  }
  size_t num = (size_t)n * (size_t)d;
  double* buf = (double*)malloc(num * sizeof(double));
  if (!buf) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "malloc failed");
    fclose(f);
    return -1;
  }
  if (fread(buf, sizeof(double), num, f) != num) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "truncated pixel data");
    free(buf);
    fclose(f);
    return -1;
  }
  fclose(f);
  out->n = (size_t)n;
  out->d = (size_t)d;
  out->pixels = buf;
  return 0;
}

int mnist_load_labels(const char* path, MnistLabels* out, char* errbuf, size_t errbufsz) {
  memset(out, 0, sizeof(*out));
  FILE* f = fopen(path, "rb");
  if (!f) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "cannot open %s", path);
    return -1;
  }
  char magic[4];
  if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "MIDY", 4) != 0) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "bad magic (expected MIDY)");
    fclose(f);
    return -1;
  }
  uint32_t ver, n, r0, r1;
  if (read_u32_le(f, &ver) || read_u32_le(f, &n) || read_u32_le(f, &r0) || read_u32_le(f, &r1)) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "truncated header");
    fclose(f);
    return -1;
  }
  if (ver != 1) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "unsupported version %u", (unsigned)ver);
    fclose(f);
    return -1;
  }
  uint8_t* buf = (uint8_t*)malloc((size_t)n);
  if (!buf) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "malloc failed");
    fclose(f);
    return -1;
  }
  if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
    if (errbuf && errbufsz)
      snprintf(errbuf, errbufsz, "truncated labels");
    free(buf);
    fclose(f);
    return -1;
  }
  fclose(f);
  out->n = (size_t)n;
  out->labels = buf;
  return 0;
}
