#ifndef MNIST_BIN_LOADER_H
#define MNIST_BIN_LOADER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t n;
  size_t d;
  double* pixels;
} MnistImages;

typedef struct {
  size_t n;
  uint8_t* labels;
} MnistLabels;

void mnist_free_images(MnistImages* m);
void mnist_free_labels(MnistLabels* m);

int mnist_load_images(const char* path, MnistImages* out, char* errbuf, size_t errbufsz);
int mnist_load_labels(const char* path, MnistLabels* out, char* errbuf, size_t errbufsz);

#ifdef __cplusplus
}
#endif

#endif
