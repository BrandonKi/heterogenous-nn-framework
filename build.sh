#!/usr/bin/env bash

#  ./build.sh
#  ./build.sh -DCMAKE_CUDA_ARCHITECTURES=75
#  ./build.sh -DML_PROJ_ENABLE_CUDA=OFF

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CMAKE_HOST_GNU=()
if [[ -n "${CONDA_PREFIX:-}" && -z "${ML_PROJ_USE_CONDA_CC:-}" && -x /usr/bin/g++ ]]; then
  export CC=/usr/bin/gcc
  export CXX=/usr/bin/g++
  CMAKE_HOST_GNU=(-DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++)
fi

PY="${PYTHON_EXECUTABLE:-$(command -v python3.11 || command -v python3 || true)}"
if [[ -z "${PY}" ]]; then
  echo "error: python3 not on PATH; set PYTHON_EXECUTABLE to your interpreter" >&2
  exit 1
fi

cmake -S "$ROOT" -B "$ROOT/build" -DPython_EXECUTABLE="$PY" -DML_PROJ_ENABLE_CUDA=ON "${CMAKE_HOST_GNU[@]}" "$@"
cmake --build "$ROOT/build" --parallel

MNIST_BIN="$ROOT/data/mnist_bin/train_images.bin"
if [[ "${ML_PROJ_SKIP_MNIST:-0}" != "1" && ! -f "$MNIST_BIN" ]]; then
  echo "MNIST binaries not found; running scripts/prepare_mnist_bin.py (needs network once)..."
  "$PY" "$ROOT/scripts/prepare_mnist_bin.py"
fi
