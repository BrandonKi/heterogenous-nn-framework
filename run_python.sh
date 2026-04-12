#!/usr/bin/env bash

#   ./run_python.sh
#   ./run_python.sh --epochs 2
#   ./run_python.sh sample_autograd.py

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_EXECUTABLE:-$(command -v python3.11 || command -v python3 || true)}"
if [[ -z "${PY}" ]]; then
  echo "error: python3 not on PATH; set PYTHON_EXECUTABLE" >&2
  exit 1
fi
if [[ $# -eq 0 || "$1" == -* ]]; then
  exec "$PY" "$ROOT/sample_mnist.py" "$@"
fi
arg="$1"
shift
if [[ "$arg" == /* ]]; then
  exec "$PY" "$arg" "$@"
fi
if [[ -f "$ROOT/$arg" ]]; then
  exec "$PY" "$ROOT/$arg" "$@"
fi
if [[ -f "$arg" ]]; then
  exec "$PY" "$arg" "$@"
fi
echo "error: script not found: $arg (run ./build.sh first if you have not built)" >&2
exit 1
