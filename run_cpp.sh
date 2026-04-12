#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT/build/mnist_cpp"
if [[ ! -f "$BIN" ]]; then
  echo "error: $BIN missing — run ./build.sh from $ROOT" >&2
  exit 1
fi
cd "$ROOT"
exec "$BIN" "$@"
