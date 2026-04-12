#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT/build/mnist_c"
if [[ ! -f "$BIN" ]]; then
  echo "error: $BIN missing — run ./build.sh from $ROOT" >&2
  exit 1
fi
case "$(uname -s)" in
  Darwin*)
    export DYLD_LIBRARY_PATH="$ROOT/build${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
    ;;
  *)
    export LD_LIBRARY_PATH="$ROOT/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ;;
esac
cd "$ROOT"
exec "$BIN" "$@"
