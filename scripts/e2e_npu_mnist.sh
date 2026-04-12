#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

MODEL=""
MNIST_BIN_DIR=""
IMAGE_INDEX=0
KEEP_TEMP=0

usage() {
  sed -n '1,20p' "$0" | tail -n +2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --mnist-bin-dir) MNIST_BIN_DIR="$2"; shift 2 ;;
    --image-index) IMAGE_INDEX="$2"; shift 2 ;;
    --keep-temp-model) KEEP_TEMP=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

[[ -z "$MNIST_BIN_DIR" ]] && MNIST_BIN_DIR="$REPO_ROOT/data/mnist_bin"

PY="${PYTHON_EXECUTABLE:-}"
if [[ -z "$PY" ]]; then
  if command -v python3.11 &>/dev/null; then PY="$(command -v python3.11)"
  elif command -v python3 &>/dev/null; then PY="$(command -v python3)"
  else
    echo "error: set PYTHON_EXECUTABLE or install python3" >&2
    exit 1
  fi
fi

die() {
  echo "error: $*" >&2
  exit 1
}

output_has() {
  printf '%s' "$1" | grep -qF "$2" || die "$3"
}

[[ -d "$REPO_ROOT/build" ]] || die "no build/ (run ./build.sh from repo root)"
shopt -s nullglob
SO=("$REPO_ROOT"/build/nn.cpython-*.so)
shopt -u nullglob
[[ ${#SO[@]} -gt 0 ]] || die "no build/nn.cpython-*.so (run ./build.sh)"

[[ -f "$MNIST_BIN_DIR/test_images.bin" ]] || die "missing $MNIST_BIN_DIR/test_images.bin"

TMP_MODEL=""
cleanup() {
  if [[ "$KEEP_TEMP" -eq 0 && -n "$TMP_MODEL" && -f "$TMP_MODEL" ]]; then
    rm -f "$TMP_MODEL"
  fi
}
trap cleanup EXIT

if [[ -z "$MODEL" ]]; then
  TMP_MODEL="$(mktemp "${TMPDIR:-/tmp}/ml_proj_e2e_mnist_npu.XXXXXX.mlp2")"
  MODEL="$TMP_MODEL"
  echo "note: no --model; writing random v2 weights to $TMP_MODEL (smoke test only)"
  "$PY" "$REPO_ROOT/scripts/e2e_npu_mnist_create_mlp2.py" "$REPO_ROOT" "$TMP_MODEL" ||
    die "failed to create temp .mlp2"
fi

[[ -f "$MODEL" ]] || die "model not found: $MODEL"

CPP="$REPO_ROOT/build/e2e_npu_mnist_gen.cpp"
JSON="$REPO_ROOT/build/e2e_npu_mnist_graph.json"
EXE="$REPO_ROOT/build/e2e_npu_mnist_exe"

export PYTHON_EXECUTABLE="$PY"
"$REPO_ROOT/run_python.sh" "$REPO_ROOT/scripts/npu_export_mnist.py" \
  --model "$MODEL" \
  --cpp "$CPP" \
  --graph-json "$JSON" || die "npu_export_mnist.py failed"

[[ -f "$CPP" ]] || die "missing generated $CPP"
[[ -f "$JSON" ]] || die "missing generated $JSON"
grep -q "ml_proj.npu_graph" "$JSON" || die "graph JSON missing expected schema"

bash "$REPO_ROOT/scripts/compile_npu_generated.sh" "$CPP" "$EXE" || die "compile failed"
[[ -x "$EXE" ]] || die "missing executable $EXE"

RUN_OUT="$("$EXE" --mnist-bin-dir "$MNIST_BIN_DIR" --image-index "$IMAGE_INDEX")" || die "run failed"
echo "$RUN_OUT"

output_has "$RUN_OUT" "ok logits" "output missing 'ok logits'"
output_has "$RUN_OUT" "predicted_label" "output missing predicted_label"
[[ -f "$MNIST_BIN_DIR/test_labels.bin" ]] &&
  output_has "$RUN_OUT" "ground_truth_label" "output missing ground_truth_label"

echo ""
echo "ok e2e_npu_mnist (MNIST NPU export: export -> compile -> run, image_index=$IMAGE_INDEX)"
echo "  exe:  $EXE"
echo "  json: $JSON"
