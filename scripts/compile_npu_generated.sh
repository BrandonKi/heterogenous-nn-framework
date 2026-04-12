#!/usr/bin/env bash
# bash scripts/compile_npu_generated.sh GENERATED.cpp OUT

set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "usage: $0 GENERATED.cpp OUT_EXEC" >&2
  exit 1
fi
GEN="$1"
OUT="$2"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GRAPHTOY_ROOT="${GRAPHTOY_ROOT:-$REPO_ROOT/third_party/graphtoy}"
if [[ ! -f "$GRAPHTOY_ROOT/graphtoy.hpp" ]]; then
  if [[ "${ML_PROJ_SKIP_GRAPHTOY:-0}" == "1" ]]; then
    echo "error: Graphtoy not found at $GRAPHTOY_ROOT (set GRAPHTOY_ROOT or unset ML_PROJ_SKIP_GRAPHTOY)" >&2
    exit 1
  fi
  if ! command -v git &>/dev/null; then
    echo "error: Graphtoy missing and git not on PATH; clone:" >&2
    echo "  git clone https://github.com/esa-tu-darmstadt/graphtoy.git $REPO_ROOT/third_party/graphtoy" >&2
    exit 1
  fi
  echo "Graphtoy not found; cloning into $REPO_ROOT/third_party/graphtoy ..."
  mkdir -p "$REPO_ROOT/third_party"
  git clone --depth 1 https://github.com/esa-tu-darmstadt/graphtoy.git "$REPO_ROOT/third_party/graphtoy"
  GRAPHTOY_ROOT="$REPO_ROOT/third_party/graphtoy"
fi
CXX="${CXX:-g++}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  case "$(command -v "$CXX")" in
    "$CONDA_PREFIX"/*)
      if [[ -x /usr/bin/g++ ]]; then CXX=/usr/bin/g++; fi
      ;;
  esac
fi
if [[ ! -f "$GRAPHTOY_ROOT/graphtoy.hpp" ]]; then
  echo "error: graphtoy not found at GRAPHTOY_ROOT=$GRAPHTOY_ROOT" >&2
  exit 1
fi
INC=( -I"$GRAPHTOY_ROOT" )
if [[ -n "${BOOST_INCLUDE:-}" ]]; then
  INC+=( -I"$BOOST_INCLUDE" )
fi
if [[ -f "$REPO_ROOT/build/CMakeCache.txt" ]]; then
  bst=$(awk -F= '/^GRAPHTOY_BOOST_INCLUDE_DIR:PATH=/{print $2; exit}' "$REPO_ROOT/build/CMakeCache.txt" || true)
  if [[ -n "$bst" && "$bst" != *NOTFOUND* && -f "$bst/boost/assert.hpp" ]]; then
    INC+=( -I"$bst" )
  fi
fi
if [[ -n "${CONDA_PREFIX:-}" && -f "$CONDA_PREFIX/include/boost/assert.hpp" ]]; then
  INC+=( -I"$CONDA_PREFIX/include" )
fi

do_compile() {
  "$1" -std=c++20 -O2 "${INC[@]}" "$GRAPHTOY_ROOT/graphtoy.cpp" "$GEN" -o "$OUT"
}

if do_compile "$CXX"; then
  exit 0
fi
if [[ "$CXX" != /usr/bin/g++ ]] && [[ -x /usr/bin/g++ ]]; then
  echo "note: retrying Graphtoy compile with /usr/bin/g++" >&2
  do_compile /usr/bin/g++ || exit 1
else
  exit 1
fi
