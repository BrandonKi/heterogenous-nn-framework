#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from nn_build import import_nn, repo_root

WIDTHS = (12, 24, 32, 24, 16, 6)


def five_layer_logits(ml, rng: np.random.Generator):
    x = ml.Variable.from_numpy(rng.random((1, WIDTHS[0])).astype(np.float64), requires_grad=False)
    h = x
    for i in range(5):
        a, b = WIDTHS[i], WIDTHS[i + 1]
        w = ml.Variable.from_numpy(
            (rng.standard_normal((a, b)) * (0.25 / np.sqrt(a))).astype(np.float64),
            requires_grad=False,
        )
        bias = ml.Variable.from_numpy(np.zeros((1, b), np.float64), requires_grad=False)
        h = h.matmul_relu(w).bias_add(bias) if i < 4 else h.matmul(w).bias_add(bias)
    return h, x


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Export 5-layer MLP to NPU-target C++ + graph JSON.")
    d_cpp = os.path.join(root, "build", "npu_5l_gen.cpp")
    d_json = os.path.join(root, "build", "npu_5l_graph.json")
    ap.add_argument("--cpp", default=d_cpp, help=f"Output C++ (default: {d_cpp})")
    ap.add_argument("--graph-json", default=d_json, help=f"Visualizer JSON (default: {d_json})")
    ap.add_argument("--no-json", action="store_true")
    args = ap.parse_args()

    ml = import_nn(root)
    logits, x = five_layer_logits(ml, np.random.default_rng(42))

    cpp = os.path.abspath(args.cpp)
    os.makedirs(os.path.dirname(cpp) or ".", exist_ok=True)
    ml.graphtoy_export_feedforward_cpp(
        logits,
        x,
        cpp,
        emit_main=True,
        graph_json_path=None if args.no_json else args.graph_json,
    )
    print(f"Wrote {cpp}")
    if not args.no_json:
        print(f"Wrote {args.graph_json}")
        print(f"Open {root}/examples/npu_graph_viz.html and load the JSON.")


if __name__ == "__main__":
    main()
