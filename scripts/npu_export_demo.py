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


def main() -> None:
    root = repo_root()
    ml = import_nn(root)

    ap = argparse.ArgumentParser(description="Export toy MLP to NPU-target C++ + graph JSON.")
    d_cpp = os.path.join(root, "build", "npu_demo_gen.cpp")
    d_json = os.path.join(root, "build", "npu_demo_graph.json")
    ap.add_argument("--cpp", default=d_cpp, help=f"Output C++ (default: {d_cpp})")
    ap.add_argument("--graph-json", default=d_json, help=f"Visualizer JSON (default: {d_json})")
    ap.add_argument("--no-json", action="store_true", help="C++ only")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    n0, n1, n2 = 8, 16, 4
    x = ml.Variable.from_numpy(rng.random((1, n0)).astype(np.float64), requires_grad=False)
    w1 = ml.Variable.from_numpy((rng.standard_normal((n0, n1)) * 0.1).astype(np.float64), requires_grad=False)
    b1 = ml.Variable.from_numpy(np.zeros((1, n1), np.float64), requires_grad=False)
    w2 = ml.Variable.from_numpy((rng.standard_normal((n1, n2)) * 0.1).astype(np.float64), requires_grad=False)
    b2 = ml.Variable.from_numpy(np.zeros((1, n2), np.float64), requires_grad=False)
    logits = x.matmul_relu(w1).bias_add(b1).matmul(w2).bias_add(b2)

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
