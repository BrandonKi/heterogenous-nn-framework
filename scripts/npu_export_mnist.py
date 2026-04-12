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


def mlp_forward(x, w1, b1, w2, b2, w3, b3):
    h1 = x.matmul_relu(w1).bias_add(b1)
    if w3 is None:
        return h1.matmul(w2).bias_add(b2)
    return h1.matmul_relu(w2).bias_add(b2).matmul(w3).bias_add(b3)


def main() -> None:
    root = repo_root()
    ap = argparse.ArgumentParser(description="Export MNIST MLP2 v2 to NPU-target C++.")
    d_cpp = os.path.join(root, "build", "npu_mnist_gen.cpp")
    d_json = os.path.join(root, "build", "npu_mnist_graph.json")
    ap.add_argument("--model", required=True, help=".mlp2 path (two hidden layers / v2)")
    ap.add_argument("--cpp", default=d_cpp, help=f"Output C++ (default: {d_cpp})")
    ap.add_argument("--graph-json", default=d_json, help=f"Graph JSON (default: {d_json})")
    ap.add_argument("--no-json", action="store_true")
    args = ap.parse_args()

    ml = import_nn(root)
    path = os.path.abspath(os.path.expanduser(args.model))
    w1, b1, w2, b2, w3o, b3o, n_in, n_h1, n_h2, n_out = ml.mlp2_load(path)
    if n_h2 == 0:
        sys.exit("error: need MLP2 v2 (two hidden layers); got v1")

    def frozen(a):
        return ml.Variable.from_numpy(a, requires_grad=False)

    w1v, b1v, w2v, b2v, w3v, b3v = frozen(w1), frozen(b1), frozen(w2), frozen(b2), frozen(w3o), frozen(b3o)
    x = ml.Variable.from_numpy(np.zeros((1, n_in), np.float64), requires_grad=False)
    logits = mlp_forward(x, w1v, b1v, w2v, b2v, w3v, b3v)

    cpp_path = os.path.abspath(os.path.expanduser(args.cpp))
    os.makedirs(os.path.dirname(cpp_path) or ".", exist_ok=True)
    graph_path = None if args.no_json else os.path.abspath(os.path.expanduser(args.graph_json))
    if graph_path:
        os.makedirs(os.path.dirname(graph_path) or ".", exist_ok=True)

    ml.graphtoy_export_feedforward_cpp(
        logits,
        x,
        cpp_path,
        emit_main=True,
        graph_json_path=graph_path,
        export_main_mnist_cli=True,
    )

    viz = os.path.join(root, "examples", "npu_graph_viz.html")
    exe = os.path.join(root, "build", "npu_mnist_exe")
    print()
    print(f"  C++:    {cpp_path}")
    if graph_path:
        print(f"  JSON:   {graph_path}")
        print(f"  Viz:    {os.path.abspath(viz)}")
    print(f"  bash {root}/scripts/compile_npu_generated.sh {cpp_path} {exe}")
    print(f"  {exe} --mnist-bin-dir {root}/data/mnist_bin --image-index 0")


if __name__ == "__main__":
    main()
