#!/usr/bin/env python3
from __future__ import annotations

import os
import sys

import numpy as np

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from nn_build import import_nn


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: e2e_npu_mnist_create_mlp2.py REPO_ROOT OUT.mlp2", file=sys.stderr)
        sys.exit(1)
    repo, out = sys.argv[1], sys.argv[2]
    mod = import_nn(repo)

    n_in, n_h1, n_h2, n_out = 784, 256, 128, 10
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((n_in, n_h1)) * (2.0 / n_in) ** 0.5
    b1 = np.zeros((1, n_h1), np.float64)
    w2 = rng.standard_normal((n_h1, n_h2)) * (2.0 / n_h1) ** 0.5
    b2 = np.zeros((1, n_h2), np.float64)
    w3 = rng.standard_normal((n_h2, n_out)) * (2.0 / n_h2) ** 0.5
    b3 = np.zeros((1, n_out), np.float64)
    mod.mlp2_save(out, w1, b1, w2, b2, w3, b3)


if __name__ == "__main__":
    main()
