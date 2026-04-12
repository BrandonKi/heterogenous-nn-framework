"""linear layer + ReLU + scalar loss.
"""

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "build"))
import nn as ml


def main():
    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((4, 3)).astype(np.float64)
    w_np = rng.standard_normal((3, 2)).astype(np.float64)

    x = ml.Variable.from_numpy(x_np, requires_grad=True)
    w = ml.Variable.from_numpy(w_np, requires_grad=True)

    h = x.matmul(w).relu()
    loss = h.sum()
    loss.backward()

    gx = x.grad_numpy()
    gw = w.grad_numpy()

    relu_mask = (x_np @ w_np) > 0
    gh = np.ones_like(relu_mask, dtype=np.float64) * relu_mask
    gw_ref = x_np.T @ gh
    gx_ref = gh @ w_np.T

    assert np.allclose(gw, gw_ref, rtol=1e-10, atol=1e-10)
    assert np.allclose(gx, gx_ref, rtol=1e-10, atol=1e-10)
    print("autograd matches reference")


if __name__ == "__main__":
    main()
