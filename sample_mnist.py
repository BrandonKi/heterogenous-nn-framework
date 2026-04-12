#!/usr/bin/env python3
"""
(784 -> ReLU -> 256 -> ReLU -> 128 -> 10).
"""

import argparse
import os
import struct
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "build"))
import nn as ml

_HDR = struct.Struct("<4sIIII")


def _load_images(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        _, _, n, d, _ = _HDR.unpack(f.read(_HDR.size))
        raw = f.read(n * d * 8)
        return np.frombuffer(raw, dtype="<f8", count=n * d).reshape(n, d)


def _load_labels(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        _, _, n, _, _ = _HDR.unpack(f.read(_HDR.size))
        return np.frombuffer(f.read(n), dtype=np.uint8).astype(np.int64)


def load_mnist_bin(data_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        _load_images(os.path.join(data_dir, "train_images.bin")),
        _load_labels(os.path.join(data_dir, "train_labels.bin")),
        _load_images(os.path.join(data_dir, "test_images.bin")),
        _load_labels(os.path.join(data_dir, "test_labels.bin")),
    )


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    return np.eye(num_classes, dtype=np.float64)[y]


def mlp_forward(xb: np.ndarray, w1, b1, w2, b2, w3, b3) -> ml.Variable:
    xv = ml.Variable.from_numpy(xb, requires_grad=False)
    h1 = xv.matmul_relu(w1).bias_add(b1)
    if w3 is None:
        return h1.matmul(w2).bias_add(b2)
    h2 = h1.matmul_relu(w2).bias_add(b2)
    return h2.matmul(w3).bias_add(b3)


def accuracy(
    x_test: np.ndarray,
    y_test: np.ndarray,
    w1,
    b1,
    w2,
    b2,
    w3,
    b3,
    batch: int = 512,
) -> float:
    w1v = ml.Variable.from_numpy(w1, requires_grad=False)
    b1v = ml.Variable.from_numpy(b1, requires_grad=False)
    w2v = ml.Variable.from_numpy(w2, requires_grad=False)
    b2v = ml.Variable.from_numpy(b2, requires_grad=False)
    w3v = ml.Variable.from_numpy(w3, requires_grad=False) if w3 is not None else None
    b3v = ml.Variable.from_numpy(b3, requires_grad=False) if b3 is not None else None
    correct = total = 0
    for start in range(0, x_test.shape[0], batch):
        xb = x_test[start : start + batch]
        pred = np.argmax(
            mlp_forward(xb, w1v, b1v, w2v, b2v, w3v, b3v).numpy(), axis=1
        )
        yb = y_test[start : start + batch]
        correct += int(np.sum(pred == yb))
        total += xb.shape[0]
    return 100.0 * correct / total


def abspath(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def main() -> None:
    ap = argparse.ArgumentParser(description="MNIST MLP with nn autograd.")
    default_data = os.path.join(_ROOT, "data", "mnist_bin")
    ap.add_argument("--data-dir", default=default_data, help=f"MNIST .bin dir (default: {default_data})")
    ap.add_argument("--save", metavar="PATH.mlp2", default=None, help="Save weights after training (MLP2 format)")
    ap.add_argument("--model", metavar="PATH.mlp2", default=None, help="Load weights; test only")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    args = ap.parse_args()

    data_dir = abspath(args.data_dir)
    x_train, y_train, x_test, y_test = load_mnist_bin(data_dir)

    if args.model:
        w1, b1, w2, b2, w3o, b3o, n_in, n_h1, n_h2, n_out = ml.mlp2_load(abspath(args.model))
        w3 = None if n_h2 == 0 else w3o
        b3 = None if n_h2 == 0 else b3o
        if int(w1.shape[0]) != x_train.shape[1]:
            raise SystemExit(f"model n_in={w1.shape[0]} but data has {x_train.shape[1]} features")
        arch = f"n_in={n_in}, n_h1={n_h1}, n_h2={n_h2 or '—'}, n_out={n_out}"
        print(f"loaded {args.model}  ({arch})\ntest accuracy {accuracy(x_test, y_test, w1, b1, w2, b2, w3, b3):.2f}%")
        return

    n_in, n_h1, n_h2, n_out = 784, 256, 128, 10
    rng = np.random.default_rng(42)
    w1 = rng.standard_normal((n_in, n_h1)) * (2.0 / n_in) ** 0.5
    b1 = np.zeros((1, n_h1), np.float64)
    w2 = rng.standard_normal((n_h1, n_h2)) * (2.0 / n_h1) ** 0.5
    b2 = np.zeros((1, n_h2), np.float64)
    w3 = rng.standard_normal((n_h2, n_out)) * (2.0 / n_h2) ** 0.5
    b3 = np.zeros((1, n_out), np.float64)

    n_train = x_train.shape[0]
    for epoch in range(args.epochs):
        perm = rng.permutation(n_train)
        loss_sum = 0.0
        n_batches = 0
        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            xb = x_train[idx]
            yb = one_hot(y_train[idx], n_out)
            bsz = xb.shape[0]

            w1v = ml.Variable.from_numpy(w1, requires_grad=True)
            b1v = ml.Variable.from_numpy(b1, requires_grad=True)
            w2v = ml.Variable.from_numpy(w2, requires_grad=True)
            b2v = ml.Variable.from_numpy(b2, requires_grad=True)
            w3v = ml.Variable.from_numpy(w3, requires_grad=True)
            b3v = ml.Variable.from_numpy(b3, requires_grad=True)
            logits = mlp_forward(xb, w1v, b1v, w2v, b2v, w3v, b3v)
            yv = ml.Variable.from_numpy(yb, requires_grad=False)
            err = logits - yv
            loss = err.ewm(err).sum().mul(1.0 / (bsz * n_out))
            loss.backward()

            lr = args.lr
            w1v.param_sgd(lr, w1)
            b1v.param_sgd(lr, b1)
            w2v.param_sgd(lr, w2)
            b2v.param_sgd(lr, b2)
            w3v.param_sgd(lr, w3)
            b3v.param_sgd(lr, b3)

            loss_sum += float(loss.numpy().reshape(-1)[0])
            n_batches += 1

        print(f"epoch {epoch + 1}/{args.epochs}  train mse {loss_sum / n_batches:.4f}")
        print(f"           test accuracy {accuracy(x_test, y_test, w1, b1, w2, b2, w3, b3):.2f}%")

    if args.save:
        out = abspath(args.save)
        ml.mlp2_save(out, w1, b1, w2, b2, w3, b3)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
