#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import os
import struct
import urllib.request

import numpy as np

MNIST_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

HEADER_I = struct.Struct("<4sIIII")
HEADER_L = struct.Struct("<4sIIII")


def download(url: str, path: str) -> None:
    if os.path.isfile(path):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"downloading {url} -> {path}")
    urllib.request.urlretrieve(url, path)


def load_images_gzip(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"bad image magic {magic}")
        data = np.frombuffer(f.read(n * rows * cols), dtype=np.uint8)
    flat = rows * cols
    return data.reshape(n, flat).astype(np.float64) / 255.0


def load_labels_gzip(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"bad label magic {magic}")
        return np.frombuffer(f.read(n), dtype=np.uint8)


def write_images_bin(path: str, x: np.ndarray) -> None:
    n, d = x.shape
    with open(path, "wb") as f:
        f.write(HEADER_I.pack(b"MIDX", 1, n, d, 0))
        f.write(np.ascontiguousarray(x, dtype=np.float64).tobytes())


def write_labels_bin(path: str, y: np.ndarray) -> None:
    n = y.shape[0]
    with open(path, "wb") as f:
        f.write(HEADER_L.pack(b"MIDY", 1, n, 0, 0))
        f.write(np.ascontiguousarray(y, dtype=np.uint8).tobytes())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(__file__), "..", "data", "mnist_bin"),
        help="output directory",
    )
    p.add_argument("--cache", default=os.path.join(os.path.dirname(__file__), "..", "data", "mnist_raw"))
    args = p.parse_args()
    out_dir = os.path.normpath(args.out)
    cache = os.path.normpath(args.cache)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache, exist_ok=True)

    paths = {}
    for key, name in FILES.items():
        url = MNIST_BASE + name
        gz_path = os.path.join(cache, name)
        download(url, gz_path)
        paths[key] = gz_path

    x_train = load_images_gzip(paths["train_images"])
    y_train = load_labels_gzip(paths["train_labels"])
    x_test = load_images_gzip(paths["test_images"])
    y_test = load_labels_gzip(paths["test_labels"])

    write_images_bin(os.path.join(out_dir, "train_images.bin"), x_train)
    write_labels_bin(os.path.join(out_dir, "train_labels.bin"), y_train)
    write_images_bin(os.path.join(out_dir, "test_images.bin"), x_test)
    write_labels_bin(os.path.join(out_dir, "test_labels.bin"), y_test)

    print(f"wrote MNIST binary dataset to {out_dir}")
    print("  train_images.bin, train_labels.bin, test_images.bin, test_labels.bin")


if __name__ == "__main__":
    main()
