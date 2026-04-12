#!/usr/bin/env python3
import struct
import sys


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "tiny.mlp2"
    n_in, n_h1, n_out = 4, 3, 2
    w1 = [0.01 * (i + 1) for i in range(n_in * n_h1)]
    b1 = [0.1 * i for i in range(n_h1)]
    w2 = [0.02 * (i + 1) for i in range(n_h1 * n_out)]
    b2 = [0.0, 0.0]
    with open(out, "wb") as f:
        f.write(b"MLP2")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<III", n_in, n_h1, n_out))
        f.write(struct.pack("<III", 0, 0, 0))
        for x in w1 + b1 + w2 + b2:
            f.write(struct.pack("<d", x))
    print(f"wrote {out} (v1, n_in={n_in}, n_h1={n_h1}, n_out={n_out})")


if __name__ == "__main__":
    main()
