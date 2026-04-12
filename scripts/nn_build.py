from __future__ import annotations

import glob
import importlib.util
import os
import sys


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def import_nn(repo_root: str) -> object:
    pattern = os.path.join(repo_root, "build", "nn.cpython-*.so")
    matches = sorted(glob.glob(pattern))
    if not matches:
        sys.exit(f"error: no nn under {repo_root}/build (run ./build.sh)")
    so_path = matches[-1]
    spec = importlib.util.spec_from_file_location("nn", so_path)
    if spec is None or spec.loader is None:
        sys.exit(f"error: cannot load {so_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["nn"] = mod
    spec.loader.exec_module(mod)
    return mod
