#!/usr/bin/env python3
from __future__ import annotations

import argparse
import http.server
import os
import socketserver
import threading
import webbrowser

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=8000,
        help="TCP port (default: 8000)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser tab",
    )
    args = parser.parse_args()

    path = "/examples/npu_graph_viz.html"
    url = f"http://127.0.0.1:{args.port}{path}"

    class _RootHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=REPO_ROOT, **kwargs)

    with socketserver.TCPServer(("", args.port), _RootHandler) as httpd:
        if not args.no_browser:
            threading.Timer(0.25, lambda: webbrowser.open(url)).start()
        print(f"Serving {REPO_ROOT}")
        print(f"Graph viz: {url}")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
