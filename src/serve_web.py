"""
Serves the web front end (src/web/) on this computer, for looking at it in a
browser. Run from the repository root:

    python -m src.serve_web              # http://localhost:8000/src/web/
    python -m src.serve_web --port 8001

Stop it with Ctrl+C.

Why not plain "python -m http.server": that server lets the browser keep its
own copies of app.js and style.css, so after the code changes the browser
can go on running the old version until the copies expire, even though the
files on disk are new. This server tells the browser not to keep copies
(Cache-Control: no-store), so a normal reload always shows the current code
and data.

It serves the repository root, because the page reads its data from
data/web/ (written by python -m src.export_web). It only listens on this
computer (localhost), not the network.
"""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class NoCacheHandler(SimpleHTTPRequestHandler):
    """
    The standard file server, plus headers telling the browser not to keep
    copies of what it is sent.
    """

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass  # keep the terminal quiet; errors still show in the browser


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the web front end")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    handler = functools.partial(NoCacheHandler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)

    print(f"Serving {ROOT}")
    print(f"Open http://localhost:{args.port}/src/web/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
