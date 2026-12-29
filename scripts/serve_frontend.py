"""Fast local static HTTP server for the VisionAssistant frontend.

Avoids Python's default HTTPServer.server_bind() reverse-DNS (getfqdn) stall on
macOS and explicitly serves .mjs ES modules with text/javascript MIME type.
"""

from __future__ import annotations

import argparse
import functools
import socketserver
from http.server import SimpleHTTPRequestHandler
from pathlib import Path


class _FastStaticHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".json": "application/json; charset=utf-8",
        ".webmanifest": "application/manifest+json; charset=utf-8",
    }

    def do_GET(self) -> None:
        raw_path, _, query = self.path.partition("?")
        if raw_path in {"/voice", "/voice/"}:
            target = "/?launch=voice&source=direct_route"
            if query:
                target = f"{target}&{query}"
            self.send_response(302)
            self.send_header("Location", target)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        if self.path.startswith("/sw.js"):
            self.send_header("Service-Worker-Allowed", "/")
        super().end_headers()

    def address_string(self) -> str:
        return self.client_address[0]


class _NoDnsThreadingHTTPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve VisionAssistant frontend locally.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5500)
    parser.add_argument(
        "--directory",
        default=str(Path(__file__).resolve().parent.parent / "frontend"),
    )
    args = parser.parse_args()
    handler = functools.partial(_FastStaticHandler, directory=args.directory)
    with _NoDnsThreadingHTTPServer((args.host, args.port), handler) as server:
        print(f"Serving {args.directory} at http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
