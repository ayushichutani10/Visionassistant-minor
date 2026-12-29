"""Fast local static HTTP server + optional same-origin API reverse proxy for VisionAssistant.

Avoids Python's default HTTPServer.server_bind() reverse-DNS (getfqdn) stall on
macOS, serves .mjs ES modules with text/javascript MIME type, supports /voice
launch redirects, and optionally reverse-proxies /api/* and /health* to the
local FastAPI backend (including unbuffered SSE streaming for /companion/analyze/stream)
so Tailscale Serve or Caddy can expose one clean same-origin HTTPS endpoint to phones.
"""

from __future__ import annotations

import argparse
import functools
import http.client
import socketserver
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
})
_MAX_PROXY_BODY_BYTES = 16 * 1024 * 1024


class _FastStaticHandler(SimpleHTTPRequestHandler):
    proxy_api_base: str | None = None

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

    def _should_proxy(self) -> bool:
        if not self.proxy_api_base:
            return False
        raw_path, _, _ = self.path.partition("?")
        return raw_path == "/health" or raw_path.startswith("/health/") or raw_path.startswith("/api/")

    def _proxy_request(self, method: str) -> None:
        assert self.proxy_api_base is not None
        parsed = urlsplit(self.proxy_api_base)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)

        body = b""
        content_length = self.headers.get("Content-Length")
        if content_length is not None:
            try:
                length = int(content_length)
            except ValueError:
                self.send_error(400, "Invalid Content-Length")
                return
            if length < 0 or length > _MAX_PROXY_BODY_BYTES:
                self.send_error(413, "Request body exceeds proxy limit")
                return
            if length > 0:
                body = self.rfile.read(length)

        fwd_headers = {}
        orig_host = self.headers.get("Host")
        for key, value in self.headers.items():
            if key.lower() in _HOP_BY_HOP_HEADERS:
                continue
            fwd_headers[key] = value
        fwd_headers["Host"] = f"{host}:{port}"
        if orig_host and "X-Forwarded-Host" not in fwd_headers:
            fwd_headers["X-Forwarded-Host"] = orig_host
        if "X-Forwarded-Proto" not in fwd_headers:
            fwd_headers["X-Forwarded-Proto"] = "https" if str(self.headers.get("Origin", "")).startswith("https://") else "http"

        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=60)
        try:
            conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
            upstream = conn.getresponse()
            self.send_response(upstream.status, upstream.reason)
            content_type = upstream.getheader("Content-Type", "")
            is_sse = "text/event-stream" in content_type.lower()
            for key, value in upstream.getheaders():
                if key.lower() in _HOP_BY_HOP_HEADERS:
                    continue
                if is_sse and key.lower() == "content-length":
                    continue
                self.send_header(key, value)
            if is_sse:
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            if method != "HEAD":
                chunk_size = 512 if is_sse else 16384
                read_fn = getattr(upstream, "read1", upstream.read) if is_sse else upstream.read
                while True:
                    chunk = read_fn(chunk_size)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    if is_sse:
                        self.wfile.flush()
        except OSError:
            self.send_response(502)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            payload = b'{"status":"error","code":"backend_unreachable","message":"VisionAssistant backend is not reachable."}'
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if method != "HEAD":
                self.wfile.write(payload)
        finally:
            conn.close()

    def do_GET(self) -> None:
        if self._should_proxy():
            self._proxy_request("GET")
            return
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

    def do_POST(self) -> None:
        if self._should_proxy():
            self._proxy_request("POST")
            return
        self.send_error(405, "Method Not Allowed")

    def do_DELETE(self) -> None:
        if self._should_proxy():
            self._proxy_request("DELETE")
            return
        self.send_error(405, "Method Not Allowed")

    def do_OPTIONS(self) -> None:
        if self._should_proxy():
            self._proxy_request("OPTIONS")
            return
        self.send_error(405, "Method Not Allowed")

    def end_headers(self) -> None:
        if not self._should_proxy():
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
    parser.add_argument(
        "--proxy-api",
        default=None,
        help="Optional backend base URL (e.g. http://127.0.0.1:8000) to reverse-proxy /api/* and /health* on the same origin.",
    )
    args = parser.parse_args()

    class _ConfiguredHandler(_FastStaticHandler):
        proxy_api_base = args.proxy_api.rstrip("/") if args.proxy_api else None

    handler = functools.partial(_ConfiguredHandler, directory=args.directory)
    with _NoDnsThreadingHTTPServer((args.host, args.port), handler) as server:
        proxy_note = f" (proxying /api/* and /health* -> {_ConfiguredHandler.proxy_api_base})" if _ConfiguredHandler.proxy_api_base else ""
        print(f"Serving {args.directory} at http://{args.host}:{args.port}{proxy_note}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
