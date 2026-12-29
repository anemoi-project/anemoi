"""Bounded private TLS transfer of one read-only snapshot between experiment hosts.

Use a pinned certificate and a random bearer token supplied through a mode-0600
file. No directory listing, arbitrary path, upload, or unauthenticated download.
"""
from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import ssl
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, required=True)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--lifetime-seconds", type=int, default=1800)
    args = parser.parse_args()
    snapshot = args.snapshot.resolve(strict=True)
    size = snapshot.stat().st_size
    token = json.loads(args.credentials.read_text())["token"]

    class Handler(BaseHTTPRequestHandler):
        def transfer(self, head=False):
            if self.path != "/snapshot.pt" or not hmac.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + token):
                self.send_error(403)
                return
            start = 0
            requested_range = self.headers.get("Range")
            if requested_range:
                match = re.fullmatch(r"bytes=(\d+)-", requested_range)
                if not match or int(match[1]) >= size:
                    self.send_error(416)
                    return
                start = int(match[1])
            self.send_response(206 if requested_range else 200)
            self.send_header("Content-Length", str(size - start))
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            if requested_range:
                self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            self.end_headers()
            if not head:
                try:
                    with snapshot.open("rb") as stream:
                        stream.seek(start)
                        while chunk := stream.read(1024 * 1024):
                            self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The receiver may resume with a verified byte range.

        def do_HEAD(self):
            self.transfer(head=True)

        def do_GET(self):
            self.transfer()

    server = HTTPServer((args.bind, args.port), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(args.certificate, args.private_key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.timeout = 5
    deadline = time.monotonic() + args.lifetime_seconds
    try:
        while time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
