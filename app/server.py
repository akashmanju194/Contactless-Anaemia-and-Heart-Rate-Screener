"""The local web server behind the interface. Python's standard library only.

Listens on 127.0.0.1, so other computers can't reach it. Every request needs the key made at start-up,
and the Host header must be this computer, so other web pages open in the browser can't reach it either.
"""

from __future__ import annotations

import csv
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from app.engine import Engine
from tracks.hemoglobin import eyelid

UI = Path(__file__).resolve().parent / "ui"
RESULTS = Path(__file__).resolve().parents[1] / "results"
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/style.css": ("style.css", "text/css; charset=utf-8"),
         "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/icon.svg": ("icon.svg", "image/svg+xml")}
MAX_PHOTO = 40_000_000
CSP = "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


def study_numbers(engine: Engine) -> dict:
    """Measured study results shown beside the answers."""
    scores: dict[str, list] = {"direct": [], "corrected": []}
    path = RESULTS / "anemia_scores.csv"
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                scores[r["route"]].append([int(r["anemic"]), float(r["score_minus_cutoff"])])
    m = engine.model
    rates = {}
    if m is not None:
        for route, info in (("direct", m.info), ("corrected", m.corrected.info if m.corrected else {})):
            if info:
                rates[route] = dict(found=round(info["cv_sensitivity"]), false_alarm=round(100 - info["cv_specificity"]))
    example = UI / "example.json"
    return dict(scores=scores, rates=rates, example=json.loads(example.read_text()) if example.exists() else None)


def make_server(engine: Engine, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    key = secrets.token_urlsafe(18)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _send(self, code: int, body: bytes = b"", kind: str = "application/json", **headers) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for k, v in {"Cache-Control": "no-store", "Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
                         "Referrer-Policy": "no-referrer", **headers}.items():
                self.send_header(k.replace("_", "-"), v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code: int = 200) -> None:
            self._send(code, json.dumps(data).encode())

        def _allowed(self, query: dict) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            given = self.headers.get("X-Key") or query.get("k", [""])[0]
            return host in ("127.0.0.1", "localhost") and secrets.compare_digest(given.encode(), key.encode())

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path in ("/style.css", "/app.js", "/icon.svg") and (self.headers.get("Host") or "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost"):
                name, kind = FILES[url.path]                        # nothing private in these
                return self._send(200, (UI / name).read_bytes(), kind)
            if not self._allowed(query):
                return self._send(403, b"Open the app with Start Screener.command.", "text/plain; charset=utf-8")
            try:
                if url.path == "/":
                    return self._send(200, (UI / "index.html").read_bytes(), FILES["/"][1])
                if url.path == "/state":
                    return self._json(engine.state())
                if url.path == "/study":
                    return self._json(study_numbers(engine))
                if url.path == "/frame":
                    got = engine.preview(int(query.get("after", ["-1"])[0]))
                    return self._send(204) if got is None else self._send(200, got[1], "image/jpeg", X_Frame=str(got[0]))
                if url.path == "/picture":
                    img = engine.picture(query.get("name", [""])[0])
                    return self._send(404) if img is None else self._send(200, img, "image/jpeg")
                self._send(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError as exc:
                self._json(dict(error=str(exc)), 400)

        def do_POST(self):
            url = urlparse(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            if not self._allowed({}) or size > MAX_PHOTO:           # POST needs the key as a header, not in the address
                self.close_connection = True
                return self._send(413 if size > MAX_PHOTO else 403)
            body = self.rfile.read(size)
            try:
                if url.path == "/act":
                    data = json.loads(body or b"{}")
                    engine.act(data.pop("action", ""), data)
                    return self._json(engine.state())
                if url.path == "/photo":
                    engine.photo(eyelid.decode_photo(body))
                    return self._json(engine.state())
                self._send(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, TypeError, KeyError, cv2.error) as exc:
                self._json(dict(error=str(exc)), 400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server, f"http://127.0.0.1:{server.server_address[1]}/?k={key}"
