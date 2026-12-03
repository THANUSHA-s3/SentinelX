"""Zero-dependency HTTP server: JSON REST API + static dashboard."""
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import db, engine

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static")


class Handler(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        for h, v in (("Access-Control-Allow-Origin", "*"),
                     ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                     ("Access-Control-Allow-Headers", "Content-Type")):
            self.send_header(h, v)
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/history":
            return self._json(db.history())
        if path == "/api/stats":
            return self._json(db.stats())
        if path == "/api/model":
            return self._json(engine.model_metrics())
        if path == "/api/health":
            return self._json({"status": "ok"})
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        full = os.path.normpath(os.path.join(STATIC, rel))
        if not full.startswith(os.path.normpath(STATIC)) or not os.path.isfile(full):
            return self._json({"error": "not found"}, 404)
        with open(full, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(full)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "invalid JSON"}, 400)
        if self.path == "/api/scan":
            url = (payload.get("url") or "").strip()
            if not url or len(url) > 2000:
                return self._json({"error": "provide 'url' (max 2000 chars)"}, 400)
            return self._json(engine.analyse_url(url))
        if self.path == "/api/scan_text":
            text = (payload.get("text") or "").strip()
            if not text or len(text) > 5000:
                return self._json({"error": "provide 'text' (max 5000 chars)"}, 400)
            return self._json(engine.analyse_text(text))
        self._json({"error": "not found"}, 404)

    def log_message(self, fmt, *args):
        pass


def serve(host="127.0.0.1", port=8000):
    engine.get_model()
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"SentinelX running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
