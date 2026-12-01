"""Server for the drawing app. Standard library only.

Run it on the main PC, then open http://<main-pc-address>:8765/ in a browser
on the second computer:

    python app/server.py            # listens on all addresses, port 8765

Every recording is saved to app/sessions/<session>.jsonl: one line of
settings, then one line per pointer event. GET /cursor returns the latest
event, so the model can read where the cursor is while it draws.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SESSIONS = HERE / "sessions"
SESSIONS.mkdir(exist_ok=True)
LOCK = threading.Lock()
LATEST = {"session": None, "event": None}


def safe(name):
    return "".join(c for c in str(name) if c.isalnum() or c in "-_")[:120] or "session"


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/cursor":
            with LOCK:
                self._send(200, LATEST)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            msg = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "bad json"})
            return
        path = SESSIONS / f"{safe(msg.get('session'))}.jsonl"
        with LOCK:
            if self.path == "/start":
                path.write_text(json.dumps({"settings": msg}) + "\n")
                LATEST["session"] = msg.get("session")
            elif self.path == "/events":
                events = msg.get("events", [])
                with path.open("a") as f:
                    for ev in events:
                        f.write(json.dumps(ev) + "\n")
                if events:
                    LATEST["event"] = events[-1]
            elif self.path == "/stop":
                with path.open("a") as f:
                    f.write(json.dumps({"stopped": True}) + "\n")
            else:
                self._send(404, {"error": "not found"})
                return
        self._send(200, {"ok": True})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8765), Handler)
    print("Drawing app on port 8765; sessions saved in", SESSIONS)
    server.serve_forever()
