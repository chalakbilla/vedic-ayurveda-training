"""Run the whole app locally (frontend + backend) exactly as Vercel serves it.

    python dev_server.py            # http://localhost:3000

Reads settings from .env.local (see .env.example). Uses the same api/chat.py and
api/instance.py handlers that run on Vercel.
"""

from __future__ import annotations

import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT))


def load_env(path: Path) -> None:
    if not path.exists():
        print(f"[warn] {path.name} not found; copy .env.example to .env.local and fill it in.")
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env(ROOT / ".env.local")

import importlib.util  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"api_{name}", ROOT / "api" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


chat_api = _load("chat")
instance_api = _load("instance")


class Dev(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/instance":
            return instance_api.handler.do_GET(self)
        if path.startswith("/api/"):
            return self._text(404, "Not found")
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (WEB / rel).resolve()
        if WEB.resolve() not in target.parents or not target.is_file():
            return self._text(404, "Not found")
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/chat":
            return chat_api.handler.do_POST(self)
        if path == "/api/instance":
            return instance_api.handler.do_POST(self)
        self._text(404, "Not found")

    def _text(self, code: int, msg: str) -> None:
        raw = msg.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt, *args) -> None:
        sys.stderr.write("%s %s\n" % (self.command, self.path))


def diagnose() -> None:
    """Print a plain pass/fail check of everything chat needs, so errors are easy to find."""
    import time

    print("\n--- Startup check ---")
    for k in ("EC2_ACCESS_KEY_ID", "EC2_SECRET_ACCESS_KEY", "EC2_INSTANCE_ID", "INSTANCE_PASSWORD"):
        print(f"[{'OK' if os.environ.get(k) else 'MISSING'}] {k}")
    print(f"[{'OK' if os.environ.get('LLM_API_KEY') else 'not set'}] LLM_API_KEY")
    try:
        from rag.webchat import get_engine

        t = time.time()
        eng = get_engine()
        print(f"[OK] search index loaded: {len(eng.retriever.records)} records in {time.time() - t:.1f}s")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] search index: {getattr(exc, 'message', None) or exc!r}")
    try:
        from rag import ec2ctl

        st = ec2ctl.get_status()
        print(f"[OK] AWS instance state: {st['state']}, model server ready: {st['llm_ready']}")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] AWS: {type(exc).__name__}: {str(exc)[:300]}")
    print("---------------------\n")


def main() -> None:
    import logging

    logging.basicConfig(level=logging.INFO)
    diagnose()
    port = int(os.environ.get("PORT", "3000"))
    print(f"Vedic Ayurveda AI running at http://localhost:{port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), Dev).serve_forever()


if __name__ == "__main__":
    main()
