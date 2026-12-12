"""POST /api/chat  ->  RAG retrieval in this function, generation on the EC2 instance."""

from __future__ import annotations

import logging
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.httputil import read_json_body, send_json  # noqa: E402

log = logging.getLogger("vedic_chat")

MAX_MESSAGES = 8
MAX_CONTENT_CHARS = 2000


def _clean_messages(raw) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        raise ValueError("messages must be a list.")
    out: list[dict[str, str]] = []
    for m in raw[-MAX_MESSAGES:]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise ValueError("Each message needs a role of user or assistant.")
        content = str(m.get("content", "")).strip()[:MAX_CONTENT_CHARS]
        if content:
            out.append({"role": m["role"], "content": content})
    if not out or out[-1]["role"] != "user":
        raise ValueError("The last message must be a user question.")
    return out


class handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        try:
            body = read_json_body(self)
            messages = _clean_messages(body.get("messages"))
        except (ValueError, KeyError) as exc:
            send_json(self, {"error": str(exc), "code": "bad_request"}, 400)
            return
        except Exception:
            send_json(self, {"error": "Invalid request.", "code": "bad_request"}, 400)
            return

        try:
            from rag.ec2ctl import Ec2ConfigError
            from rag.webchat import ChatError, get_engine

            try:
                result = get_engine().answer(messages, use_rag=bool(body.get("use_rag", True)))
            except ChatError as exc:
                send_json(self, {"error": exc.message, "code": exc.code}, exc.status)
                return
            except Ec2ConfigError as exc:
                send_json(self, {"error": str(exc), "code": "not_configured"}, 503)
                return
            send_json(self, result)
        except Exception as exc:
            log.exception("chat failed")
            payload = {"error": "The assistant could not answer right now.", "code": "server_error"}
            if os.environ.get("DEBUG_ERRORS", "").lower() in ("1", "true", "yes"):
                payload["detail"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            else:
                payload["detail"] = type(exc).__name__  # class name only: no paths or secrets
            send_json(self, payload, 500)

    def do_GET(self) -> None:  # noqa: N802
        send_json(self, {"error": "Use POST."}, 405)

    def log_message(self, format, *args):  # silence default stderr access log
        return
