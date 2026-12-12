"""GET  /api/instance            -> EC2 state + LLM readiness (no secrets, no IP)
POST /api/instance {action, password}  -> start / stop the instance (password required)
"""

from __future__ import annotations

import hmac
import logging
import os
import sys
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.httputil import read_json_body, send_json  # noqa: E402

log = logging.getLogger("vedic_instance")


def _public_status(st: dict) -> dict:
    return {
        "state": st["state"],
        "llm_ready": st["llm_ready"],
        "instance_type": st["instance_type"],
        "region": os.environ.get("EC2_REGION", "ap-southeast-2"),
    }


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        try:
            from rag import ec2ctl

            send_json(self, _public_status(ec2ctl.get_status()))
        except Exception as exc:
            log.exception("status failed")
            from rag.ec2ctl import Ec2ConfigError

            msg = str(exc) if isinstance(exc, Ec2ConfigError) else "Could not read the instance status."
            send_json(self, {"error": msg, "state": "unknown", "llm_ready": False}, 503)

    def do_POST(self) -> None:  # noqa: N802
        expected = os.environ.get("INSTANCE_PASSWORD", "")
        if not expected:
            send_json(self, {"error": "INSTANCE_PASSWORD is not configured on the server."}, 503)
            return
        try:
            body = read_json_body(self)
        except Exception:
            send_json(self, {"error": "Invalid request."}, 400)
            return

        action = body.get("action")
        supplied = str(body.get("password", ""))
        if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            time.sleep(1.5)  # slow down guessing
            send_json(self, {"error": "Wrong password.", "code": "bad_password"}, 401)
            return
        if action not in ("start", "stop"):
            send_json(self, {"error": "action must be start or stop."}, 400)
            return

        try:
            from rag import ec2ctl

            st = ec2ctl.get_status(check_llm=False)
            if action == "start" and st["state"] in ("stopped", "stopping"):
                if st["state"] == "stopping":
                    send_json(self, {"error": "The instance is still stopping. Try again in a minute."}, 409)
                    return
                ec2ctl.start_instance()
            elif action == "stop" and st["state"] in ("running", "pending"):
                ec2ctl.stop_instance()
            st = ec2ctl.get_status(check_llm=False)
            send_json(self, {"ok": True, **_public_status(st)})
        except Exception as exc:
            log.exception("instance action failed")
            from rag.ec2ctl import Ec2ConfigError

            msg = str(exc) if isinstance(exc, Ec2ConfigError) else "AWS rejected the request. Check the IAM policy and instance settings."
            send_json(self, {"error": msg}, 502)

    def log_message(self, format, *args):
        return
