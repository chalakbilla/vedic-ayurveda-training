"""EC2 instance control + LLM health check, used by the Vercel API functions.

Credentials come from Vercel environment variables (custom names, so they do not
clash with the AWS_* variables Vercel manages itself):

    EC2_ACCESS_KEY_ID, EC2_SECRET_ACCESS_KEY, EC2_REGION, EC2_INSTANCE_ID
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

LLM_PORT = int(os.environ.get("LLM_PORT", "8080"))


class Ec2ConfigError(RuntimeError):
    pass


def _client():
    import boto3  # imported lazily so cold starts that never touch EC2 stay fast

    key = os.environ.get("EC2_ACCESS_KEY_ID", "").strip()
    secret = os.environ.get("EC2_SECRET_ACCESS_KEY", "").strip()
    region = os.environ.get("EC2_REGION", "ap-southeast-2").strip()
    if not key or not secret:
        raise Ec2ConfigError("EC2 credentials are not configured on the server.")
    return boto3.client(
        "ec2", region_name=region, aws_access_key_id=key, aws_secret_access_key=secret
    )


def instance_id() -> str:
    iid = os.environ.get("EC2_INSTANCE_ID", "").strip()
    if not iid:
        raise Ec2ConfigError("EC2_INSTANCE_ID is not configured on the server.")
    return iid


def llm_is_ready(ip: str) -> bool:
    try:
        with urllib.request.urlopen(f"http://{ip}:{LLM_PORT}/health", timeout=2.5) as r:
            return json.loads(r.read().decode("utf-8")).get("status") == "ok"
    except Exception:
        return False


def get_status(check_llm: bool = True) -> dict[str, Any]:
    resp = _client().describe_instances(InstanceIds=[instance_id()])
    inst = resp["Reservations"][0]["Instances"][0]
    state = inst["State"]["Name"]
    ip = inst.get("PublicIpAddress") or ""
    ready = bool(check_llm and state == "running" and ip and llm_is_ready(ip))
    return {
        "state": state,  # pending | running | stopping | stopped | ...
        "public_ip": ip,  # server-side only; never returned to the browser
        "instance_type": inst.get("InstanceType", ""),
        "llm_ready": ready,
    }


def start_instance() -> None:
    _client().start_instances(InstanceIds=[instance_id()])


def stop_instance() -> None:
    _client().stop_instances(InstanceIds=[instance_id()])
