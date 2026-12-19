"""Post measured experiments to the gateway so the dashboard can read them.

The laboratory writes JSON files as its primary record; this module is the
bridge to the store the UI reads. It logs in with a normal account (the API is
per-user), posts one experiment per call, and reports what the API said. It
never edits a payload: what was measured is what is sent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from lab.config import RESULTS_DIR


def _client(gateway: str) -> httpx.Client:
    return httpx.Client(base_url=gateway.rstrip("/"), timeout=60.0)


def login(client: httpx.Client, email: str, password: str) -> str:
    response = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    if response.status_code >= 400:
        response = client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password, "full_name": "InferScale lab"},
        )
    response.raise_for_status()
    return response.json()["access_token"]


def _payload_for_api(payload: dict[str, Any]) -> dict[str, Any]:
    """Shape the lab result for POST /api/v1/lab/experiments."""
    return {
        "external_id": f"{payload['experiment']}-{payload.get('started_at', '')}",
        "experiment": payload["experiment"],
        "title": payload["title"],
        "question": payload.get("question"),
        "backend": payload.get("backend"),
        "status": payload["status"] if payload["status"] in {"completed", "partial", "unavailable"} else "partial",
        "started_at": payload.get("started_at"),
        "finished_at": payload.get("finished_at"),
        "config": payload.get("config") or {},
        "environment": payload.get("environment") or {},
        "findings": payload.get("findings") or [],
        "notes": payload.get("notes"),
        "trials": [
            {
                "name": trial["name"],
                "variant": trial["variant"],
                "status": trial["status"],
                "status_reason": trial.get("status_reason"),
                "metrics": trial.get("metrics") or {},
                "config": trial.get("config") or {},
                "evidence": trial.get("evidence") or {},
            }
            for trial in payload.get("trials", [])
        ],
    }


def publish(
    payload: dict[str, Any],
    *,
    gateway: str | None = None,
    email: str | None = None,
    password: str | None = None,
) -> dict[str, Any]:
    gateway = gateway or os.environ.get("LAB_GATEWAY_URL", "http://127.0.0.1:8000")
    email = email or os.environ.get("LAB_EMAIL", "lab@example.com")
    password = password or os.environ.get("LAB_PASSWORD", "inferscale-lab-password")
    try:
        with _client(gateway) as client:
            token = login(client, email, password)
            response = client.post(
                "/api/v1/lab/experiments",
                headers={"Authorization": f"Bearer {token}"},
                json=_payload_for_api(payload),
            )
            body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
            return {
                "ok": response.status_code in {200, 201},
                "status_code": response.status_code,
                "id": body.get("id"),
                "trials": body.get("trial_count"),
                "error": None if response.status_code in {200, 201} else body or response.text[:300],
            }
    except httpx.HTTPError as exc:
        return {"ok": False, "status_code": 0, "error": f"{type(exc).__name__}: {exc}"}


def publish_all(directory: Path | None = None, **kwargs: Any) -> list[dict[str, Any]]:
    directory = directory or RESULTS_DIR
    results = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text())
        outcome = publish(payload, **kwargs)
        results.append({"file": path.name, **outcome})
    return results
