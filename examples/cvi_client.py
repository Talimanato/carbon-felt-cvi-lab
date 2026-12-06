"""Small, dependency-free client for a running CVI Lab server."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen


class CviClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 300) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, path: str, body: dict | None = None, method: str | None = None) -> dict[str, Any]:
        data = json.dumps(body, allow_nan=False).encode() if body is not None else None
        req = Request(self.base_url + path, data, headers={"Content-Type": "application/json"}, method=method)
        with urlopen(req, timeout=self.timeout) as response:
            return json.load(response)

    def simulate(self, config: dict, arrangement: list | None = None) -> dict[str, Any]:
        return self.request("/api/simulate", {"config": config, "arrangement": arrangement})

    def mesh_study(self, config: dict, arrangement: list | None = None) -> dict[str, Any]:
        return self.request("/api/mesh-study", {"config": config, "arrangement": arrangement})

    def uncertainty(self, config: dict, bounds: dict, *, samples: int = 8, seed: int = 42) -> dict[str, Any]:
        return self.request("/api/uncertainty", {"config": config, "bounds": bounds, "sampleCount": samples, "seed": seed})

    def submit(self, config: dict, arrangement: list | None = None) -> str:
        return self.request("/api/jobs", {"config": config, "arrangement": arrangement})["id"]

    def job(self, job_id: str, *, result: bool = False) -> dict[str, Any]:
        return self.request("/api/jobs/" + quote(job_id, safe="") + ("?result=true" if result else ""))

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self.request("/api/jobs/" + quote(job_id, safe=""), method="DELETE")
