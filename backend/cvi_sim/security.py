"""P3 enterprise security: optional RBAC bearer/API-key auth and Prometheus metrics exposition."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import os
from typing import Any, Mapping

ROLE_RANK = {"viewer": 1, "engineer": 2, "admin": 3}


@dataclass(frozen=True)
class Actor:
    name: str
    role: str


class AuthError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def auth_enabled() -> bool:
    return os.getenv("CVI_AUTH_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")


def _parse_tokens() -> dict[str, Actor]:
    """Parse CVI_API_TOKENS='admin:tok1,engineer:tok2,viewer:tok3' into token -> Actor map."""
    raw = os.getenv("CVI_API_TOKENS", "").strip()
    tokens: dict[str, Actor] = {}
    for entry in raw.split(","):
        part = entry.strip()
        if ":" not in part:
            continue
        role_or_name, tok = part.split(":", 1)
        role = role_or_name.strip().lower()
        if role not in ROLE_RANK:
            role = "engineer"
        if tok.strip():
            tokens[tok.strip()] = Actor(name=role_or_name.strip(), role=role)
    return tokens


def _extract_token(headers: Mapping[str, str]) -> str:
    lower = {k.lower(): v for k, v in headers.items()}
    auth_header = lower.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    if "x-api-key" in lower:
        return lower["x-api-key"].strip()
    return ""


def resolve_token_actor(headers: Mapping[str, str]) -> Actor | None:
    """Resolve an API token header against CVI_API_TOKENS without anonymous fallback."""
    token = _extract_token(headers)
    if not token:
        return None
    for configured_tok, actor in _parse_tokens().items():
        if hmac.compare_digest(token, configured_tok):
            return actor
    return None


def authorize_request(headers: Mapping[str, str], min_role: str = "viewer") -> Actor:
    """Authorize incoming request headers when CVI_AUTH_ENABLED=true; open anonymous admin otherwise."""
    if not auth_enabled():
        return Actor(name="anonymous", role="admin")

    token = _extract_token(headers)
    if not token:
        raise AuthError(401, "缺少认证凭据 (Authorization: Bearer <token> 或 X-API-Key)")

    actor = resolve_token_actor(headers)
    if actor is None:
        raise AuthError(401, "认证凭据无效")

    if ROLE_RANK.get(actor.role, 0) < ROLE_RANK.get(min_role, 1):
        raise AuthError(403, f"权限不足：需要 {min_role} 及以上角色")
    return actor


def format_prometheus_metrics(metrics: dict[str, Any]) -> str:
    """Render runtime metrics dict in Prometheus text exposition format (0.0.4)."""
    cache = metrics.get("cache") or {}
    hits = int(cache.get("hits", 0))
    misses = int(cache.get("misses", 0))
    hit_ratio = hits / max(hits + misses, 1)
    lines = [
        "# HELP cvi_uptime_seconds Process uptime in seconds",
        "# TYPE cvi_uptime_seconds gauge",
        f"cvi_uptime_seconds {float(metrics.get('uptimeSec', 0.0)):.2f}",
        "# HELP cvi_active_jobs Currently executing simulation jobs",
        "# TYPE cvi_active_jobs gauge",
        f"cvi_active_jobs {int(metrics.get('activeJobs', 0))}",
        "# HELP cvi_simulations_total Total completed simulation requests",
        "# TYPE cvi_simulations_total counter",
        f"cvi_simulations_total {int(metrics.get('totalSimulations', 0))}",
        "# HELP cvi_failed_jobs_total Total failed simulation jobs",
        "# TYPE cvi_failed_jobs_total counter",
        f"cvi_failed_jobs_total {int(metrics.get('failedJobs', 0))}",
        "# HELP cvi_cancelled_jobs_total Total cancelled simulation jobs",
        "# TYPE cvi_cancelled_jobs_total counter",
        f"cvi_cancelled_jobs_total {int(metrics.get('cancelledJobs', 0))}",
        "# HELP cvi_avg_simulation_ms Average simulation duration in milliseconds",
        "# TYPE cvi_avg_simulation_ms gauge",
        f"cvi_avg_simulation_ms {float(metrics.get('avgSimulationMs', 0.0)):.2f}",
        "# HELP cvi_cache_hit_ratio Simulation LRU cache hit ratio",
        "# TYPE cvi_cache_hit_ratio gauge",
        f"cvi_cache_hit_ratio {hit_ratio:.4f}",
        "",
    ]
    return "\n".join(lines)
