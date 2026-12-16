"""Direct Google OAuth 2.0 / OIDC authentication, signed HttpOnly sessions, and rate-limit guard."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from typing import Any, Mapping
import urllib.error
import urllib.parse
import urllib.request

from .persistence import is_vercel_runtime
from .security import AuthError, auth_enabled, resolve_token_actor

SESSION_COOKIE_NAME = "cvi_session"
OAUTH_STATE_COOKIE_NAME = "cvi_oauth_state"
SESSION_TTL_SEC = 7 * 24 * 3600
OAUTH_STATE_TTL_SEC = 600

_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(32)
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = {}


@dataclass(frozen=True)
class AuthUser:
    id: str
    email: str
    name: str
    picture: str
    role: str = "engineer"

    def to_public_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "picture": self.picture,
            "role": self.role,
        }


def google_client_id() -> str:
    return os.getenv("GOOGLE_CLIENT_ID", "").strip()


def google_client_secret() -> str:
    return os.getenv("GOOGLE_CLIENT_SECRET", "").strip()


def google_oauth_configured() -> bool:
    return bool(google_client_id() and google_client_secret())


def auth_required_for_compute() -> bool:
    raw = os.getenv("CVI_REQUIRE_AUTH", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return google_oauth_configured() or auth_enabled()


def user_max_concurrent_jobs() -> int:
    raw = os.getenv("CVI_USER_MAX_CONCURRENT_JOBS", "2").strip()
    try:
        return max(1, min(20, int(raw)))
    except ValueError:
        return 2


def session_secret() -> str:
    explicit = os.getenv("AUTH_SESSION_SECRET", "").strip()
    if explicit:
        return explicit
    g_secret = google_client_secret()
    if g_secret:
        return hashlib.sha256(f"cvi-session:{g_secret}".encode("utf-8")).hexdigest()
    return _EPHEMERAL_DEV_SECRET


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(raw: str) -> bytes:
    pad = "=" * ((4 - len(raw) % 4) % 4)
    return base64.urlsafe_b64decode(raw + pad)


def sign_token(payload: dict[str, Any], secret: str | None = None) -> str:
    key = (secret if secret is not None else session_secret()).encode("utf-8")
    body = _b64url_encode(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    sig = _b64url_encode(hmac.new(key, body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_token(token: str, secret: str | None = None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    parts = token.split(".", 1)
    if len(parts) != 2:
        return None
    body, sig = parts
    key = (secret if secret is not None else session_secret()).encode("utf-8")
    expected = _b64url_encode(hmac.new(key, body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        data = json.loads(_b64url_decode(body).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    exp = data.get("exp")
    if isinstance(exp, (int, float)) and time.time() > float(exp):
        return None
    return data


def create_session_cookie_value(user: AuthUser) -> str:
    now = int(time.time())
    return sign_token(
        {
            "uid": user.id,
            "email": user.email,
            "name": user.name,
            "picture": user.picture,
            "role": user.role,
            "iat": now,
            "exp": now + SESSION_TTL_SEC,
        }
    )


def sanitize_next_path(raw: str | None) -> str:
    if not raw:
        return "/"
    trimmed = raw.strip()
    if not trimmed.startswith("/") or trimmed.startswith("//") or "\\" in trimmed:
        return "/"
    return trimmed[:256]


def build_google_authorize_url(
    redirect_uri: str,
    next_path: str = "/",
    lang: str | None = None,
) -> tuple[str, str]:
    cid = google_client_id()
    if not cid or not google_client_secret():
        raise AuthError(503, "服务端尚未配置 Google OAuth 凭据 (GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET)")
    state = secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(48)
    nonce = secrets.token_urlsafe(24)
    challenge = _b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
    safe_next = sanitize_next_path(next_path)

    state_payload: dict[str, Any] = {
        "state": state,
        "verifier": code_verifier,
        "nonce": nonce,
        "next": safe_next,
        "exp": int(time.time()) + OAUTH_STATE_TTL_SEC,
    }
    if lang:
        state_payload["lang"] = lang
    state_cookie = sign_token(state_payload)
    params = urllib.parse.urlencode(
        {
            "client_id": cid,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "prompt": "select_account",
        }
    )
    return f"https://accounts.google.com/o/oauth2/v2/auth?{params}", state_cookie


def extract_oauth_state_lang(state_cookie: str) -> str | None:
    """Return preferred locale stored in the signed OAuth state cookie, if valid."""
    if not state_cookie:
        return None
    saved = verify_token(state_cookie)
    if not saved:
        return None
    raw = saved.get("lang")
    return str(raw) if isinstance(raw, str) and raw else None


def _admin_emails() -> set[str]:
    raw = os.getenv("CVI_ADMIN_EMAILS", "").strip()
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def exchange_google_code(
    code: str,
    state: str,
    state_cookie: str,
    redirect_uri: str,
) -> tuple[AuthUser, str]:
    if not google_oauth_configured():
        raise AuthError(503, "服务端尚未配置 Google OAuth")
    saved = verify_token(state_cookie)
    if not saved:
        raise AuthError(400, "登录会话已过期，请重新点击 Google 登录")
    if not state or not hmac.compare_digest(str(saved.get("state", "")), state):
        raise AuthError(400, "OAuth state 校验失败，请重新登录")

    verifier = str(saved.get("verifier", ""))
    expected_nonce = str(saved.get("nonce", ""))
    next_path = sanitize_next_path(str(saved.get("next", "/")))

    token_body = urllib.parse.urlencode(
        {
            "client_id": google_client_id(),
            "client_secret": google_client_secret(),
            "code": code,
            "code_verifier": verifier,
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://oauth2.googleapis.com/token",
        data=token_body,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            token_data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise AuthError(401, f"Google 授权码交换失败 (HTTP {exc.code})") from exc
    except Exception as exc:
        raise AuthError(502, "无法连接 Google 认证服务，请稍后重试") from exc

    id_token = str(token_data.get("id_token") or "")
    if not id_token:
        raise AuthError(401, "Google 未返回有效的身份令牌 (id_token)")

    info_url = "https://oauth2.googleapis.com/tokeninfo?" + urllib.parse.urlencode({"id_token": id_token})
    try:
        with urllib.request.urlopen(info_url, timeout=15) as resp:
            claims = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise AuthError(401, "Google 身份令牌验签失败") from exc

    if str(claims.get("aud", "")) != google_client_id():
        raise AuthError(401, "Google 身份令牌受众 (aud) 不匹配")
    email_verified = claims.get("email_verified")
    if str(email_verified).lower() != "true":
        raise AuthError(403, "请使用已验证邮箱的 Google 账号登录")
    if expected_nonce and str(claims.get("nonce", "")) != expected_nonce:
        raise AuthError(401, "Google 登录随机数 (nonce) 校验失败")

    sub = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().lower()
    if not sub or not email:
        raise AuthError(401, "Google 用户信息不完整")
    name = str(claims.get("name") or email.split("@")[0]).strip()[:80]
    picture = str(claims.get("picture") or "").strip()[:500]
    role = "admin" if email in _admin_emails() else "engineer"
    return AuthUser(id=f"google:{sub}", email=email, name=name, picture=picture, role=role), next_path


def resolve_request_user(
    headers: Mapping[str, str],
    cookies: Mapping[str, str],
) -> AuthUser | None:
    session_val = cookies.get(SESSION_COOKIE_NAME, "")
    if session_val:
        data = verify_token(session_val)
        if data and data.get("uid"):
            return AuthUser(
                id=str(data["uid"]),
                email=str(data.get("email") or ""),
                name=str(data.get("name") or ""),
                picture=str(data.get("picture") or ""),
                role=str(data.get("role") or "engineer"),
            )

    # Optional API-token fallback for CLI / service automation
    actor = resolve_token_actor(headers)
    if actor is not None:
        return AuthUser(
            id=f"token:{actor.name}",
            email="",
            name=actor.name,
            picture="",
            role=actor.role,
        )
    return None


def require_compute_user(
    headers: Mapping[str, str],
    cookies: Mapping[str, str],
) -> AuthUser:
    if not auth_required_for_compute():
        existing = resolve_request_user(headers, cookies)
        if existing is not None:
            return existing
        return AuthUser(id="anonymous", email="", name="Local", picture="", role="admin")

    user = resolve_request_user(headers, cookies)
    if user is None:
        raise AuthError(401, "请先使用 Google 账号登录后再提交仿真计算")
    return user


def require_admin_user(
    headers: Mapping[str, str],
    cookies: Mapping[str, str],
) -> AuthUser:
    if not (auth_required_for_compute() or auth_enabled()):
        existing = resolve_request_user(headers, cookies)
        if existing is not None:
            return existing
        return AuthUser(id="anonymous", email="", name="Local", picture="", role="admin")

    user = resolve_request_user(headers, cookies)
    if user is None:
        raise AuthError(401, "需要管理员登录或有效认证凭据才能访问此接口")
    if user.role != "admin":
        raise AuthError(403, "权限不足：需要 admin 角色")
    return user


def rate_limit_enabled() -> bool:
    raw = os.getenv("CVI_RATE_LIMIT_ENABLED", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return is_vercel_runtime()


def check_rate_limit(key: str, max_per_min: int | None = None) -> None:
    if not rate_limit_enabled():
        return
    if max_per_min is None:
        raw = os.getenv("CVI_RATE_LIMIT_PER_MIN", "30").strip()
        try:
            max_per_min = max(5, min(600, int(raw)))
        except ValueError:
            max_per_min = 30
    now = time.monotonic()
    cutoff = now - 60.0
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS.get(key)
        if bucket is None:
            bucket = deque()
            _RATE_BUCKETS[key] = bucket
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= max_per_min:
            raise AuthError(429, "请求过于频繁，请稍候 1 分钟后再试")
        bucket.append(now)
        if len(_RATE_BUCKETS) > 1024:
            stale = [k for k, dq in _RATE_BUCKETS.items() if not dq or dq[-1] < cutoff]
            for k in stale[:256]:
                _RATE_BUCKETS.pop(k, None)
