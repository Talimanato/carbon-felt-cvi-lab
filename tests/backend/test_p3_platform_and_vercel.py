"""Unit tests for P3 persistent PlatformStore, RBAC auth, Prometheus metrics, and Vercel config."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.cvi_sim.auth import (
    AuthUser,
    SESSION_COOKIE_NAME,
    build_google_authorize_url,
    create_session_cookie_value,
    require_admin_user,
    require_compute_user,
    resolve_request_user,
    sanitize_next_path,
    sign_token,
    verify_token,
)
from backend.cvi_sim.persistence import (
    PlatformStore,
    VercelBlobAdapter,
    default_writable_dir,
    is_vercel_runtime,
)
from backend.cvi_sim.security import (
    AuthError,
    authorize_request,
    format_prometheus_metrics,
    resolve_token_actor,
)


class TestP3PlatformAndVercel(unittest.TestCase):
    def test_platform_store_jobs_checkpoints_and_audit_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PlatformStore(db_path=Path(tmpdir) / "platform.db")
            store.upsert_job(
                "job-1",
                "running",
                actor="engineer",
                progress={"step": 2, "total": 10},
                checkpoint={"hours": 12.0, "meanDensity": 1.12},
            )
            fetched = store.get_job("job-1")
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched["state"], "running")
            self.assertEqual(fetched["checkpoint"]["hours"], 12.0)

            # Update state while preserving checkpoint when checkpoint=None
            store.upsert_job("job-1", "done", progress={"step": 10, "total": 10})
            fetched2 = store.get_job("job-1")
            assert fetched2 is not None
            self.assertEqual(fetched2["state"], "done")
            self.assertEqual(fetched2["checkpoint"]["meanDensity"], 1.12)
            self.assertEqual(len(store.list_jobs()), 1)

            store.record_audit(
                request_id="req-123",
                actor="admin",
                role="admin",
                method="POST",
                path="/api/simulate",
                status_code=200,
                detail="ok",
            )
            logs = store.list_audit_logs(limit=10)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["request_id"], "req-123")
            self.assertEqual(logs[0]["status_code"], 200)

    def test_rbac_auth_disabled_and_enabled(self) -> None:
        with mock.patch.dict(os.environ, {"CVI_AUTH_ENABLED": "false"}, clear=False):
            actor = authorize_request({}, min_role="admin")
            self.assertEqual(actor.name, "anonymous")
            self.assertEqual(actor.role, "admin")

        env = {
            "CVI_AUTH_ENABLED": "true",
            "CVI_API_TOKENS": "admin:tok-admin,engineer:tok-eng,viewer:tok-view",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            # Missing token -> 401
            with self.assertRaises(AuthError) as ctx:
                authorize_request({}, min_role="viewer")
            self.assertEqual(ctx.exception.status_code, 401)

            # Viewer accessing engineer endpoint -> 403
            with self.assertRaises(AuthError) as ctx2:
                authorize_request({"Authorization": "Bearer tok-view"}, min_role="engineer")
            self.assertEqual(ctx2.exception.status_code, 403)

            # Engineer accessing engineer endpoint via X-API-Key -> allowed
            eng = authorize_request({"X-API-Key": "tok-eng"}, min_role="engineer")
            self.assertEqual(eng.role, "engineer")

            # Admin accessing admin endpoint -> allowed
            adm = authorize_request({"Authorization": "Bearer tok-admin"}, min_role="admin")
            self.assertEqual(adm.role, "admin")

    def test_prometheus_metrics_format(self) -> None:
        text = format_prometheus_metrics(
            {
                "uptimeSec": 123.45,
                "activeJobs": 2,
                "totalSimulations": 15,
                "failedJobs": 1,
                "cancelledJobs": 0,
                "avgSimulationMs": 420.5,
                "cache": {"hits": 6, "misses": 4},
            }
        )
        self.assertIn("cvi_uptime_seconds 123.45", text)
        self.assertIn("cvi_active_jobs 2", text)
        self.assertIn("cvi_simulations_total 15", text)
        self.assertIn("cvi_cache_hit_ratio 0.6000", text)

    def test_vercel_runtime_tmp_fallback_and_blob_disabled(self) -> None:
        with mock.patch.dict(os.environ, {"VERCEL": "1"}, clear=False):
            os.environ.pop("CVI_TEST_DIR", None)
            self.assertTrue(is_vercel_runtime())
            p = default_writable_dir("CVI_TEST_DIR", ".cvi_artifacts")
            self.assertEqual(p, Path("/tmp/.cvi_artifacts"))

        blob = VercelBlobAdapter(token="")
        self.assertFalse(blob.enabled)
        with self.assertRaises(RuntimeError):
            blob.put_bytes("test.bin", b"123")

    def test_vercel_json_and_pyproject_config_valid(self) -> None:
        vercel_path = Path(ROOT) / "vercel.json"
        self.assertTrue(vercel_path.exists())
        cfg = json.loads(vercel_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg.get("buildCommand"), "npm run build")
        self.assertEqual(cfg.get("outputDirectory"), "dist")
        self.assertIn("functions", cfg)
        self.assertEqual(cfg["functions"]["api/index.py"]["maxDuration"], 300)
        self.assertTrue(
            any(
                str(r.get("source", "")).startswith("/api/") and r.get("destination") == "/api/index.py"
                for r in cfg.get("rewrites", [])
            )
        )
        # Ensure root Dockerfile.vercel does not hijack Vite + Python auto-detection
        self.assertFalse((Path(ROOT) / "Dockerfile.vercel").exists())
        self.assertTrue((Path(ROOT) / "docker" / "Dockerfile.vercel-container").exists())
        # Ensure pyproject.toml declares lean Python dependencies + Neon/Blob/Queue SDKs
        pyproject_text = (Path(ROOT) / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("fastapi", pyproject_text)
        self.assertIn("scipy", pyproject_text)
        self.assertIn("psycopg[binary]", pyproject_text)
        self.assertIn("vercel-blob", pyproject_text)
        self.assertIn("vercel-queue", pyproject_text)
        # Ensure queue worker trigger is registered cleanly
        self.assertIn("api/queue_worker.py", cfg["functions"])
        triggers = cfg["functions"]["api/queue_worker.py"].get("experimentalTriggers", [])
        self.assertTrue(any(t.get("type") == "queue/v2beta" and t.get("topic") == "cvi-jobs" for t in triggers))

    def test_google_oauth_signing_pkce_and_compute_guard(self) -> None:
        tok = sign_token({"uid": "google:123", "exp": 9999999999}, secret="test-secret")
        parsed = verify_token(tok, secret="test-secret")
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["uid"], "google:123")
        # Tampered token rejected
        self.assertIsNone(verify_token(tok[:-2] + "xx", secret="test-secret"))
        # Expired token rejected
        expired = sign_token({"uid": "google:123", "exp": 1}, secret="test-secret")
        self.assertIsNone(verify_token(expired, secret="test-secret"))

        # Next-path open-redirect sanitization
        self.assertEqual(sanitize_next_path("/dashboard?tab=1"), "/dashboard?tab=1")
        self.assertEqual(sanitize_next_path("//evil.com"), "/")
        self.assertEqual(sanitize_next_path("https://evil.com"), "/")

        env = {
            "GOOGLE_CLIENT_ID": "cid-123.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec-xyz",
            "AUTH_SESSION_SECRET": "unit-test-session-secret-0123456789",
            "CVI_REQUIRE_AUTH": "true",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            url, state_cookie = build_google_authorize_url("https://example.com/api/auth/google/callback", "/run")
            self.assertIn("accounts.google.com/o/oauth2/v2/auth", url)
            self.assertIn("code_challenge_method=S256", url)
            self.assertIsNotNone(verify_token(state_cookie))

            # Unauthenticated compute request raises 401
            with self.assertRaises(AuthError) as ctx:
                require_compute_user({}, {})
            self.assertEqual(ctx.exception.status_code, 401)

            # Valid signed session cookie passes compute guard
            user = AuthUser(id="google:42", email="eng@example.com", name="Eng", picture="", role="engineer")
            cookie_val = create_session_cookie_value(user)
            resolved = require_compute_user({}, {SESSION_COOKIE_NAME: cookie_val})
            self.assertEqual(resolved.id, "google:42")
            self.assertEqual(resolved.email, "eng@example.com")

    def test_platform_store_user_isolation_and_cancel_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PlatformStore(db_path=Path(tmpdir) / "durable.db")
            store.upsert_user("google:u1", "u1@example.com", "User 1", "", "engineer")
            store.create_job("j1", user_id="google:u1", kind="simulate", title="T1", actor="u1@example.com", payload={"a": 1})
            store.create_job("j2", user_id="google:u2", kind="simulate", title="T2", actor="u2@example.com", payload={"a": 2})

            self.assertEqual(store.count_active_jobs("google:u1"), 1)
            u1_jobs = store.list_jobs(user_id="google:u1")
            self.assertEqual([j["id"] for j in u1_jobs], ["j1"])

            self.assertFalse(store.is_cancel_requested("j1"))
            store.request_cancel_job("j1")
            self.assertTrue(store.is_cancel_requested("j1"))

    def test_admin_guard_and_token_lookup_hardening(self) -> None:
        oauth_env = {
            "GOOGLE_CLIENT_ID": "cid-123.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec-xyz",
            "AUTH_SESSION_SECRET": "unit-test-admin-secret-0123456789",
            "CVI_REQUIRE_AUTH": "true",
            "CVI_AUTH_ENABLED": "",
            "CVI_API_TOKENS": "",
        }
        with mock.patch.dict(os.environ, oauth_env, clear=False):
            with self.assertRaises(AuthError) as ctx_anon:
                require_admin_user({}, {})
            self.assertEqual(ctx_anon.exception.status_code, 401)

            eng_user = AuthUser(id="google:e1", email="eng@example.com", name="Eng", picture="", role="engineer")
            eng_cookie = create_session_cookie_value(eng_user)
            with self.assertRaises(AuthError) as ctx_eng:
                require_admin_user({}, {SESSION_COOKIE_NAME: eng_cookie})
            self.assertEqual(ctx_eng.exception.status_code, 403)

            adm_user = AuthUser(id="google:a1", email="adm@example.com", name="Admin", picture="", role="admin")
            adm_cookie = create_session_cookie_value(adm_user)
            resolved_adm = require_admin_user({}, {SESSION_COOKIE_NAME: adm_cookie})
            self.assertEqual(resolved_adm.role, "admin")
            self.assertEqual(resolved_adm.email, "adm@example.com")

        # Token lookup without CVI_AUTH_ENABLED=true must never escalate invalid tokens to anonymous admin
        mixed_env = {
            **oauth_env,
            "CVI_API_TOKENS": "admin:tok-admin,engineer:tok-eng",
        }
        with mock.patch.dict(os.environ, mixed_env, clear=False):
            self.assertIsNone(resolve_token_actor({"Authorization": "Bearer wrong-token"}))
            self.assertIsNone(resolve_request_user({"Authorization": "Bearer wrong-token"}, {}))
            with self.assertRaises(AuthError) as ctx_bad_tok:
                require_admin_user({"Authorization": "Bearer wrong-token"}, {})
            self.assertEqual(ctx_bad_tok.exception.status_code, 401)

            tok_admin = resolve_token_actor({"Authorization": "Bearer tok-admin"})
            self.assertIsNotNone(tok_admin)
            assert tok_admin is not None
            self.assertEqual(tok_admin.role, "admin")
            self.assertEqual(require_admin_user({"Authorization": "Bearer tok-admin"}, {}).role, "admin")

            tok_eng = resolve_token_actor({"X-API-Key": "tok-eng"})
            self.assertIsNotNone(tok_eng)
            assert tok_eng is not None
            self.assertEqual(tok_eng.role, "engineer")
            with self.assertRaises(AuthError) as ctx_tok_eng:
                require_admin_user({"X-API-Key": "tok-eng"}, {})
            self.assertEqual(ctx_tok_eng.exception.status_code, 403)

        # Legacy CVI_AUTH_ENABLED=true without Google OAuth
        legacy_env = {
            "GOOGLE_CLIENT_ID": "",
            "GOOGLE_CLIENT_SECRET": "",
            "CVI_REQUIRE_AUTH": "",
            "CVI_AUTH_ENABLED": "true",
            "CVI_API_TOKENS": "admin:tok-admin,engineer:tok-eng",
        }
        with mock.patch.dict(os.environ, legacy_env, clear=False):
            with self.assertRaises(AuthError) as ctx_legacy_anon:
                require_admin_user({}, {})
            self.assertEqual(ctx_legacy_anon.exception.status_code, 401)
            with self.assertRaises(AuthError) as ctx_legacy_eng:
                require_admin_user({"Authorization": "Bearer tok-eng"}, {})
            self.assertEqual(ctx_legacy_eng.exception.status_code, 403)
            self.assertEqual(require_admin_user({"Authorization": "Bearer tok-admin"}, {}).role, "admin")

        # All auth disabled -> local dev compatibility
        open_env = {
            "GOOGLE_CLIENT_ID": "",
            "GOOGLE_CLIENT_SECRET": "",
            "CVI_REQUIRE_AUTH": "",
            "CVI_AUTH_ENABLED": "",
            "CVI_API_TOKENS": "",
        }
        with mock.patch.dict(os.environ, open_env, clear=False):
            local_user = require_admin_user({}, {})
            self.assertEqual(local_user.id, "anonymous")
            self.assertEqual(local_user.role, "admin")


if __name__ == "__main__":
    unittest.main()
