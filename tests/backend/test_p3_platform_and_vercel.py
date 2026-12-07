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
                r.get("source") == "/api/(.*)" and r.get("destination") == "/api/index.py"
                for r in cfg.get("rewrites", [])
            )
        )
        # Ensure root Dockerfile.vercel does not hijack Vite + Python auto-detection
        self.assertFalse((Path(ROOT) / "Dockerfile.vercel").exists())
        self.assertTrue((Path(ROOT) / "docker" / "Dockerfile.vercel-container").exists())
        # Ensure pyproject.toml declares lean Python dependencies for Vercel uv builder
        pyproject_text = (Path(ROOT) / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("fastapi", pyproject_text)
        self.assertIn("scipy", pyproject_text)


if __name__ == "__main__":
    unittest.main()
