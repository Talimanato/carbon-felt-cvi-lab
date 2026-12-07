"""P3 persistent platform storage: SQLite job/checkpoint/audit store + Vercel serverless /tmp & Blob adapters."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional


def is_vercel_runtime() -> bool:
    """Return True when executing inside a Vercel Serverless / Fluid Compute environment."""
    return os.getenv("VERCEL") == "1" or bool(os.getenv("VERCEL_ENV"))


def default_writable_dir(env_name: str, local_name: str) -> Path:
    """Resolve a writable path: respects explicit env var, falls back to /tmp on Vercel."""
    explicit = os.getenv(env_name, "").strip()
    if explicit:
        return Path(explicit)
    if is_vercel_runtime():
        return Path("/tmp") / local_name
    return Path(__file__).resolve().parents[2] / local_name


class PlatformStore:
    """Thread-safe SQLite store persisting background jobs, checkpoints, and RBAC audit logs."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_writable_dir("CVI_PLATFORM_DB", ".cvi_platform.db")
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        if not self._initialized:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    actor TEXT DEFAULT 'anonymous',
                    progress_json TEXT,
                    checkpoint_json TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    request_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    method TEXT NOT NULL,
                    path TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    detail TEXT DEFAULT ''
                );
                """
            )
            conn.commit()
            self._initialized = True
        return conn

    def upsert_job(
        self,
        job_id: str,
        state: str,
        *,
        actor: str = "anonymous",
        progress: Optional[dict[str, Any]] = None,
        checkpoint: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO jobs (id, state, actor, progress_json, checkpoint_json, error, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        state = excluded.state,
                        progress_json = COALESCE(excluded.progress_json, jobs.progress_json),
                        checkpoint_json = COALESCE(excluded.checkpoint_json, jobs.checkpoint_json),
                        error = excluded.error,
                        updated_at = excluded.updated_at
                    """,
                    (
                        job_id,
                        state,
                        actor,
                        json.dumps(progress, ensure_ascii=False) if progress is not None else None,
                        json.dumps(checkpoint, ensure_ascii=False) if checkpoint is not None else None,
                        error,
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                r = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if r is None:
                    return None
                return {
                    "id": r["id"],
                    "state": r["state"],
                    "actor": r["actor"],
                    "progress": json.loads(r["progress_json"]) if r["progress_json"] else None,
                    "checkpoint": json.loads(r["checkpoint_json"]) if r["checkpoint_json"] else None,
                    "error": r["error"],
                    "createdAt": r["created_at"],
                    "updatedAt": r["updated_at"],
                }
            finally:
                conn.close()

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, state, actor, progress_json, error, created_at, updated_at FROM jobs ORDER BY updated_at DESC LIMIT ?",
                    (max(1, min(200, int(limit))),),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "state": r["state"],
                        "actor": r["actor"],
                        "progress": json.loads(r["progress_json"]) if r["progress_json"] else None,
                        "error": r["error"],
                        "createdAt": r["created_at"],
                        "updatedAt": r["updated_at"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    def record_audit(
        self,
        *,
        request_id: str,
        actor: str,
        role: str,
        method: str,
        path: str,
        status_code: int,
        detail: str = "",
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO audit_logs (timestamp, request_id, actor, role, method, path, status_code, detail)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (time.time(), request_id, actor, role, method, path, int(status_code), detail[:300]),
                )
                conn.commit()
            finally:
                conn.close()

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                    (max(1, min(500, int(limit))),),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()


class VercelBlobAdapter:
    """Zero-dependency REST uploader for Vercel Blob when BLOB_READ_WRITE_TOKEN is configured."""

    def __init__(self, token: Optional[str] = None) -> None:
        self.token = (token if token is not None else os.getenv("BLOB_READ_WRITE_TOKEN", "")).strip()

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def put_bytes(self, pathname: str, data: bytes, content_type: str = "application/octet-stream") -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("未配置 BLOB_READ_WRITE_TOKEN，无法上传至 Vercel Blob")
        url = f"https://blob.vercel-storage.com/{pathname.lstrip('/')}"
        req = urllib.request.Request(
            url,
            data=data,
            method="PUT",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": content_type,
                "x-api-version": "7",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))


_DEFAULT_PLATFORM_STORE: Optional[PlatformStore] = None


def get_platform_store() -> PlatformStore:
    global _DEFAULT_PLATFORM_STORE
    if _DEFAULT_PLATFORM_STORE is None:
        _DEFAULT_PLATFORM_STORE = PlatformStore()
    return _DEFAULT_PLATFORM_STORE
