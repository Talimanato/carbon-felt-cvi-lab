"""P3 persistent platform storage: Neon Postgres / SQLite dual-backend store + Vercel Blob adapter."""

from __future__ import annotations

import gzip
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


def configured_postgres_url() -> str:
    return (os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL") or "").strip()


STALE_RUNNING_ERROR_ZH = "后台求解超时或计算实例意外中断，请降低网格分辨率或缩短时间步后重试"
STALE_QUEUED_ERROR_ZH = "后台任务排队超时，队列消费者未能接单，请重新提交"


def _env_float(name: str, default: float, *, minimum: float = 1.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def job_cancelling_timeout_sec() -> float:
    return _env_float("CVI_JOB_CANCELLING_TIMEOUT_SEC", 45.0, minimum=1.0)


def job_running_stale_sec() -> float:
    # Vercel functions have maxDuration=300s; 360s gives a 60s margin above platform SIGKILL
    # while active workers refresh updated_at every ~15s via heartbeat.
    return _env_float("CVI_JOB_RUNNING_STALE_SEC", 360.0, minimum=5.0)


def job_queued_stale_sec() -> float:
    return _env_float("CVI_JOB_QUEUED_STALE_SEC", 900.0, minimum=5.0)


def _import_psycopg():
    try:
        import psycopg  # type: ignore[import-not-found]
        from psycopg.rows import dict_row  # type: ignore[import-not-found]
        return psycopg, dict_row
    except ImportError:
        return None, None


class PlatformStore:
    """Thread-safe Neon Postgres (when DATABASE_URL/POSTGRES_URL set) or SQLite store."""

    def __init__(self, db_path: Optional[Path] = None, postgres_url: Optional[str] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_writable_dir("CVI_PLATFORM_DB", ".cvi_platform.db")
        self._explicit_db_path = db_path is not None
        self._explicit_pg_url = postgres_url
        self._lock = threading.Lock()
        self._sqlite_initialized = False
        self._pg_initialized = False

    @property
    def postgres_url(self) -> str:
        if self._explicit_db_path and not self._explicit_pg_url:
            return ""
        if self._explicit_pg_url is not None:
            return self._explicit_pg_url.strip()
        return configured_postgres_url()

    @property
    def mode(self) -> str:
        if self.postgres_url:
            pg, _ = _import_psycopg()
            if pg is not None:
                return "postgres"
        return "sqlite"

    def _connect_sqlite(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        if not self._sqlite_initialized:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL,
                    name TEXT DEFAULT '',
                    picture TEXT DEFAULT '',
                    role TEXT DEFAULT 'engineer',
                    created_at REAL NOT NULL,
                    last_login_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'anonymous',
                    kind TEXT NOT NULL DEFAULT 'simulate',
                    title TEXT DEFAULT '',
                    state TEXT NOT NULL,
                    actor TEXT DEFAULT 'anonymous',
                    payload_json TEXT,
                    progress_json TEXT,
                    checkpoint_json TEXT,
                    result_blob_url TEXT,
                    result_blob_access TEXT,
                    result_json TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    finished_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_user_updated ON jobs (user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_jobs_state_updated ON jobs (state, updated_at);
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
            # Safe schema migration for pre-existing local SQLite databases
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            migrations = [
                ("user_id", "TEXT NOT NULL DEFAULT 'anonymous'"),
                ("kind", "TEXT NOT NULL DEFAULT 'simulate'"),
                ("title", "TEXT DEFAULT ''"),
                ("payload_json", "TEXT"),
                ("result_blob_url", "TEXT"),
                ("result_blob_access", "TEXT"),
                ("result_json", "TEXT"),
                ("finished_at", "REAL"),
            ]
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")
            conn.commit()
            self._sqlite_initialized = True
        return conn

    def _connect_pg(self):
        pg, dict_row = _import_psycopg()
        if pg is None:
            raise RuntimeError("psycopg 未安装，无法连接 Neon Postgres")
        conn = pg.connect(self.postgres_url, autocommit=True, row_factory=dict_row)
        if not self._pg_initialized:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id TEXT PRIMARY KEY,
                        email TEXT NOT NULL,
                        name TEXT DEFAULT '',
                        picture TEXT DEFAULT '',
                        role TEXT DEFAULT 'engineer',
                        created_at DOUBLE PRECISION NOT NULL,
                        last_login_at DOUBLE PRECISION NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL DEFAULT 'anonymous',
                        kind TEXT NOT NULL DEFAULT 'simulate',
                        title TEXT DEFAULT '',
                        state TEXT NOT NULL,
                        actor TEXT DEFAULT 'anonymous',
                        payload_json TEXT,
                        progress_json TEXT,
                        checkpoint_json TEXT,
                        result_blob_url TEXT,
                        result_blob_access TEXT,
                        result_json TEXT,
                        error TEXT,
                        created_at DOUBLE PRECISION NOT NULL,
                        updated_at DOUBLE PRECISION NOT NULL,
                        finished_at DOUBLE PRECISION
                    );
                    CREATE INDEX IF NOT EXISTS idx_jobs_user_updated ON jobs (user_id, updated_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_jobs_state_updated ON jobs (state, updated_at);
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id BIGSERIAL PRIMARY KEY,
                        timestamp DOUBLE PRECISION NOT NULL,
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
            self._pg_initialized = True
        return conn

    def _execute(self, sql_sqlite: str, params: tuple[Any, ...], *, fetch: str = "none") -> Any:
        if self.mode == "postgres":
            sql_pg = sql_sqlite.replace("?", "%s")
            with self._lock:
                conn = self._connect_pg()
                try:
                    with conn.cursor() as cur:
                        cur.execute(sql_pg, params)
                        if fetch == "one":
                            row = cur.fetchone()
                            return dict(row) if row is not None else None
                        if fetch == "all":
                            return [dict(r) for r in cur.fetchall()]
                        if fetch == "rowcount":
                            return int(cur.rowcount or 0)
                        return None
                finally:
                    conn.close()
        with self._lock:
            conn = self._connect_sqlite()
            try:
                cur = conn.execute(sql_sqlite, params)
                if fetch == "one":
                    row = cur.fetchone()
                    return dict(row) if row is not None else None
                if fetch == "all":
                    return [dict(r) for r in cur.fetchall()]
                if fetch == "rowcount":
                    rc = int(cur.rowcount or 0)
                    conn.commit()
                    return rc
                conn.commit()
                return None
            finally:
                conn.close()

    def upsert_user(self, user_id: str, email: str, name: str, picture: str, role: str = "engineer") -> dict[str, Any]:
        now = time.time()
        self._execute(
            """
            INSERT INTO users (id, email, name, picture, role, created_at, last_login_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                email = excluded.email,
                name = excluded.name,
                picture = excluded.picture,
                role = excluded.role,
                last_login_at = excluded.last_login_at
            """,
            (user_id, email, name, picture, role, now, now),
        )
        return {"id": user_id, "email": email, "name": name, "picture": picture, "role": role}

    def create_job(
        self,
        job_id: str,
        *,
        user_id: str,
        kind: str,
        title: str,
        actor: str,
        payload: dict[str, Any],
        state: str = "queued",
    ) -> dict[str, Any]:
        now = time.time()
        self._execute(
            """
            INSERT INTO jobs (id, user_id, kind, title, state, actor, payload_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (job_id, user_id, kind, title[:160], state, actor, json.dumps(payload, ensure_ascii=False), now, now),
        )
        return {
            "id": job_id,
            "userId": user_id,
            "kind": kind,
            "title": title[:160],
            "state": state,
            "createdAt": now,
            "updatedAt": now,
        }

    def upsert_job(
        self,
        job_id: str,
        state: str,
        *,
        actor: str = "anonymous",
        user_id: Optional[str] = None,
        kind: Optional[str] = None,
        title: Optional[str] = None,
        progress: Optional[dict[str, Any]] = None,
        checkpoint: Optional[dict[str, Any]] = None,
        result_blob_url: Optional[str] = None,
        result_blob_access: Optional[str] = None,
        result_json: Optional[str] = None,
        error: Optional[str] = None,
        finished_at: Optional[float] = None,
    ) -> None:
        now = time.time()
        uid = user_id or "anonymous"
        jkind = kind or "simulate"
        jtitle = (title or "")[:160]
        self._execute(
            """
            INSERT INTO jobs (
                id, user_id, kind, title, state, actor,
                progress_json, checkpoint_json,
                result_blob_url, result_blob_access, result_json,
                error, created_at, updated_at, finished_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                state = excluded.state,
                user_id = CASE WHEN jobs.user_id = 'anonymous' AND excluded.user_id <> 'anonymous' THEN excluded.user_id ELSE jobs.user_id END,
                kind = COALESCE(NULLIF(excluded.kind, ''), jobs.kind),
                title = CASE WHEN excluded.title <> '' THEN excluded.title ELSE jobs.title END,
                progress_json = COALESCE(excluded.progress_json, jobs.progress_json),
                checkpoint_json = COALESCE(excluded.checkpoint_json, jobs.checkpoint_json),
                result_blob_url = COALESCE(excluded.result_blob_url, jobs.result_blob_url),
                result_blob_access = COALESCE(excluded.result_blob_access, jobs.result_blob_access),
                result_json = COALESCE(excluded.result_json, jobs.result_json),
                error = excluded.error,
                updated_at = excluded.updated_at,
                finished_at = COALESCE(excluded.finished_at, jobs.finished_at)
            """,
            (
                job_id,
                uid,
                jkind,
                jtitle,
                state,
                actor,
                json.dumps(progress, ensure_ascii=False) if progress is not None else None,
                json.dumps(checkpoint, ensure_ascii=False) if checkpoint is not None else None,
                result_blob_url,
                result_blob_access,
                result_json,
                error,
                now,
                now,
                finished_at,
            ),
        )

    def _row_to_job(self, r: dict[str, Any], *, include_payload: bool = False, include_result: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": r["id"],
            "userId": r.get("user_id") or "anonymous",
            "kind": r.get("kind") or "simulate",
            "title": r.get("title") or "",
            "state": r["state"],
            "actor": r.get("actor") or "anonymous",
            "progress": json.loads(r["progress_json"]) if r.get("progress_json") else None,
            "checkpoint": json.loads(r["checkpoint_json"]) if r.get("checkpoint_json") else None,
            "error": r.get("error"),
            "hasResult": bool(r.get("result_blob_url") or r.get("result_json")),
            "resultBlobUrl": r.get("result_blob_url"),
            "resultBlobAccess": r.get("result_blob_access"),
            "createdAt": r["created_at"],
            "updatedAt": r["updated_at"],
            "finishedAt": r.get("finished_at"),
        }
        if include_payload:
            out["payload"] = json.loads(r["payload_json"]) if r.get("payload_json") else None
        if include_result:
            out["resultJson"] = r.get("result_json")
        return out

    def reconcile_stale_jobs(
        self,
        *,
        now: Optional[float] = None,
        user_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> dict[str, int]:
        """Auto-finalize orphaned cancelling/running/queued jobs after serverless timeouts or crashes."""
        ts = time.time() if now is None else float(now)
        cancelling_cutoff = ts - job_cancelling_timeout_sec()
        running_cutoff = ts - job_running_stale_sec()
        queued_cutoff = ts - job_queued_stale_sec()

        clauses: list[str] = []
        extra_params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            extra_params.append(user_id)
        if job_id is not None:
            clauses.append("id = ?")
            extra_params.append(job_id)
        filter_sql = (" AND " + " AND ".join(clauses)) if clauses else ""
        extra = tuple(extra_params)

        cancelled_n = int(
            self._execute(
                f"""
                UPDATE jobs
                SET state = 'cancelled',
                    updated_at = ?,
                    finished_at = COALESCE(finished_at, ?)
                WHERE state = 'cancelling' AND updated_at <= ?{filter_sql}
                """,
                (ts, ts, cancelling_cutoff, *extra),
                fetch="rowcount",
            )
            or 0
        )
        failed_running_n = int(
            self._execute(
                f"""
                UPDATE jobs
                SET state = 'failed',
                    error = COALESCE(NULLIF(error, ''), ?),
                    updated_at = ?,
                    finished_at = COALESCE(finished_at, ?)
                WHERE state = 'running' AND updated_at <= ?{filter_sql}
                """,
                (STALE_RUNNING_ERROR_ZH, ts, ts, running_cutoff, *extra),
                fetch="rowcount",
            )
            or 0
        )
        failed_queued_n = int(
            self._execute(
                f"""
                UPDATE jobs
                SET state = 'failed',
                    error = COALESCE(NULLIF(error, ''), ?),
                    updated_at = ?,
                    finished_at = COALESCE(finished_at, ?)
                WHERE state = 'queued' AND updated_at <= ?{filter_sql}
                """,
                (STALE_QUEUED_ERROR_ZH, ts, ts, queued_cutoff, *extra),
                fetch="rowcount",
            )
            or 0
        )
        return {
            "cancelled": cancelled_n,
            "failedRunning": failed_running_n,
            "failedQueued": failed_queued_n,
        }

    def claim_job_running(self, job_id: str, *, progress: Optional[dict[str, Any]] = None) -> bool:
        """Atomically transition a queued job to running without overwriting cancelling/cancelled states."""
        now = time.time()
        prog_json = json.dumps(progress, ensure_ascii=False) if progress is not None else None
        updated = self._execute(
            """
            UPDATE jobs
            SET state = 'running',
                progress_json = COALESCE(?, progress_json),
                updated_at = ?
            WHERE id = ? AND state = 'queued'
            """,
            (prog_json, now, job_id),
            fetch="rowcount",
        )
        return bool(updated)

    def update_job_progress(
        self,
        job_id: str,
        *,
        progress: Optional[dict[str, Any]] = None,
        checkpoint: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Refresh progress/heartbeat ONLY while state = 'running' so 'cancelling' is never overwritten."""
        now = time.time()
        prog_json = json.dumps(progress, ensure_ascii=False) if progress is not None else None
        ckpt_json = json.dumps(checkpoint, ensure_ascii=False) if checkpoint is not None else None
        updated = self._execute(
            """
            UPDATE jobs
            SET progress_json = COALESCE(?, progress_json),
                checkpoint_json = COALESCE(?, checkpoint_json),
                updated_at = ?
            WHERE id = ? AND state = 'running'
            """,
            (prog_json, ckpt_json, now, job_id),
            fetch="rowcount",
        )
        return bool(updated)

    def complete_job_if_active(
        self,
        job_id: str,
        *,
        progress: Optional[dict[str, Any]] = None,
        result_blob_url: Optional[str] = None,
        result_blob_access: Optional[str] = None,
        result_json: Optional[str] = None,
        finished_at: Optional[float] = None,
    ) -> bool:
        """Mark a running job complete ONLY if it has not been cancelled/cancelling."""
        now = time.time()
        fin = now if finished_at is None else float(finished_at)
        prog_json = json.dumps(progress, ensure_ascii=False) if progress is not None else None
        updated = self._execute(
            """
            UPDATE jobs
            SET state = 'complete',
                progress_json = COALESCE(?, progress_json),
                result_blob_url = COALESCE(?, result_blob_url),
                result_blob_access = COALESCE(?, result_blob_access),
                result_json = COALESCE(?, result_json),
                error = NULL,
                updated_at = ?,
                finished_at = ?
            WHERE id = ? AND state = 'running'
            """,
            (prog_json, result_blob_url, result_blob_access, result_json, now, fin, job_id),
            fetch="rowcount",
        )
        return bool(updated)

    def get_job(
        self,
        job_id: str,
        *,
        include_payload: bool = False,
        include_result: bool = False,
        reconcile: bool = True,
    ) -> Optional[dict[str, Any]]:
        if reconcile:
            self.reconcile_stale_jobs(job_id=job_id)
        row = self._execute("SELECT * FROM jobs WHERE id = ?", (job_id,), fetch="one")
        if row is None:
            return None
        return self._row_to_job(row, include_payload=include_payload, include_result=include_result)

    def list_jobs(
        self,
        limit: int = 50,
        *,
        user_id: Optional[str] = None,
        reconcile: bool = True,
    ) -> list[dict[str, Any]]:
        if reconcile:
            self.reconcile_stale_jobs(user_id=user_id)
        lim = max(1, min(200, int(limit)))
        if user_id is not None:
            rows = self._execute(
                """
                SELECT id, user_id, kind, title, state, actor, progress_json,
                       result_blob_url, (result_json IS NOT NULL) AS has_inline,
                       error, created_at, updated_at, finished_at
                FROM jobs WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?
                """,
                (user_id, lim),
                fetch="all",
            )
        else:
            rows = self._execute(
                """
                SELECT id, user_id, kind, title, state, actor, progress_json,
                       result_blob_url, (result_json IS NOT NULL) AS has_inline,
                       error, created_at, updated_at, finished_at
                FROM jobs ORDER BY updated_at DESC LIMIT ?
                """,
                (lim,),
                fetch="all",
            )
        return [
            {
                "id": r["id"],
                "userId": r.get("user_id") or "anonymous",
                "kind": r.get("kind") or "simulate",
                "title": r.get("title") or "",
                "state": r["state"],
                "actor": r.get("actor") or "anonymous",
                "progress": json.loads(r["progress_json"]) if r.get("progress_json") else None,
                "hasResult": bool(r.get("result_blob_url") or r.get("has_inline")),
                "error": r.get("error"),
                "createdAt": r["created_at"],
                "updatedAt": r["updated_at"],
                "finishedAt": r.get("finished_at"),
            }
            for r in rows
        ]

    def count_active_jobs(self, user_id: str) -> int:
        self.reconcile_stale_jobs(user_id=user_id)
        row = self._execute(
            "SELECT COUNT(*) AS cnt FROM jobs WHERE user_id = ? AND state IN ('queued', 'running', 'cancelling')",
            (user_id,),
            fetch="one",
        )
        return int(row["cnt"]) if row else 0

    def request_cancel_job(self, job_id: str, *, force: bool = False) -> Optional[dict[str, Any]]:
        now = time.time()
        self.reconcile_stale_jobs(now=now, job_id=job_id)
        # Queued jobs have no running worker yet -> finalize immediately so they never stall in cancelling.
        self._execute(
            """
            UPDATE jobs
            SET state = 'cancelled',
                updated_at = ?,
                finished_at = COALESCE(finished_at, ?)
            WHERE id = ? AND state = 'queued'
            """,
            (now, now, job_id),
        )
        if force:
            self._execute(
                """
                UPDATE jobs
                SET state = 'cancelled',
                    updated_at = ?,
                    finished_at = COALESCE(finished_at, ?)
                WHERE id = ? AND state IN ('running', 'cancelling')
                """,
                (now, now, job_id),
            )
        else:
            self._execute(
                "UPDATE jobs SET state = 'cancelling', updated_at = ? WHERE id = ? AND state = 'running'",
                (now, job_id),
            )
        return self.get_job(job_id, reconcile=False)

    def is_cancel_requested(self, job_id: str) -> bool:
        row = self._execute("SELECT state FROM jobs WHERE id = ?", (job_id,), fetch="one")
        return bool(row and row.get("state") in ("cancelling", "cancelled"))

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
        self._execute(
            """
            INSERT INTO audit_logs (timestamp, request_id, actor, role, method, path, status_code, detail)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (time.time(), request_id, actor, role, method, path, int(status_code), detail[:300]),
        )

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
            (max(1, min(500, int(limit))),),
            fetch="all",
        )
        return list(rows)


class VercelBlobAdapter:
    """Vercel Blob uploader/downloader using official vercel.blob.sync SDK with zero-dep REST fallback."""

    _detected_access: Optional[str] = None

    def __init__(self, token: Optional[str] = None) -> None:
        self.token = (token if token is not None else os.getenv("BLOB_READ_WRITE_TOKEN", "")).strip()

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def _preferred_access(self) -> str:
        explicit = os.getenv("CVI_BLOB_ACCESS", "").strip().lower()
        if explicit in ("public", "private"):
            return explicit
        return self._detected_access or "private"

    def put_bytes(self, pathname: str, data: bytes, content_type: str = "application/octet-stream") -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("未配置 BLOB_READ_WRITE_TOKEN，无法上传至 Vercel Blob")
        try:
            from vercel.blob import sync as vblob  # type: ignore[import-not-found]
            from vercel.blob.errors import BlobAccessError  # type: ignore[import-not-found]
            access = self._preferred_access()
            try:
                res = vblob.put_blob(
                    pathname.lstrip("/"),
                    data,
                    access=access,  # type: ignore[arg-type]
                    content_type=content_type,
                    allow_overwrite=True,
                )
                return {"url": res.url, "pathname": res.pathname, "access": access}
            except BlobAccessError:
                alt = "public" if access == "private" else "private"
                res = vblob.put_blob(
                    pathname.lstrip("/"),
                    data,
                    access=alt,  # type: ignore[arg-type]
                    content_type=content_type,
                    allow_overwrite=True,
                )
                VercelBlobAdapter._detected_access = alt
                return {"url": res.url, "pathname": res.pathname, "access": alt}
        except ImportError:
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
                parsed = json.loads(resp.read().decode("utf-8"))
                parsed.setdefault("access", self._preferred_access())
                return parsed

    def get_bytes(self, url: str, access: Optional[str] = None) -> bytes:
        if not self.enabled:
            raise RuntimeError("未配置 BLOB_READ_WRITE_TOKEN，无法读取 Vercel Blob")
        mode = access if access in ("public", "private") else self._preferred_access()
        try:
            from vercel.blob import sync as vblob  # type: ignore[import-not-found]
            res = vblob.get_blob(url, access=mode)  # type: ignore[arg-type]
            return bytes(res.body)
        except ImportError:
            req = urllib.request.Request(
                url,
                method="GET",
                headers={"Authorization": f"Bearer {self.token}"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()

    def put_json_gz(self, pathname: str, payload: dict[str, Any]) -> tuple[str, str]:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        compressed = gzip.compress(raw, compresslevel=6)
        res = self.put_bytes(pathname, compressed, content_type="application/gzip")
        return str(res["url"]), str(res.get("access") or self._preferred_access())

    def get_json_gz_bytes(self, url: str, access: Optional[str] = None) -> bytes:
        data = self.get_bytes(url, access=access)
        if data[:2] == b"\x1f\x8b":
            return gzip.decompress(data)
        return data


_DEFAULT_PLATFORM_STORE: Optional[PlatformStore] = None


def get_platform_store() -> PlatformStore:
    global _DEFAULT_PLATFORM_STORE
    if _DEFAULT_PLATFORM_STORE is None:
        _DEFAULT_PLATFORM_STORE = PlatformStore()
    return _DEFAULT_PLATFORM_STORE
