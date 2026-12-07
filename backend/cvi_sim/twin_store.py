"""Persistent SQLite archive for factory furnace runs, PLC logs, QC results, and calibration history."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional


class TwinStore:
    """Thread-safe SQLite store for digital twin furnace runs and equipment calibration records."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        default_path = Path(os.getenv("CVI_TWIN_DB", str(Path(__file__).resolve().parents[2] / ".cvi_twin.db")))
        self.db_path = Path(db_path) if db_path is not None else default_path
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        if not self._initialized:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS furnace_runs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    furnace_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    config_json TEXT NOT NULL,
                    plc_summary_json TEXT NOT NULL,
                    qc_json TEXT NOT NULL,
                    replay_metrics_json TEXT NOT NULL,
                    calibrated_scale REAL,
                    notes TEXT DEFAULT ''
                )
                """
            )
            conn.commit()
            self._initialized = True
        return conn

    def save_run(
        self,
        *,
        name: str,
        furnace_id: str,
        config: dict[str, Any],
        plc_summary: dict[str, Any],
        qc_rows: list[dict[str, Any]],
        replay_metrics: dict[str, Any],
        calibrated_scale: Optional[float] = None,
        notes: str = "",
    ) -> str:
        run_id = uuid.uuid4().hex[:16]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO furnace_runs
                    (id, name, furnace_id, created_at, config_json, plc_summary_json, qc_json, replay_metrics_json, calibrated_scale, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        name.strip()[:80] or f"炉次-{run_id[:6]}",
                        furnace_id.strip()[:48] or "furnace-01",
                        time.time(),
                        json.dumps(config, ensure_ascii=False),
                        json.dumps(plc_summary, ensure_ascii=False),
                        json.dumps(qc_rows, ensure_ascii=False),
                        json.dumps(replay_metrics, ensure_ascii=False),
                        calibrated_scale,
                        notes.strip()[:500],
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return run_id

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, name, furnace_id, created_at, plc_summary_json, replay_metrics_json, calibrated_scale, notes FROM furnace_runs ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(200, int(limit))),),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "name": r["name"],
                        "furnaceId": r["furnace_id"],
                        "createdAt": r["created_at"],
                        "plcSummary": json.loads(r["plc_summary_json"]),
                        "metrics": json.loads(r["replay_metrics_json"]),
                        "calibratedScale": r["calibrated_scale"],
                        "notes": r["notes"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    def get_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                r = conn.execute("SELECT * FROM furnace_runs WHERE id = ?", (run_id,)).fetchone()
                if r is None:
                    return None
                return {
                    "id": r["id"],
                    "name": r["name"],
                    "furnaceId": r["furnace_id"],
                    "createdAt": r["created_at"],
                    "config": json.loads(r["config_json"]),
                    "plcSummary": json.loads(r["plc_summary_json"]),
                    "qc": json.loads(r["qc_json"]),
                    "metrics": json.loads(r["replay_metrics_json"]),
                    "calibratedScale": r["calibrated_scale"],
                    "notes": r["notes"],
                }
            finally:
                conn.close()

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM furnace_runs WHERE id = ?", (run_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()


_DEFAULT_TWIN_STORE: Optional[TwinStore] = None


def get_twin_store() -> TwinStore:
    global _DEFAULT_TWIN_STORE
    if _DEFAULT_TWIN_STORE is None:
        _DEFAULT_TWIN_STORE = TwinStore()
    return _DEFAULT_TWIN_STORE
