"""Regression tests for durable & local background job cancellation and stale-job reconciliation."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

import backend.app as app_module
from backend.cvi_sim import persistence as persistence_mod
from backend.cvi_sim.jobs import JobRegistry
from backend.cvi_sim.persistence import (
    PlatformStore,
    STALE_QUEUED_ERROR_ZH,
    STALE_RUNNING_ERROR_ZH,
)
from backend.cvi_sim.queue_jobs import execute_durable_job_sync
from backend.cvi_sim.runtime import SimulationCancelledError, SimulationRuntime

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _patch_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> PlatformStore:
    store = PlatformStore(db_path=tmp_path / "jobs_cancel.db")
    monkeypatch.setattr(persistence_mod, "_DEFAULT_PLATFORM_STORE", store)
    return store


def test_cancel_queued_job_finalizes_immediately_and_releases_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _patch_store(monkeypatch, tmp_path)
    store.create_job(
        "queued01",
        user_id="google:u1",
        kind="simulate",
        title="通道式6层 · 1050.0°C · 500.0h",
        actor="u1@example.com",
        payload={"config": {"layout": "channel", "layers": 6}},
    )
    assert store.count_active_jobs("google:u1") == 1

    cancelled = store.request_cancel_job("queued01")
    assert cancelled is not None
    assert cancelled["state"] == "cancelled"
    assert cancelled["finishedAt"] is not None
    assert store.is_cancel_requested("queued01") is True
    assert store.count_active_jobs("google:u1") == 0

    # Even if a delayed queue consumer later receives the message, it must skip without running.
    runtime = SimulationRuntime()
    try:
        called = False

        def _should_not_run(*_args, **_kwargs):
            nonlocal called
            called = True
            return {}, False

        monkeypatch.setattr(runtime, "run_cached_simulation", _should_not_run)
        outcome = execute_durable_job_sync("queued01", runtime)
        assert outcome["status"] == "cancelled"
        assert called is False
    finally:
        runtime.shutdown()


def test_progress_update_never_overwrites_cancelling_and_watcher_stops_running_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _patch_store(monkeypatch, tmp_path)
    store.create_job(
        "run01",
        user_id="google:u1",
        kind="simulate",
        title="通道式6层 · 1050.0°C · 500.0h",
        actor="u1@example.com",
        payload={"config": {}},
    )

    # 1. Atomic claim succeeds once and rejects duplicate/cancelled claims.
    assert store.claim_job_running("run01", progress={"step": 0, "totalSteps": 4, "phase": "启动求解"}) is True
    assert store.claim_job_running("run01") is False

    # 2. Requesting cancel moves running -> cancelling; progress updates and completion MUST NOT clobber it.
    cancelling = store.request_cancel_job("run01")
    assert cancelling is not None and cancelling["state"] == "cancelling"
    assert store.update_job_progress("run01", progress={"step": 2, "totalSteps": 4}) is False
    assert store.get_job("run01", reconcile=False)["state"] == "cancelling"  # type: ignore[index]
    assert store.complete_job_if_active("run01", result_json="{}") is False
    assert store.get_job("run01", reconcile=False)["state"] == "cancelling"  # type: ignore[index]

    # 3. Live execute_durable_job_sync aborts promptly via background cancel watcher + on_progress.
    store.create_job(
        "live01",
        user_id="google:u1",
        kind="simulate",
        title="通道式6层 · 1050.0°C · 500.0h",
        actor="u1@example.com",
        payload={"config": {}},
    )
    started = threading.Event()
    saw_cancel = threading.Event()
    runtime = SimulationRuntime()

    def _fake_run(_cfg, _arr, on_progress=None, cancel_event=None):
        started.set()
        if on_progress is not None:
            on_progress({"step": 1, "totalSteps": 8})
        assert cancel_event is not None
        if cancel_event.wait(timeout=5.0):
            saw_cancel.set()
            raise SimulationCancelledError("仿真任务已中止")
        return {"frames": []}, False

    monkeypatch.setattr(runtime, "run_cached_simulation", _fake_run)
    result_box: dict[str, object] = {}

    def _worker() -> None:
        result_box["out"] = execute_durable_job_sync("live01", runtime)

    try:
        with mock.patch.dict(os.environ, {"CVI_JOB_CANCEL_POLL_SEC": "0.05", "CVI_JOB_HEARTBEAT_SEC": "0.2"}):
            t = threading.Thread(target=_worker)
            t.start()
            assert started.wait(timeout=3.0)
            req = store.request_cancel_job("live01")
            assert req is not None and req["state"] == "cancelling"
            assert saw_cancel.wait(timeout=3.0)
            t.join(timeout=3.0)
            assert not t.is_alive()
    finally:
        runtime.shutdown()

    assert result_box["out"] == {"status": "cancelled", "jobId": "live01"}
    final = store.get_job("live01", reconcile=False)
    assert final is not None
    assert final["state"] == "cancelled"
    assert final["finishedAt"] is not None
    assert store.count_active_jobs("google:u1") == 1  # only run01 remains active


def test_reconcile_stale_cancelling_running_and_queued_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _patch_store(monkeypatch, tmp_path)
    now = time.time()

    rows = [
        ("stale_cancelling_12h", "cancelling", now - 12 * 3600),
        ("stale_cancelling_9d", "cancelling", now - 9 * 86400),
        ("stale_running_10m", "running", now - 600),
        ("stale_queued_30m", "queued", now - 1800),
        ("fresh_cancelling", "cancelling", now - 5),
        ("fresh_running", "running", now - 10),
        ("fresh_queued", "queued", now - 10),
    ]
    for jid, state, updated_at in rows:
        store.create_job(
            jid,
            user_id="google:u1",
            kind="simulate",
            title="通道式6层 · 1050.0°C · 500.0h",
            actor="u1@example.com",
            payload={"config": {}},
            state=state,
        )
        store._execute("UPDATE jobs SET created_at = ?, updated_at = ? WHERE id = ?", (updated_at, updated_at, jid))

    # Listing jobs automatically reconciles stale rows (exact production refresh behavior).
    jobs = {j["id"]: j for j in store.list_jobs(user_id="google:u1")}

    assert jobs["stale_cancelling_12h"]["state"] == "cancelled"
    assert jobs["stale_cancelling_12h"]["finishedAt"] is not None
    assert jobs["stale_cancelling_12h"]["error"] is None

    assert jobs["stale_cancelling_9d"]["state"] == "cancelled"
    assert jobs["stale_cancelling_9d"]["finishedAt"] is not None

    assert jobs["stale_running_10m"]["state"] == "failed"
    assert jobs["stale_running_10m"]["error"] == STALE_RUNNING_ERROR_ZH
    assert jobs["stale_running_10m"]["finishedAt"] is not None

    assert jobs["stale_queued_30m"]["state"] == "failed"
    assert jobs["stale_queued_30m"]["error"] == STALE_QUEUED_ERROR_ZH
    assert jobs["stale_queued_30m"]["finishedAt"] is not None

    # Fresh active jobs stay intact.
    assert jobs["fresh_cancelling"]["state"] == "cancelling"
    assert jobs["fresh_running"]["state"] == "running"
    assert jobs["fresh_queued"]["state"] == "queued"

    # Active quota drops from 7 -> 3 once the 4 orphaned rows are reconciled.
    assert store.count_active_jobs("google:u1") == 3


def test_api_delete_force_cancels_stuck_cancelling_and_en_i18n_has_zero_cjk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _patch_store(monkeypatch, tmp_path)
    monkeypatch.setattr(app_module, "_jobs", JobRegistry())

    now = time.time()
    store.create_job(
        "running_stuck_api",
        user_id="anonymous",
        kind="simulate",
        title="通道式6层 · 1050.0°C · 500.0h",
        actor="anonymous",
        payload={"config": {}},
        state="queued",
    )
    assert store.claim_job_running(
        "running_stuck_api",
        progress={"step": 0, "totalSteps": 1, "phase": "启动求解"},
    )

    # Also add stale running & stale queued rows to check English translation on GET /api/jobs.
    store.create_job(
        "stale_run_api",
        user_id="anonymous",
        kind="simulate",
        title="通道式6层 · 1050.0°C · 500.0h",
        actor="anonymous",
        payload={"config": {}},
        state="running",
    )
    store._execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (now - 1000, "stale_run_api"))

    store.create_job(
        "stale_queue_api",
        user_id="anonymous",
        kind="simulate",
        title="通道式6层 · 1050.0°C · 500.0h",
        actor="anonymous",
        payload={"config": {}},
        state="queued",
    )
    store._execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (now - 2000, "stale_queue_api"))

    with mock.patch.dict(
        os.environ,
        {"CVI_REQUIRE_AUTH": "false", "CVI_AUTH_ENABLED": "false", "GOOGLE_CLIENT_ID": ""},
        clear=False,
    ):
        client = TestClient(app_module.app)

        # GET /api/jobs in English translates stale timeout errors + starting phase + title with 0 CJK.
        resp_en = client.get("/api/jobs", headers={"Accept-Language": "en"})
        assert resp_en.status_code == 200
        body_en = resp_en.text
        assert not _CJK_RE.search(body_en), f"Unexpected CJK in English /api/jobs response: {body_en}"
        jobs_en = {j["id"]: j for j in resp_en.json()["jobs"]}
        assert jobs_en["running_stuck_api"]["progress"]["phase"] == "Starting solver"
        assert jobs_en["stale_run_api"]["state"] == "failed"
        assert "timed out" in jobs_en["stale_run_api"]["error"].lower()
        assert jobs_en["stale_queue_api"]["state"] == "failed"
        assert "queue" in jobs_en["stale_queue_api"]["error"].lower()

        # First DELETE moves running -> cancelling.
        del1 = client.delete("/api/jobs/running_stuck_api", headers={"Accept-Language": "en"})
        assert del1.status_code == 202
        assert del1.json()["state"] == "cancelling"

        # Second DELETE with ?force=true immediately finalizes cancelling -> cancelled.
        del2 = client.delete("/api/jobs/running_stuck_api?force=true", headers={"Accept-Language": "en"})
        assert del2.status_code == 202
        assert del2.json()["state"] == "cancelled"
        assert store.count_active_jobs("anonymous") == 0


def test_local_job_registry_persists_cancelled_state_and_force_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _patch_store(monkeypatch, tmp_path)
    registry = JobRegistry()
    runtime = SimulationRuntime()
    started = threading.Event()
    finished = threading.Event()

    def _study(cancel_event: threading.Event) -> dict[str, object]:
        started.set()
        try:
            if cancel_event.wait(timeout=5.0):
                raise SimulationCancelledError("作业已取消")
            return {"ok": True}
        finally:
            finished.set()

    try:
        jid = registry.submit_study(
            runtime,
            _study,
            user_id="google:local1",
            actor="local1@example.com",
            kind="mesh-study",
            title="网格收敛 · 通道式6层 · 1050.0°C · 500.0h",
        )
        assert jid is not None
        assert started.wait(timeout=3.0)

        snap = registry.snapshot(jid, cancel=True)
        assert snap is not None
        assert snap["state"] == "cancelling"
        assert finished.wait(timeout=3.0)

        # Wait briefly for JobRegistry.run except-block persistence to complete.
        deadline = time.time() + 2.0
        persisted = None
        while time.time() < deadline:
            persisted = store.get_job(jid, reconcile=False)
            if persisted and persisted["state"] == "cancelled":
                break
            time.sleep(0.02)
        assert persisted is not None
        assert persisted["state"] == "cancelled"
        assert persisted["finishedAt"] is not None
        assert store.count_active_jobs("google:local1") == 0
    finally:
        runtime.shutdown()

    # Force snapshot immediately transitions running/cancelling job to cancelled in-memory.
    runtime2 = SimulationRuntime()
    started2 = threading.Event()
    release2 = threading.Event()
    try:
        def _blocked(cancel_event: threading.Event) -> dict[str, object]:
            started2.set()
            release2.wait(timeout=5.0)
            if cancel_event.is_set():
                raise SimulationCancelledError("作业已取消")
            return {"ok": True}

        jid2 = registry.submit_study(runtime2, _blocked, user_id="google:local1", kind="mesh-study", title="t2")
        assert jid2 is not None
        assert started2.wait(timeout=3.0)
        forced = registry.snapshot(jid2, cancel=True, force=True)
        assert forced is not None
        assert forced["state"] == "cancelled"
        release2.set()
    finally:
        runtime2.shutdown()


def test_vercel_queue_worker_dynamically_binds_incoming_consumer_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Queue worker must bind incoming ce-vqsconsumergroup via SanitizedName without double-escaping."""
    import json as _json
    import sys
    import types
    from backend.cvi_sim import queue_jobs

    registered: dict[tuple[str, str], object] = {}

    class _FakeSanitizedName(str):
        pass

    class _FakeSub:
        def __init__(self, topic: str, cg: str, func: object) -> None:
            self.topic = topic
            self.consumer_group = _FakeSanitizedName(cg)
            self.func = func

    def _fake_subscribe(*, topic: str, consumer_group: object = None, retry_after: int | None = None):
        def _dec(fn):
            cg = str(consumer_group) if isinstance(consumer_group, _FakeSanitizedName) else (
                f"mangled_{consumer_group}" if consumer_group is not None else "mangled_default_qualname"
            )
            registered[(topic, cg)] = fn
            return fn
        return _dec

    def _fake_get_subscriptions():
        return tuple(_FakeSub(t, cg, fn) for (t, cg), fn in registered.items())

    dispatched_regions: list[str | None] = []
    dispatched_jobs: list[str] = []

    class _FakeQueueClient:
        def __init__(self, *, region: str | None = None) -> None:
            self.region = region
            dispatched_regions.append(region)

        async def accept_and_handle(self, raw_body: bytes, headers: dict[str, str], *, lease_duration: int | None = None):
            lower = {k.lower(): v for k, v in headers.items()}
            key = (lower["ce-vqsqueuename"], lower["ce-vqsconsumergroup"])
            fn = registered.get(key)
            if fn is None:
                raise RuntimeError(f"UnhandledMessageError: {key}")
            payload = _json.loads(raw_body.decode("utf-8"))
            await fn(payload)

    fake_vercel = types.ModuleType("vercel")
    fake_vq = types.ModuleType("vercel.queue")
    fake_vq.SanitizedName = _FakeSanitizedName  # type: ignore[attr-defined]
    fake_vq.subscribe = _fake_subscribe  # type: ignore[attr-defined]
    fake_vq.get_subscriptions = _fake_get_subscriptions  # type: ignore[attr-defined]
    fake_vq.QueueClient = _FakeQueueClient  # type: ignore[attr-defined]
    fake_vercel.queue = fake_vq  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vercel", fake_vercel)
    monkeypatch.setitem(sys.modules, "vercel.queue", fake_vq)
    monkeypatch.setattr(queue_jobs, "_CONSUMER_HANDLERS", {})
    monkeypatch.setattr(
        queue_jobs,
        "execute_durable_job_sync",
        lambda jid, _rt: dispatched_jobs.append(jid) or {"status": "complete"},
    )

    import api.queue_worker as queue_worker

    client = TestClient(queue_worker.app)
    for idx, cg in enumerate(("default", "api-queue_worker", "api_Squeue__worker_Dpy"), 1):
        resp = client.post(
            "/api/queue_worker",
            content=f'{{"jobId":"job-{idx}","kind":"simulate"}}'.encode("utf-8"),
            headers={
                "content-type": "application/json",
                "ce-type": "com.vercel.queue.v2beta",
                "ce-vqsqueuename": "cvi-jobs",
                "ce-vqsconsumergroup": cg,
                "ce-vqsmessageid": f"m-{idx}",
                "ce-vqsregion": "iad1",
            },
        )
        assert resp.status_code == 204
    assert dispatched_jobs == ["job-1", "job-2", "job-3"]
    assert dispatched_regions == ["iad1", "iad1", "iad1"]
    assert ("cvi-jobs", "api_Squeue__worker_Dpy") in registered

    # Unexpected topic must be rejected cleanly with 403
    bad_topic = client.post(
        "/api/queue_worker",
        content=b'{"jobId":"bad"}',
        headers={
            "ce-type": "com.vercel.queue.v2beta",
            "ce-vqsqueuename": "wrong-topic",
            "ce-vqsconsumergroup": "default",
        },
    )
    assert bad_topic.status_code == 403
