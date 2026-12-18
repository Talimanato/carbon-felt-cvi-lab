"""Durable background CVI job orchestration over Vercel Queues + Neon Postgres + Vercel Blob."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from typing import Any
from uuid import uuid4

from .auth import AuthUser, user_max_concurrent_jobs
from .config import SimulationRequest
from .optimizer import OptimizationRequest, run_multi_objective_optimization
from .persistence import VercelBlobAdapter, get_platform_store, is_vercel_runtime
from .runtime import CapacityExceededError, SimulationCancelledError, SimulationRuntime
from .studies import UncertaintyRequest, run_mesh_study, run_uncertainty

logger = logging.getLogger("cvi_sim.queue")

CVI_QUEUE_TOPIC = "cvi-jobs"

_LAYOUT_LABELS = {
    "stack": "叠层",
    "channel": "通道式",
    "single": "单块",
    "annular": "同心环",
    "rack": "料架",
    "staggered": "错层料架",
    "tube": "竖直圆筒",
}


def _has_vercel_queue() -> bool:
    try:
        import vercel.queue  # type: ignore[import-not-found]  # noqa: F401
        return True
    except ImportError:
        return False


def queue_mode_enabled() -> bool:
    raw = os.getenv("CVI_QUEUE_ENABLED", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return _has_vercel_queue()
    if raw in ("0", "false", "no", "off"):
        return False
    return is_vercel_runtime() and get_platform_store().mode == "postgres" and _has_vercel_queue()


def summarize_job_title(kind: str, payload: dict[str, Any]) -> str:
    cfg = payload.get("config") if isinstance(payload, dict) else None
    if not isinstance(cfg, dict):
        return kind
    layout = _LAYOUT_LABELS.get(str(cfg.get("layout", "")), str(cfg.get("layout", "碳毡")))
    layers = cfg.get("layers", "")
    temp = cfg.get("temperature", "")
    hours = cfg.get("hours", "")
    base = f"{layout}{layers}层 · {temp}°C · {hours}h"
    if kind == "mesh-study":
        return f"网格收敛 · {base}"
    if kind == "uncertainty":
        return f"不确定度 · {base}"
    if kind == "optimize":
        return f"Pareto 优化 · {layout}{layers}层"
    return base


async def enqueue_durable_job(user: AuthUser, kind: str, payload: dict[str, Any]) -> str:
    store = get_platform_store()
    active = store.count_active_jobs(user.id)
    limit = user_max_concurrent_jobs()
    if user.role != "admin" and active >= limit:
        raise CapacityExceededError(f"您当前已有 {active} 个运行/排队中的后台任务（上限 {limit} 个），请等待完成或中止后再提交")

    job_id = uuid4().hex
    title = summarize_job_title(kind, payload)
    store.create_job(
        job_id,
        user_id=user.id,
        kind=kind,
        title=title,
        actor=user.email or user.name or user.id,
        payload=payload,
        state="queued",
    )

    try:
        from vercel.queue import send  # type: ignore[import-not-found]
        await send(
            CVI_QUEUE_TOPIC,
            {"jobId": job_id, "kind": kind, "userId": user.id},
            idempotency_key=job_id,
        )
    except Exception as exc:
        logger.exception("Failed to enqueue job id=%s to Vercel Queue", job_id)
        store.upsert_job(job_id, "failed", error=f"后台队列投递失败: {exc}", finished_at=time.time())
        raise
    return job_id


def _cancel_poll_interval_sec() -> float:
    try:
        return max(0.05, float(os.getenv("CVI_JOB_CANCEL_POLL_SEC", "2.0")))
    except ValueError:
        return 2.0


def _heartbeat_interval_sec() -> float:
    try:
        return max(0.2, float(os.getenv("CVI_JOB_HEARTBEAT_SEC", "15.0")))
    except ValueError:
        return 15.0


def execute_durable_job_sync(job_id: str, runtime: SimulationRuntime) -> dict[str, Any]:
    store = get_platform_store()
    record = store.get_job(job_id, include_payload=True, reconcile=False)
    if record is None:
        logger.warning("Queue worker skipped missing job id=%s", job_id)
        return {"status": "missing"}
    if record["state"] in ("complete", "cancelled", "failed"):
        return {"status": record["state"]}
    if record["state"] == "cancelling":
        store.upsert_job(job_id, "cancelled", finished_at=time.time())
        return {"status": "cancelled"}

    kind = str(record.get("kind") or "simulate")
    user_id = str(record.get("userId") or "anonymous")
    payload = record.get("payload") or {}
    if not store.claim_job_running(job_id, progress={"step": 0, "totalSteps": 1, "phase": "启动求解"}):
        if store.is_cancel_requested(job_id):
            store.upsert_job(job_id, "cancelled", finished_at=time.time())
            return {"status": "cancelled"}
        current = store.get_job(job_id, reconcile=False)
        return {"status": str(current["state"]) if current else "missing"}

    cancel_event = threading.Event()
    done_event = threading.Event()
    last_flush = [0.0]

    def _watch_cancel_and_heartbeat() -> None:
        poll_sec = _cancel_poll_interval_sec()
        hb_sec = _heartbeat_interval_sec()
        last_hb = time.monotonic()
        while not done_event.wait(poll_sec):
            try:
                if store.is_cancel_requested(job_id):
                    cancel_event.set()
                    return
                now_mono = time.monotonic()
                if now_mono - last_hb >= hb_sec:
                    last_hb = now_mono
                    if not store.update_job_progress(job_id):
                        if store.is_cancel_requested(job_id):
                            cancel_event.set()
                            return
            except Exception:
                pass

    watcher = threading.Thread(target=_watch_cancel_and_heartbeat, name=f"job-watch-{job_id[:8]}", daemon=True)
    watcher.start()

    def on_progress(progress: dict[str, Any]) -> None:
        if cancel_event.is_set():
            return
        now = time.monotonic()
        if now - last_flush[0] < 1.5:
            return
        last_flush[0] = now
        try:
            if store.is_cancel_requested(job_id):
                cancel_event.set()
                return
            if not store.update_job_progress(job_id, progress=progress):
                if store.is_cancel_requested(job_id):
                    cancel_event.set()
        except Exception:
            pass

    runtime.mark_active(1)
    try:
        if kind == "simulate":
            req = SimulationRequest.model_validate(payload)
            sim, _ = runtime.run_cached_simulation(req.config, req.arrangement, on_progress, cancel_event)
            bundle: dict[str, Any] = {
                "result": sim,
                "arrangement": [o.model_dump() for o in req.arrangement] if req.arrangement is not None else None,
            }
        elif kind == "mesh-study":
            req = SimulationRequest.model_validate(payload)
            res = run_mesh_study(req, runtime, cancel_event)
            bundle = {"result": res, "arrangement": None}
        elif kind == "uncertainty":
            ureq = UncertaintyRequest.model_validate(payload)
            res = run_uncertainty(ureq, cancel_event)
            bundle = {"result": res, "arrangement": None}
        elif kind == "optimize":
            oreq = OptimizationRequest.model_validate(payload)
            res = run_multi_objective_optimization(
                oreq,
                sim_runner=lambda cfg, arr, ce: runtime.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
                cancel_event=cancel_event,
            )
            bundle = {"result": res, "arrangement": None}
        else:
            raise ValueError(f"不支持的后台任务类型: {kind}")

        if cancel_event.is_set() or store.is_cancel_requested(job_id):
            raise SimulationCancelledError("作业已取消")

        blob = VercelBlobAdapter()
        blob_url = None
        blob_access = None
        inline_json = None
        if blob.enabled:
            safe_uid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in user_id)[:64]
            blob_url, blob_access = blob.put_json_gz(f"jobs/{safe_uid}/{job_id}/result.json.gz", bundle)
        else:
            inline_json = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False)

        completed = store.complete_job_if_active(
            job_id,
            result_blob_url=blob_url,
            result_blob_access=blob_access,
            result_json=inline_json,
            finished_at=time.time(),
        )
        if not completed:
            raise SimulationCancelledError("作业已取消")
        return {"status": "complete", "jobId": job_id}
    except SimulationCancelledError:
        runtime.record_outcome(cancelled=True)
        store.upsert_job(job_id, "cancelled", finished_at=time.time())
        return {"status": "cancelled", "jobId": job_id}
    except ValueError as exc:
        runtime.record_outcome(failed=True)
        store.upsert_job(job_id, "failed", error=str(exc), finished_at=time.time())
        return {"status": "failed", "jobId": job_id, "error": str(exc)}
    except Exception:
        if cancel_event.is_set() or store.is_cancel_requested(job_id):
            runtime.record_outcome(cancelled=True)
            store.upsert_job(job_id, "cancelled", finished_at=time.time())
            return {"status": "cancelled", "jobId": job_id}
        runtime.record_outcome(failed=True)
        logger.exception("Durable queue job failed id=%s", job_id)
        store.upsert_job(job_id, "failed", error="后台作业求解失败", finished_at=time.time())
        raise
    finally:
        done_event.set()
        watcher.join(timeout=1.0)
        runtime.mark_active(-1)


_CONSUMER_LOCK = threading.Lock()
_CONSUMER_HANDLERS: dict[str, Any] = {}


async def _handle_cvi_queue_payload(payload: dict[str, Any]) -> None:
    from ..app import get_runtime
    job_id = str(payload.get("jobId") or "").strip()
    if not job_id:
        return
    await asyncio.to_thread(execute_durable_job_sync, job_id, get_runtime())


def ensure_queue_consumer_registered(consumer_group: str) -> None:
    """Register a @subscribe handler for the exact incoming Vercel Queue v2beta consumer group.

    In `vercel.json`, `queue/v2beta` triggers do not specify a Python function path as the
    consumer group, whereas `@subscribe(topic="cvi-jobs")` without `consumer_group` defaults
    to the mangled module.qualname (`backend_Dcvi__sim_...`). Registering with `SanitizedName`
    avoids double-escaping underscores and matches the exact `ce-vqsconsumergroup` header.
    """
    cg = (consumer_group or "").strip()
    if not cg:
        return
    from vercel.queue import (  # type: ignore[import-not-found]
        SanitizedName,
        get_subscriptions,
        subscribe as _vq_subscribe,
    )

    safe_cg = SanitizedName(cg)
    cg_key = str(safe_cg)
    with _CONSUMER_LOCK:
        if cg_key in _CONSUMER_HANDLERS:
            return
        for existing in get_subscriptions():
            if existing.topic == CVI_QUEUE_TOPIC and str(existing.consumer_group) == cg_key:
                _CONSUMER_HANDLERS[cg_key] = existing.func
                return

        @_vq_subscribe(topic=CVI_QUEUE_TOPIC, consumer_group=safe_cg, retry_after=30)
        async def _bound_cvi_queue_handler(payload: dict[str, Any]) -> None:
            await _handle_cvi_queue_payload(payload)

        # Retain a strong reference because vercel-queue stores subscribers via weakref.
        _CONSUMER_HANDLERS[cg_key] = _bound_cvi_queue_handler


# Register Vercel Queue subscriber when vercel-queue is installed
try:
    from vercel.queue import subscribe as _vq_subscribe  # type: ignore[import-not-found]

    @_vq_subscribe(topic=CVI_QUEUE_TOPIC, retry_after=30)
    async def handle_cvi_queue_message(payload: dict[str, Any]) -> None:
        await _handle_cvi_queue_payload(payload)

    ensure_queue_consumer_registered("default")
except ImportError:
    handle_cvi_queue_message = None  # type: ignore[assignment]
