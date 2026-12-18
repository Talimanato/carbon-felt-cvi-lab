"""Vercel Queue v2beta push-callback consumer function for durable background CVI simulations."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("CVI_ARTIFACT_DIR", "/tmp/cvi_artifacts")
os.environ.setdefault("CVI_TWIN_DB", "/tmp/cvi_twin.db")
os.environ.setdefault("CVI_PLATFORM_DB", "/tmp/cvi_platform.db")

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response

# Import registers the @subscribe(topic="cvi-jobs") handler
from backend.cvi_sim.queue_jobs import (
    CVI_QUEUE_TOPIC,
    ensure_queue_consumer_registered,
)

logger = logging.getLogger("cvi_sim.queue_worker")
app = FastAPI(title="CVI Lab Queue Worker")


async def _handle_callback(request: Request) -> Response:
    ce_type = request.headers.get("ce-type", "")
    if ce_type != "com.vercel.queue.v2beta":
        raise HTTPException(status_code=403, detail="Forbidden: invalid queue CloudEvent")
    ce_topic = request.headers.get("ce-vqsqueuename", "").strip()
    if ce_topic and ce_topic != CVI_QUEUE_TOPIC:
        raise HTTPException(status_code=403, detail=f"Forbidden: unexpected queue topic {ce_topic!r}")
    ce_consumer = request.headers.get("ce-vqsconsumergroup", "").strip()
    ce_msg_id = request.headers.get("ce-vqsmessageid", "").strip()
    ce_delivery = request.headers.get("ce-vqsdeliverycount", "").strip()
    ce_region = request.headers.get("ce-vqsregion", "").strip()
    try:
        from vercel.queue import QueueClient  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="vercel-queue SDK not installed") from exc
    if ce_consumer:
        try:
            ensure_queue_consumer_registered(ce_consumer)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid queue consumer group: {exc}") from exc
    logger.info(
        "Queue worker delivery topic=%s consumer_group=%s region=%s msg_id=%s delivery=%s",
        ce_topic,
        ce_consumer,
        ce_region,
        ce_msg_id,
        ce_delivery,
    )
    raw_body = await request.body()
    try:
        client = QueueClient(region=ce_region or None)
        await client.accept_and_handle(raw_body, dict(request.headers), lease_duration=290)
    except Exception:
        logger.exception(
            "Queue worker failed topic=%s consumer_group=%s msg_id=%s",
            ce_topic,
            ce_consumer,
            ce_msg_id,
        )
        raise
    return Response(status_code=204)


@app.post("/")
async def queue_root(request: Request) -> Response:
    return await _handle_callback(request)


@app.post("/{full_path:path}")
async def queue_subpath(request: Request, full_path: str) -> Response:  # noqa: ARG001
    return await _handle_callback(request)


__all__ = ["app"]
