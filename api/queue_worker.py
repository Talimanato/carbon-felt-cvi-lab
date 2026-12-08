"""Vercel Queue v2beta push-callback consumer function for durable background CVI simulations."""

from __future__ import annotations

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
import backend.cvi_sim.queue_jobs  # noqa: F401

app = FastAPI(title="CVI Lab Queue Worker")


async def _handle_callback(request: Request) -> Response:
    ce_type = request.headers.get("ce-type", "")
    if ce_type != "com.vercel.queue.v2beta":
        raise HTTPException(status_code=403, detail="Forbidden: invalid queue CloudEvent")
    try:
        from vercel.queue import accept_and_handle  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="vercel-queue SDK not installed") from exc
    raw_body = await request.body()
    await accept_and_handle(raw_body, dict(request.headers))
    return Response(status_code=204)


@app.post("/")
async def queue_root(request: Request) -> Response:
    return await _handle_callback(request)


@app.post("/{full_path:path}")
async def queue_subpath(request: Request, full_path: str) -> Response:  # noqa: ARG001
    return await _handle_callback(request)


__all__ = ["app"]
