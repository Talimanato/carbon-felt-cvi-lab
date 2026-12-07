from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any, Optional
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .cvi_sim.benchmarks import BenchmarkRunRequest, CONTEXTUAL_PAPER_DATA, QUANTITATIVE_BENCHMARKS, run_quantitative_benchmarks
from .cvi_sim.calibration import LITERATURE_ENVELOPES, CalibrationRequest, MultiCalibrationRequest, fit_kinetic_scale, fit_multi_parameters
from .cvi_sim.config import SimulationRequest, SweepRequest
from .cvi_sim.digital_twin import PlcParseRequest, TwinReplayRequest, parse_plc_csv, replay_furnace_run
from .cvi_sim.field_store import get_artifact_store
from .cvi_sim.jobs import JobRegistry
from .cvi_sim.mechanics import analyze_thermo_mechanics
from .cvi_sim.mechanism import GasMechanism, MechanismRequest
from .cvi_sim.openfoam_engine import create_openfoam_case_archive, detect_openfoam_runtime
from .cvi_sim.optimizer import OptimizationRequest, run_multi_objective_optimization
from .cvi_sim.persistence import get_platform_store, is_vercel_runtime
from .cvi_sim.runtime import (
    RuntimeSettings,
    SimulationCancelledError,
    SimulationRuntime,
)
from .cvi_sim.security import AuthError, authorize_request, format_prometheus_metrics
from .cvi_sim.sweep import run_parameter_sweep
from .cvi_sim.studies import UncertaintyRequest, run_mesh_study, run_uncertainty
from .cvi_sim.twin_store import get_twin_store

logger = logging.getLogger("cvi_sim.api")

_SSE_PATHS = ("/api/simulate/stream", "/api/sweep/stream")
_settings = RuntimeSettings()
_runtime: Optional[SimulationRuntime] = None
_runtime_lock = threading.Lock()
_jobs = JobRegistry()


def get_runtime() -> SimulationRuntime:
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = SimulationRuntime(_settings)
        return _runtime


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    logger.setLevel(level)


@asynccontextmanager
async def lifespan(application: FastAPI):
    _configure_logging(_settings.log_level)
    rt = get_runtime()
    application.state.runtime = rt
    logger.info(
        "CVI runtime ready version=%s max_concurrent=%d cache_size=%d",
        application.version,
        rt.settings.max_concurrent_jobs,
        rt.settings.cache_size,
    )
    try:
        yield
    finally:
        rt.shutdown()
        logger.info("CVI runtime shut down cleanly")


class SelectiveGZipMiddleware:
    """Apply GZip compression to regular responses while bypassing SSE endpoints."""

    def __init__(self, app: Any, minimum_size: int = 1024) -> None:
        self.app = app
        self.gzip_app = GZipMiddleware(app, minimum_size=minimum_size)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("path") not in _SSE_PATHS:
            await self.gzip_app(scope, receive, send)
            return
        await self.app(scope, receive, send)


class RequestTracingSecurityMiddleware:
    """Assign X-Request-ID, add security headers, and log /api/* latencies without buffering SSE."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        req_headers = dict(scope.get("headers") or [])
        raw_id = req_headers.get(b"x-request-id")
        req_id = raw_id.decode("latin-1").strip()[:48] if raw_id else uuid.uuid4().hex[:12]
        if not req_id:
            req_id = uuid.uuid4().hex[:12]
        scope.setdefault("state", {})["request_id"] = req_id

        status_code = 500
        start = time.perf_counter()

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status", 200))
                headers = list(message.get("headers") or [])
                existing = {k.lower() for k, _ in headers}
                extra: list[tuple[bytes, bytes]] = [
                    (b"x-request-id", req_id.encode("latin-1")),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"strict-origin-when-cross-origin"),
                    (b"x-frame-options", b"SAMEORIGIN"),
                ]
                for k, v in extra:
                    if k not in existing:
                        headers.append((k, v))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            path = str(scope.get("path") or "")
            if path.startswith("/api/"):
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                logger.info(
                    "method=%s path=%s status=%d duration_ms=%.1f request_id=%s",
                    scope.get("method", "GET"),
                    path,
                    status_code,
                    elapsed_ms,
                    req_id,
                )


app = FastAPI(
    title="Carbon Felt CVI Multiphysics Simulator API",
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)
app.add_middleware(RequestTracingSecurityMiddleware)
app.add_middleware(SelectiveGZipMiddleware, minimum_size=1024)


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12])


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    req_id = _request_id(request)
    code = f"HTTP_{exc.status_code}"
    if exc.status_code == 429:
        code = "CAPACITY_EXCEEDED"
    elif exc.status_code == 400:
        code = "BAD_REQUEST"
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": str(exc.detail), "code": code, "requestId": req_id},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    req_id = _request_id(request)
    errors = exc.errors()
    first_msg = str(errors[0].get("msg", "请求参数校验失败")) if errors else "请求参数校验失败"
    return JSONResponse(
        status_code=422,
        content={"detail": first_msg, "code": "VALIDATION_ERROR", "requestId": req_id},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = _request_id(request)
    logger.exception("Unhandled error request_id=%s: %s", req_id, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": f"服务器内部异常: {exc}", "code": "INTERNAL_ERROR", "requestId": req_id},
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return get_runtime().health_payload()


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    return get_runtime().metrics_payload()


async def _execute_study(request: Request, run) -> dict[str, Any]:
    rt = get_runtime()
    if not rt.try_acquire_slot():
        raise HTTPException(status_code=429, detail="后端研究队列已满，请稍后重试")
    cancelled = threading.Event()

    def worker() -> dict[str, Any]:
        rt.mark_active(1)
        try:
            return run(rt, cancelled)
        finally:
            rt.mark_active(-1)
            rt.release_slot()

    job = asyncio.get_running_loop().run_in_executor(rt.executor, worker)
    try:
        while not job.done():
            if await request.is_disconnected():
                cancelled.set()
            await asyncio.wait({job}, timeout=0.25)
        return job.result()
    except SimulationCancelledError as exc:
        raise HTTPException(status_code=499, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        cancelled.set()


@app.post("/api/mesh-study", summary="Compare fast, standard and fine meshes")
async def mesh_study_endpoint(request: Request, req: SimulationRequest) -> dict[str, Any]:
    return await _execute_study(request, lambda runtime, cancel: run_mesh_study(req, runtime, cancel))


@app.post("/api/uncertainty", summary="Propagate input ranges using Latin hypercube sampling")
async def uncertainty_endpoint(request: Request, req: UncertaintyRequest) -> dict[str, Any]:
    return await _execute_study(request, lambda _, cancel: run_uncertainty(req, cancel))


def _queued_job(job_id: str | None) -> JSONResponse:
    if job_id is None:
        raise HTTPException(status_code=429, detail="后台作业队列已满")
    return JSONResponse({"id": job_id}, status_code=202, headers={"Cache-Control": "no-store"})


@app.post("/api/jobs", status_code=202, summary="Queue a background simulation on a single server")
def submit_job(req: SimulationRequest) -> JSONResponse:
    return _queued_job(_jobs.submit(get_runtime(), req))


@app.post("/api/jobs/mesh-study", status_code=202, summary="Queue a background grid study")
def submit_mesh_study(req: SimulationRequest) -> JSONResponse:
    runtime = get_runtime()
    return _queued_job(_jobs.submit_study(runtime, lambda cancel: run_mesh_study(req, runtime, cancel)))


@app.post("/api/jobs/uncertainty", status_code=202, summary="Queue a background uncertainty study")
def submit_uncertainty(req: UncertaintyRequest) -> JSONResponse:
    return _queued_job(_jobs.submit_study(get_runtime(), lambda cancel: run_uncertainty(req, cancel)))


@app.post("/api/mechanism/check", summary="Check an inline Cantera YAML gas mechanism")
def check_mechanism(req: MechanismRequest) -> dict[str, Any]:
    try:
        mechanism = GasMechanism(req.yaml, req.gas, req.carrier)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"species": mechanism.gas.species_names, "reactionCount": mechanism.gas.n_reactions}


@app.get("/api/jobs/{job_id}", summary="Get progress or retrieve a finished job")
def get_job(job_id: str, result: bool = False) -> JSONResponse:
    snapshot = _jobs.snapshot(job_id, include_result=result)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="作业已过期或不存在")
    return JSONResponse(snapshot, headers={"Cache-Control": "no-store"})


@app.delete("/api/jobs/{job_id}", status_code=202, summary="Request cancellation of a background simulation")
def cancel_job(job_id: str) -> JSONResponse:
    snapshot = _jobs.snapshot(job_id, cancel=True)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="作业已过期或不存在")
    return JSONResponse(snapshot, status_code=202, headers={"Cache-Control": "no-store"})


@app.post("/api/simulate")
async def simulate_endpoint(req: SimulationRequest) -> JSONResponse:
    rt = get_runtime()
    _, cached = rt.check_cache(req.config, req.arrangement)
    if cached is not None:
        return JSONResponse(content=cached, headers={"X-Cache": "HIT"})

    if not rt.try_acquire_slot():
        raise HTTPException(status_code=429, detail="后端仿真队列已满，请稍后重试或减少并发请求")

    loop = asyncio.get_running_loop()

    def _run() -> dict[str, Any]:
        rt.mark_active(1)
        try:
            sim, _ = rt.run_cached_simulation(req.config, req.arrangement, skip_lookup=True)
            return sim
        except ValueError:
            rt.record_outcome(failed=True)
            raise
        except Exception:
            rt.record_outcome(failed=True)
            raise
        finally:
            rt.mark_active(-1)
            rt.release_slot()

    try:
        result = await loop.run_in_executor(rt.executor, _run)
        return JSONResponse(content=result, headers={"X-Cache": "MISS"})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"仿真计算异常: {exc}") from exc


@app.post("/api/simulate/stream")
async def simulate_stream_endpoint(request: Request, req: SimulationRequest) -> StreamingResponse:
    rt = get_runtime()
    _, cached = rt.check_cache(req.config, req.arrangement)
    if cached is not None:
        frames = cached.get("frames") or []
        last_frame = frames[-1] if frames else {}
        diag = cached.get("diagnostics") or {}
        total_steps = req.config.macroSteps if req.config.hours > 0.0 else 1
        prog_payload = {
            "step": total_steps,
            "totalSteps": total_steps,
            "timeHours": round(float(last_frame.get("time", req.config.hours)), 2),
            "meanDensity": round(float(last_frame.get("mean", req.config.initialDensity)), 4),
            "uniformity": round(float(last_frame.get("uniformity", 100.0)), 2),
            "crustingRatio": float(diag.get("crustingRatio", 1.0)),
            "pressureDropPa": round(float(diag.get("pressureDropPa", 0.0)), 2),
            "feltMeanTempC": round(float(diag.get("feltMeanTempC", req.config.temperature)), 1),
        }

        async def cached_events():
            yield f"event: progress\ndata: {json.dumps(prog_payload, ensure_ascii=False)}\n\n"
            yield f"event: result\ndata: {json.dumps(cached, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            cached_events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Cache": "HIT",
            },
        )

    if not rt.try_acquire_slot():
        raise HTTPException(status_code=429, detail="后端仿真队列已满，请稍后重试或减少并发请求")

    q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
    cancel_event = threading.Event()

    def worker() -> None:
        rt.mark_active(1)
        try:
            def on_progress(info: dict[str, Any]) -> None:
                q.put(("progress", info))

            result, _ = rt.run_cached_simulation(
                req.config,
                req.arrangement,
                progress_cb=on_progress,
                cancel_event=cancel_event,
                skip_lookup=True,
            )
            q.put(("result", result))
        except SimulationCancelledError as exc:
            rt.record_outcome(cancelled=True)
            q.put(("cancelled", {"message": str(exc)}))
        except Exception as exc:
            rt.record_outcome(failed=True)
            q.put(("error", {"message": str(exc)}))
        finally:
            rt.mark_active(-1)
            rt.release_slot()
            q.put(("done", {}))

    rt.executor.submit(worker)

    async def event_generator():
        last_keepalive = time.monotonic()
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    kind, payload = q.get_nowait()
                except queue.Empty:
                    now = time.monotonic()
                    if now - last_keepalive >= 5.0:
                        last_keepalive = now
                        yield ": keepalive\n\n"
                    await asyncio.sleep(0.03)
                    continue
                if kind == "done":
                    break
                yield f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                if kind in ("result", "error", "cancelled"):
                    break
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Cache": "MISS",
        },
    )


@app.get("/api/validation/benchmarks")
def literature_benchmarks() -> dict[str, Any]:
    return {
        "status": "ok",
        "benchmarks": LITERATURE_ENVELOPES,
        "quantitativeCases": QUANTITATIVE_BENCHMARKS,
        "contextualPapers": CONTEXTUAL_PAPER_DATA,
        "note": "这些是文献包络/趋势基准和端点代理案例，不是完整原始数据复现；严格复现必须提供论文几何、工况和增重曲线并进行标定。",
    }


@app.post("/api/validation/run")
async def validation_run_endpoint(req: BenchmarkRunRequest) -> dict[str, Any]:
    rt = get_runtime()
    if not rt.try_acquire_slot():
        raise HTTPException(status_code=429, detail="后端验证队列已满，请稍后重试")
    loop = asyncio.get_running_loop()

    def _run() -> dict[str, Any]:
        rt.mark_active(1)
        try:
            return run_quantitative_benchmarks(req)
        finally:
            rt.mark_active(-1)
            rt.release_slot()

    try:
        return await loop.run_in_executor(rt.executor, _run)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"文献交叉验证异常: {exc}") from exc


@app.post("/api/calibrate")
async def calibrate_endpoint(req: CalibrationRequest) -> dict[str, Any]:
    rt = get_runtime()
    if not rt.try_acquire_slot():
        raise HTTPException(status_code=429, detail="后端标定队列已满，请稍后重试")

    loop = asyncio.get_running_loop()

    def _run() -> dict[str, Any]:
        rt.mark_active(1)
        try:
            return fit_kinetic_scale(
                req,
                sim_runner=lambda cfg, arr, ce: rt.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
            )
        finally:
            rt.mark_active(-1)
            rt.release_slot()

    try:
        return await loop.run_in_executor(rt.executor, _run)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"实验数据标定异常: {exc}") from exc


@app.post("/api/sweep")
async def sweep_endpoint(req: SweepRequest) -> dict[str, Any]:
    rt = get_runtime()
    if not rt.try_acquire_slot():
        raise HTTPException(status_code=429, detail="后端仿真队列已满，请稍后重试")

    loop = asyncio.get_running_loop()

    def _run() -> dict[str, Any]:
        rt.mark_active(1)
        try:
            res = run_parameter_sweep(
                req,
                sim_runner=lambda cfg, arr, ce: rt.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
            )
            rt.record_outcome(sweep=True)
            return res
        except ValueError:
            rt.record_outcome(failed=True)
            raise
        except Exception:
            rt.record_outcome(failed=True)
            raise
        finally:
            rt.mark_active(-1)
            rt.release_slot()

    try:
        return await loop.run_in_executor(rt.executor, _run)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"参数扫描计算异常: {exc}") from exc


@app.post("/api/sweep/stream")
async def sweep_stream_endpoint(request: Request, req: SweepRequest) -> StreamingResponse:
    rt = get_runtime()
    if not rt.try_acquire_slot():
        raise HTTPException(status_code=429, detail="后端仿真队列已满，请稍后重试")

    q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
    cancel_event = threading.Event()

    def worker() -> None:
        rt.mark_active(1)
        try:
            def on_progress(info: dict[str, Any]) -> None:
                q.put(("progress", info))

            result = run_parameter_sweep(
                req,
                progress_cb=on_progress,
                cancel_event=cancel_event,
                sim_runner=lambda cfg, arr, ce: rt.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
            )
            rt.record_outcome(sweep=True)
            q.put(("result", result))
        except SimulationCancelledError as exc:
            rt.record_outcome(cancelled=True)
            q.put(("cancelled", {"message": str(exc)}))
        except Exception as exc:
            rt.record_outcome(failed=True)
            q.put(("error", {"message": str(exc)}))
        finally:
            rt.mark_active(-1)
            rt.release_slot()
            q.put(("done", {}))

    rt.executor.submit(worker)

    async def event_generator():
        last_keepalive = time.monotonic()
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    kind, payload = q.get_nowait()
                except queue.Empty:
                    now = time.monotonic()
                    if now - last_keepalive >= 5.0:
                        last_keepalive = now
                        yield ": keepalive\n\n"
                    await asyncio.sleep(0.03)
                    continue
                if kind == "done":
                    break
                yield f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                if kind in ("result", "error", "cancelled"):
                    break
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/openfoam/status", summary="Inspect OpenFOAM + Cantera production solver availability")
def openfoam_status() -> dict[str, Any]:
    return detect_openfoam_runtime()


@app.post("/api/openfoam/export-case", summary="Export a runnable OpenFOAM v2406 + Cantera case tarball")
def export_openfoam_case_endpoint(req: SimulationRequest) -> Response:
    payload = create_openfoam_case_archive(req.config, req.arrangement)
    filename = f"cvi-openfoam-{req.config.layout}-{int(req.config.temperature)}C.tar.gz"
    return Response(
        content=payload,
        media_type="application/gzip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/artifacts/{artifact_id}/meta", summary="Get lossless field artifact metadata")
def artifact_meta(artifact_id: str) -> dict[str, Any]:
    try:
        return get_artifact_store().get_meta(artifact_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/artifacts/{artifact_id}/slice", summary="Extract a full-resolution 2D slice from an artifact")
def artifact_slice(artifact_id: str, field: str = "density", axis: str = "xy", offset: float = 0.0, stage: int = -1) -> dict[str, Any]:
    try:
        return get_artifact_store().extract_slice(artifact_id, field, axis, offset, stage)  # type: ignore[arg-type]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/artifacts/{artifact_id}/line", summary="Sample a full-resolution 3D field along a line segment")
def artifact_line(
    artifact_id: str,
    field: str = "density",
    x0: float = 0.0, y0: float = -200.0, z0: float = 0.0,
    x1: float = 0.0, y1: float = 200.0, z1: float = 0.0,
    samples: int = 64,
    stage: int = -1,
) -> dict[str, Any]:
    try:
        return get_artifact_store().extract_line(artifact_id, field, (x0, y0, z0), (x1, y1, z1), samples, stage)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/artifacts/{artifact_id}/vtu", summary="Download full-resolution ParaView VTK XML file")
def artifact_vtu(artifact_id: str, stage: int = -1) -> Response:
    try:
        data = get_artifact_store().build_vtu_bytes(artifact_id, stage)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=data,
        media_type="application/xml",
        headers={"Content-Disposition": f'attachment; filename="cvi-field-{artifact_id}.vti"'},
    )


@app.post("/api/mechanics/analyze", summary="Run one-way thermo-mechanical cooling stress & warpage analysis")
async def mechanics_analyze_endpoint(request: Request, req: SimulationRequest) -> dict[str, Any]:
    def _run(runtime: SimulationRuntime, cancel: threading.Event) -> dict[str, Any]:
        cfg = req.config.model_copy(update={"computeMechanics": True})
        sim, _ = runtime.run_cached_simulation(cfg, req.arrangement, cancel_event=cancel)
        if sim.get("mechanics"):
            return sim["mechanics"]
        # Fallback if cached without mechanics
        import numpy as np
        last = sim["frames"][-1]
        n_layers = max(1, len(last.get("layerStats") or []))
        dens = np.zeros((n_layers, 12), dtype=np.float64)
        temp = np.full_like(dens, cfg.temperature)
        owner = np.repeat(np.arange(n_layers, dtype=np.int32)[:, None], 12, axis=1)
        for i, ls in enumerate(last.get("layerStats") or []):
            dens[i] = np.linspace(ls.get("min", last["mean"]), ls.get("max", last["mean"]), 12)
        return analyze_thermo_mechanics(cfg, dens, temp, owner)

    return await _execute_study(request, _run)


@app.post("/api/optimize", summary="Run surrogate-assisted multi-objective Pareto optimization")
async def optimize_endpoint(request: Request, req: OptimizationRequest) -> dict[str, Any]:
    return await _execute_study(
        request,
        lambda runtime, cancel: run_multi_objective_optimization(
            req,
            sim_runner=lambda cfg, arr, ce: runtime.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
            cancel_event=cancel,
        ),
    )


@app.post("/api/jobs/optimize", status_code=202, summary="Queue background multi-objective Pareto optimization")
def submit_optimize_job(req: OptimizationRequest) -> JSONResponse:
    runtime = get_runtime()
    return _queued_job(
        _jobs.submit_study(
            runtime,
            lambda cancel: run_multi_objective_optimization(
                req,
                sim_runner=lambda cfg, arr, ce: runtime.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
                cancel_event=cancel,
            ),
        )
    )


@app.post("/api/twin/parse-plc", summary="Parse industrial furnace PLC CSV into process segments")
def twin_parse_plc(req: PlcParseRequest) -> dict[str, Any]:
    try:
        return parse_plc_csv(req.csvText, max_segments=req.maxSegments)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/twin/replay", summary="Replay factory PLC run against QC measurements and archive")
async def twin_replay_endpoint(request: Request, req: TwinReplayRequest) -> dict[str, Any]:
    return await _execute_study(
        request,
        lambda runtime, cancel: replay_furnace_run(
            req,
            sim_runner=lambda cfg, arr, ce: runtime.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
            cancel_event=cancel,
        ),
    )


@app.get("/api/twin/runs", summary="List archived factory digital twin furnace runs")
def twin_list_runs(limit: int = 50) -> dict[str, Any]:
    return {"runs": get_twin_store().list_runs(limit=limit)}


@app.delete("/api/twin/runs/{run_id}", summary="Delete an archived digital twin furnace run")
def twin_delete_run(run_id: str) -> dict[str, Any]:
    deleted = get_twin_store().delete_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="炉次记录不存在")
    return {"deleted": True, "id": run_id}


@app.post("/api/calibrate/multi", summary="Multi-parameter regularized calibration with 95% confidence intervals")
async def calibrate_multi_endpoint(request: Request, req: MultiCalibrationRequest) -> dict[str, Any]:
    return await _execute_study(
        request,
        lambda runtime, cancel: fit_multi_parameters(
            req,
            sim_runner=lambda cfg, arr, ce: runtime.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
            cancel_event=cancel,
        ),
    )


@app.get("/api/jobs", summary="List persisted background simulation jobs")
def list_persisted_jobs(request: Request, limit: int = 50) -> dict[str, Any]:
    try:
        authorize_request(request.headers, min_role="viewer")
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {"jobs": get_platform_store().list_jobs(limit=limit)}


@app.get("/api/metrics/prometheus", summary="Prometheus exposition metrics for runtime observability")
def prometheus_metrics() -> Response:
    body = format_prometheus_metrics(get_runtime().metrics_payload())
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/api/audit/logs", summary="List RBAC audit log entries (admin role when auth enabled)")
def audit_logs(request: Request, limit: int = 100) -> dict[str, Any]:
    try:
        actor = authorize_request(request.headers, min_role="admin")
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    store = get_platform_store()
    store.record_audit(
        request_id=_request_id(request),
        actor=actor.name,
        role=actor.role,
        method="GET",
        path="/api/audit/logs",
        status_code=200,
    )
    return {"logs": store.list_audit_logs(limit=limit)}


_DIST_DIR = Path(__file__).resolve().parent.parent / "dist"
if _DIST_DIR.is_dir() and not is_vercel_runtime():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
