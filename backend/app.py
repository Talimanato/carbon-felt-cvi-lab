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
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import os
import urllib.parse

from .cvi_sim.auth import (
    OAUTH_STATE_COOKIE_NAME,
    OAUTH_STATE_TTL_SEC,
    SESSION_COOKIE_NAME,
    SESSION_TTL_SEC,
    AuthUser,
    auth_required_for_compute,
    build_google_authorize_url,
    check_rate_limit,
    create_session_cookie_value,
    exchange_google_code,
    extract_oauth_state_lang,
    google_oauth_configured,
    require_admin_user,
    require_compute_user,
    resolve_request_user,
    user_max_concurrent_jobs,
)
from .cvi_sim.benchmarks import BenchmarkRunRequest, CONTEXTUAL_PAPER_DATA, QUANTITATIVE_BENCHMARKS, run_quantitative_benchmarks
from .cvi_sim.blind_validation import BlindValidationRequest, list_blind_datasets, run_blind_validation
from .cvi_sim.li2008 import SOURCE as LI2008_SOURCE
from .cvi_sim.calibration import LITERATURE_ENVELOPES, CalibrationRequest, MultiCalibrationRequest, fit_kinetic_scale, fit_multi_parameters
from .cvi_sim.config import SimulationRequest, SweepRequest
from .cvi_sim.digital_twin import PlcParseRequest, TwinReplayRequest, parse_plc_csv, replay_furnace_run
from .cvi_sim.field_store import get_artifact_store
from .cvi_sim.i18n_backend import (
    Locale,
    localize_error_message,
    localize_response_payload,
    normalize_locale,
    resolve_request_locale,
    resolve_scope_locale,
)
from .cvi_sim.jobs import JobRegistry
from .cvi_sim.mechanics import analyze_thermo_mechanics
from .cvi_sim.mechanism import GasMechanism, MechanismRequest
from .cvi_sim.openfoam_engine import create_openfoam_case_archive, detect_openfoam_runtime
from .cvi_sim.optimizer import OptimizationRequest, run_multi_objective_optimization
from .cvi_sim.persistence import VercelBlobAdapter, get_platform_store, is_vercel_runtime
from .cvi_sim.queue_jobs import enqueue_durable_job, queue_mode_enabled, summarize_job_title
from .cvi_sim.runtime import (
    CapacityExceededError,
    RuntimeSettings,
    SimulationCancelledError,
    SimulationRuntime,
)
from .cvi_sim.security import AuthError, format_prometheus_metrics
from .cvi_sim.sweep import run_parameter_sweep
from .cvi_sim.studies import UncertaintyRequest, run_mesh_study, run_time_study, run_uncertainty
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
        state_dict = scope.setdefault("state", {})
        state_dict["request_id"] = req_id
        initial_locale = resolve_scope_locale(scope)
        state_dict["locale"] = initial_locale
        req_path = str(scope.get("path") or "")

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
                if req_path.startswith("/api/"):
                    active_locale = str(state_dict.get("locale") or initial_locale)
                    if b"content-language" not in existing:
                        headers.append((b"content-language", active_locale.encode("latin-1")))
                    vary_idx = next((i for i, (k, _) in enumerate(headers) if k.lower() == b"vary"), None)
                    if vary_idx is None:
                        headers.append((b"vary", b"Accept-Language"))
                    else:
                        cur_vary = headers[vary_idx][1].decode("latin-1", errors="ignore")
                        parts = [p.strip() for p in cur_vary.split(",") if p.strip()]
                        if not any(p.lower() == "accept-language" for p in parts):
                            parts.append("Accept-Language")
                            headers[vary_idx] = (b"vary", ", ".join(parts).encode("latin-1"))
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
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Cache", "Content-Language"],
)
app.add_middleware(RequestTracingSecurityMiddleware)
app.add_middleware(SelectiveGZipMiddleware, minimum_size=1024)


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12])


def _request_locale(request: Request, explicit_locale: Optional[str] = None) -> Locale:
    if explicit_locale is not None:
        request.state.explicit_locale = explicit_locale
    else:
        explicit_locale = getattr(request.state, "explicit_locale", None)
    locale = resolve_request_locale(request, explicit_locale)
    request.state.locale = locale
    return locale


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    req_id = _request_id(request)
    locale = _request_locale(request)
    code = f"HTTP_{exc.status_code}"
    if exc.status_code == 429:
        code = "CAPACITY_EXCEEDED"
    elif exc.status_code == 400:
        code = "BAD_REQUEST"
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": localize_error_message(str(exc.detail), locale), "code": code, "requestId": req_id},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    req_id = _request_id(request)
    locale = _request_locale(request)
    errors = exc.errors()
    first_msg = str(errors[0].get("msg", "请求参数校验失败")) if errors else "请求参数校验失败"
    return JSONResponse(
        status_code=422,
        content={"detail": localize_error_message(first_msg, locale), "code": "VALIDATION_ERROR", "requestId": req_id},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = _request_id(request)
    locale = _request_locale(request)
    logger.exception("Unhandled error request_id=%s: %s", req_id, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": localize_error_message(f"服务器内部异常: {exc}", locale), "code": "INTERNAL_ERROR", "requestId": req_id},
    )


def _public_origin(request: Request) -> str:
    explicit = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}"


def _is_https_request(request: Request) -> bool:
    return _public_origin(request).startswith("https://")


def _client_rate_key(request: Request, user: AuthUser) -> str:
    if user.id != "anonymous":
        return f"u:{user.id}"
    fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    host = fwd or (request.client.host if request.client else "unknown")
    return f"ip:{host}"


def _require_compute_access(request: Request) -> AuthUser:
    try:
        user = require_compute_user(request.headers, request.cookies)
        check_rate_limit(_client_rate_key(request, user))
        return user
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _require_admin_access(request: Request) -> AuthUser:
    try:
        return require_admin_user(request.headers, request.cookies)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/auth/me", summary="Inspect current Google OAuth / session authentication state")
def auth_me(request: Request) -> dict[str, Any]:
    user = resolve_request_user(request.headers, request.cookies)
    return {
        "authRequired": auth_required_for_compute(),
        "googleConfigured": google_oauth_configured(),
        "authenticated": user is not None,
        "user": user.to_public_dict() if user is not None else None,
    }


@app.get("/api/auth/google/login", summary="Initiate direct Google OAuth 2.0 PKCE sign-in")
def auth_google_login(request: Request, next: str = "/", lang: Optional[str] = None) -> RedirectResponse:
    redirect_uri = f"{_public_origin(request)}/api/auth/google/callback"
    locale = _request_locale(request, lang)
    try:
        authorize_url, state_cookie = build_google_authorize_url(redirect_uri, next_path=next, lang=locale)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    resp = RedirectResponse(url=authorize_url, status_code=302)
    resp.set_cookie(
        key=OAUTH_STATE_COOKIE_NAME,
        value=state_cookie,
        max_age=OAUTH_STATE_TTL_SEC,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )
    return resp


@app.get("/api/auth/google/callback", summary="Complete Google OAuth 2.0 callback and issue signed session cookie")
def auth_google_callback(
    request: Request,
    code: str = "",
    state: str = "",
    error: str = "",
) -> RedirectResponse:
    state_cookie = request.cookies.get(OAUTH_STATE_COOKIE_NAME, "")
    state_lang = normalize_locale(extract_oauth_state_lang(state_cookie))
    locale = _request_locale(request, state_lang)
    if error:
        msg = urllib.parse.quote(localize_error_message("Google 登录已取消或被拒绝", locale))
        return RedirectResponse(url=f"/?auth_error={msg}", status_code=302)
    redirect_uri = f"{_public_origin(request)}/api/auth/google/callback"
    try:
        user, next_path = exchange_google_code(code, state, state_cookie, redirect_uri)
    except AuthError as exc:
        msg = urllib.parse.quote(localize_error_message(exc.detail, locale))
        resp = RedirectResponse(url=f"/?auth_error={msg}", status_code=302)
        resp.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
        return resp

    try:
        get_platform_store().upsert_user(user.id, user.email, user.name, user.picture, user.role)
    except Exception:
        logger.exception("Failed to persist user profile uid=%s", user.id)

    resp = RedirectResponse(url=next_path, status_code=302)
    resp.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=create_session_cookie_value(user),
        max_age=SESSION_TTL_SEC,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )
    return resp


@app.post("/api/auth/logout", summary="Clear current session cookie")
def auth_logout() -> JSONResponse:
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return resp


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    locale = _request_locale(request)
    payload = get_runtime().health_payload()
    store = get_platform_store()
    payload.update(
        {
            "authRequired": auth_required_for_compute(),
            "googleConfigured": google_oauth_configured(),
            "storageMode": store.mode,
            "blobEnabled": VercelBlobAdapter().enabled,
            "queueMode": "vercel-queue" if queue_mode_enabled() else "local",
        }
    )
    return localize_response_payload(payload, locale)


@app.get("/api/metrics")
def metrics(request: Request) -> dict[str, Any]:
    _require_admin_access(request)
    return get_runtime().metrics_payload()


async def _execute_study(request: Request, run) -> dict[str, Any]:
    _require_compute_access(request)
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
    locale = _request_locale(request, req.locale)
    res = await _execute_study(request, lambda runtime, cancel: run_mesh_study(req, runtime, cancel))
    return localize_response_payload(res, locale)


@app.post("/api/time-study", summary="Compare 4, 8 and 16 macro steps at fixed mesh")
async def time_study_endpoint(request: Request, req: SimulationRequest) -> dict[str, Any]:
    locale = _request_locale(request, req.locale)
    res = await _execute_study(request, lambda runtime, cancel: run_time_study(req, runtime, cancel))
    return localize_response_payload(res, locale)


@app.post("/api/uncertainty", summary="Propagate input ranges using Latin hypercube sampling")
async def uncertainty_endpoint(request: Request, req: UncertaintyRequest) -> dict[str, Any]:
    return await _execute_study(request, lambda _, cancel: run_uncertainty(req, cancel))


def _queued_job(job_id: str | None, mode: str = "local") -> JSONResponse:
    if job_id is None:
        raise HTTPException(status_code=429, detail="后台作业队列已满")
    return JSONResponse({"id": job_id, "mode": mode}, status_code=202, headers={"Cache-Control": "no-store"})


async def _submit_durable_or_local(
    request: Request,
    kind: str,
    payload: dict[str, Any],
    local_submit,
) -> JSONResponse:
    user = _require_compute_access(request)
    if queue_mode_enabled():
        try:
            job_id = await enqueue_durable_job(user, kind, payload)
        except CapacityExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return _queued_job(job_id, mode="vercel-queue")

    if user.id != "anonymous" and user.role != "admin":
        active = get_platform_store().count_active_jobs(user.id)
        if active >= user_max_concurrent_jobs():
            raise HTTPException(status_code=429, detail="您当前已有正在运行的后台任务，请等待完成或中止后再提交")
    title = summarize_job_title(kind, payload)
    job_id = local_submit(user, title)
    return _queued_job(job_id, mode="local")


@app.post("/api/jobs", status_code=202, summary="Queue a background simulation")
async def submit_job(request: Request, req: SimulationRequest) -> JSONResponse:
    return await _submit_durable_or_local(
        request,
        "simulate",
        req.model_dump(),
        lambda user, title: _jobs.submit(
            get_runtime(),
            req,
            user_id=user.id,
            actor=user.email or user.name or user.id,
            title=title,
        ),
    )


@app.post("/api/jobs/mesh-study", status_code=202, summary="Queue a background grid study")
async def submit_mesh_study(request: Request, req: SimulationRequest) -> JSONResponse:
    runtime = get_runtime()
    return await _submit_durable_or_local(
        request,
        "mesh-study",
        req.model_dump(),
        lambda user, title: _jobs.submit_study(
            runtime,
            lambda cancel: run_mesh_study(req, runtime, cancel),
            user_id=user.id,
            actor=user.email or user.name or user.id,
            kind="mesh-study",
            title=title,
        ),
    )


@app.post("/api/jobs/uncertainty", status_code=202, summary="Queue a background uncertainty study")
async def submit_uncertainty(request: Request, req: UncertaintyRequest) -> JSONResponse:
    return await _submit_durable_or_local(
        request,
        "uncertainty",
        req.model_dump(),
        lambda user, title: _jobs.submit_study(
            get_runtime(),
            lambda cancel: run_uncertainty(req, cancel),
            user_id=user.id,
            actor=user.email or user.name or user.id,
            kind="uncertainty",
            title=title,
        ),
    )


@app.post("/api/mechanism/check", summary="Check an inline Cantera YAML gas mechanism")
def check_mechanism(request: Request, req: MechanismRequest) -> dict[str, Any]:
    _require_compute_access(request)
    try:
        mechanism = GasMechanism(req.yaml, req.gas, req.carrier)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"species": mechanism.gas.species_names, "reactionCount": mechanism.gas.n_reactions}


@app.get("/api/jobs/{job_id}", summary="Get progress or retrieve a finished job")
def get_job(request: Request, job_id: str, result: bool = False) -> Response:
    locale = _request_locale(request)
    user = resolve_request_user(request.headers, request.cookies)
    if auth_required_for_compute() and user is None:
        raise HTTPException(status_code=401, detail="请先登录后查看后台作业")
    req_uid = user.id if user is not None else "anonymous"
    is_admin = bool(user is not None and user.role == "admin")

    snapshot = _jobs.snapshot(job_id, include_result=result, requester_id=req_uid, is_admin=is_admin)
    if snapshot is not None:
        return JSONResponse(localize_response_payload(snapshot, locale), headers={"Cache-Control": "no-store"})

    record = get_platform_store().get_job(job_id, include_result=result)
    if record is None:
        raise HTTPException(status_code=404, detail="作业已过期或不存在")
    if req_uid != "anonymous" and not is_admin and record["userId"] not in (req_uid, "anonymous"):
        raise HTTPException(status_code=403, detail="无权访问其他用户的仿真任务")

    base = {
        "id": record["id"],
        "kind": record["kind"],
        "title": record["title"],
        "state": record["state"],
        "progress": record["progress"],
        "error": record["error"],
        "hasResult": record["hasResult"],
    }
    if result and record["state"] == "complete":
        bundle: dict[str, Any] | None = None
        if record.get("resultBlobUrl"):
            try:
                raw_bytes = VercelBlobAdapter().get_json_gz_bytes(
                    str(record["resultBlobUrl"]),
                    access=record.get("resultBlobAccess"),
                )
                bundle = json.loads(raw_bytes.decode("utf-8"))
            except Exception as exc:
                logger.exception("Failed to read Blob result for job=%s", job_id)
                raise HTTPException(status_code=502, detail=f"读取云端结果文件失败: {exc}") from exc
        elif record.get("resultJson"):
            bundle = json.loads(str(record["resultJson"]))
        if bundle is not None:
            base["result"] = bundle.get("result")
            if bundle.get("arrangement") is not None:
                base["arrangement"] = bundle.get("arrangement")
        localized_base = localize_response_payload(base, locale)
        encoded = json.dumps(localized_base, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

        def _chunks():
            step = 65536
            for idx in range(0, len(encoded), step):
                yield encoded[idx : idx + step]

        return StreamingResponse(
            _chunks(),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(localize_response_payload(base, locale), headers={"Cache-Control": "no-store"})


@app.delete("/api/jobs/{job_id}", status_code=202, summary="Request cancellation of a background simulation")
def cancel_job(request: Request, job_id: str, force: bool = False) -> JSONResponse:
    locale = _request_locale(request)
    user = _require_compute_access(request)
    is_admin = user.role == "admin"
    snapshot = _jobs.snapshot(job_id, cancel=True, force=force, requester_id=user.id, is_admin=is_admin)
    record = get_platform_store().get_job(job_id)
    if snapshot is None and record is None:
        raise HTTPException(status_code=404, detail="作业已过期或不存在")
    if record is not None and user.id != "anonymous" and not is_admin and record["userId"] not in (user.id, "anonymous"):
        raise HTTPException(status_code=403, detail="无权中止其他用户的仿真任务")
    if record is not None:
        updated = get_platform_store().request_cancel_job(job_id, force=force)
        if updated is not None:
            if snapshot is None or updated["state"] == "cancelled":
                snapshot = {
                    "id": updated["id"],
                    "state": updated["state"],
                    "progress": updated["progress"],
                    "error": updated["error"],
                }
    return JSONResponse(
        localize_response_payload(snapshot or {"id": job_id, "state": "cancelling"}, locale),
        status_code=202,
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/simulate")
async def simulate_endpoint(request: Request, req: SimulationRequest) -> JSONResponse:
    locale = _request_locale(request, req.locale)
    _require_compute_access(request)
    rt = get_runtime()
    _, cached = rt.check_cache(req.config, req.arrangement)
    if cached is not None:
        return JSONResponse(content=localize_response_payload(cached, locale), headers={"X-Cache": "HIT"})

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
        return JSONResponse(content=localize_response_payload(result, locale), headers={"X-Cache": "MISS"})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"仿真计算异常: {exc}") from exc


@app.post("/api/simulate/stream")
async def simulate_stream_endpoint(request: Request, req: SimulationRequest) -> StreamingResponse:
    locale = _request_locale(request, req.locale)
    _require_compute_access(request)
    rt = get_runtime()
    _, cached = rt.check_cache(req.config, req.arrangement)
    if cached is not None:
        localized_cached = localize_response_payload(cached, locale)
        frames = localized_cached.get("frames") or []
        last_frame = frames[-1] if frames else {}
        diag = localized_cached.get("diagnostics") or {}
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
            yield f"event: result\ndata: {json.dumps(localized_cached, ensure_ascii=False)}\n\n"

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
                q.put(("progress", localize_response_payload(info, locale)))

            result, _ = rt.run_cached_simulation(
                req.config,
                req.arrangement,
                progress_cb=on_progress,
                cancel_event=cancel_event,
                skip_lookup=True,
            )
            q.put(("result", localize_response_payload(result, locale)))
        except SimulationCancelledError as exc:
            rt.record_outcome(cancelled=True)
            q.put(("cancelled", {"message": localize_error_message(str(exc), locale)}))
        except Exception as exc:
            rt.record_outcome(failed=True)
            q.put(("error", {"message": localize_error_message(str(exc), locale)}))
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
def literature_benchmarks(request: Request) -> dict[str, Any]:
    locale = _request_locale(request)
    payload = {
        "status": "ok",
        "benchmarks": LITERATURE_ENVELOPES,
        "quantitativeCases": QUANTITATIVE_BENCHMARKS,
        "li2008Source": LI2008_SOURCE,
        "contextualPapers": CONTEXTUAL_PAPER_DATA,
        "note": "这些是文献包络/趋势基准和端点代理案例，不是完整原始数据复现；严格复现必须提供论文几何、工况和增重曲线并进行标定。",
    }
    return localize_response_payload(payload, locale)


@app.get("/api/validation/blind-catalog", summary="List independent international-journal blind validation datasets (read-only)")
def blind_validation_catalog(request: Request) -> dict[str, Any]:
    locale = _request_locale(request)
    return localize_response_payload(list_blind_datasets(), locale)


@app.post("/api/validation/blind", summary="Run frozen-parameter blind validation against independent literature datasets")
async def blind_validation_run_endpoint(request: Request, req: BlindValidationRequest) -> dict[str, Any]:
    locale = _request_locale(request, req.locale)
    _require_compute_access(request)
    rt = get_runtime()
    if not rt.try_acquire_slot():
        raise HTTPException(status_code=429, detail="后端验证队列已满，请稍后重试")
    cancelled = threading.Event()
    loop = asyncio.get_running_loop()

    def _run() -> dict[str, Any]:
        rt.mark_active(1)
        try:
            return run_blind_validation(
                dataset_ids=req.datasetIds,
                model_presets=req.modelPresets,
                grid=req.grid,
                cancel_event=cancelled,
            )
        finally:
            rt.mark_active(-1)
            rt.release_slot()

    job = loop.run_in_executor(rt.executor, _run)
    try:
        while not job.done():
            if await request.is_disconnected():
                cancelled.set()
            await asyncio.wait({job}, timeout=0.25)
        result = job.result()
        return localize_response_payload(result, locale)
    except SimulationCancelledError as exc:
        rt.record_outcome(cancelled=True)
        raise HTTPException(status_code=499, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"独立盲测验证异常: {exc}") from exc
    finally:
        cancelled.set()


@app.post("/api/validation/run")
async def validation_run_endpoint(request: Request, req: BenchmarkRunRequest) -> dict[str, Any]:
    locale = _request_locale(request, req.locale)
    _require_compute_access(request)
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
        result = await loop.run_in_executor(rt.executor, _run)
        return localize_response_payload(result, locale)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"文献交叉验证异常: {exc}") from exc


@app.post("/api/calibrate")
async def calibrate_endpoint(request: Request, req: CalibrationRequest) -> dict[str, Any]:
    locale = _request_locale(request, req.locale)
    _require_compute_access(request)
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
        result = await loop.run_in_executor(rt.executor, _run)
        return localize_response_payload(result, locale)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"实验数据标定异常: {exc}") from exc


@app.post("/api/sweep")
async def sweep_endpoint(request: Request, req: SweepRequest) -> dict[str, Any]:
    locale = _request_locale(request, req.locale)
    _require_compute_access(request)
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
        result = await loop.run_in_executor(rt.executor, _run)
        return localize_response_payload(result, locale)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"参数扫描计算异常: {exc}") from exc


@app.post("/api/sweep/stream")
async def sweep_stream_endpoint(request: Request, req: SweepRequest) -> StreamingResponse:
    locale = _request_locale(request, req.locale)
    _require_compute_access(request)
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
            q.put(("result", localize_response_payload(result, locale)))
        except SimulationCancelledError as exc:
            rt.record_outcome(cancelled=True)
            q.put(("cancelled", {"message": localize_error_message(str(exc), locale)}))
        except Exception as exc:
            rt.record_outcome(failed=True)
            q.put(("error", {"message": localize_error_message(str(exc), locale)}))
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
def openfoam_status(request: Request) -> dict[str, Any]:
    locale = _request_locale(request)
    return localize_response_payload(detect_openfoam_runtime(), locale)


@app.post("/api/openfoam/export-case", summary="Export a runnable OpenFOAM v2406 + Cantera case tarball")
def export_openfoam_case_endpoint(request: Request, req: SimulationRequest) -> Response:
    _require_compute_access(request)
    try:
        payload = create_openfoam_case_archive(req.config, req.arrangement)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    filename = f"cvi-openfoam-{req.config.layout}-{int(req.config.temperature)}C.tar.gz"
    return Response(
        content=payload,
        media_type="application/gzip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/artifacts/{artifact_id}/meta", summary="Get lossless field artifact metadata")
def artifact_meta(request: Request, artifact_id: str) -> dict[str, Any]:
    _require_compute_access(request)
    try:
        return get_artifact_store().get_meta(artifact_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/artifacts/{artifact_id}/slice", summary="Extract a full-resolution 2D slice from an artifact")
def artifact_slice(request: Request, artifact_id: str, field: str = "density", axis: str = "xy", offset: float = 0.0, stage: int = -1) -> dict[str, Any]:
    _require_compute_access(request)
    try:
        return get_artifact_store().extract_slice(artifact_id, field, axis, offset, stage)  # type: ignore[arg-type]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/artifacts/{artifact_id}/line", summary="Sample a full-resolution 3D field along a line segment")
def artifact_line(
    request: Request,
    artifact_id: str,
    field: str = "density",
    x0: float = 0.0, y0: float = -200.0, z0: float = 0.0,
    x1: float = 0.0, y1: float = 200.0, z1: float = 0.0,
    samples: int = 64,
    stage: int = -1,
) -> dict[str, Any]:
    _require_compute_access(request)
    try:
        return get_artifact_store().extract_line(artifact_id, field, (x0, y0, z0), (x1, y1, z1), samples, stage)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/artifacts/{artifact_id}/vtu", summary="Download full-resolution ParaView VTK XML file")
def artifact_vtu(request: Request, artifact_id: str, stage: int = -1) -> Response:
    _require_compute_access(request)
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
async def submit_optimize_job(request: Request, req: OptimizationRequest) -> JSONResponse:
    runtime = get_runtime()
    return await _submit_durable_or_local(
        request,
        "optimize",
        req.model_dump(),
        lambda user, title: _jobs.submit_study(
            runtime,
            lambda cancel: run_multi_objective_optimization(
                req,
                sim_runner=lambda cfg, arr, ce: runtime.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
                cancel_event=cancel,
            ),
            user_id=user.id,
            actor=user.email or user.name or user.id,
            kind="optimize",
            title=title,
        ),
    )


@app.post("/api/twin/parse-plc", summary="Parse industrial furnace PLC CSV into process segments")
def twin_parse_plc(request: Request, req: PlcParseRequest) -> dict[str, Any]:
    _require_compute_access(request)
    try:
        return parse_plc_csv(req.csvText, max_segments=req.maxSegments)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/twin/replay", summary="Replay factory PLC run against QC measurements and archive")
async def twin_replay_endpoint(request: Request, req: TwinReplayRequest) -> dict[str, Any]:
    locale = _request_locale(request)
    res = await _execute_study(
        request,
        lambda runtime, cancel: replay_furnace_run(
            req,
            sim_runner=lambda cfg, arr, ce: runtime.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
            cancel_event=cancel,
        ),
    )
    return localize_response_payload(res, locale)


@app.get("/api/twin/runs", summary="List archived factory digital twin furnace runs")
def twin_list_runs(request: Request, limit: int = 50) -> dict[str, Any]:
    _require_compute_access(request)
    locale = _request_locale(request)
    return localize_response_payload({"runs": get_twin_store().list_runs(limit=limit)}, locale)


@app.delete("/api/twin/runs/{run_id}", summary="Delete an archived digital twin furnace run")
def twin_delete_run(request: Request, run_id: str) -> dict[str, Any]:
    _require_compute_access(request)
    deleted = get_twin_store().delete_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="炉次记录不存在")
    return {"deleted": True, "id": run_id}


@app.post("/api/calibrate/multi", summary="Multi-parameter regularized calibration with 95% confidence intervals")
async def calibrate_multi_endpoint(request: Request, req: MultiCalibrationRequest) -> dict[str, Any]:
    locale = _request_locale(request, req.locale)
    raw_payload: Optional[dict[str, Any]] = None
    try:
        parsed_raw = await request.json()
        if isinstance(parsed_raw, dict):
            raw_payload = parsed_raw
    except Exception:
        raw_payload = None
    res = await _execute_study(
        request,
        lambda runtime, cancel: fit_multi_parameters(
            req,
            sim_runner=lambda cfg, arr, ce: runtime.run_cached_simulation(cfg, arr, cancel_event=ce)[0],
            cancel_event=cancel,
            raw_payload=raw_payload,
        ),
    )
    return localize_response_payload(res, locale)


@app.get("/api/jobs", summary="List persisted background simulation jobs")
def list_persisted_jobs(request: Request, limit: int = 50) -> dict[str, Any]:
    locale = _request_locale(request)
    user = resolve_request_user(request.headers, request.cookies)
    if auth_required_for_compute() and user is None:
        raise HTTPException(status_code=401, detail="请先使用 Google 账号登录后查看任务列表")
    filter_uid = None
    if user is not None and user.role != "admin" and user.id != "anonymous":
        filter_uid = user.id
    return localize_response_payload({"jobs": get_platform_store().list_jobs(limit=limit, user_id=filter_uid)}, locale)


@app.get("/api/metrics/prometheus", summary="Prometheus exposition metrics for runtime observability")
def prometheus_metrics(request: Request) -> Response:
    _require_admin_access(request)
    body = format_prometheus_metrics(get_runtime().metrics_payload())
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/api/audit/logs", summary="List RBAC audit log entries (admin role when auth enabled)")
def audit_logs(request: Request, limit: int = 100) -> dict[str, Any]:
    user = _require_admin_access(request)
    store = get_platform_store()
    store.record_audit(
        request_id=_request_id(request),
        actor=user.email or user.name or user.id,
        role=user.role,
        method="GET",
        path="/api/audit/logs",
        status_code=200,
    )
    return {"logs": store.list_audit_logs(limit=limit)}


_DIST_DIR = Path(__file__).resolve().parent.parent / "dist"
if _DIST_DIR.is_dir() and not is_vercel_runtime():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
