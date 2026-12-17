from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import threading
import time
from typing import Any, Callable, Optional

from .config import ArrangementObject, Config


class SimulationCancelledError(Exception):
    """Raised when a client disconnects or cancels an in-flight simulation/sweep."""


class CapacityExceededError(Exception):
    """Raised when concurrent simulation queue capacity is saturated."""


def _parse_int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return default


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CVI_CORS_ORIGINS")
    if not raw or not raw.strip():
        return [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    return [part.strip() for part in raw.split(",") if part.strip()]


class RuntimeSettings:
    def __init__(self) -> None:
        self.max_concurrent_jobs: int = _parse_int_env("CVI_MAX_CONCURRENT_JOBS", 2, 1, 8)
        self.max_pending_jobs: int = _parse_int_env("CVI_MAX_PENDING_JOBS", 4, 1, 16)
        self.cache_size: int = _parse_int_env("CVI_CACHE_SIZE", 24, 0, 128)
        self.log_level: str = os.getenv("CVI_LOG_LEVEL", "INFO").strip().upper() or "INFO"
        self.cors_origins: list[str] = _parse_cors_origins()


def make_cache_key(config: Config, arrangement: Optional[list[ArrangementObject]]) -> str:
    payload = {
        "config": config.model_dump(),
        "arrangement": [o.model_dump() for o in arrangement] if arrangement is not None else None,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SimulationCache:
    def __init__(self, max_size: int = 24) -> None:
        self.max_size = max(0, int(max_size))
        self._lock = threading.Lock()
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[dict[str, Any]]:
        with self._lock:
            if self.max_size <= 0:
                self._misses += 1
                return None
            val = self._items.get(key)
            if val is None:
                self._misses += 1
                return None
            self._items.move_to_end(key)
            self._hits += 1
            cloned = dict(val)
            cloned["elapsedMs"] = 0.0
            cloned["diagnostics"] = {**(val.get("diagnostics") or {}), "cacheHit": True}
            return cloned

    def put(self, key: str, value: dict[str, Any]) -> None:
        if self.max_size <= 0:
            return
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._items),
                "maxSize": self.max_size,
                "hits": self._hits,
                "misses": self._misses,
            }


class SimulationRuntime:
    def __init__(self, settings: Optional[RuntimeSettings] = None) -> None:
        self.settings = settings or RuntimeSettings()
        self.started_at = time.monotonic()
        self.cache = SimulationCache(self.settings.cache_size)
        self.executor = ThreadPoolExecutor(
            max_workers=self.settings.max_concurrent_jobs,
            thread_name_prefix="cvi-solver",
        )
        self._semaphore = threading.BoundedSemaphore(
            self.settings.max_concurrent_jobs + self.settings.max_pending_jobs
        )
        self._stats_lock = threading.Lock()
        self.active_jobs = 0
        self.total_simulations = 0
        self.total_sweeps = 0
        self.cancelled_jobs = 0
        self.failed_jobs = 0
        self.total_sim_ms = 0.0
        self._executed_runs = 0

    def try_acquire_slot(self) -> bool:
        return self._semaphore.acquire(blocking=False)

    def release_slot(self) -> None:
        try:
            self._semaphore.release()
        except ValueError:
            pass

    def mark_active(self, delta: int) -> None:
        with self._stats_lock:
            self.active_jobs = max(0, self.active_jobs + delta)

    def record_outcome(
        self,
        *,
        cancelled: bool = False,
        failed: bool = False,
        sweep: bool = False,
    ) -> None:
        with self._stats_lock:
            if cancelled:
                self.cancelled_jobs += 1
            if failed:
                self.failed_jobs += 1
            if sweep and not cancelled and not failed:
                self.total_sweeps += 1

    def check_cache(
        self,
        config: Config,
        arrangement: Optional[list[ArrangementObject]],
    ) -> tuple[str, Optional[dict[str, Any]]]:
        key = make_cache_key(config, arrangement)
        cached = self.cache.get(key)
        if cached is not None:
            with self._stats_lock:
                self.total_simulations += 1
        return key, cached

    def run_cached_simulation(
        self,
        config: Config,
        arrangement: Optional[list[ArrangementObject]],
        progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        skip_lookup: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        if skip_lookup:
            key = make_cache_key(config, arrangement)
            cached = None
        else:
            key, cached = self.check_cache(config, arrangement)

        if cached is not None:
            if progress_cb is not None:
                frames = cached.get("frames") or []
                last_frame = frames[-1] if frames else {}
                diag = cached.get("diagnostics") or {}
                total_steps = config.macroSteps if config.hours > 0.0 else 1
                progress_cb({
                    "step": total_steps,
                    "totalSteps": total_steps,
                    "timeHours": round(float(last_frame.get("time", config.hours)), 2),
                    "meanDensity": round(float(last_frame.get("mean", config.initialDensity)), 4),
                    "uniformity": round(float(last_frame.get("uniformity", 100.0)), 2),
                    "crustingRatio": float(diag.get("crustingRatio", 1.0)),
                    "pressureDropPa": round(float(diag.get("pressureDropPa", 0.0)), 2),
                    "feltMeanTempC": round(float(diag.get("feltMeanTempC", config.temperature)), 1),
                })
            return cached, True

        if config.solverEngine == "openfoam-cantera":
            from .openfoam_engine import run_openfoam_simulation

            result = run_openfoam_simulation(
                config,
                arrangement,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
        else:
            from .solver_coupled import run_simulation

            result = run_simulation(
                config,
                arrangement,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
        result["provenance"] = {
            "parameterHash": key,
            "hashFormat": "sha256/server-canonical-json",
            "solverVersion": "2.2.0",
            "gitCommit": os.getenv("CVI_GIT_COMMIT") or os.getenv("VERCEL_GIT_COMMIT_SHA") or None,
            "gridResolution": config.gridResolution,
            "kineticScaleSource": config.kineticScaleSource,
            "kineticScaleModelVersion": config.kineticScaleModelVersion,
            "speciesConvergenceMode": config.speciesConvergenceMode,
            "inletControlMode": config.inletControlMode,
            "microstructureModel": config.microstructureModel,
            "kineticsModel": config.kineticsModel,
            "wallReactionMode": config.wallReactionMode,
            "fiberOrientation": config.fiberOrientation,
            "thermalBoundaryMode": config.thermalBoundaryMode,
            "substepConservationMode": config.substepConservationMode,
            "textureDensityModel": config.textureDensityModel,
            "molarExpansionFlow": config.molarExpansionFlow,
            "buoyancyMode": config.buoyancyMode,
            "axialWallProfileMode": config.axialWallProfileMode,
            "overcoatModel": config.overcoatModel,
        }
        self.cache.put(key, result)
        elapsed_ms = float(result.get("elapsedMs") or 0.0)
        with self._stats_lock:
            self.total_simulations += 1
            self.total_sim_ms += elapsed_ms
            self._executed_runs += 1
        return result, False

    def health_payload(self) -> dict[str, Any]:
        from .openfoam_engine import detect_openfoam_runtime

        cache_stats = self.cache.stats()
        with self._stats_lock:
            active = self.active_jobs
        return {
            "status": "ok",
            "version": "2.2.0",
            "engine": "python-fvm-coupled",
            "openfoam": detect_openfoam_runtime(),
            "uptimeSec": round(time.monotonic() - self.started_at, 2),
            "activeJobs": active,
            "maxConcurrentJobs": self.settings.max_concurrent_jobs,
            "cache": cache_stats,
            "capabilities": [
                "simple-fvm-flow",
                "openfoam-cantera",
                "field-artifacts",
                "p1-radiation-thermal",
                "fvdom-radiation",
                "helmholtz-induction-em",
                "em3d-bridge",
                "dc-ecvi-em",
                "4-species-cvi-kinetics",
                "two-way-coupling",
                "pulse-pcvi",
                "geometric-decusting",
                "soot-risk",
                "thermo-mechanics",
                "multi-objective-opt",
                "digital-twin",
                "rk4-streamlines",
                "parameter-sweep",
                "experimental-data-calibration",
                "literature-envelope-validation",
                "literature-cross-validation",
                "sse-stream-cancel",
                "lru-cache",
                "sweep-stream",
            ],
        }

    def metrics_payload(self) -> dict[str, Any]:
        cache_stats = self.cache.stats()
        with self._stats_lock:
            avg_ms = (
                round(self.total_sim_ms / self._executed_runs, 2)
                if self._executed_runs > 0
                else 0.0
            )
            return {
                "uptimeSec": round(time.monotonic() - self.started_at, 2),
                "activeJobs": self.active_jobs,
                "maxConcurrentJobs": self.settings.max_concurrent_jobs,
                "totalSimulations": self.total_simulations,
                "totalSweeps": self.total_sweeps,
                "cancelledJobs": self.cancelled_jobs,
                "failedJobs": self.failed_jobs,
                "avgSimulationMs": avg_ms,
                "cache": cache_stats,
            }

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
