"""Numerical and input sensitivity studies for the coupled solver."""

from __future__ import annotations

import math
from threading import Event
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy.optimize import brentq
from scipy.stats import qmc, spearmanr

from .acceptance import TIME_CHANGE_LIMIT_PCT
from .config import HIGH_T_METHANE_KINETICS_MODELS, Config, SimulationRequest
from .runtime import SimulationCancelledError, SimulationRuntime
from .solver_coupled import run_simulation


def grid_estimate(h: list[float], values: list[float]) -> dict[str, Any]:
    """Generalized three-grid Richardson fit with a fine-grid GCI safety factor of 1.25."""
    delta21 = values[1] - values[2]
    delta32 = values[0] - values[1]
    if not h[0] > h[1] > h[2] or abs(delta21) < 1e-12 or abs(delta32) < 1e-12:
        return {"status": "undetermined"}
    if delta21 * delta32 < 0:
        return {"status": "oscillatory"}

    log_r21 = math.log(h[1] / h[2])
    log_r32 = math.log(h[0] / h[1])
    ratio = delta32 / delta21

    def mismatch(order: float) -> float:
        return math.exp(order * log_r21) * math.expm1(order * log_r32) / math.expm1(order * log_r21) - ratio

    if mismatch(1e-4) * mismatch(8.0) >= 0.0:
        return {"status": "undetermined"}
    order = brentq(mismatch, 1e-4, 8.0)
    correction = delta21 / math.expm1(order * log_r21)
    half_width = 1.25 * abs(correction)
    fine = values[2]
    return {
        "status": "estimated",
        "order": order,
        "extrapolated": fine - correction,
        "halfWidth": half_width,
        "relativePct": 100.0 * half_width / abs(fine) if fine != 0 else None,
        "interval": [fine - half_width, fine + half_width],
    }


def _species_convergence_failed(audit: dict[str, Any] | None) -> bool:
    sc = (audit or {}).get("speciesConvergence") or {}
    return bool(sc.get("failedSteps", 0) > 0 or sc.get("speciesConverged") is False)


def run_mesh_study(req: SimulationRequest, runtime: SimulationRuntime, cancel: Event) -> dict[str, Any]:
    grids = []
    for resolution in ("fast", "standard", "fine"):
        if cancel.is_set():
            raise SimulationCancelledError("网格研究已中止")
        config = req.config.model_copy(update={"gridResolution": resolution})
        sim, _ = runtime.run_cached_simulation(config, req.arrangement, cancel_event=cancel)
        frame, diag = sim["frames"][-1], sim["diagnostics"]
        shape = diag["gridShape"]
        grids.append({
            "resolution": resolution,
            "shape": shape,
            "cellCount": math.prod(shape),
            "meanDensity": frame["mean"],
            "uniformity": frame["uniformity"],
            "crustingRatio": diag["crustingRatio"],
            "flowBalancePassed": diag["numericalAudit"]["maxFlowImbalancePct"] < 5 if "numericalAudit" in diag else diag["converged"],
            "audit": diag.get("numericalAudit"),
        })
    spacing = [grid["cellCount"] ** (-1.0 / len(grid["shape"])) for grid in grids]
    any_species_failed = any(_species_convergence_failed(grid.get("audit")) for grid in grids)
    metrics = {}
    for metric in ("meanDensity", "uniformity", "crustingRatio"):
        values = [grid[metric] for grid in grids]
        if any_species_failed:
            metrics[metric] = {"status": "species-convergence-failed"}
        elif not all(grid["flowBalancePassed"] for grid in grids):
            metrics[metric] = {"status": "flow-balance-failed"}
        else:
            metrics[metric] = grid_estimate(spacing, values)
    return {"grids": grids, "metrics": metrics, "safetyFactor": 1.25}


def run_time_study(req: SimulationRequest, runtime: SimulationRuntime, cancel: Event) -> dict[str, Any]:
    """Isolate time discretization at fixed spatial resolution."""
    if req.config.solverEngine != "python-fvm":
        raise ValueError("时间步研究仅支持 Python FVM")
    if req.config.hours <= 0 or req.config.schedule or req.config.adaptiveTimeStepping:
        raise ValueError("时间步研究要求正时长、恒定工况和固定步长")
    runs = []
    for count in (4, 8, 16):
        if cancel.is_set():
            raise SimulationCancelledError("时间步研究已中止")
        cfg = req.config.model_copy(update={"macroSteps": count})
        sim, _ = runtime.run_cached_simulation(cfg, req.arrangement, cancel_event=cancel)
        frame = sim["frames"][-1]
        audit = sim["diagnostics"]["numericalAudit"]
        runs.append({
            "macroSteps": count, "stepHours": cfg.hours / count,
            "meanDensity": frame["mean"], "massGainG": frame["gain"],
            "crustingRatio": sim["diagnostics"]["crustingRatio"], "audit": audit,
        })
    spacing = [row["stepHours"] for row in runs]
    any_species_failed = any(_species_convergence_failed(row.get("audit")) for row in runs)
    metrics = {}
    for key in ("meanDensity", "massGainG", "crustingRatio"):
        values = [row[key] for row in runs]
        if any_species_failed:
            estimate = {"status": "species-convergence-failed"}
        elif not all(row["audit"]["maxFlowImbalancePct"] < 5 for row in runs):
            estimate = {"status": "flow-balance-failed"}
        else:
            estimate = grid_estimate(spacing, values)
        estimate["lastChangePct"] = 100 * abs(values[-2] / values[-1] - 1) if values[-1] else None
        metrics[key] = estimate
    return {"runs": runs, "metrics": metrics, "gridResolution": req.config.gridResolution,
            "changeLimitPct": TIME_CHANGE_LIMIT_PCT}


class Interval(BaseModel):
    low: float = Field(allow_inf_nan=False)
    high: float = Field(allow_inf_nan=False)


INPUT_BOUNDS = {
    "kineticScale": (0.02, 50.0),
    "hydrogenInhibitionScale": (0.1, 10.0),
    "pyrocarbonDensity": (1.4, 2.25),
    "fiberRadiusUm": (2.0, 15.0),
    "temperature": (800, 1300),
    "initialDensity": (0.1, 0.6),
    "surfaceActivationScale": (0.5, 1.5),
    "diffusivityAxial": (0.05, 3.0),
    "poreDiameterLogStd": (0, 1.5),
}


class UncertaintyRequest(SimulationRequest):
    bounds: dict[str, Interval]
    sampleCount: int = Field(default=8, ge=6, le=24)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def validate_bounds(self) -> UncertaintyRequest:
        if self.config.inletControlMode == "velocity" and "flow" in self.bounds:
            raise ValueError("速度控制模式 (velocity) 下不能对标准流量 (flow) 进行不确定度采样")
        if not self.bounds or not self.bounds.keys() <= INPUT_BOUNDS.keys():
            raise ValueError("请提供至少一个受支持的采样参数")
        if self.config.solverEngine != "python-fvm":
            raise ValueError("不确定度分析仅支持 Python FVM")
        if "temperature" in self.bounds and (self.config.schedule or self.config.zoneTemperatures):
            raise ValueError("分段或分区控温时不能采样全局炉温")
        if "poreDiameterLogStd" in self.bounds and self.config.couplingMode == "two-scale":
            raise ValueError("两尺度求解不支持双孔径采样")
        for key, interval in self.bounds.items():
            minimum, maximum = INPUT_BOUNDS[key]
            if self.config.kineticsModel in HIGH_T_METHANE_KINETICS_MODELS:
                if key == "temperature":
                    maximum = 1450.0
                elif key == "pressure":
                    minimum = 0.25
            if not minimum <= interval.low < interval.high <= maximum:
                raise ValueError(f"{key} 的采样范围须位于 {minimum}–{maximum} 内，且下限小于上限")
        return self


def run_uncertainty(req: UncertaintyRequest, cancel: Event) -> dict[str, Any]:
    names = [key for key in INPUT_BOUNDS if key in req.bounds]
    intervals = [req.bounds[name] for name in names]
    latin = qmc.LatinHypercube(d=len(names), seed=req.seed).random(req.sampleCount)
    samples = qmc.scale(latin, [i.low for i in intervals], [i.high for i in intervals])
    curves, times, failed = [], [], []
    gains, layers, carbon_errors = [], [], []
    for i, sample in enumerate(samples):
        if cancel.is_set():
            raise SimulationCancelledError("不确定度分析已中止")
        config = Config(**{
            **req.config.model_dump(),
            **dict(zip(names, map(float, sample))),
            "kineticScaleSource": "manual",
        })
        sim = run_simulation(config, req.arrangement, cancel_event=cancel)
        diag = sim["diagnostics"]
        audit = diag.get("numericalAudit", {})
        if not diag["converged"] or audit.get("maxFlowImbalancePct", 0) >= 5:
            failed.append(i + 1)
        if audit.get("carbonImbalancePct") is not None:
            carbon_errors.append(audit["carbonImbalancePct"])
        final = sim["frames"][-1]
        if "gain" in final:
            gains.append(final["gain"])
        if final.get("layerStats") and all(layer["volume"] > 0 for layer in final["layerStats"]):
            layers.append([layer["mean"] for layer in final["layerStats"]])
        curves.append([frame["mean"] for frame in sim["frames"]])
        times = [frame["time"] for frame in sim["frames"]]

    if failed:
        return {"sampleCount": req.sampleCount, "seed": req.seed, "failedSamples": failed, "band": [], "sensitivity": []}
    p5, p50, p95 = np.percentile(curves, [5, 50, 95], axis=0)
    final_density = [curve[-1] for curve in curves]
    sensitivity = []
    for index, name in enumerate(names):
        coefficient = float(spearmanr(samples[:, index], final_density).statistic) if np.ptp(final_density) > 0 else None
        sensitivity.append({"parameter": name, "spearman": coefficient})
    sensitivity.sort(key=lambda item: -abs(item["spearman"] or 0))
    def percentiles(values):
        return dict(zip(("p2_5", "p50", "p97_5"), np.percentile(values, [2.5, 50, 97.5]).tolist()))

    return {
        "sampleCount": req.sampleCount,
        "intervalMeaning": "independent-uniform-input-quantiles-not-prediction-coverage",
        "finalDensity": percentiles(final_density),
        "finalMassGainG": percentiles(gains) if len(gains) == req.sampleCount else None,
        "finalLayerDensities": [percentiles(v) for v in zip(*layers, strict=True)] if len(layers) == req.sampleCount else [],
        "maxCarbonImbalancePct": max(carbon_errors, default=None),
        "seed": req.seed,
        "failedSamples": [],
        "band": [
            {"time": time, "p5": lo, "p50": median, "p95": hi}
            for time, lo, median, hi in zip(times, p5.tolist(), p50.tolist(), p95.tolist())
        ],
        "sensitivity": sensitivity,
    }
