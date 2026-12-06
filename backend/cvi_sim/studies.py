"""Numerical and input sensitivity studies for the coupled solver."""

from __future__ import annotations

import math
from threading import Event
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy.optimize import brentq
from scipy.stats import qmc, spearmanr

from .config import SimulationRequest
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
            "flowBalancePassed": diag["converged"],
        })
    spacing = [grid["cellCount"] ** (-1.0 / len(grid["shape"])) for grid in grids]
    metrics = {}
    for metric in ("meanDensity", "uniformity", "crustingRatio"):
        values = [grid[metric] for grid in grids]
        metrics[metric] = grid_estimate(spacing, values) if all(grid["flowBalancePassed"] for grid in grids) else {
            "status": "flow-balance-failed",
        }
    return {"grids": grids, "metrics": metrics, "safetyFactor": 1.25}


class Interval(BaseModel):
    low: float = Field(allow_inf_nan=False)
    high: float = Field(allow_inf_nan=False)


INPUT_BOUNDS = {
    "kineticScale": (0.02, 50.0),
    "hydrogenInhibitionScale": (0.1, 10.0),
    "pyrocarbonDensity": (1.4, 2.25),
    "fiberRadiusUm": (2.0, 15.0),
}


class UncertaintyRequest(SimulationRequest):
    bounds: dict[str, Interval]
    sampleCount: int = Field(default=8, ge=6, le=24)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def validate_bounds(self) -> UncertaintyRequest:
        if self.bounds.keys() != INPUT_BOUNDS.keys():
            raise ValueError("不确定度分析需要四个输入参数的范围")
        for key, (minimum, maximum) in INPUT_BOUNDS.items():
            interval = self.bounds[key]
            if not minimum <= interval.low < interval.high <= maximum:
                raise ValueError(f"{key} 的采样范围须位于 {minimum}–{maximum} 内，且下限小于上限")
        return self


def run_uncertainty(req: UncertaintyRequest, cancel: Event) -> dict[str, Any]:
    names = list(INPUT_BOUNDS)
    intervals = [req.bounds[name] for name in names]
    latin = qmc.LatinHypercube(d=len(names), seed=req.seed).random(req.sampleCount)
    samples = qmc.scale(latin, [i.low for i in intervals], [i.high for i in intervals])
    curves, times, failed = [], [], []
    for i, sample in enumerate(samples):
        if cancel.is_set():
            raise SimulationCancelledError("不确定度分析已中止")
        config = req.config.model_copy(update={
            **dict(zip(names, map(float, sample))),
            "kineticScaleSource": "manual",
        })
        sim = run_simulation(config, req.arrangement, cancel_event=cancel)
        if not sim["diagnostics"]["converged"]:
            failed.append(i + 1)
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
    return {
        "sampleCount": req.sampleCount,
        "seed": req.seed,
        "failedSamples": [],
        "band": [
            {"time": time, "p5": lo, "p50": median, "p95": hi}
            for time, lo, median, hi in zip(times, p5.tolist(), p50.tolist(), p95.tolist())
        ],
        "sensitivity": sensitivity,
    }
