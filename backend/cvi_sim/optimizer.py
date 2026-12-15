"""Surrogate-assisted multi-objective Pareto optimizer (pure NumPy Gaussian Process + non-dominated sorting)."""

from __future__ import annotations

import math
import threading
from typing import Any, Callable, Literal, Optional
import numpy as np
from pydantic import BaseModel, Field, model_validator

from .config import ArrangementObject, Config, generate_arrangement
from .runtime import SimulationCancelledError

ALLOWED_OPT_VARS = {
    "temperature": (850.0, 1250.0),
    "pressure": (2.0, 60.0),
    "flow": (1.0, 80.0),
    "fraction": (10.0, 90.0),
    "gap": (10.0, 90.0),
    "bore": (15.0, 55.0),
    "hours": (10.0, 300.0),
}
GEOMETRIC_OPT_VARS = {"gap", "bore"}


class OptimizationVariable(BaseModel):
    name: Literal["temperature", "pressure", "flow", "fraction", "gap", "bore", "hours"]
    minValue: float
    maxValue: float

    @model_validator(mode="after")
    def check_bounds(self) -> "OptimizationVariable":
        lo, hi = ALLOWED_OPT_VARS[self.name]
        if not (lo <= self.minValue < self.maxValue <= hi):
            raise ValueError(f"优化变量 {self.name} 范围须在 {lo}–{hi} 之间且下限小于上限")
        return self


class OptimizationRequest(BaseModel):
    config: Config
    arrangement: Optional[list[ArrangementObject]] = None
    variables: list[OptimizationVariable] = Field(min_length=2, max_length=5)
    budget: int = Field(default=12, ge=6, le=48)
    targetDensity: float = Field(default=1.40, ge=0.25, le=2.0)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def validate_inlet_control_variables(self) -> "OptimizationRequest":
        if self.config.inletControlMode == "velocity" and any(v.name == "flow" for v in self.variables):
            raise ValueError("速度控制模式 (velocity) 下不能将标准流量 (flow) 设为优化变量，请切换到 flow 模式或移除 flow 变量")
        return self


def _lhs_unit(n_samples: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Pure-NumPy stratified Latin Hypercube samples in [0, 1]^dim."""
    pts = np.zeros((n_samples, dim), dtype=np.float64)
    for d in range(dim):
        perm = rng.permutation(n_samples)
        pts[:, d] = (perm + rng.uniform(0.0, 1.0, size=n_samples)) / n_samples
    return pts


def _matern52_kernel(x1: np.ndarray, x2: np.ndarray, length_scale: float = 0.45) -> np.ndarray:
    """Isotropic Matérn-5/2 covariance matrix between rows of x1 (M,D) and x2 (N,D)."""
    diff = x1[:, None, :] - x2[None, :, :]
    r = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12) / max(length_scale, 1e-3)
    s5 = math.sqrt(5.0) * r
    return (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)


class _GaussianProcess1D:
    """Lightweight Cholesky Gaussian Process regressor in pure NumPy."""

    def __init__(self, noise: float = 1e-3, length_scale: float = 0.5) -> None:
        self.noise = noise
        self.length_scale = length_scale
        self._x: Optional[np.ndarray] = None
        self._alpha: Optional[np.ndarray] = None
        self._chol: Optional[np.ndarray] = None
        self._mean = 0.0
        self._std = 1.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> float:
        self._x = np.asarray(x, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        self._mean = float(np.mean(yv))
        self._std = max(float(np.std(yv)), 1e-6)
        yn = (yv - self._mean) / self._std
        k = _matern52_kernel(self._x, self._x, self.length_scale)
        k[np.diag_indices_from(k)] += self.noise
        self._chol = np.linalg.cholesky(k)
        self._alpha = np.linalg.solve(self._chol.T, np.linalg.solve(self._chol, yn))

        # Leave-one-out R^2 estimate from diagonal of K^-1
        k_inv = np.linalg.solve(self._chol.T, np.linalg.solve(self._chol, np.eye(len(yn))))
        loo_err = self._alpha / np.maximum(np.diag(k_inv), 1e-9)
        ss_res = float(np.sum(loo_err ** 2))
        ss_tot = max(float(np.sum(yn ** 2)), 1e-9)
        return max(-1.0, min(1.0, 1.0 - ss_res / ss_tot))

    def predict(self, x_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self._x is not None and self._alpha is not None and self._chol is not None
        k_star = _matern52_kernel(np.asarray(x_new, dtype=np.float64), self._x, self.length_scale)
        mean_n = k_star @ self._alpha
        v = np.linalg.solve(self._chol, k_star.T)
        var_n = np.maximum(1e-8, 1.0 - np.sum(v * v, axis=0))
        return self._mean + self._std * mean_n, self._std * np.sqrt(var_n)


def pareto_front_indices(objectives: np.ndarray) -> list[int]:
    """Return indices of non-dominated points (all columns are MAXIMIZED)."""
    n = objectives.shape[0]
    pareto: list[int] = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if np.all(objectives[j] >= objectives[i] - 1e-12) and np.any(objectives[j] > objectives[i] + 1e-12):
                dominated = True
                break
        if not dominated:
            pareto.append(i)
    return pareto


def _scalar_utility(pt: dict[str, Any], target_density: float) -> float:
    """Balanced production utility: reach target density + high uniformity + low crusting + high C-eff - soot."""
    density_term = 1.0 - min(1.0, abs(pt["meanDensity"] - target_density) / max(target_density, 0.3))
    unif_term = pt["uniformity"] / 100.0
    crust_term = max(0.0, 1.0 - max(0.0, pt["crustingRatio"] - 1.0) / 0.8)
    eff_term = min(1.0, pt["carbonEfficiencyPct"] / 80.0)
    soot_pen = 0.25 * pt["sootRiskIndex"]
    return 0.35 * density_term + 0.30 * unif_term + 0.20 * crust_term + 0.15 * eff_term - soot_pen


def run_multi_objective_optimization(
    request: OptimizationRequest,
    sim_runner: Callable[[Config, Optional[list[ArrangementObject]], Optional[threading.Event]], dict[str, Any]],
    progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Run surrogate-assisted multi-objective Pareto optimization over 2–5 CVI parameters."""
    rng = np.random.default_rng(request.seed)
    vars_spec = request.variables
    dim = len(vars_spec)
    lows = np.array([v.minValue for v in vars_spec], dtype=np.float64)
    highs = np.array([v.maxValue for v in vars_spec], dtype=np.float64)
    budget = request.budget
    n_init = max(4, min(budget, dim * 2 + 2))

    x_unit_list: list[np.ndarray] = []
    points: list[dict[str, Any]] = []
    utilities: list[float] = []

    def evaluate_unit(u: np.ndarray, idx: int) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("多目标工艺优化已中止")
        phys = lows + u * (highs - lows)
        raw = request.config.model_dump()
        params: dict[str, float] = {}
        needs_arr = request.arrangement is None
        for v, val in zip(vars_spec, phys):
            rounded = round(float(val), 3)
            raw[v.name] = rounded
            params[v.name] = rounded
            if v.name in GEOMETRIC_OPT_VARS:
                needs_arr = True
        raw["gridResolution"] = "fast"
        raw["macroSteps"] = min(6, max(4, request.config.macroSteps))
        cfg = Config(**raw)
        arr = generate_arrangement(cfg) if needs_arr else request.arrangement
        sim = sim_runner(cfg, arr, cancel_event)
        last = sim["frames"][-1]
        diag = sim.get("diagnostics") or {}
        soot = sim.get("sootRisk") or {}
        pt = {
            "index": idx,
            "params": params,
            "meanDensity": round(float(last["mean"]), 4),
            "uniformity": round(float(last["uniformity"]), 2),
            "crustingRatio": round(float(diag.get("crustingRatio", 1.0)), 3),
            "carbonEfficiencyPct": round(float(diag.get("carbonEfficiencyPct", 0.0)), 2),
            "sootRiskIndex": round(float(soot.get("riskIndex", 0.0)), 3),
            "score": 0.0,
            "isPareto": False,
            "config": cfg.model_dump(),
        }
        score = _scalar_utility(pt, request.targetDensity)
        pt["score"] = round(score, 4)
        x_unit_list.append(u)
        points.append(pt)
        utilities.append(score)
        if progress_cb is not None:
            progress_cb({"completed": idx + 1, "total": budget, "bestScore": round(max(utilities), 4)})

    # Phase 1: Latin Hypercube space-filling initial design
    init_samples = _lhs_unit(n_init, dim, rng)
    for i in range(n_init):
        evaluate_unit(init_samples[i], i)

    # Phase 2: Gaussian Process UCB surrogate-guided refinement
    gp = _GaussianProcess1D(noise=2e-3, length_scale=0.5)
    surrogate_r2 = 0.0
    for step in range(n_init, budget):
        x_mat = np.vstack(x_unit_list)
        y_vec = np.array(utilities, dtype=np.float64)
        surrogate_r2 = gp.fit(x_mat, y_vec)
        candidates = rng.uniform(0.0, 1.0, size=(256, dim))
        mu, sigma = gp.predict(candidates)
        # Penalize candidates very close to existing evaluations
        dists = np.min(np.linalg.norm(candidates[:, None, :] - x_mat[None, :, :], axis=2), axis=1)
        ucb = mu + 0.65 * sigma - np.where(dists < 0.04, 1.0, 0.0)
        best_cand = candidates[int(np.argmax(ucb))]
        evaluate_unit(best_cand, step)

    if len(utilities) >= 4:
        surrogate_r2 = gp.fit(np.vstack(x_unit_list), np.array(utilities, dtype=np.float64))

    # Extract exact 4-objective Pareto front: max density closeness, max uniformity, min crusting, max carbon eff
    obj_matrix = np.array(
        [
            [
                -abs(p["meanDensity"] - request.targetDensity),
                p["uniformity"],
                -p["crustingRatio"],
                p["carbonEfficiencyPct"] - 25.0 * p["sootRiskIndex"],
            ]
            for p in points
        ],
        dtype=np.float64,
    )
    pareto_idx = pareto_front_indices(obj_matrix)
    pareto_set = set(pareto_idx)
    for i, p in enumerate(points):
        p["isPareto"] = i in pareto_set

    recommended = max(pareto_idx, key=lambda i: points[i]["score"]) if pareto_idx else int(np.argmax(utilities))
    return {
        "evaluatedCount": len(points),
        "paretoIndices": pareto_idx,
        "recommendedIndex": recommended,
        "surrogateR2": round(float(surrogate_r2), 3),
        "variables": [v.name for v in vars_spec],
        "points": points,
    }
