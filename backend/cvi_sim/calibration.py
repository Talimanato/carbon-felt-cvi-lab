from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from typing import Any, Callable, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .acceptance import CARBON_LIMIT_PCT
from .config import ArrangementObject, Config, KINETIC_MODEL_VERSION, generate_arrangement, layer_count
from .p0_physics import multi_param_regularized_calibration
from .geometry import build_3d_grid, build_axisymmetric_grid, is_axisymmetric_case
from .materials import EPS_CLOSED
from .runtime import SimulationCancelledError
from .solver_thermal import uses_m10_3d_bare_wall_heating

CalibrationMetric = Literal["massGainG", "relativeMassGainPct", "meanDensity"]
SimRunner = Callable[[Config, Optional[list[ArrangementObject]], Optional[threading.Event]], dict[str, Any]]


class CalibrationPoint(BaseModel):
    model_config = ConfigDict(extra="ignore")

    timeHours: float = Field(ge=0.0, le=500.0)
    massGainG: Optional[float] = Field(default=None, ge=0.0)
    relativeMassGainPct: Optional[float] = Field(default=None, ge=0.0)
    meanDensity: Optional[float] = Field(default=None, ge=0.0)
    weight: float = Field(default=1.0, gt=0.0, le=100.0)

    @model_validator(mode="after")
    def exactly_one_observation(self) -> "CalibrationPoint":
        present = [
            self.massGainG is not None,
            self.relativeMassGainPct is not None,
            self.meanDensity is not None,
        ]
        if sum(present) != 1:
            raise ValueError("每个标定点必须且只能提供 massGainG、relativeMassGainPct 或 meanDensity 之一")
        return self


class Observations(BaseModel):
    model_config = ConfigDict(extra="ignore")

    config: Config
    arrangement: Optional[list[ArrangementObject]] = Field(default=None, max_length=128)
    points: list[CalibrationPoint] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def validate_observations(self) -> "Observations":
        times = [p.timeHours for p in self.points]
        if len(set(times)) != len(times):
            raise ValueError("标定点时间不能重复")
        if not any(t > 0.0 for t in times):
            raise ValueError("至少需要一个 timeHours > 0 的标定点")
        initial_porosity = max(0.0, 1.0 - self.config.initialDensity / max(self.config.fiberDensity, 1.0e-9))
        max_bulk_density = self.config.initialDensity + self.config.pyrocarbonDensity * max(initial_porosity - EPS_CLOSED, 0.0)
        for p in self.points:
            if p.meanDensity is not None and p.meanDensity < self.config.initialDensity:
                raise ValueError("meanDensity 标定点低于初始密度，物理上不可用于增密标定")
            if p.meanDensity is not None and p.meanDensity > max_bulk_density + 1.0e-9:
                raise ValueError("meanDensity 标定点超过求解器在 6% 闭口残余孔隙率下可达到的致密化上限")
        return self


class CalibrationRequest(Observations):
    minScale: float = Field(default=0.1, ge=0.02, le=50.0)
    maxScale: float = Field(default=10.0, ge=0.02, le=50.0)
    maxEvaluations: int = Field(default=6, ge=3, le=8)
    useFastSurrogate: bool = True
    locale: Optional[Literal["en", "zh-CN"]] = None

    @model_validator(mode="after")
    def validate_request(self) -> "CalibrationRequest":
        if self.minScale >= self.maxScale:
            raise ValueError("minScale 必须小于 maxScale")
        return self


def _resolved_porous_volume_m3(config: Config, arrangement: Optional[list[ArrangementObject]]) -> float:
    objects = arrangement if arrangement is not None else generate_arrangement(config)
    if is_axisymmetric_case(config, objects):
        grid = build_axisymmetric_grid(config, objects)
        return float(np.sum(grid.porous_frac * grid.vol))
    grid = build_3d_grid(config, objects)
    return float(np.sum(grid.porous_frac) * grid.cell_vol)


def _interpolate(frames: list[dict[str, Any]], times: np.ndarray, key: str, at_hours: np.ndarray) -> np.ndarray:
    values = np.asarray([float(f[key]) for f in frames], dtype=np.float64)
    return np.asarray(np.interp(at_hours, times, values), dtype=np.float64)


def _prediction_gains(sim: dict[str, Any], points: list[CalibrationPoint]) -> np.ndarray:
    frames = sim.get("frames") or []
    if not frames:
        raise RuntimeError("仿真结果缺少时间序列，无法标定")
    frame_times = np.asarray([float(f["time"]) for f in frames], dtype=np.float64)
    at = np.asarray([p.timeHours for p in points], dtype=np.float64)
    gain = _interpolate(frames, frame_times, "gain", at)
    mean_density = _interpolate(frames, frame_times, "mean", at)
    initial_mass = float(sim.get("initialMass") or 0.0)
    volume_cm3 = float(sim.get("volume") or 0.0)
    initial_density = float((sim.get("config") or {}).get("initialDensity") or 0.0)

    out = np.zeros(len(points), dtype=np.float64)
    for i, p in enumerate(points):
        if p.massGainG is not None or p.relativeMassGainPct is not None:
            out[i] = gain[i]
        else:
            out[i] = max(0.0, (mean_density[i] - initial_density) * volume_cm3)
    return out


def _target_gains(points: list[CalibrationPoint], initial_mass_g: float, volume_cm3: float, initial_density: float) -> np.ndarray:
    out = np.zeros(len(points), dtype=np.float64)
    for i, p in enumerate(points):
        if p.massGainG is not None:
            out[i] = p.massGainG
        elif p.relativeMassGainPct is not None:
            out[i] = p.relativeMassGainPct / 100.0 * initial_mass_g
        elif p.meanDensity is not None:
            out[i] = max(0.0, (p.meanDensity - initial_density) * volume_cm3)
    return out


def _cost_and_rows(
    sim: dict[str, Any],
    points: list[CalibrationPoint],
) -> tuple[float, list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    frames = sim.get("frames") or []
    frame_times = np.asarray([float(f["time"]) for f in frames], dtype=np.float64)
    at = np.asarray([p.timeHours for p in points], dtype=np.float64)
    pred_gain = _prediction_gains(sim, points)
    pred_mean = _interpolate(frames, frame_times, "mean", at)
    raw_initial_mass = float(sim.get("initialMass") or 0.0)
    volume = float(sim.get("volume") or 0.0)
    if raw_initial_mass <= 1.0e-9 or volume <= 1.0e-9:
        raise ValueError("标定网格未解析到有效碳毡体积；请改用 standard/fine 网格或检查装填几何")
    initial_mass = max(raw_initial_mass, 1.0e-9)
    initial_density = float((sim.get("config") or {}).get("initialDensity") or 0.0)
    target_gain = _target_gains(points, initial_mass, volume, initial_density)
    weights = np.asarray([p.weight for p in points], dtype=np.float64)

    # Positive experimental gains use strict relative residuals; the 1% initial-mass floor is
    # only a scale for exactly zero-gain observations. Users can down-weight noisy early points
    # explicitly instead of letting the floor hide a complete miss.
    denom = np.where(np.abs(target_gain) > 1.0e-12, np.abs(target_gain), 0.01 * initial_mass)
    norm_err = (pred_gain - target_gain) / denom
    strict_err = norm_err
    cost = float(np.sum(weights * norm_err**2) / np.sum(weights))

    rows: list[dict[str, Any]] = []
    for i, p in enumerate(points):
        err = float(pred_gain[i] - target_gain[i])
        rows.append({
            "timeHours": p.timeHours,
            "metric": (
                "massGainG" if p.massGainG is not None
                else "relativeMassGainPct" if p.relativeMassGainPct is not None
                else "meanDensity"
            ),
            "observedMassGainG": round(float(target_gain[i]), 4),
            "predictedMassGainG": round(float(pred_gain[i]), 4),
            "massGainErrorG": round(err, 4),
            "relativeErrorPct": round(float(strict_err[i] * 100.0), 2),
            "observedMeanDensity": p.meanDensity,
            "predictedMeanDensity": round(float(pred_mean[i]), 5),
            "weight": p.weight,
        })
    return cost, rows, pred_gain, target_gain, norm_err


def fit_kinetic_scale(
    request: CalibrationRequest,
    sim_runner: Optional[SimRunner] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Fit the exposed heterogeneous kinetic multiplier to paper/experimental densification data.

    This is intentionally a one-factor inverse problem. It can absorb differences in pre-exponential
    surface kinetics for a narrow process window, but it cannot identify independent activation energies,
    detailed soot/PAH chemistry, reactor-specific inlet distribution, or unreported sample geometry.
    """
    if sim_runner is None:
        from .solver_coupled import run_simulation

        def default_runner(cfg: Config, arr: Optional[list[ArrangementObject]], ce: Optional[threading.Event]) -> dict[str, Any]:
            return run_simulation(cfg, arr, cancel_event=ce)

        sim_runner = default_runner

    max_time = max(p.timeHours for p in request.points)
    raw = request.config.model_dump()
    raw["hours"] = max_time
    arrangement = request.arrangement
    surrogate_resolution: Optional[str] = None
    if request.useFastSurrogate:
        raw["gridResolution"] = "fast"
        raw["macroSteps"] = min(4, max(2, request.config.macroSteps))
        for candidate_resolution in ("fast", "standard", "fine"):
            trial = Config(**{**raw, "gridResolution": candidate_resolution})
            if _resolved_porous_volume_m3(trial, arrangement) > 1.0e-12:
                surrogate_resolution = candidate_resolution
                break
        if surrogate_resolution is None:
            raise ValueError("即使 fine 网格也无法解析有效碳毡体积，请检查装填几何或样品尺寸")
        raw["gridResolution"] = surrogate_resolution
        if surrogate_resolution != "fast":
            raw["macroSteps"] = request.config.macroSteps

    evaluations: list[dict[str, Any]] = []
    cache: dict[float, tuple[float, list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]] = {}

    def evaluate(scale: float) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("标定任务已中止")
        scale = float(np.clip(scale, request.minScale, request.maxScale))
        key = round(scale, 8)
        if key not in cache:
            cfg = Config(**{**raw, "kineticScale": scale})
            arr = arrangement if arrangement is not None else generate_arrangement(cfg)
            t0 = time.perf_counter()
            sim = sim_runner(cfg, arr, cancel_event)
            cost, rows, pred, target, norm_err = _cost_and_rows(sim, request.points)
            cache[key] = (cost, rows, pred, target, norm_err)
            evaluations.append({
                "scale": scale,
                "cost": cost,
                "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1),
                "rows": rows,
            })
        cost, rows, pred, target, norm_err = cache[key]
        return {
            "scale": scale,
            "cost": cost,
            "rows": rows,
            "pred": pred,
            "target": target,
            "normErr": norm_err,
        }

    first = evaluate(1.0)
    pred = first["pred"]
    target = first["target"]
    weights = np.asarray([p.weight for p in request.points], dtype=np.float64)
    fit_mask = np.asarray([p.timeHours > 0.0 for p in request.points], dtype=bool)
    pred_fit = np.maximum(pred[fit_mask], 1.0e-12)
    target_fit = target[fit_mask]
    w_fit = weights[fit_mask]

    if first["cost"] > 1.0e-10:
        ratio_num = float(np.sum(w_fit * pred_fit * target_fit))
        ratio_den = float(np.sum(w_fit * pred_fit * pred_fit))
        linear_scale = ratio_num / max(ratio_den, 1.0e-18)
        if not math.isfinite(linear_scale) or linear_scale <= 0.0:
            linear_scale = 1.0
        second_scale = float(np.clip(linear_scale, request.minScale, request.maxScale))
        if abs(second_scale - 1.0) < 0.03:
            second_scale = float(np.clip(1.25 if linear_scale >= 1.0 else 0.8, request.minScale, request.maxScale))
        if abs(second_scale - 1.0) <= max(1.0e-8, 1.0e-6 * (request.maxScale - request.minScale)):
            span = request.maxScale - request.minScale
            for frac in (0.382, 0.618, 0.236, 0.764):
                probe = request.minScale + frac * span
                if abs(probe - 1.0) > max(1.0e-8, 1.0e-6 * span):
                    second_scale = probe
                    break
        evaluate(second_scale)

    # Minimize the positive weighted squared-error objective. Signed residuals must not cancel
    # across time points. Use the linear estimate to choose a direction, expand multiplicatively
    # until the objective turns upward, then golden-section refine that bracket. Every step reuses
    # the trials already paid for, which matters for both low- and high-scale optima.
    if len(evaluations) >= 2 and min(e["cost"] for e in evaluations) > 1.0e-10:
        first_ev, second_ev = evaluations[0], evaluations[1]
        x0, c0 = float(first_ev["scale"]), float(first_ev["cost"])
        x1, c1 = float(second_ev["scale"]), float(second_ev["cost"])
        bracket: Optional[tuple[float, float]] = None
        if c1 < c0 and abs(x1 - x0) > 1.0e-12:
            direction = 1.0 if x1 > x0 else -1.0
            anchor, best_x, best_c = x0, x1, c1
            expansion_steps = max(0, request.maxEvaluations - len(evaluations))
            for _ in range(expansion_steps):
                trial = best_x * 1.62 if direction > 0.0 else best_x / 1.62
                trial = float(np.clip(trial, request.minScale, request.maxScale))
                if abs(trial - best_x) <= 0.01 * max(1.0, abs(trial)):
                    edge = request.maxScale if direction > 0.0 else request.minScale
                    bracket = (min(anchor, edge), max(anchor, edge))
                    break
                ev = evaluate(trial)
                if float(ev["cost"]) < best_c:
                    anchor, best_x, best_c = best_x, float(ev["scale"]), float(ev["cost"])
                else:
                    bracket = (min(anchor, trial), max(anchor, trial))
                    break
            if bracket is None:
                edge = request.maxScale if direction > 0.0 else request.minScale
                bracket = (min(anchor, edge), max(anchor, edge))
        else:
            if abs(x1 - x0) <= 1.0e-12:
                bracket = (request.minScale, request.maxScale)
            elif x1 > x0:
                bracket = (request.minScale, x1)
            else:
                bracket = (x1, request.maxScale)

        lo, hi = bracket
        if hi > lo and len(evaluations) < request.maxEvaluations:
            invphi = (math.sqrt(5.0) - 1.0) / 2.0
            left_x = hi - invphi * (hi - lo)
            right_x = lo + invphi * (hi - lo)
            left_c = float(evaluate(left_x)["cost"]) if len(evaluations) < request.maxEvaluations else math.inf
            right_c = float(evaluate(right_x)["cost"]) if len(evaluations) < request.maxEvaluations else math.inf
            remaining = max(0, request.maxEvaluations - len(evaluations))
            for _ in range(remaining):
                if hi - lo <= 0.005 * max(1.0, min(abs(lo), abs(hi))):
                    break
                if left_c <= right_c:
                    hi = right_x
                    right_x, right_c = left_x, left_c
                    left_x = hi - invphi * (hi - lo)
                    if any(abs(left_x - e["scale"]) < 1.0e-8 for e in evaluations):
                        break
                    left_c = float(evaluate(left_x)["cost"])
                else:
                    lo = left_x
                    left_x, left_c = right_x, right_c
                    right_x = lo + invphi * (hi - lo)
                    if any(abs(right_x - e["scale"]) < 1.0e-8 for e in evaluations):
                        break
                    right_c = float(evaluate(right_x)["cost"])

    best = min(evaluations, key=lambda e: e["cost"])
    best_rows = best["rows"]
    errors = np.asarray([r["massGainErrorG"] for r in best_rows], dtype=np.float64)
    rel_errors = np.asarray([abs(r["relativeErrorPct"]) for r in best_rows if r["timeHours"] > 0.0], dtype=np.float64)
    rmse_g = float(np.sqrt(np.mean(errors**2))) if errors.size else 0.0
    mae_g = float(np.mean(np.abs(errors))) if errors.size else 0.0
    mean_rel_pct = float(np.mean(rel_errors)) if rel_errors.size else 0.0
    max_rel_pct = float(np.max(rel_errors)) if rel_errors.size else 0.0

    if mean_rel_pct <= 10.0:
        quality = "narrow-window-calibrated"
    elif mean_rel_pct <= 25.0:
        quality = "approximate-calibrated"
    else:
        quality = "poor-fit-do-not-use-quantitatively"

    final_config = Config(**{
        **raw,
        "kineticScale": best["scale"],
        "kineticScaleSource": "calibrated",
        "kineticScaleModelVersion": KINETIC_MODEL_VERSION,
    })
    warnings = [
        "单参数 kineticScale 只能在相近炉型、温度、压力、流量和碳毡结构内使用，不能外推为通用动力学常数",
        "若论文缺少炉膛/装填尺寸、流量换算、初始密度和增重曲线，拟合结果会吸收几何与边界条件误差",
        "标定使用快速网格代理时，应再用 standard/fine 网格做一次正向验证",
    ]
    if request.useFastSurrogate:
        if surrogate_resolution == "fast":
            warnings.append("本次逆演默认使用 fast 网格与最多 4 个双向耦合步，属于工程标定而非高保真参数辨识")
        else:
            warnings.append(f"fast 网格无法解析当前碳毡，逆演已自动改用 {surrogate_resolution} 网格；仍建议做一次独立正向网格收敛检查")
    if quality == "poor-fit-do-not-use-quantitatively":
        warnings.append("残差仍过大：优先核对论文单位、总流量是否为标况、样品几何、保温时间和是否含氢气")

    return {
        "status": "ok",
        "kineticScale": round(float(best["scale"]), 5),
        "kineticScaleModelVersion": KINETIC_MODEL_VERSION,
        "quality": quality,
        "objective": round(float(best["cost"]), 6),
        "rmseG": round(rmse_g, 4),
        "maeG": round(mae_g, 4),
        "meanRelativeErrorPct": round(mean_rel_pct, 2),
        "maxRelativeErrorPct": round(max_rel_pct, 2),
        "evaluations": [
            {k: v for k, v in ev.items() if k != "rows"}
            for ev in evaluations
        ],
        "points": best_rows,
        "inverseGridResolution": raw["gridResolution"],
        "calibratedConfig": final_config.model_dump(),
        "modelMeaning": {
            "fittedParameter": "heterogeneous surface deposition kinetic multiplier",
            "notFitted": ["activation energies", "gas-phase cracking rates", "effective diffusivity correlations", "reactor inlet geometry"],
            "validity": "single-process-window inverse estimate",
        },
        "warnings": warnings,
    }


def simulation_validation_metadata(
    config: Config,
    final_porosity_pct: Optional[float] = None,
    *,
    arrangement: Optional[list[ArrangementObject]] = None,
    solver_mode_used: Optional[str] = None,
) -> dict[str, Any]:
    source = getattr(config, "kineticScaleSource", "nominal")
    scale_changed = abs(config.kineticScale - 1.0) > 1.0e-9
    if source == "multi-calibrated":
        quantitative_status = "multi-factor-calibrated"
        accuracy_statement = "当前结果使用联合反演参数。拟合和局部可辨识性不等于独立盲测通过。"
    elif source == "calibrated":
        quantitative_status = "single-factor-calibrated"
        accuracy_statement = "当前结果使用论文/实验数据拟合的单一沉积动力学系数；只应在相近工况窗口内解释定量结果。"
    elif scale_changed or source == "manual":
        quantitative_status = "manual-adjusted-unvalidated"
        accuracy_statement = "当前沉积动力学系数为手动调整值，尚未通过论文/实验数据标定；不能把输出宣称为实验定量复现。"
    else:
        quantitative_status = "uncalibrated-nominal-model"
        accuracy_statement = "当前结果使用名义动力学系数；可用于趋势、均匀性和敏感性分析，不应直接作为实验绝对增重/密度真值。"
    literature_checks: list[dict[str, Any]] = []
    initial_porosity_pct = 100.0 * (1.0 - config.initialDensity / config.fiberDensity)
    window_issues: list[str] = []
    window_issue_codes: list[str] = []
    window_issue_entries: list[dict[str, Any]] = []

    def _add_issue(code: str, msg: str, params: Optional[dict[str, Any]] = None) -> None:
        window_issues.append(msg)
        window_issue_codes.append(code)
        window_issue_entries.append({"code": code, "params": params or {}})

    if config.schedule:
        _add_issue("WINDOW_SCHEDULE", "内置文献验证采用恒定工况，分段时间表需独立验证。")
    if config.feltMesh:
        _add_issue("WINDOW_IMPORTED_MESH", "导入几何需独立进行网格和实验验证。")
    if config.radiationMode == "surface":
        _add_issue("WINDOW_SURFACE_RADIATION", "面对面辐射采用透明气体和等温炉壁，需要独立热场验证。")
    if config.couplingMode == "two-scale":
        _add_issue("WINDOW_TWO_SCALE", "两尺度模型固定反应器气场，需验证增密反馈及平板厚度方向剖面。")
    if config.poreDiameterLogStd:
        _add_issue("WINDOW_BIMODAL_PORE", "双孔径扩散需要孔径分布测量和独立增密实验验证。")
    if config.hydrogenSiteSaturation == "local":
        _add_issue("WINDOW_SITE_SAT_LOCAL", "局部温氢饱和模型以 Li、Tang 等数据开发，含反应生成的氢气。温度修正仅在 1343–1398 K 内变化，未经独立验证。")
    elif config.hydrogenSiteSaturation:
        _add_issue("WINDOW_SITE_SAT_FEED", "氢气双位点模型使用 Li 径向数据开发，不是独立验证；入口 H₂/CH₄ 超过 0.5 时位点比例不再增加。")
    elif config.textureDensityCoupling:
        _add_issue("WINDOW_TEXTURE_LEGACY", "局部织构与热解碳密度的关系需独立测量。")
    if config.microstructureModel == "ts-bosanquet":
        _add_issue("WINDOW_M3_TS_BOSANQUET", "已启用 M3 试算微结构模型 (ts-bosanquet)：采用 Tomadakis–Sotirchos (1993) / Vignoles (2007) Table I 分离 (τ_b, τ_K) Bosanquet 扩散与 Tomadakis–Robertson (2005) 渗透率，不计入固定 CVI-7/1 验收。")
    elif config.microstructureModel == "rikvold-stell-ts":
        _add_issue("WINDOW_M3_RIKVOLD_STELL", "已启用实验性 M3/M4 微结构模型 (rikvold-stell-ts)：采用 Rikvold–Stell (1985) / Coindreau–Vignoles (2005) 解析比表面积、TS/TR 输运与 M4-P2 逾渗一致光滑闭孔（band=0.04）；4 宏步等粗时间步建议配合 substepConservationMode 消除子步碳漂移，不计入固定 CVI-7/1 验收。")
    elif config.microstructureModel == "m7-dual-scale-tow":
        _add_issue("WINDOW_M7_DUAL_SCALE_TOW", "已启用 M7 双尺度纤维束-束间大孔微结构模型 (m7-dual-scale-tow / D3_cmt_cc2_ec06)：基于 Coindreau–Vignoles (2005) 与 Vignoles (2007) 同步辐射 CMT 零拟合参数显式追踪束内微孔与束间大孔，不计入固定 CVI-7/1 验收。")
    elif config.microstructureModel == "m8-laminate-crack":
        _add_issue("WINDOW_M8_LAMINATE_CRACK", "已启用 M8 一次碳化碳布层合板收缩裂纹微结构模型 (m8-laminate-crack)：基于 Lavaggi & Advani (2025/2026)、Alghamdi (2013/2019)、Vorel (2013) 与 Wittel (2003) 独立文献锚定裂纹开度 (H_c0=11.46 µm)、8% 闭孔阈值与各向异性狭缝渗透率，仅适用于炭化树脂/沥青碳布层合板，不计入固定 CVI-7/1 验收。")
        if initial_porosity_pct > 45.0:
            _add_issue(
                "WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW",
                f"当前初始孔隙率 {initial_porosity_pct:.1f}% 高于 45%，超出 m8-laminate-crack 一次碳化碳布层合板适用范围（约 12–35%）；无规碳毡、碳泡沫或未浸渍 2.5D/3D 纤维束预制体请改用 rikvold-stell-ts 或 m7-dual-scale-tow。",
                {"initialPorosityPct": round(initial_porosity_pct, 1)},
            )
    if config.microstructureModel != "legacy" and config.fiberOrientation != "isotropic":
        _add_issue(
            "WINDOW_M3_FIBER_ORIENTATION",
            f"M3 微结构已启用定向纤维取向张量 ({config.fiberOrientation})，需结合预制体铺层/缠绕结构独立校核。",
            {"orientation": config.fiberOrientation},
        )
    if config.kineticsModel == "m3-lh-saturated":
        _add_issue("WINDOW_M3_LH_SATURATED", "已启用 M3 试算动力学模型 (m3-lh-saturated / F1)：采用单活性位点 Langmuir–Hinshelwood 氢抑制 (K_H2=4.0 m³/mol) 与壁面饱和 CH₄ 活化 (S_sat=2.5×10⁴ m⁻¹)，不计入固定 CVI-7/1 验收。")
    elif config.kineticsModel == "m3-lh-pathway":
        _add_issue("WINDOW_M3_LH_PATHWAY", "已启用 M3 试算动力学模型 (m3-lh-pathway / F4)：采用竞争单活性位点 LH 抑制 (K_H2=3.8, K_HC=2.5 m³/mol)、壁面饱和 CH₄ 活化 (S_sat=1.8×10⁴ m⁻¹) 与 Cantera GRI-3.0 1% C₂H₄ (0.2 s, y_C2H2=1.0) 碳氢守恒路径，不计入固定 CVI-7/1 验收。")
    elif config.kineticsModel == "m6-propane-pathway":
        _add_issue("WINDOW_M6_PROPANE_PATHWAY", "已启用 M6 丙烷原子守恒动力学模型 (m6-propane-pathway)：采用 CRECK C1–C3 高温均相裂解表、显式 C₂H₂ 芳构化路径及竞争单活性位点 LH 氢抑制，仅适用于丙烷气源，不计入固定 CVI-7/1 验收。")
    elif config.kineticsModel == "m6-high-t-soot":
        _add_issue("WINDOW_M6_HIGH_T_SOOT", "已启用 M6 高温/低压甲烷与烟炱动力学模型 (m6-high-t-soot)：采用等温 Cantera GRI-3.0 查表、CRECK 位点饱和与 Hertz–Knudsen 碰撞上限，以及 Leung–Lindstedt–Jones + LH 碳守恒烟炱气溶胶沉降通道，不计入固定 CVI-7/1 验收。")
    elif config.kineticsModel == "m7-high-t-pah-soot":
        _add_issue("WINDOW_M7_HIGH_T_PAH_SOOT", "已启用 M7 高温多环芳烃与炭黑动力学模型 (m7-high-t-pah-soot / P6-pure-pah)：基于 CRECK CVICVD_2210 静态查表显式追踪芘代理重芳烃 (C₁₆H₁₀)、纯 PAH 二聚成核及碳氢双守恒烟炱生长，不计入固定 CVI-7/1 验收。")
    elif config.kineticsModel == "m8-propane-pah":
        _add_issue("WINDOW_M8_PROPANE_PAH", "已启用 M8 丙烷重芳烃与慢甲烷旁路动力学模型 (m8-propane-pah)：基于 CRECK CVICVD_2210 静态 12×10 查表与 GRI-3.0 显式追踪 7 组分（含 CH₄ 慢旁路与 C₁₆H₁₀ 重芳烃）及纯 PAH 二聚炭黑成核（800–1450 °C、0.25–100 kPa），仅适用于丙烷气源，不计入固定 CVI-7/1 验收。")
    elif config.kineticsModel == "m9-methane-creck-pah":
        _add_issue("WINDOW_M9_METHANE_CRECK_PAH", "已启用 M9 甲烷双层多环芳烃与 CRECK 表面动力学模型 (m9-methane-creck-pah)：基于 CRECK CVICVD_2210 静态 19 组查表与原始表面机理显式追踪 7 组分（含 C₁₀H₈ 轻芳烃与 C₁₆H₁₀ 重芳烃）、直接 C1 表面沉积、热石墨壁面自由基引发及线性石墨烟炱生长（800–1450 °C、0.25–100 kPa），仅适用于甲烷气源，不计入固定 CVI-7/1 验收。")
    elif config.kineticsModel == "m9-propane-2tier-pah":
        _add_issue("WINDOW_M9_PROPANE_2TIER_PAH", "已启用 M9 丙烷双层多环芳烃与热解烟炱动力学模型 (m9-propane-2tier-pah)：基于 CRECK CVICVD_2210 静态 12×10 查表显式追踪 8 组分（含 CH₄ 慢旁路、C₁₀H₈ 轻芳烃与 C₁₆H₁₀ 重芳烃）、线性石墨热解烟炱生长及压力无关 Li (2008) 边位氢抑制与基面 π-π 芘沉积（800–1450 °C、0.25–100 kPa），仅适用于丙烷气源，不计入固定 CVI-7/1 验收。")
    if config.wallReactionMode == "graphite-wall":
        _add_issue("WINDOW_M6_GRAPHITE_WALL", "已启用 M6 热石墨炉壁非均相反应 (wallReactionMode=graphite-wall)：仅依据 FVM 边界几何面积引入光滑石墨壁面活化与热解碳壁面沉积竞争，不计入固定 CVI-7/1 验收。")
    if config.thermalBoundaryMode != "legacy":
        _add_issue("WINDOW_M4_THERMAL_DANCKWERTS", "已启用 M4 热边界模式 (danckwerts-pid)：采用 Danckwerts 入口对流焓边界、不透明界面基体导热及热区控温 PID（并将薄壁圆筒 subgrid 阈值对齐至 wall < dx），不计入固定 CVI-7/1 验收。")
    if config.substepConservationMode != "legacy-frozen":
        _add_issue(
            "WINDOW_M4_SUBSTEP_CONSERVATION",
            f"已启用 M4 子步守恒模式 ({config.substepConservationMode})：在宏步子步积分中按实际固相沉积增量修正出口碳通量并保留瞬时物种 PDE 残差，不计入固定 CVI-7/1 验收。",
            {"mode": config.substepConservationMode},
        )
    if config.textureDensityModel != "legacy":
        _add_issue("WINDOW_M4_TEXTURE_ZHANG2002", "已启用 M4 Zhang (2002) 织构-密度耦合模型 (zhang2002-h2-ch4)：仅验证适用于 ~1050–1120 °C、15–35 kPa 的中温中压甲烷 ICVI 窗口（Jeong 2019 盲测在 1200 °C / 1.33 kPa 低压高温下存在 HT/LT 织构反转），不计入固定 CVI-7/1 验收。")
    if config.molarExpansionFlow:
        _add_issue("WINDOW_M4_MOLAR_EXPANSION", "已启用实验性 M4 化学摩尔膨胀 / Stefan 流 (molarExpansionFlow)：在连续性方程注入 Darcy-逾渗门控的净摩尔源项并执行外层流场-组分 Picard 耦合（耗时约增加 3.5×，且停留时间缩短可能改变 7.1% Vf 轴向拟合），不计入固定 CVI-7/1 验收。")
    if config.buoyancyMode != "legacy":
        _add_issue(
            "WINDOW_M10_BUOYANCY",
            f"已启用 M10 热浮力对流模式 ({config.buoyancyMode})：在动量方程引入体积加权参考密度重力浮升源项与双向 (u, T) 阻尼外耦合，不计入固定 CVI-7/1 验收。",
            {"mode": config.buoyancyMode},
        )
    if config.axialWallProfileMode != "off" or abs(config.inletGasTempC - 26.85) > 1.0e-6:
        _add_issue(
            "WINDOW_M10_AXIAL_WALL_PROFILE",
            f"已启用 M10 显式入口预热 / 轴向炉壁温场剖面 ({config.axialWallProfileMode}，入口气温度 {config.inletGasTempC:g} °C)，不计入固定 CVI-7/1 验收。",
            {"mode": config.axialWallProfileMode, "inletGasTempC": round(float(config.inletGasTempC), 2)},
        )
    if config.overcoatModel != "off":
        _add_issue(
            "WINDOW_M10_OVERCOAT_CRUST",
            f"已启用 M10 闭孔后外表面结壳覆层追踪 ({config.overcoatModel})：基于切分单元外表面积、W1 闭孔暴露权重及气-孔扩散窒息门控追踪外表面热解碳覆层，不计入固定 CVI-7/1 验收。",
            {"model": config.overcoatModel},
        )
    if config.kineticsModel != "legacy" and config.textureDensityCoupling:
        if config.textureDensityModel == "zhang2002-h2-ch4":
            _add_issue("WINDOW_M3_KINETICS_PLUS_M4_TEXTURE", "已显式叠加 M3 动力学与 M4 Zhang (2002) 织构-密度耦合（探索性试算，仅限 ~1050–1120 °C, 15–35 kPa 甲烷 ICVI 窗口）。")
        else:
            _add_issue("WINDOW_M3_KINETICS_PLUS_LEGACY_TEXTURE", "已显式叠加 M3 动力学与织构-密度耦合（非默认组合，仅用于探索性试算；现有织构关系在纯 CH₄ 工况下会低估热解碳密度）。")
    if config.mechanismYaml:
        _add_issue("WINDOW_CUSTOM_MECHANISM", "导入机理改变了均相反应，现有文献标定窗口需要重新验证。")
    if any(factor != 1.0 for factor in (config.permeabilityRadial, config.permeabilityAxial, config.diffusivityRadial, config.diffusivityAxial)):
        _add_issue("WINDOW_ANISOTROPIC_TRANSPORT", "定向渗透率和扩散倍率需要独立材料试验校验。")
    if config.gas != "methane" or config.heatingMode != "resistance":
        _add_issue("WINDOW_NON_METHANE_OR_NON_RESISTANCE", "定量案例覆盖电阻加热下的甲烷 CVI。")
    if not 1070 <= config.temperature <= 1100:
        _add_issue("WINDOW_TEMP_RANGE", "炉温超出文献案例 1070–1100 °C。")
    if max([config.temperature, *config.zoneTemperatures, *(s.temperature for s in config.schedule)]) > 1300.0:
        _add_issue("WINDOW_HIGH_T_ABOVE_1300C", "炉温高于 1300 °C（1300–1450 °C M6 高温扩展区），烟炱成核与热炉壁碳消耗风险显著升高，需结合高温盲测与碳守恒审计解释。")
    if not 20 <= config.pressure <= 30:
        _add_issue("WINDOW_PRESSURE_RANGE", "总压超出文献案例 20–30 kPa。")
    if not 88 <= initial_porosity_pct <= 93:
        _add_issue("WINDOW_POROSITY_RANGE", "初始孔隙率超出文献案例 88–93%。")
    if config.hours > 144:
        _add_issue("WINDOW_DURATION_RANGE", "运行时长超出文献案例最长 144 h。")
    if (
        (solver_mode_used == "3d" or config.solverMode == "3d")
        and config.heatingMode == "resistance"
        and arrangement is not None
        and not any(item.role == "heater" for item in arrangement)
        and not uses_m10_3d_bare_wall_heating(config)
    ):
        _add_issue("WINDOW_3D_RESISTANCE_NO_HEATER", '三维电阻加热自定义装配缺少 role="heater" 加热体，温场未达到工艺设定温度。')
    if window_issues:
        accuracy_statement += " 工况超出内置文献案例覆盖范围，文献外推仅供趋势分析。"
    benzinger_applicable = (
        config.gas == "methane"
        and config.heatingMode == "resistance"
        and 1075.0 <= config.temperature <= 1125.0
        and 18.0 <= config.pressure <= 22.0
        and 86.0 <= initial_porosity_pct <= 90.0
        and 96.0 <= config.hours <= 144.0
        and config.thickness <= 25.0
    )
    if benzinger_applicable and final_porosity_pct is not None:
        lo, hi = 14.5, 19.9
        status = "within-envelope" if lo <= final_porosity_pct <= hi else ("below-envelope" if final_porosity_pct < lo else "above-envelope")
        literature_checks.append({
            "benchmarkId": "benzinger1999-methane-felt-envelope",
            "status": status,
            "finalPorosityPct": round(float(final_porosity_pct), 2),
            "expectedRangePct": [lo, hi],
            "caveat": "宽泛端点包络，不是严格复现；原文炉膛几何、流量和完整增重曲线未完整输入",
        })
    return {
        "quantitativeStatus": quantitative_status,
        "kineticScale": config.kineticScale,
        "kineticScaleSource": source,
        "accuracyStatement": accuracy_statement,
        "windowIssues": window_issues,
        "windowIssueCodes": window_issue_codes,
        "windowIssueEntries": window_issue_entries,
        "literatureConfidence": "trend-only" if window_issues else "within-case-envelope",
        "literatureChecks": literature_checks,
        "requiredForPaperReproduction": [
            "炉膛与装填几何、碳毡尺寸和初始密度",
            "温度/压力/碳源分数/载气/标准流量及是否脉冲或变压",
            "增重曲线或至少终点密度/孔隙率",
            "气体流量标况定义与论文单位换算",
        ],
    }


class CampaignProvenance(BaseModel):
    model_config = ConfigDict(extra="ignore")

    facility: Optional[str] = Field(default=None, max_length=120)
    furnaceModel: Optional[str] = Field(default=None, max_length=120)
    gasFlowBasis: Optional[str] = Field(default=None, max_length=80)
    units: Optional[str] = Field(default=None, max_length=160)
    measurementMethod: Optional[str] = Field(default=None, max_length=160)
    operatorOrCitation: Optional[str] = Field(default=None, max_length=160)
    missingItems: list[str] = Field(default_factory=list, max_length=32)
    duplicateCheck: Optional[str] = Field(default=None, max_length=200)


class LayerObservations(Observations):
    finalLayerDensities: list[float] = Field(default_factory=list, max_length=128)
    specimenIds: list[str] = Field(default_factory=list, max_length=64)
    batchId: Optional[str] = Field(default=None, max_length=80)
    furnaceId: Optional[str] = Field(default=None, max_length=64)
    measurementMethod: Optional[str] = Field(default=None, max_length=160)
    uncertaintyNotes: Optional[str] = Field(default=None, max_length=240)

    @model_validator(mode="after")
    def check_measurements(self) -> "LayerObservations":
        if (self.config.schedule or self.finalLayerDensities) and max(p.timeHours for p in self.points) > self.config.hours:
            raise ValueError("观测时间不能超过炉次时长")
        if any(s.targetMeanDensity is not None for s in self.config.schedule):
            raise ValueError("标定需要确定的炉次时长，不能启用目标密度提前停机")
        if any(not 0 < density <= 3 for density in self.finalLayerDensities):
            raise ValueError("分层密度应在 (0, 3] g/cm³ 内")
        if self.finalLayerDensities:
            initial_porosity = max(0.0, 1.0 - self.config.initialDensity / max(self.config.fiberDensity, 1.0e-9))
            max_bulk_density = self.config.initialDensity + self.config.pyrocarbonDensity * max(initial_porosity - EPS_CLOSED, 0.0)
            if any(density < self.config.initialDensity - 1.0e-9 for density in self.finalLayerDensities):
                raise ValueError("分层密度低于初始密度，物理上不可用于增密标定")
            if any(density > max_bulk_density + 1.0e-9 for density in self.finalLayerDensities):
                raise ValueError("分层密度超过求解器在 6% 闭口残余孔隙率下可达到的致密化上限")
            if not self.config.feltMesh and self.arrangement is None:
                expected_layers = layer_count(self.config)
                explicit_layers = (
                    "layout" in self.config.model_fields_set
                    or "layers" in self.config.model_fields_set
                )
                if len(self.finalLayerDensities) > expected_layers or (
                    (explicit_layers or len(self.finalLayerDensities) != 1)
                    and len(self.finalLayerDensities) != expected_layers
                ):
                    raise ValueError(
                        f"分层密度数量 ({len(self.finalLayerDensities)}) 与装填配置层数 ({expected_layers}) 不匹配"
                    )
        return self


class FurnaceRun(LayerObservations):
    runId: str = Field(min_length=1, max_length=80, pattern=r"^\S+$")


def _canonical_run_fingerprint(run: LayerObservations) -> str:
    payload = {
        "config": run.config.model_dump(),
        "points": [p.model_dump() for p in run.points],
        "finalLayerDensities": [round(float(x), 8) for x in run.finalLayerDensities],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class MultiCalibrationRequest(CalibrationRequest, LayerObservations):
    schemaVersion: Optional[str] = Field(default=None, max_length=32)
    campaignId: Optional[str] = Field(default=None, max_length=80)
    isSynthetic: bool = False
    provenance: Optional[CampaignProvenance] = None
    runId: str = Field(default="primary", min_length=1, max_length=80, pattern=r"^\S+$")
    trainingRuns: list[FurnaceRun] = Field(default_factory=list, max_length=12)
    holdoutRuns: list[FurnaceRun] = Field(default_factory=list, max_length=16)
    fitActivationScale: bool = True
    fitPyrocarbonDensity: bool = True
    fitHydrogenInhibition: bool = False
    fitAxialDiffusivity: bool = False
    regWeight: float = Field(default=1.0e-2, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def check_split(self) -> "MultiCalibrationRequest":
        train_runs: list[LayerObservations] = [self, *self.trainingRuns]
        holdout_runs: list[LayerObservations] = list(self.holdoutRuns)
        all_runs = train_runs + holdout_runs

        # 1. Case- and whitespace-insensitive runId uniqueness
        norm_ids = [r.runId.strip().lower() for r in all_runs]  # type: ignore[attr-defined]
        if len(set(norm_ids)) != len(norm_ids):
            raise ValueError("训练与盲测炉次编号不能重复（忽略大小写与空白）")

        # 2. Cross-split specimenIds leakage check
        train_specs = {s.strip().lower() for r in train_runs for s in r.specimenIds if s.strip()}
        holdout_specs = {s.strip().lower() for r in holdout_runs for s in r.specimenIds if s.strip()}
        overlap_specs = sorted(train_specs & holdout_specs)
        if overlap_specs:
            raise ValueError("训练与盲测炉次存在重复试样编号（数据泄漏）: " + ", ".join(overlap_specs))

        # 3. Cross-split batchId leakage check
        train_batches = {r.batchId.strip().lower() for r in train_runs if r.batchId and r.batchId.strip()}
        holdout_batches = {r.batchId.strip().lower() for r in holdout_runs if r.batchId and r.batchId.strip()}
        overlap_batches = sorted(train_batches & holdout_batches)
        if overlap_batches:
            raise ValueError("训练与盲测炉次存在重复炉批号（数据泄漏）: " + ", ".join(overlap_batches))

        # 4. Identical (config, points, finalLayerDensities) fingerprint across splits
        train_fps = {_canonical_run_fingerprint(r) for r in train_runs}
        for r in holdout_runs:
            if _canonical_run_fingerprint(r) in train_fps:
                raise ValueError(f"训练与盲测炉次存在完全相同的工况与观测指纹（数据泄漏）: {r.runId}")  # type: ignore[attr-defined]

        # 5. Cross-split physics consistency (gas, microstructureModel, kineticsModel, wallReactionMode)
        base_sig = (
            self.config.gas,
            self.config.microstructureModel,
            self.config.kineticsModel,
            self.config.wallReactionMode,
        )
        for r in all_runs[1:]:
            sig = (
                r.config.gas,
                r.config.microstructureModel,
                r.config.kineticsModel,
                r.config.wallReactionMode,
            )
            if sig != base_sig:
                raise ValueError("多炉次标定的训练与盲测炉次必须使用一致的气源、微结构模型与动力学模型")

        return self


def fit_multi_parameters(
    request: MultiCalibrationRequest,
    sim_runner: Optional[SimRunner] = None,
    cancel_event: Optional[threading.Event] = None,
    raw_payload: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Share material parameters across training runs; score held-out runs only after fitting."""
    from .intake_audit import audit_campaign_intake

    if sim_runner is None:
        from .solver_coupled import run_simulation

        def default_runner(cfg: Config, arr: Optional[list[ArrangementObject]], ce: Optional[threading.Event]) -> dict[str, Any]:
            return run_simulation(cfg, arr, cancel_event=ce)

        sim_runner = default_runner

    names = ["kineticScale"]
    initial = [float(request.config.kineticScale)]
    bounds: list[tuple[float, float]] = [(request.minScale, request.maxScale)]
    if request.fitActivationScale:
        names.append("surfaceActivationScale")
        initial.append(float(request.config.surfaceActivationScale))
        bounds.append((0.85, 1.15))
    if request.fitPyrocarbonDensity:
        names.append("pyrocarbonDensity")
        initial.append(float(request.config.pyrocarbonDensity))
        bounds.append((1.55, 2.20))

    if request.fitHydrogenInhibition:
        names.append("hydrogenInhibitionScale")
        initial.append(request.config.hydrogenInhibitionScale)
        bounds.append((0.1, 10.0))
    if request.fitAxialDiffusivity:
        names.append("diffusivityAxial")
        initial.append(request.config.diffusivityAxial)
        bounds.append((0.05, 3.0))

    training = [request, *request.trainingRuns]

    # Cache safe surrogate resolution per training run so thin preforms never lose porous volume on fast grid
    surrogate_res_cache: dict[str, str] = {}

    def _safe_surrogate_resolution(run: FurnaceRun | MultiCalibrationRequest, raw_cfg: dict[str, Any]) -> str:
        if run.runId in surrogate_res_cache:
            return surrogate_res_cache[run.runId]
        for candidate in ("fast", "standard", "fine"):
            trial = Config(**{**raw_cfg, "gridResolution": candidate})
            if _resolved_porous_volume_m3(trial, run.arrangement) > 1.0e-12:
                surrogate_res_cache[run.runId] = candidate
                return candidate
        raise ValueError(f"{run.runId} 即使 fine 网格也无法解析有效碳毡体积，请检查装填几何或样品尺寸")

    def evaluate(run: FurnaceRun | MultiCalibrationRequest, patch: dict[str, float], *, inverse=False):
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("多参数标定已中止")
        raw = run.config.model_dump()
        if not run.config.schedule and not run.finalLayerDensities:
            raw["hours"] = max(p.timeHours for p in run.points)
        if inverse and request.useFastSurrogate:
            res_choice = _safe_surrogate_resolution(run, raw)
            raw["gridResolution"] = res_choice
            if res_choice == "fast":
                raw["macroSteps"] = min(4, run.config.macroSteps)
        cfg = Config(**{**raw, **patch})
        arr = run.arrangement if run.arrangement is not None else generate_arrangement(cfg)
        sim = sim_runner(cfg, arr, cancel_event)
        if sim["frames"][-1]["time"] < max(p.timeHours for p in run.points) - 1e-9:
            raise ValueError(f"{run.runId} 观测时间超出仿真范围")
        _, rows, _, _, errors = _cost_and_rows(sim, run.points)
        keep = [p.timeHours > 0 for p in run.points]
        weights = np.array([p.weight for p in run.points])[keep]
        errors = errors[keep]
        diag = sim.get("diagnostics", {})
        audit = diag.get("numericalAudit")
        flow_passed = audit["maxFlowImbalancePct"] < 5 if audit else diag.get("converged")
        sc = (audit or {}).get("speciesConvergence") or {}
        species_failed = int(sc.get("failedSteps", 0)) if sc else 0
        species_converged = sc.get("speciesConverged") if sc else None
        species_ok = (species_failed == 0 and species_converged is not False) if audit is not None else diag.get("converged")
        carbon_imb = (audit or {}).get("carbonImbalancePct")
        carbon_limit = float((audit or {}).get("carbonLimitPct", CARBON_LIMIT_PCT))
        carbon_ok = (
            (carbon_imb is None or abs(float(carbon_imb)) <= carbon_limit)
            if audit is not None
            else diag.get("converged")
        )
        if inverse and flow_passed is False:
            raise ValueError(f"{run.runId} 训练炉次流量平衡未达标")
        result = {
            "runId": run.runId,
            "points": rows,
            "gridResolution": cfg.gridResolution,
            "meanAbsGainErrorPct": float(np.mean(np.abs(errors))) * 100,
            "flowBalancePassed": flow_passed,
            "speciesConverged": species_converged,
            "speciesFailedSteps": species_failed,
            "carbonImbalancePct": carbon_imb,
            "speciesOk": species_ok,
            "carbonOk": carbon_ok,
            "audit": audit,
        }
        observed = run.finalLayerDensities
        if observed and not inverse:
            layers = sim["frames"][-1]["layerStats"]
            if len(layers) != len(observed) or any(layer["volume"] <= 0 for layer in layers):
                raise ValueError(f"{run.runId} 分层数据与网格解析的装填层不匹配")
            delta = np.array([layer["mean"] for layer in layers]) - observed
            result.update(layerDensityErrors=delta.tolist(), layerDensityRMSE=float(np.sqrt(np.mean(delta**2))))
        return errors * np.sqrt(weights), result

    def eval_residuals(vec: np.ndarray) -> np.ndarray:
        patch = dict(zip(names, map(float, vec)))
        return np.concatenate([evaluate(run, patch, inverse=True)[0] for run in training])

    fitted = multi_param_regularized_calibration(
        eval_residuals,
        np.array(initial, dtype=np.float64),
        bounds,
        reg_weight=request.regWeight,
        max_iters=request.maxEvaluations,
    )
    param_map = dict(zip(names, fitted["params"]))
    identifiable = fitted["jacobianRank"] == len(names) and fitted["observations"] > len(names)
    train_results = [evaluate(run, param_map)[1] for run in training]
    holdout_results = [evaluate(run, param_map)[1] for run in request.holdoutRuns]
    usable = (
        identifiable
        and fitted["converged"]
        and all(
            bool(r["flowBalancePassed"]) and bool(r["speciesOk"]) and bool(r["carbonOk"])
            for r in train_results
        )
    )
    ci_map = dict(zip(names, fitted["ci95"])) if usable else None
    source = "multi-calibrated" if len(names) > 1 else "calibrated"
    calibrated_cfg = Config(**{
        **request.config.model_dump(), **param_map,
        "kineticScaleSource": source if usable else "manual",
        "kineticScaleModelVersion": KINETIC_MODEL_VERSION,
    })
    intake_audit = audit_campaign_intake(request, raw_dict=raw_payload, locale="zh-CN")
    return {
        "status": "ok",
        "parameters": param_map,
        "training": train_results,
        "holdout": holdout_results,
        "jacobianRank": fitted["jacobianRank"],
        "observations": fitted["observations"],
        "identifiable": identifiable,
        "ci95": ci_map,
        "rmseNormalized": fitted["rmse"],
        "iterations": fitted["iterations"],
        "converged": fitted["converged"],
        "calibratedConfig": calibrated_cfg.model_dump(),
        "intakeAudit": intake_audit,
    }


LITERATURE_ENVELOPES: list[dict[str, Any]] = [
    {
        "id": "benzinger1999-methane-felt-envelope",
        "title": "Benzinger & Hüttinger 1999 甲烷 CVI 碳毡端点包络",
        "evidenceLevel": "abstract-checked; envelope-only",
        "conditions": {
            "temperatureC": 1100.0,
            "pressureKPa": 20.0,
            "initialPorosityPct": 88.0,
            "feltThicknessMm": 20.0,
            "durationHours": [96.0, 144.0],
            "gas": "methane or methane/hydrogen",
        },
        "observed": {"finalPorosityPctRange": [14.5, 19.9]},
        "use": "只能作为宽泛物理包络检查；缺少原文炉膛几何、流量、装填方向和完整增重曲线，不能算作严格论文复现",
    },
    {
        "id": "hu2022-ecvi-rate-envelope",
        "title": "Hu 等 2022 直接通电 E-CVI 初期速率与活化能",
        "evidenceLevel": "abstract-checked; mode-restricted",
        "conditions": {
            "heatingMode": "ecvi",
            "temperatureC": [700.0, 750.0, 800.0, 850.0],
            "initialRateNmPerS": [8.7, 11.5, 16.5, 22.7],
            "apparentActivationEnergyKJPerMol": 57.9,
        },
        "use": "仅用于直接通电 E-CVI 模式的温度趋势合理性检查；不可换算为普通等温 CVI 的体密度增长",
    },
]
