from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import ArrangementObject, Config, KINETIC_MODEL_VERSION, generate_arrangement
from .p0_physics import multi_param_regularized_calibration
from .geometry import build_3d_grid, build_axisymmetric_grid, is_axisymmetric_case
from .materials import EPS_CLOSED
from .runtime import SimulationCancelledError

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


def simulation_validation_metadata(config: Config, final_porosity_pct: Optional[float] = None) -> dict[str, Any]:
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
    window_issues = []
    if config.schedule:
        window_issues.append("内置文献验证采用恒定工况，分段时间表需独立验证。")
    if config.feltMesh:
        window_issues.append("导入几何需独立进行网格和实验验证。")
    if config.radiationMode == "surface":
        window_issues.append("面对面辐射采用透明气体和等温炉壁，需要独立热场验证。")
    if config.couplingMode == "two-scale":
        window_issues.append("两尺度模型固定反应器气场，需验证增密反馈及平板厚度方向剖面。")
    if config.poreDiameterLogStd:
        window_issues.append("双孔径扩散需要孔径分布测量和独立增密实验验证。")
    if config.hydrogenSiteSaturation == "local":
        window_issues.append("局部温氢饱和模型以 Li、Tang 等数据开发，含反应生成的氢气。温度修正仅在 1343–1398 K 内变化，未经独立验证。")
    elif config.hydrogenSiteSaturation:
        window_issues.append("氢气双位点模型使用 Li 径向数据开发，不是独立验证；入口 H₂/CH₄ 超过 0.5 时位点比例不再增加。")
    elif config.textureDensityCoupling:
        window_issues.append("局部织构与热解碳密度的关系需独立测量。")
    if config.microstructureModel == "ts-bosanquet":
        window_issues.append("已启用 M3 试算微结构模型 (ts-bosanquet)：采用 Tomadakis–Sotirchos (1993) / Vignoles (2007) Table I 分离 (τ_b, τ_K) Bosanquet 扩散与 Tomadakis–Robertson (2005) 渗透率，不计入固定 CVI-7/1 验收。")
    elif config.microstructureModel == "rikvold-stell-ts":
        window_issues.append("已启用实验性 M3/M4 微结构模型 (rikvold-stell-ts)：采用 Rikvold–Stell (1985) / Coindreau–Vignoles (2005) 解析比表面积、TS/TR 输运与 M4-P2 逾渗一致光滑闭孔（band=0.04）；4 宏步等粗时间步建议配合 substepConservationMode 消除子步碳漂移，不计入固定 CVI-7/1 验收。")
    if config.microstructureModel != "legacy" and config.fiberOrientation != "isotropic":
        window_issues.append(f"M3 微结构已启用定向纤维取向张量 ({config.fiberOrientation})，需结合预制体铺层/缠绕结构独立校核。")
    if config.kineticsModel == "m3-lh-saturated":
        window_issues.append("已启用 M3 试算动力学模型 (m3-lh-saturated / F1)：采用单活性位点 Langmuir–Hinshelwood 氢抑制 (K_H2=4.0 m³/mol) 与壁面饱和 CH₄ 活化 (S_sat=2.5×10⁴ m⁻¹)，不计入固定 CVI-7/1 验收。")
    elif config.kineticsModel == "m3-lh-pathway":
        window_issues.append("已启用 M3 试算动力学模型 (m3-lh-pathway / F4)：采用竞争单活性位点 LH 抑制 (K_H2=3.8, K_HC=2.5 m³/mol)、壁面饱和 CH₄ 活化 (S_sat=1.8×10⁴ m⁻¹) 与 Cantera GRI-3.0 1% C₂H₄ (0.2 s, y_C2H2=1.0) 碳氢守恒路径，不计入固定 CVI-7/1 验收。")
    if config.thermalBoundaryMode != "legacy":
        window_issues.append("已启用 M4 热边界模式 (danckwerts-pid)：采用 Danckwerts 入口对流焓边界、不透明界面基体导热及热区控温 PID（并将薄壁圆筒 subgrid 阈值对齐至 wall < dx），不计入固定 CVI-7/1 验收。")
    if config.substepConservationMode != "legacy-frozen":
        window_issues.append(f"已启用 M4 子步守恒模式 ({config.substepConservationMode})：在宏步子步积分中按实际固相沉积增量修正出口碳通量并保留瞬时物种 PDE 残差，不计入固定 CVI-7/1 验收。")
    if config.textureDensityModel != "legacy":
        window_issues.append("已启用 M4 Zhang (2002) 织构-密度耦合模型 (zhang2002-h2-ch4)：仅验证适用于 ~1050–1120 °C、15–35 kPa 的中温中压甲烷 ICVI 窗口（Jeong 2019 盲测在 1200 °C / 1.33 kPa 低压高温下存在 HT/LT 织构反转），不计入固定 CVI-7/1 验收。")
    if config.molarExpansionFlow:
        window_issues.append("已启用实验性 M4 化学摩尔膨胀 / Stefan 流 (molarExpansionFlow)：在连续性方程注入 Darcy-逾渗门控的净摩尔源项并执行外层流场-组分 Picard 耦合（耗时约增加 3.5×，且停留时间缩短可能改变 7.1% Vf 轴向拟合），不计入固定 CVI-7/1 验收。")
    if config.kineticsModel != "legacy" and config.textureDensityCoupling:
        if config.textureDensityModel == "zhang2002-h2-ch4":
            window_issues.append("已显式叠加 M3 动力学与 M4 Zhang (2002) 织构-密度耦合（探索性试算，仅限 ~1050–1120 °C, 15–35 kPa 甲烷 ICVI 窗口）。")
        else:
            window_issues.append("已显式叠加 M3 动力学与织构-密度耦合（非默认组合，仅用于探索性试算；现有织构关系在纯 CH₄ 工况下会低估热解碳密度）。")
    if config.mechanismYaml:
        window_issues.append("导入机理改变了均相反应，现有文献标定窗口需要重新验证。")
    if any(factor != 1.0 for factor in (config.permeabilityRadial, config.permeabilityAxial, config.diffusivityRadial, config.diffusivityAxial)):
        window_issues.append("定向渗透率和扩散倍率需要独立材料试验校验。")
    if config.gas != "methane" or config.heatingMode != "resistance":
        window_issues.append("定量案例覆盖电阻加热下的甲烷 CVI。")
    if not 1070 <= config.temperature <= 1100:
        window_issues.append("炉温超出文献案例 1070–1100 °C。")
    if not 20 <= config.pressure <= 30:
        window_issues.append("总压超出文献案例 20–30 kPa。")
    if not 88 <= initial_porosity_pct <= 93:
        window_issues.append("初始孔隙率超出文献案例 88–93%。")
    if config.hours > 144:
        window_issues.append("运行时长超出文献案例最长 144 h。")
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
        "literatureConfidence": "trend-only" if window_issues else "within-case-envelope",
        "literatureChecks": literature_checks,
        "requiredForPaperReproduction": [
            "炉膛与装填几何、碳毡尺寸和初始密度",
            "温度/压力/碳源分数/载气/标准流量及是否脉冲或变压",
            "增重曲线或至少终点密度/孔隙率",
            "气体流量标况定义与论文单位换算",
        ],
    }


class LayerObservations(Observations):
    finalLayerDensities: list[float] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def check_measurements(self) -> "LayerObservations":
        if (self.config.schedule or self.finalLayerDensities) and max(p.timeHours for p in self.points) > self.config.hours:
            raise ValueError("观测时间不能超过炉次时长")
        if any(s.targetMeanDensity is not None for s in self.config.schedule):
            raise ValueError("标定需要确定的炉次时长，不能启用目标密度提前停机")
        if any(not 0 < density <= 3 for density in self.finalLayerDensities):
            raise ValueError("分层密度应在 (0, 3] g/cm³ 内")
        return self


class FurnaceRun(LayerObservations):
    runId: str = Field(min_length=1, max_length=80, pattern=r"^\S+$")


class MultiCalibrationRequest(CalibrationRequest, LayerObservations):
    runId: str = Field(default="primary", min_length=1, max_length=80, pattern=r"^\S+$")
    trainingRuns: list[FurnaceRun] = Field(default_factory=list, max_length=3)
    holdoutRuns: list[FurnaceRun] = Field(default_factory=list, max_length=4)
    fitActivationScale: bool = True
    fitPyrocarbonDensity: bool = True
    fitHydrogenInhibition: bool = False
    fitAxialDiffusivity: bool = False
    regWeight: float = Field(default=1.0e-2, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def check_split(self) -> "MultiCalibrationRequest":
        ids = [self.runId, *(r.runId for r in self.trainingRuns + self.holdoutRuns)]
        if len(set(ids)) != len(ids):
            raise ValueError("训练与盲测炉次编号不能重复")
        return self


def fit_multi_parameters(
    request: MultiCalibrationRequest,
    sim_runner: Optional[SimRunner] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Share material parameters across training runs; score held-out runs only after fitting."""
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

    def evaluate(run: FurnaceRun | MultiCalibrationRequest, patch: dict[str, float], *, inverse=False):
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("多参数标定已中止")
        raw = run.config.model_dump()
        if not run.config.schedule and not run.finalLayerDensities:
            raw["hours"] = max(p.timeHours for p in run.points)
        if inverse and request.useFastSurrogate:
            raw.update(gridResolution="fast", macroSteps=min(4, run.config.macroSteps))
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
        if inverse and flow_passed is False:
            raise ValueError(f"{run.runId} 训练炉次流量平衡未达标")
        result = {
            "runId": run.runId, "points": rows, "gridResolution": cfg.gridResolution,
            "meanAbsGainErrorPct": float(np.mean(np.abs(errors))) * 100,
            "flowBalancePassed": flow_passed, "audit": audit,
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
    usable = identifiable and fitted["converged"] and all(r["flowBalancePassed"] for r in train_results)
    ci_map = dict(zip(names, fitted["ci95"])) if usable else None
    source = "multi-calibrated" if len(names) > 1 else "calibrated"
    calibrated_cfg = Config(**{
        **request.config.model_dump(), **param_map,
        "kineticScaleSource": source if usable else "manual",
        "kineticScaleModelVersion": KINETIC_MODEL_VERSION,
    })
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
