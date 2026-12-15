"""Factory Digital Twin: PLC furnace log ingestion, QC density replay, and multi-parameter calibration flywheel."""

from __future__ import annotations

import csv
import io
import math
import threading
from typing import Any, Callable, Optional
import numpy as np
from pydantic import BaseModel, Field

from .config import ArrangementObject, Config, ProcessSegment
from .twin_store import TwinStore, get_twin_store


class PlcParseRequest(BaseModel):
    csvText: str = Field(min_length=1, max_length=200_000)
    maxSegments: int = Field(default=6, ge=1, le=8)


class TwinReplayRequest(BaseModel):
    name: str = Field(default="工业炉次复盘", max_length=80)
    furnaceId: str = Field(default="CVI-01", max_length=48)
    config: Config
    arrangement: Optional[list[ArrangementObject]] = None
    plcCsv: str = Field(min_length=1, max_length=200_000)
    qcCsv: str = Field(default="", max_length=50_000)
    calibrate: bool = False
    saveToArchive: bool = True
    notes: str = Field(default="", max_length=500)


def parse_plc_csv(csv_text: str, max_segments: int = 6) -> dict[str, Any]:
    """Parse industrial furnace PLC CSV into piecewise ProcessSegments + telemetry summary.

    Accepted columns (case-insensitive):
      time_h (or time), temp_C (or temp_zone1_C..temp_zone3_C), pressure_kPa, flow_SLM, ch4_pct (optional)
    """
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("PLC 日志缺少表头行")
    norm_rows: list[dict[str, float]] = []
    zone_deltas: list[float] = []

    for row in reader:
        lower = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        t_raw = lower.get("time_h") or lower.get("time") or lower.get("hours")
        if not t_raw:
            continue
        t_h = float(t_raw)
        zones = [
            float(lower[k])
            for k in ("temp_zone1_c", "temp_zone2_c", "temp_zone3_c", "t1", "t2", "t3")
            if k in lower and lower[k] != ""
        ]
        if zones:
            temp_c = float(np.mean(zones))
            zone_deltas.append(float(max(zones) - min(zones)))
        else:
            temp_raw = lower.get("temp_c") or lower.get("temperature") or lower.get("temp")
            if not temp_raw:
                raise ValueError("PLC 日志缺少温度列 (temp_C 或 temp_zone1_C..3)")
            temp_c = float(temp_raw)
        p_kpa = float(lower.get("pressure_kpa") or lower.get("pressure") or 10.0)
        flow = float(lower.get("flow_slm") or lower.get("flow") or 15.0)
        ch4_raw = lower.get("ch4_pct") or lower.get("fraction") or ""
        entry = {"time_h": t_h, "temp_c": temp_c, "pressure_kpa": p_kpa, "flow_slm": flow}
        if ch4_raw != "":
            entry["ch4_pct"] = float(ch4_raw)
        norm_rows.append(entry)

    if len(norm_rows) < 2:
        raise ValueError("PLC 日志至少需要 2 行有效时间点数据")
    norm_rows.sort(key=lambda r: r["time_h"])
    total_h = max(0.01, norm_rows[-1]["time_h"] - norm_rows[0]["time_h"])

    # Compress time series into up to max_segments piecewise ProcessSegments
    n_seg = max(1, min(max_segments, len(norm_rows) - 1))
    edges = np.linspace(0, len(norm_rows) - 1, n_seg + 1)
    segments: list[ProcessSegment] = []
    for i in range(n_seg):
        i0 = int(round(edges[i]))
        i1 = max(i0 + 1, int(round(edges[i + 1])))
        chunk = norm_rows[i0 : i1 + 1]
        dt = max(0.01, chunk[-1]["time_h"] - chunk[0]["time_h"])
        t_start, t_end = chunk[0]["temp_c"], chunk[-1]["temp_c"]
        is_ramp = abs(t_end - t_start) >= 15.0
        target_t = max(800.0, min(1300.0, t_end if is_ramp else float(np.mean([r["temp_c"] for r in chunk]))))
        mean_p = max(1.0, min(100.0, float(np.mean([r["pressure_kpa"] for r in chunk]))))
        mean_flow = max(0.1, min(100.0, float(np.mean([r["flow_slm"] for r in chunk]))))
        fracs = [r["ch4_pct"] for r in chunk if "ch4_pct" in r]
        gas_frac = max(0.0, min(100.0, float(np.mean(fracs)))) if fracs else None
        segments.append(
            ProcessSegment(
                hours=round(dt, 3),
                temperature=round(target_t, 1),
                pressure=round(mean_p, 2),
                flow=round(mean_flow, 2),
                ramp=is_ramp,
                gasFraction=round(gas_frac, 1) if gas_frac is not None else None,
            )
        )

    return {
        "segments": [s.model_dump() for s in segments],
        "summary": {
            "rowCount": len(norm_rows),
            "totalHours": round(total_h, 2),
            "peakTempC": round(max(r["temp_c"] for r in norm_rows), 1),
            "meanFlowSlm": round(float(np.mean([r["flow_slm"] for r in norm_rows])), 2),
            "zoneDeltaMaxC": round(max(zone_deltas) if zone_deltas else 0.0, 1),
            "segmentCount": len(segments),
        },
    }


def parse_qc_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse per-layer QC density measurements (`layer, density_gcm3`)."""
    if not csv_text.strip():
        return []
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        return []
    out: list[dict[str, Any]] = []
    for row in reader:
        lower = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        layer_raw = lower.get("layer") or lower.get("层") or ""
        dens_raw = lower.get("density_gcm3") or lower.get("density") or lower.get("密度") or ""
        if not layer_raw or not dens_raw:
            continue
        out.append({"layer": int(layer_raw), "densityGcm3": float(dens_raw)})
    return out


def _evaluate_qc_error(sim: dict[str, Any], qc_rows: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    last = sim["frames"][-1]
    layer_stats = last.get("layerStats") or []
    rows: list[dict[str, Any]] = []
    errs: list[float] = []
    obs_vals: list[float] = []
    for qc in qc_rows:
        idx = qc["layer"] - 1
        pred = float(layer_stats[idx]["mean"]) if 0 <= idx < len(layer_stats) else float(last["mean"])
        obs = float(qc["densityGcm3"])
        err = pred - obs
        errs.append(err)
        obs_vals.append(obs)
        rows.append({
            "label": f"碳毡第 {qc['layer']} 层",
            "predicted": round(pred, 4),
            "observed": round(obs, 4),
            "error": round(err, 4),
        })
    if not errs:
        return {"mae": 0.0, "rmse": 0.0, "biasPct": 0.0}, rows
    arr = np.array(errs, dtype=np.float64)
    mae = float(np.mean(np.abs(arr)))
    rmse = float(np.sqrt(np.mean(arr ** 2)))
    mean_obs = max(float(np.mean(obs_vals)), 1e-6)
    bias_pct = float(np.mean(arr) / mean_obs * 100.0)
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "biasPct": round(bias_pct, 2)}, rows


def replay_furnace_run(
    req: TwinReplayRequest,
    sim_runner: Callable[[Config, Optional[list[ArrangementObject]], Optional[threading.Event]], dict[str, Any]],
    store: Optional[TwinStore] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Replay a real furnace PLC run, compare against QC layer densities, and optionally calibrate."""
    parsed = parse_plc_csv(req.plcCsv)
    segments = [ProcessSegment(**s) for s in parsed["segments"]]
    qc_rows = parse_qc_csv(req.qcCsv)

    replay_cfg = Config(
        **{
            **req.config.model_dump(),
            "inletControlMode": "flow",
            "inletVelocityMs": None,
            "schedule": [s.model_dump() for s in segments],
            "hours": round(sum(s.hours for s in segments), 3),
            "temperature": segments[0].temperature,
            "pressure": segments[0].pressure,
            "flow": segments[0].flow,
        }
    )
    sim = sim_runner(replay_cfg, req.arrangement, cancel_event)
    metrics, comparison_rows = _evaluate_qc_error(sim, qc_rows)

    suggested_cal: Optional[dict[str, float]] = None
    if req.calibrate and qc_rows:
        # Lightweight 2D coordinate/pattern search over (kineticScale, pyrocarbonDensity)
        best_k = float(replay_cfg.kineticScale)
        best_pyc = float(replay_cfg.pyrocarbonDensity)
        best_rmse = metrics["rmse"]
        for k_cand in (best_k * 0.7, best_k * 0.85, best_k * 1.15, best_k * 1.35):
            k_clamped = max(0.05, min(20.0, k_cand))
            cand_cfg = replay_cfg.model_copy(update={"kineticScale": k_clamped, "gridResolution": "fast"})
            cand_sim = sim_runner(cand_cfg, req.arrangement, cancel_event)
            cand_m, _ = _evaluate_qc_error(cand_sim, qc_rows)
            if cand_m["rmse"] < best_rmse:
                best_rmse = cand_m["rmse"]
                best_k = k_clamped
        for pyc_cand in (1.75, 1.95, 2.10):
            cand_cfg = replay_cfg.model_copy(
                update={"kineticScale": best_k, "pyrocarbonDensity": pyc_cand, "gridResolution": "fast"}
            )
            cand_sim = sim_runner(cand_cfg, req.arrangement, cancel_event)
            cand_m, _ = _evaluate_qc_error(cand_sim, qc_rows)
            if cand_m["rmse"] < best_rmse:
                best_rmse = cand_m["rmse"]
                best_pyc = pyc_cand
        suggested_cal = {
            "kineticScale": round(best_k, 3),
            "pyrocarbonDensity": round(best_pyc, 3),
            "improvedRmse": round(best_rmse, 4),
        }

    run_id: Optional[str] = None
    if req.saveToArchive:
        active_store = store or get_twin_store()
        run_id = active_store.save_run(
            name=req.name,
            furnace_id=req.furnaceId,
            config=replay_cfg.model_dump(),
            plc_summary=parsed["summary"],
            qc_rows=qc_rows,
            replay_metrics=metrics,
            calibrated_scale=suggested_cal["kineticScale"] if suggested_cal else replay_cfg.kineticScale,
            notes=req.notes,
        )

    return {
        "runId": run_id,
        "plcSummary": parsed["summary"],
        "metrics": metrics,
        "rows": comparison_rows,
        "suggestedCalibration": suggested_cal,
        "simulation": sim,
    }
