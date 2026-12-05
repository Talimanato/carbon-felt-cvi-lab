from __future__ import annotations

import threading
from typing import Any, Callable, Optional
import numpy as np

from .config import ArrangementObject, Config, SweepRequest, generate_arrangement
from .runtime import SimulationCancelledError
from .solver_coupled import run_simulation

GEOMETRIC_PARAMS = {"thickness", "gap"}


def run_parameter_sweep(
    request: SweepRequest,
    progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    sim_runner: Optional[
        Callable[[Config, Optional[list[ArrangementObject]], Optional[threading.Event]], dict[str, Any]]
    ] = None,
) -> dict:
    values = np.linspace(request.minValue, request.maxValue, request.steps).tolist()
    points: list[dict] = []

    for idx, val in enumerate(values):
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("参数扫描已中止")

        raw = request.config.model_dump()
        raw[request.parameter] = float(val)
        raw["gridResolution"] = "fast"
        raw["macroSteps"] = min(6, max(4, request.config.macroSteps))
        cfg = Config(**raw)

        arr = (
            generate_arrangement(cfg)
            if (request.parameter in GEOMETRIC_PARAMS or request.arrangement is None)
            else request.arrangement
        )
        if sim_runner is not None:
            sim = sim_runner(cfg, arr, cancel_event)
        else:
            sim = run_simulation(cfg, arr, cancel_event=cancel_event)
        diag = sim["diagnostics"]
        last_frame = sim["frames"][-1]
        pt = {
            "value": round(float(val), 4),
            "meanDensity": round(last_frame["mean"], 4),
            "uniformity": round(last_frame["uniformity"], 2),
            "gainG": round(last_frame["gain"], 2),
            "porosityPct": round(last_frame["porosity"], 2),
            "crustingRatio": diag["crustingRatio"],
            "meanThiele": diag["meanThiele"],
            "maxThiele": diag["maxThiele"],
            "carbonEfficiencyPct": diag["carbonEfficiencyPct"],
            "feltMeanTempC": diag["feltMeanTempC"],
            "feltDeltaTempC": diag["feltDeltaTempC"],
            "pressureDropPa": diag["pressureDropPa"],
            "thermalPowerKw": diag["thermalPowerKw"],
            "emPowerKw": diag["emPowerKw"],
            "config": cfg.model_dump(),
        }
        points.append(pt)

        if progress_cb is not None:
            progress_cb({
                "completed": idx + 1,
                "total": request.steps,
                "value": pt["value"],
                "point": pt,
            })

    # Pareto score balancing density gain, uniformity, and low crusting
    densities = np.array([p["meanDensity"] for p in points], dtype=np.float64)
    uniformities = np.array([p["uniformity"] for p in points], dtype=np.float64)
    crustings = np.array([p["crustingRatio"] for p in points], dtype=np.float64)

    d_span = max(float(np.ptp(densities)), 1.0e-6)
    u_span = max(float(np.ptp(uniformities)), 1.0e-6)
    c_span = max(float(np.ptp(crustings)), 1.0e-6)

    scores = (
        0.45 * (densities - densities.min()) / d_span
        + 0.35 * (uniformities - uniformities.min()) / u_span
        - 0.20 * (crustings - crustings.min()) / c_span
    )
    best_index = int(np.argmax(scores))

    return {
        "parameter": request.parameter,
        "minValue": request.minValue,
        "maxValue": request.maxValue,
        "steps": request.steps,
        "recommendedIndex": best_index,
        "points": points,
    }
