"""Frozen, out-of-condition comparison. Not an independent lab or a CVI-7/1 target."""

import base64
from typing import Any

import numpy as np


SOURCE = {
    "paper": "Li, Norinaga, Zhang & Deutschmann, Composites Science and Technology 68 (2008) 1097–1104",
    "doi": "10.1016/j.compscitech.2007.07.007",
    "manuscript": "https://hal.science/hal-00498992v1",
    "sourceLocation": "Accepted manuscript pp. 8–10, 20 (Fig. 4), 22 (Fig. 7, left panels)",
    "evidenceLevel": "journal-experimental-symbols-digitized-proxy",
    "conditions": {"temperatureK": 1368, "methanePressureKPa": 22.5, "inletVelocityMS": 0.45},
    "knownGap": "与 Li 2006 同一研究体系。环隙尺寸、端面封闭和温场为代理假设，非实测边界。图 7 为单件四等分切片，"
                "不是四层装炉；30 h 第二层无可辨实验符号。读图值不是原始测量表。",
}

# Fig. 4: red circles and blue squares, not the fitted lines. Omit t=0
# (initial condition); the circle between 60 and 70 h reads approximately 64 h.
CURVES = {
    7.1: [(20, 0.670), (30, 0.906), (45, 1.299), (64, 1.573), (90, 1.785), (120, 1.809)],
    14.2: [(30, 1.119), (45, 1.411), (60, 1.629), (90, 1.791), (120, 1.816)],
}

# Fig. 7: open symbols on the left only, for Vf = 7.1%. Layers are
# numbered from the bottom. Keep both measured sides even though the
# axisymmetric prediction at equal absolute depths must be identical.
DEPTHS_MM = (-15, -5, 5, 15)
PROFILES = {
    30: {
        1: (0.762, 0.919, 0.906, 0.814),
        3: (0.816, 0.934, 0.935, 0.816),
        4: (0.858, 0.972, 0.987, 0.918),
    },
    90: {
        1: (1.754, 1.788, 1.776, 1.748),
        2: (1.774, 1.778, 1.778, 1.772),
        3: (1.797, 1.764, 1.770, 1.804),
        4: (1.763, 1.740, 1.736, 1.779),
    },
}


def _comparison(target: float, prediction: float) -> dict:
    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError("Li 2008 密度采样无效")
    return {"targetDensityGcm3": target, "predictedDensityGcm3": float(prediction),
            "densityErrorGcm3": float(prediction - target)}


def _summary(points: list[dict]) -> dict:
    errors = np.array([p["densityErrorGcm3"] for p in points])
    return {"points": points, "rmseGcm3": float(np.sqrt(np.mean(errors**2))),
            "maxAbsErrorGcm3": float(np.max(np.abs(errors)))}


def _profile(section: dict, hours: int) -> dict:
    # The solver exports its native mirrored RZ slice, bottom row first.
    # Integrate each 10 mm band by cell overlap, not by rounded row number.
    stage = section["stages"][section["stageTimes"].index(hours)]
    nx, ny = section["nx"], section["ny"]
    field = np.frombuffer(base64.b64decode(stage["density"]), dtype=np.float32).reshape(ny, nx)
    faces = np.linspace(-0.5, 0.5, ny + 1) * section["heightMm"]
    x = ((np.arange(nx) + 0.5) / nx - 0.5) * section["widthMm"]
    points = []
    for layer, targets in PROFILES[hours].items():
        lo = -20 + (layer - 1) * 10
        weights = np.maximum(0, np.minimum(faces[1:], lo + 10) - np.maximum(faces[:-1], lo))
        if not np.isclose(weights.sum(), 10):
            raise ValueError("Li 2008 切片超出计算域")
        band = np.average(field, axis=0, weights=weights)
        for depth, target in zip(DEPTHS_MM, targets, strict=True):
            predicted = np.interp(depth, x, band, left=np.nan, right=np.nan)
            points.append({"layer": layer, "depthMm": depth, **_comparison(target, predicted)})
    # Compare the same four positions in the two end bands. This is a
    # signed density difference, not a volume average or a derivative.
    def contrast(key: str) -> float:
        def mean(layer: int) -> float:
            return float(np.mean([p[key] for p in points if p["layer"] == layer]))
        return mean(4) - mean(1)

    target = contrast("targetDensityGcm3")
    prediction = contrast("predictedDensityGcm3")
    return {"timeHours": hours, **_summary(points),
            "topMinusBottom": {"targetGcm3": target, "predictedGcm3": prediction,
                               "errorGcm3": prediction - target}}


def evaluate(result: dict[str, Any], fiber_pct: float) -> dict:
    if result["solverModeUsed"] != "axisymmetric":
        raise ValueError("Li 2008 取样需要轴对称原生截面")
    times = [frame["time"] for frame in result["frames"]]
    means = [frame["mean"] for frame in result["frames"]]
    curve = [
        {"timeHours": t, **_comparison(target, np.interp(t, times, means, left=np.nan, right=np.nan))}
        for t, target in CURVES[fiber_pct]
    ]
    return {
        "fiberVolumeFractionPct": fiber_pct,
        "curve": _summary(curve),
        "profiles": [_profile(result["slice2d"], t) for t in PROFILES] if fiber_pct == 7.1 else [],
        "audit": result["diagnostics"]["numericalAudit"],
    }
