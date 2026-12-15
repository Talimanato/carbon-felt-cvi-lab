"""Engineering limits, not fitted tolerances or experimental confidence bounds."""

from __future__ import annotations

import math


CARBON_LIMIT_PCT = 1.0
TIME_CHANGE_LIMIT_PCT = 2.0


def fixed_scorecard(rows: list[dict], mean_gain_error: float) -> dict:
    """Score the complete nominal suite only. Missing observations never pass."""
    gain = [abs(row["error"]["densityGainRelativePct"]) for row in rows]
    radial = [row["error"]["radialRmsDensityErrorGcm3"] for row in rows
              if row["target"].get("radialDensityGcm3")]
    carbon = [(row["prediction"].get("audit") or {}).get("carbonImbalancePct") for row in rows]

    def worst(values):
        return max(values) if values and all(x is not None and math.isfinite(x) for x in values) else None

    def check(value, limit, stretch):
        if value is None or not math.isfinite(value):
            value = None
        return {"value": value, "limit": limit, "stretch": stretch,
                "passed": None if value is None else value <= limit}

    return {
        "protocol": "CVI-7/1",
        "metrics": {
            "meanGainPct": check(mean_gain_error, 10.0, 5.0),
            "worstEndpointPct": check(worst(gain), 10.0, 5.0),
            "worstRadialRMSE": check(worst(radial), 0.10, 0.05),
            "worstCarbonPct": check(worst(carbon), CARBON_LIMIT_PCT, 0.1),
        },
    }
