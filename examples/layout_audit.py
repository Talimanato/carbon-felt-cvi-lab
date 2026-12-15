"""Numerical checks only, not experimental validation. Run with python -m examples.layout_audit."""

import argparse
import json
import math
from typing import get_args

from backend.cvi_sim.config import Config, GridResolution, Layout, SpeciesConvergenceMode, generate_felt_objects, layer_count
from backend.cvi_sim.solver_coupled import run_simulation


def design_volume_cm3(config: Config) -> float:
    """Sum the disjoint, unmeshed preforms of a built-in layout (mm³ → cm³)."""
    volume = 0.0
    for item in generate_felt_objects(config):
        if item.shape == "box":
            area = item.width * item.depth
        elif item.shape in ("cylinder", "annulus"):
            area = math.pi / 4 * (item.diameter**2 - (item.innerDiameter or 0)**2)
        else:
            raise ValueError(f"Unsupported preform: {item.shape}")
        volume += area * (item.thickness or item.height)
    return volume / 1000


def audit_layout(config: Config) -> dict:
    result = run_simulation(config)
    audit = result["diagnostics"]["numericalAudit"]
    frame = result["frames"][-1]
    layers = frame["layerStats"]
    design = design_volume_cm3(config)
    volume = result["volume"]
    gain = sum((row["mean"] - config.initialDensity) * row["volume"] for row in layers)
    carbon = audit["carbonImbalancePct"]
    species_conv = audit.get("speciesConvergence") or {}
    species_ok = not (species_conv.get("failedSteps", 0) > 0 or species_conv.get("speciesConverged") is False)
    return {
        "layout": config.layout,
        "grid": config.gridResolution,
        "solver": result["solverModeUsed"],
        "siteModel": config.hydrogenSiteSaturation,
        "speciesConvergenceMode": config.speciesConvergenceMode,
        "designVolumeCm3": design,
        "resolvedVolumeCm3": volume,
        "volumeBiasPct": 100 * (volume / design - 1),
        "meanDensityGcm3": frame["mean"],
        "gainG": frame["gain"],
        "layerDensitiesGcm3": [row["mean"] for row in layers],
        "carbonImbalancePct": carbon,
        "instantaneousCarbonImbalancePct": audit.get("maxInstantaneousCarbonImbalancePct"),
        "maxFlowImbalancePct": audit["maxFlowImbalancePct"],
        "solidInventoryDefectG": audit["solidInventoryDefectG"],
        "speciesConvergence": species_conv,
        "checks": {
            "layersResolved": len(layers) == layer_count(config) and all(row["volume"] > 0 for row in layers),
            "layerVolumeClosed": math.isclose(sum(row["volume"] for row in layers), volume, abs_tol=1e-6),
            "layerGainClosed": abs(gain - frame["gain"]) < 1e-6,
            "solidInventoryClosed": abs(audit["solidInventoryDefectG"]) < 1e-6,
            "flowBalanced": audit["maxFlowImbalancePct"] < 5,
            "carbonBalanced": carbon is not None and 0 <= carbon <= audit["carbonLimitPct"],
            "speciesConvergenceOk": species_ok,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=get_args(GridResolution), default="standard")
    parser.add_argument("--model", choices=("local", "nominal"), default="local")
    parser.add_argument("--layout", choices=get_args(Layout))
    parser.add_argument("--species-mode", choices=get_args(SpeciesConvergenceMode), default="fixed")
    parser.add_argument("--species-rtol", type=float, default=1.0e-3)
    parser.add_argument("--species-max-iter", type=int, default=40)
    parser.add_argument("--species-relaxation", type=float, default=1.0)
    args = parser.parse_args()
    for layout in [args.layout] if args.layout else get_args(Layout):
        config = Config(
            layout=layout,
            gridResolution=args.grid,
            macroSteps=4,
            hydrogenSiteSaturation="local" if args.model == "local" else False,
            speciesConvergenceMode=args.species_mode,
            speciesRtol=args.species_rtol,
            speciesMaxIterations=args.species_max_iter,
            speciesRelaxation=args.species_relaxation,
        )
        print(json.dumps(audit_layout(config), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
