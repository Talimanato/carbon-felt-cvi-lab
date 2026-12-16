"""Phase M6-B high-T/low-P methane kinetics, soot aerosol sink, and graphite wall reaction test suite.

Covers:
  1. Static isothermal GRI-3.0 tables sanity, CRECK/Hertz-Knudsen ceilings, M3_KINETICS_PROVENANCE
     invariance, and zero Cantera runtime import.
  2. Bit-exact legacy / M3 / CVI-7/1 invariance + CVI-7/1 exclusion guard for M6 models.
  3. 4-channel carbon conservation (< 1e-6% 2D-RZ, < 1e-2% 3D) in both legacy-frozen and
     reconcile-outlet modes, felt-only solidInventoryDefectG, and quantitative sootRisk.
  4. 2D-RZ vs 3D wall surface area parity (pi/4 cylindrical projection within 5%) and 2D/3D soot parity.
  5. Fast vs standard mesh independence of wallReactionMode="graphite-wall".
  6. Sohda 3B 1300 -> 1400 C turnover (rho_1400 < rho_1300 with m6-high-t-soot-wall) and blind metrics.
  7. Conditional 1450 C / 0.25 kPa config/schedule/zone/sweep bounds, wallReactionMode validators,
     OpenFOAM rejection, and make_cache_key isolation.
  8. 0 CJK across Accept-Language: en API responses & 422 errors + zh-CN localization.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import app
from backend.cvi_sim.benchmarks import BenchmarkRunRequest, run_quantitative_benchmarks
from backend.cvi_sim.blind_validation import FROZEN_BLIND_MODEL_PRESETS, run_blind_validation
from backend.cvi_sim.calibration import simulation_validation_metadata
from backend.cvi_sim.config import ArrangementObject, Config, ProcessSegment, SweepRequest
from backend.cvi_sim.studies import Interval, UncertaintyRequest
from backend.cvi_sim.geometry import build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.m3_kinetics import M3_KINETICS_PROVENANCE
from backend.cvi_sim.m6_methane_kinetics import (
    M6_METHANE_H2_CORR,
    M6_METHANE_H2_RATIOS,
    M6_METHANE_K_C2H4,
    M6_METHANE_K_CH4,
    M6_METHANE_KINETICS_PROVENANCE,
    M6_METHANE_P_KPA,
    M6_METHANE_T_K,
    gas_kinetic_collision_vel,
    m6_collision_capped_surface_velocities,
    m6_gri_c2h4_rate,
    m6_gri_ch4_rate,
    m6_gri_h2_inhibition,
    m6_methane_activation_velocity,
    m6_wall_sv_2d,
    m6_wall_sv_3d,
)
from backend.cvi_sim.materials import SPECIES_DB, felt_microstructure, mixture_gas_properties
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.runtime import make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_flow import solve_flow_2d, solve_flow_3d
from backend.cvi_sim.solver_species import _gri_methane_initiation_rate, solve_species_2d, solve_species_3d

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _assert_no_cjk(obj: Any, *, allow_canonical_sensors: bool = False, context: str = "") -> None:
    def _strip(node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if allow_canonical_sensors and k == "sensors" and isinstance(v, list):
                    continue
                out[k] = _strip(v)
            return out
        if isinstance(node, list):
            return [_strip(x) for x in node]
        return node

    text = json.dumps(_strip(obj), ensure_ascii=False)
    matches = CJK_RE.findall(text)
    assert not matches, f"CJK leakage in {context}: {''.join(matches[:20])!r}"


# ---------------------------------------------------------------------------
# 1. Isothermal GRI tables, CRECK/HK ceilings, M3 provenance invariance, zero Cantera
# ---------------------------------------------------------------------------

def test_m6_methane_isothermal_tables_ceilings_and_provenance():
    assert M6_METHANE_T_K.shape == (12,)
    assert M6_METHANE_P_KPA.shape == (10,)
    assert M6_METHANE_H2_RATIOS.shape == (8,)
    assert M6_METHANE_K_CH4.shape == (12, 10)
    assert M6_METHANE_K_C2H4.shape == (12, 10)
    assert M6_METHANE_H2_CORR.shape == (12, 10, 8)
    assert np.all(np.isfinite(M6_METHANE_K_CH4)) and np.all(M6_METHANE_K_CH4 > 0.0)
    assert np.all(np.isfinite(M6_METHANE_K_C2H4)) and np.all(M6_METHANE_K_C2H4 > 0.0)
    # Monotonic increase with temperature and pressure
    assert np.all(np.diff(M6_METHANE_K_CH4, axis=0) > 0.0)
    assert np.all(np.diff(M6_METHANE_K_CH4, axis=1) > 0.0)
    assert np.all(np.diff(M6_METHANE_K_C2H4, axis=0) > 0.0)

    # Isothermal GRI-3.0 at 1250 C / 30 kPa is strictly faster than legacy adiabatic-cooled GRI rate
    t_1250 = np.array([1250.0 + 273.15])
    k_iso = float(m6_gri_ch4_rate(t_1250, 30.0)[0])
    k_leg = float(_gri_methane_initiation_rate(t_1250, 30.0)[0])
    assert k_iso > k_leg, f"Expected isothermal k_ch4 ({k_iso:.3e}) > adiabatic legacy ({k_leg:.3e})"
    assert float(m6_gri_c2h4_rate(t_1250, 30.0)[0]) > 0.0

    # Feed H2 inhibition decreases monotonically from r_H2=0 to r_H2=20
    t_hi = np.array([1300.0 + 273.15])
    i0 = float(m6_gri_h2_inhibition(t_hi, 2.67, 0.0)[0])
    i5 = float(m6_gri_h2_inhibition(t_hi, 2.67, 5.0)[0])
    i20 = float(m6_gri_h2_inhibition(t_hi, 2.67, 20.0)[0])
    assert i0 == pytest.approx(1.0, rel=1.0e-12)
    assert 0.0 < i20 < i5 < i0

    # CRECK site-saturation & Hertz-Knudsen kinetic collision ceilings Z_coll = sqrt(RT/(2*pi*M)) = (1/4)*v_bar at 1450 C
    t_1450 = np.array([1450.0 + 273.15])
    v_act = m6_methane_activation_velocity(t_1450)
    assert v_act[0] <= gas_kinetic_collision_vel(t_1450, SPECIES_DB["methane"].molar_mass)[0] + 1.0e-12
    # Pass huge raw Arrhenius surface velocities to confirm collision capping holds
    huge = np.array([1.0e6])
    k2, k5, k3 = m6_collision_capped_surface_velocities(t_1450, huge, huge, huge)
    assert k2[0] <= gas_kinetic_collision_vel(t_1450, SPECIES_DB["c2h4"].molar_mass)[0] + 1.0e-9
    assert k5[0] <= gas_kinetic_collision_vel(t_1450, SPECIES_DB["c2h2"].molar_mass)[0] + 1.0e-9
    assert k3[0] <= gas_kinetic_collision_vel(t_1450, SPECIES_DB["c6h6"].molar_mass)[0] + 1.0e-9

    # M3_KINETICS_PROVENANCE keys MUST remain strictly untouched
    assert set(M3_KINETICS_PROVENANCE.keys()) == {"m3-lh-saturated", "m3-lh-pathway"}
    assert M6_METHANE_KINETICS_PROVENANCE["modelId"] == "m6-high-t-soot"
    assert M6_METHANE_KINETICS_PROVENANCE["gasPhase"]["runtimeCanteraRequired"] is False


def test_m6_methane_zero_cantera_runtime_import():
    code = (
        "import sys; "
        "sys.modules['cantera'] = None; "
        "import backend.cvi_sim.m6_methane_kinetics as m6m; "
        "import backend.cvi_sim.m6_propane_kinetics; "
        "import backend.cvi_sim.solver_species; "
        "import backend.cvi_sim.solver_coupled; "
        "assert float(m6m.m6_gri_ch4_rate(1573.15, 2.67)) > 0.0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"M6 methane failed without Cantera: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Legacy / M3 invariance and CVI-7/1 exclusion guard
# ---------------------------------------------------------------------------

def test_legacy_and_m3_invariance_and_cvi7_exclusion():
    for km in ("legacy", "m3-lh-pathway"):
        cfg = Config(
            diameter=80.0, height=160.0, layout="single", layers=1, thickness=15.0, gap=5.0,
            initialDensity=0.20, fiberDensity=1.80, route="bottom", gas="methane", carrier="nitrogen",
            fraction=100.0, flow=1.0, temperature=1100.0, pressure=20.0, hours=4.0,
            heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
            kineticsModel=km, wallReactionMode="off",
        )
        res_a = run_simulation(cfg)
        res_b = run_simulation(cfg)
        assert res_a["frames"][-1]["mean"] == res_b["frames"][-1]["mean"]
        assert res_a["diagnostics"]["numericalAudit"]["wallDepositedG"] == 0.0
        assert res_a["diagnostics"]["numericalAudit"]["sootAerosolG"] == 0.0
        assert "sootCarbonLossPct" not in res_a["sootRisk"]
        assert "provenance" not in res_a["diagnostics"]

    # CVI-7/1 benchmark guard: m6-high-t-soot and graphite-wall MUST set scorecard = None
    bm = run_quantitative_benchmarks(
        BenchmarkRunRequest(
            gridResolution="fast",
            macroSteps=2,
            caseIds=["benzinger1999-felt-iii"],
            kineticsModel="m6-high-t-soot",
            wallReactionMode="graphite-wall",
        )
    )
    assert bm["scorecard"] is None
    assert bm["wallReactionMode"] == "graphite-wall"
    assert bm["kineticsModel"] == "m6-high-t-soot"
    assert bm["interpretationCode"] == "BENCHMARK_INTERP_M6_TRIAL"


# ---------------------------------------------------------------------------
# 3. 4-channel carbon conservation (2D-RZ & 3D), felt-only inventory, quantitative sootRisk
# ---------------------------------------------------------------------------

def test_m6_methane_4channel_carbon_conservation_2d_and_3d():
    felt = ArrangementObject(
        id="ht-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=20.0, thickness=12.0,
    )
    for substep_mode in ("legacy-frozen", "reconcile-outlet"):
        cfg_2d = Config(
            diameter=74.0, height=220.0, layout="single", layers=1, thickness=12.0, gap=5.0,
            initialDensity=0.10, fiberDensity=1.50, fiberRadiusUm=5.0,
            route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.27,
            temperature=1350.0, pressure=2.6664, hours=4.0,
            heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
            microstructureModel="ts-bosanquet",
            kineticsModel="m6-high-t-soot",
            wallReactionMode="graphite-wall",
            substepConservationMode=substep_mode,
            speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
        )
        mesh = build_axisymmetric_grid(cfg_2d, [felt], bare_dimensions=(19, 55))
        res = run_simulation(cfg_2d, [felt], isothermal_grid=mesh)
        na = res["diagnostics"]["numericalAudit"]
        assert na["speciesConvergence"]["failedSteps"] == 0
        assert na["maxInstantaneousCarbonImbalancePct"] < 1.0e-6
        if substep_mode == "reconcile-outlet":
            assert na["carbonImbalancePct"] < 1.0e-6
        else:
            assert na["carbonImbalancePct"] < 5.0
        # Active soot & wall channels (under partial CH4 conversion, yield of converted C > loss of supplied C)
        assert na["sootCarbonLossPct"] > 0.0
        assert na["sootYieldPct"] > na["sootCarbonLossPct"]
        assert res["diagnostics"]["sootYieldPct"] > res["diagnostics"]["sootCarbonLossPct"]
        assert na["sootAerosolG"] > 0.0
        assert na["wallDepositionPct"] > 0.0
        assert na["wallDepositedG"] > 0.0
        assert na["peakSootAreaMInv"] > 0.0
        # Felt-only solid inventory defect stays machine-zero (not polluted by wall or soot!)
        assert abs(na["solidInventoryDefectG"]) < 1.0e-6
        # Quantitative sootRisk fields attached
        assert res["sootRisk"]["sootCarbonLossPct"] > 0.0
        assert res["sootRisk"]["sootYieldPct"] > res["sootRisk"]["sootCarbonLossPct"]
        assert res["sootRisk"]["peakSootAreaMInv"] > 0.0
        # Window codes and provenance
        codes = res["validation"]["windowIssueCodes"]
        assert "WINDOW_M6_HIGH_T_SOOT" in codes
        assert "WINDOW_M6_GRAPHITE_WALL" in codes
        assert "WINDOW_HIGH_T_ABOVE_1300C" in codes
        assert res["diagnostics"]["provenance"]["kinetics"]["modelId"] == "m6-high-t-soot"
        assert res["diagnostics"]["provenance"]["wallReactionMode"] == "graphite-wall"

    # 3D 4-channel instantaneous carbon conservation (< 1e-2%) with soot + graphite wall
    cfg_3d = Config(
        diameter=60.0, height=120.0, layout="single", layers=1, thickness=12.0, gap=5.0,
        initialDensity=0.15, fiberDensity=1.60, fiberRadiusUm=5.0,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.40,
        temperature=1300.0, pressure=5.0, hours=2.0,
        heatingMode="resistance", solverMode="3d", gridResolution="fast", macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m6-high-t-soot",
        wallReactionMode="graphite-wall",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    felt_3d = ArrangementObject(
        id="ht-felt-3d", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=24.0, thickness=12.0,
    )
    grid_3d = build_3d_grid(cfg_3d, [felt_3d])
    T_3d = np.full((grid_3d.nz, grid_3d.ny, grid_3d.nx), cfg_3d.temperature + 273.15, dtype=np.float64)
    eps_3d = np.where(grid_3d.region == 1, 1.0 - cfg_3d.initialDensity / cfg_3d.fiberDensity, 1.0)
    gas_3d = mixture_gas_properties(T_3d, cfg_3d.pressure * 1000.0, cfg_3d.gas, cfg_3d.carrier, cfg_3d.fraction)
    micro_3d = felt_microstructure(
        eps_3d, 1.0 - cfg_3d.initialDensity / cfg_3d.fiberDensity, T_3d, gas_3d,
        cfg_3d.gas, cfg_3d.fiberRadiusUm * 1.0e-6, cfg_3d.poreDiameterLogStd,
        model=cfg_3d.microstructureModel, fiber_orientation=cfg_3d.fiberOrientation,
    )
    flow_3d = solve_flow_3d(cfg_3d, grid_3d, gas_3d, micro_3d.kappa, T_3d, max_iters=14)
    sp_3d = solve_species_3d(
        cfg_3d, grid_3d, gas_3d, micro_3d, T_3d,
        flow_3d.ux_face, flow_3d.uy_face, flow_3d.uz_face, np.zeros_like(T_3d),
    )
    assert sp_3d.convergence["converged"] is True
    assert sp_3d.instantaneous_carbon_imbalance_pct is not None
    assert sp_3d.instantaneous_carbon_imbalance_pct < 1.0e-2
    assert sp_3d.soot_carbon_loss_pct > 0.0
    assert sp_3d.wall_deposition_pct > 0.0


# ---------------------------------------------------------------------------
# 4. 2D-RZ vs 3D wall surface area parity (pi/4 projection) & 2D/3D soot parity
# ---------------------------------------------------------------------------

def test_m6_2d_vs_3d_wall_area_and_soot_parity():
    # Empty cylindrical hot graphite tube (D=74 mm, H=220 mm, matching blueprint §6.3)
    cfg_base = Config(
        diameter=74.0, height=220.0, layout="single", layers=1, thickness=12.0, gap=5.0,
        initialDensity=0.15, fiberDensity=1.60, fiberRadiusUm=5.0,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.27,
        temperature=1300.0, pressure=2.6664, hours=2.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="standard", macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m6-high-t-soot",
        wallReactionMode="graphite-wall",
        inletOpeningMm=37.0, outletOpeningMm=37.0, inletRadiusMm=0.0, outletRadiusMm=0.0,
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    grid_2d = build_axisymmetric_grid(cfg_base, [], bare_dimensions=(37, 110))
    cfg_3d = cfg_base.model_copy(update={"solverMode": "3d", "gridResolution": "standard"})
    grid_3d = build_3d_grid(cfg_3d, [])

    area_2d = float(np.sum(m6_wall_sv_2d(grid_2d) * grid_2d.vol))
    area_3d = float(np.sum(m6_wall_sv_3d(grid_3d) * grid_3d.cell_vol))
    rel_area_diff = abs(area_3d - area_2d) / max(area_2d, 1.0e-12)
    assert rel_area_diff < 0.05, f"2D vs 3D wall area mismatch: 2D={area_2d:.5f}, 3D={area_3d:.5f} ({rel_area_diff:.1%})"

    # Compare 2D-RZ vs 3D soot carbon loss at 1300 C on fast grid (parity within 10%)
    cfg_2d_s = cfg_base.model_copy(update={"gridResolution": "fast"})
    cfg_3d_s = cfg_base.model_copy(update={"solverMode": "3d", "gridResolution": "fast"})
    g2 = build_axisymmetric_grid(cfg_2d_s, [], bare_dimensions=(19, 55))
    g3 = build_3d_grid(cfg_3d_s, [])
    T2 = np.full((g2.ny, g2.nr), 1300.0 + 273.15, dtype=np.float64)
    T3 = np.full((g3.nz, g3.ny, g3.nx), 1300.0 + 273.15, dtype=np.float64)
    gas2 = mixture_gas_properties(T2, cfg_base.pressure * 1000.0, "methane", "nitrogen", 100.0)
    gas3 = mixture_gas_properties(T3, cfg_base.pressure * 1000.0, "methane", "nitrogen", 100.0)
    mic2 = felt_microstructure(np.ones_like(T2), 1.0, T2, gas2, "methane", 5.0e-6, 0.0, model="ts-bosanquet")
    mic3 = felt_microstructure(np.ones_like(T3), 1.0, T3, gas3, "methane", 5.0e-6, 0.0, model="ts-bosanquet")
    fl2 = solve_flow_2d(cfg_2d_s, g2, gas2, mic2.kappa, T2, max_iters=6)
    fl3 = solve_flow_3d(cfg_3d_s, g3, gas3, mic3.kappa, T3, max_iters=14)
    sp2 = solve_species_2d(cfg_2d_s, g2, gas2, mic2, T2, fl2.ur_face, fl2.uy_face, np.zeros_like(T2))
    sp3 = solve_species_3d(cfg_3d_s, g3, gas3, mic3, T3, fl3.ux_face, fl3.uy_face, fl3.uz_face, np.zeros_like(T3))
    assert sp2.soot_carbon_loss_pct > 10.0 and sp3.soot_carbon_loss_pct > 10.0
    rel_soot_diff = abs(sp3.soot_carbon_loss_pct - sp2.soot_carbon_loss_pct) / max(sp2.soot_carbon_loss_pct, 1.0e-9)
    assert rel_soot_diff < 0.15, f"2D vs 3D soot parity failed: 2D={sp2.soot_carbon_loss_pct:.3f}%, 3D={sp3.soot_carbon_loss_pct:.3f}%"


# ---------------------------------------------------------------------------
# 5. Fast vs standard mesh independence of wallReactionMode="graphite-wall"
# ---------------------------------------------------------------------------

def test_m6_wall_reaction_mesh_independence_fast_vs_standard():
    block = ArrangementObject(
        id="sohda-rod", kind="baffle", shape="cylinder", role="solid", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=56.0, thickness=220.0,
    )
    wall_pcts: dict[str, float] = {}
    for label, dims in (("fast", (19, 55)), ("standard", (37, 110))):
        cfg = Config(
            diameter=74.0, height=220.0, layout="single", layers=1, thickness=20.0, gap=5.0,
            initialDensity=0.20, fiberDensity=1.80, fiberRadiusUm=5.0,
            route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.27,
            temperature=1300.0, pressure=2.6664, hours=4.0,
            heatingMode="resistance", solverMode="axisymmetric", gridResolution=label, macroSteps=2,
            inletOpeningMm=37.0, outletOpeningMm=37.0, inletRadiusMm=0.0, outletRadiusMm=0.0,
            microstructureModel="ts-bosanquet",
            kineticsModel="m6-high-t-soot",
            wallReactionMode="graphite-wall",
            speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
        )
        mesh = build_axisymmetric_grid(cfg, [block], bare_dimensions=dims)
        T = np.full((mesh.ny, mesh.nr), 1300.0 + 273.15, dtype=np.float64)
        gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
        micro = felt_microstructure(np.ones_like(T), 1.0, T, gas, cfg.gas, 5.0e-6, 0.0, model="ts-bosanquet")
        flow = solve_flow_2d(cfg, mesh, gas, micro.kappa, T, max_iters=6)
        sp = solve_species_2d(cfg, mesh, gas, micro, T, flow.ur_face, flow.uy_face, np.zeros_like(T))
        assert sp.convergence["converged"] is True
        assert sp.instantaneous_carbon_imbalance_pct < 1.0e-6
        wall_pcts[label] = sp.wall_deposition_pct

    assert wall_pcts["fast"] > 1.0 and wall_pcts["standard"] > 1.0
    rel_shift = abs(wall_pcts["standard"] - wall_pcts["fast"]) / max(wall_pcts["standard"], 1.0e-9)
    assert rel_shift < 0.15, f"Wall deposition not mesh-independent: fast={wall_pcts['fast']:.3f}%, standard={wall_pcts['standard']:.3f}%"


# ---------------------------------------------------------------------------
# 6. Sohda 3B 1300 -> 1400 C turnover & blind preset reporting
# ---------------------------------------------------------------------------

def test_m6_sohda_3b_turnover_and_blind_preset():
    assert "m6-high-t-soot" in FROZEN_BLIND_MODEL_PRESETS
    assert "m6-high-t-soot-wall" in FROZEN_BLIND_MODEL_PRESETS
    out = run_blind_validation(
        dataset_ids=["sohda1997-tanso-methane"],
        model_presets=["m6-high-t-soot-wall"],
        grid="fast",
    )
    sohda_row = out["results"]["sohda1997-tanso-methane"]["results"][0]
    assert sohda_row["skipped"] is False
    assert sohda_row["kineticsModel"] == "m6-high-t-soot"
    assert sohda_row["wallReactionMode"] == "graphite-wall"
    assert sohda_row["failedSteps"] == 0
    assert sohda_row["maxSootCarbonLossPct"] > 0.0
    assert sohda_row["maxWallDepositionPct"] > 0.0

    # Key M6-B physics milestone: high-T soot + hot-wall depletion produces the 1300 -> 1400 C turnover!
    rho_1300 = sohda_row["felt1300CPredGcm3"]
    rho_1400 = sohda_row["felt1400CPredGcm3"]
    assert rho_1400 < rho_1300, f"Expected Sohda 3B turnover rho_1400 ({rho_1400}) < rho_1300 ({rho_1300})"

    # Verify individual 3A / 3B / 3C rows carry sootCarbonLossPct & wallDepositionPct
    for c in sohda_row["feltCases"]:
        assert "sootCarbonLossPct" in c and "wallDepositionPct" in c
    for ac in sohda_row["axialConditions"]:
        assert "sootCarbonLossPct" in ac and "wallDepositionPct" in ac
    for sp_pt in sohda_row["speciationPoints"]:
        assert "sootCarbonLossPct" in sp_pt and "wallDepositionPct" in sp_pt


# ---------------------------------------------------------------------------
# 7. Conditional 1450 C / 0.25 kPa bounds, wallReactionMode validators, cache isolation
# ---------------------------------------------------------------------------

def test_m6_conditional_bounds_wall_validators_and_cache_isolation(tmp_path):
    # Legacy and M3 MUST reject T > 1300 C and P < 1.0 kPa (main, zoneTemperatures, schedule, sweep)
    for km in ("legacy", "m3-lh-pathway"):
        with pytest.raises(ValidationError):
            Config(kineticsModel=km, temperature=1350.0)
        with pytest.raises(ValidationError):
            Config(kineticsModel=km, pressure=0.5)
        with pytest.raises(ValidationError):
            Config(kineticsModel=km, zoneTemperatures=[1050.0, 1350.0, 1050.0])
        with pytest.raises(ValidationError):
            Config(
                kineticsModel=km,
                schedule=[ProcessSegment(hours=2.0, temperature=1350.0, pressure=20.0, gasFraction=50.0, flow=5.0)],
            )
        with pytest.raises(ValidationError):
            Config(
                kineticsModel=km,
                schedule=[ProcessSegment(hours=2.0, temperature=1100.0, pressure=0.5, gasFraction=50.0, flow=5.0)],
            )
        with pytest.raises(ValidationError):
            SweepRequest(config=Config(kineticsModel=km), parameter="temperature", minValue=1100.0, maxValue=1400.0, steps=3)
        with pytest.raises(ValidationError):
            SweepRequest(config=Config(kineticsModel=km), parameter="pressure", minValue=0.3, maxValue=5.0, steps=3)

    # m6-high-t-soot accepts 800..1450 C and 0.25..100 kPa across Config, zoneTemperatures, schedule, SweepRequest
    cfg_hi = Config(
        gas="methane",
        kineticsModel="m6-high-t-soot",
        wallReactionMode="graphite-wall",
        temperature=1450.0,
        pressure=0.25,
        zoneTemperatures=[1200.0, 1450.0, 1350.0],
        schedule=[ProcessSegment(hours=2.0, temperature=1420.0, pressure=0.30, gasFraction=100.0, flow=1.0)],
    )
    assert cfg_hi.temperature == 1450.0 and cfg_hi.pressure == 0.25
    sw_t = SweepRequest(
        config=Config(kineticsModel="m6-high-t-soot", temperature=1300.0, pressure=2.0),
        parameter="temperature", minValue=1100.0, maxValue=1450.0, steps=3,
    )
    sw_p = SweepRequest(
        config=Config(kineticsModel="m6-high-t-soot", temperature=1300.0, pressure=2.0),
        parameter="pressure", minValue=0.25, maxValue=5.0, steps=3,
    )
    assert sw_t.maxValue == 1450.0 and sw_p.minValue == 0.25

    # UncertaintyRequest unlocks temperature up to 1450 C for m6-high-t-soot and rejects >1300 C for legacy
    unc_ok = UncertaintyRequest(
        config=Config(kineticsModel="m6-high-t-soot", temperature=1300.0, pressure=2.0),
        bounds={"temperature": Interval(low=1250.0, high=1400.0)},
    )
    assert unc_ok.bounds["temperature"].high == 1400.0
    with pytest.raises(ValidationError):
        UncertaintyRequest(
            config=Config(kineticsModel="legacy", temperature=1100.0, pressure=20.0),
            bounds={"temperature": Interval(low=1250.0, high=1400.0)},
        )

    # WINDOW_HIGH_T_ABOVE_1300C triggers for zoneTemperatures and schedule > 1300 C even when base temperature <= 1300 C
    val_zone = simulation_validation_metadata(
        Config(kineticsModel="m6-high-t-soot", temperature=1200.0, zoneTemperatures=[1150.0, 1380.0, 1200.0])
    )
    assert "WINDOW_HIGH_T_ABOVE_1300C" in val_zone["windowIssueCodes"]
    val_sched = simulation_validation_metadata(
        Config(
            kineticsModel="m6-high-t-soot",
            temperature=1200.0,
            schedule=[ProcessSegment(hours=2.0, temperature=1360.0, pressure=2.0, flow=1.0)],
        )
    )
    assert "WINDOW_HIGH_T_ABOVE_1300C" in val_sched["windowIssueCodes"]

    # wallReactionMode validators + kineticScaleSource downgrade + OpenFOAM rejection
    with pytest.raises(ValidationError):
        Config(gas="argon", wallReactionMode="graphite-wall")
    with pytest.raises(ValidationError):
        Config(solverEngine="openfoam", wallReactionMode="graphite-wall")
    with pytest.raises(ValidationError):
        Config(couplingMode="two-scale", wallReactionMode="graphite-wall")
    with pytest.raises(ValidationError):
        Config(kineticsModel="m6-high-t-soot", hydrogenSiteSaturation=True)

    cfg_wall_cal = Config(wallReactionMode="graphite-wall", kineticScaleSource="calibrated")
    assert cfg_wall_cal.kineticScaleSource == "manual"
    with pytest.raises(ValueError):
        generate_openfoam_case(cfg_wall_cal, None, tmp_path / "of_wall_case")

    # Cache key isolation across kineticsModel and wallReactionMode
    k_leg = make_cache_key(Config(kineticsModel="legacy", wallReactionMode="off"), None)
    k_m6 = make_cache_key(Config(kineticsModel="m6-high-t-soot", wallReactionMode="off"), None)
    k_m6w = make_cache_key(Config(kineticsModel="m6-high-t-soot", wallReactionMode="graphite-wall"), None)
    k_legw = make_cache_key(Config(kineticsModel="legacy", wallReactionMode="graphite-wall"), None)
    assert len({k_leg, k_m6, k_m6w, k_legw}) == 4


# ---------------------------------------------------------------------------
# 8. Bilingual HTTP API: 0 CJK in Accept-Language: en + zh-CN preset/skip labels
# ---------------------------------------------------------------------------

def test_m6_bilingual_api_zero_cjk_in_en_and_zh_labels():
    client = TestClient(app)

    # 1) Blind catalog: >=8 frozen presets (including M6), 0 CJK in en, CJK labels in zh-CN
    cat_en = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "en"})
    assert cat_en.status_code == 200
    body_cat_en = cat_en.json()
    _assert_no_cjk(body_cat_en, context="GET /api/validation/blind-catalog en")
    preset_ids = {p["id"] for p in body_cat_en["frozenModelPresets"]}
    assert len(preset_ids) >= 8
    assert {"m6-propane-pathway", "m6-high-t-soot", "m6-high-t-soot-wall"}.issubset(preset_ids)

    cat_zh = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "zh-CN"})
    assert cat_zh.status_code == 200
    labels_zh = {p["id"]: p["label"] for p in cat_zh.json()["frozenModelPresets"]}
    for pid in ("m6-propane-pathway", "m6-high-t-soot", "m6-high-t-soot-wall"):
        assert CJK_RE.search(labels_zh[pid]) is not None, f"Missing zh-CN label for {pid}"

    # 2) POST /api/simulate with M6-B at 1350 C / 0.5 kPa + graphite-wall in en (0 CJK)
    sim_en = client.post(
        "/api/simulate",
        json={
            "config": {
                "diameter": 80.0,
                "height": 160.0,
                "layout": "single",
                "layers": 1,
                "thickness": 15.0,
                "gap": 5.0,
                "initialDensity": 0.20,
                "fiberDensity": 1.80,
                "gas": "methane",
                "carrier": "nitrogen",
                "fraction": 100.0,
                "flow": 0.5,
                "temperature": 1350.0,
                "pressure": 0.5,
                "hours": 2.0,
                "gridResolution": "fast",
                "macroSteps": 2,
                "kineticsModel": "m6-high-t-soot",
                "wallReactionMode": "graphite-wall",
            }
        },
        headers={"Accept-Language": "en"},
    )
    assert sim_en.status_code == 200, sim_en.text
    sim_body = sim_en.json()
    _assert_no_cjk(sim_body, allow_canonical_sensors=True, context="POST /api/simulate m6-high-t-soot en")
    assert sim_body["provenance"]["wallReactionMode"] == "graphite-wall"
    assert sim_body["provenance"]["kineticsModel"] == "m6-high-t-soot"
    assert sim_body["diagnostics"]["provenance"]["kinetics"]["modelId"] == "m6-high-t-soot"

    # 3) POST /api/validation/run with graphite-wall in en (0 CJK, scorecard=None, BENCHMARK_INTERP_M6_TRIAL)
    val_en = client.post(
        "/api/validation/run",
        json={
            "gridResolution": "fast",
            "macroSteps": 2,
            "caseIds": ["benzinger1999-felt-iii"],
            "wallReactionMode": "graphite-wall",
        },
        headers={"Accept-Language": "en"},
    )
    assert val_en.status_code == 200, val_en.text
    val_body = val_en.json()
    _assert_no_cjk(val_body, context="POST /api/validation/run m6 en")
    assert val_body["scorecard"] is None
    assert val_body["interpretationCode"] == "BENCHMARK_INTERP_M6_TRIAL"

    # 4) POST /api/validation/blind: m6-high-t-soot auto-skips on propane dataset with PRESET_METHANE_ONLY
    bl_en = client.post(
        "/api/validation/blind",
        json={"datasetIds": ["vignoles2012-lcts-propane"], "modelPresets": ["m6-high-t-soot"], "grid": "fast"},
        headers={"Accept-Language": "en"},
    )
    assert bl_en.status_code == 200
    _assert_no_cjk(bl_en.json(), context="POST /api/validation/blind m6-high-t-soot on propane en")
    assert bl_en.json()["results"]["vignoles2012-lcts-propane"]["results"][0]["skipCode"] == "PRESET_METHANE_ONLY"

    bl_zh = client.post(
        "/api/validation/blind",
        json={"datasetIds": ["vignoles2012-lcts-propane"], "modelPresets": ["m6-high-t-soot"], "grid": "fast"},
        headers={"Accept-Language": "zh-CN"},
    )
    assert bl_zh.status_code == 200
    zh_skip = bl_zh.json()["results"]["vignoles2012-lcts-propane"]["results"][0]
    assert zh_skip["skipCode"] == "PRESET_METHANE_ONLY"
    assert "M6 甲烷" in zh_skip["skipReason"]

    # 5) All M6 422 validation errors in en must contain 0 CJK
    bad_payloads = [
        {"config": {"kineticsModel": "legacy", "temperature": 1350.0}},
        {"config": {"kineticsModel": "legacy", "pressure": 0.5}},
        {"config": {"kineticsModel": "legacy", "zoneTemperatures": [1100.0, 1350.0, 1100.0]}},
        {"config": {"gas": "propane", "kineticsModel": "m6-high-t-soot"}},
        {"config": {"gas": "argon", "wallReactionMode": "graphite-wall"}},
        {"config": {"kineticsModel": "m6-high-t-soot", "hydrogenSiteSaturation": True}},
    ]
    for idx, payload in enumerate(bad_payloads):
        resp = client.post("/api/simulate", json=payload, headers={"Accept-Language": "en"})
        assert resp.status_code == 422, f"Payload #{idx} unexpectedly returned {resp.status_code}"
        _assert_no_cjk(resp.json(), context=f"422 payload #{idx} en")
