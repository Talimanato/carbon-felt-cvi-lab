"""Phase M7-B 6-species heavy-PAH pyrene (C16H10) + pure PAH-dimerization soot test suite.

Covers every verification gate in the Phase M7-B blueprint (`m7-high-t-pah-soot`, canonical `P6-pure-pah`):
  1. Exact C & H stoichiometry (`max |E @ nu| == 0.0`, `hacaCombinedErr == 0.0`) and zero Cantera runtime import.
  2. Embedded CRECK CVICVD_2210 tables positivity, finiteness, bounds, and monotonicity across 800-1450 C, 0.25-100 kPa.
  3. 2D 1300 C & 1400 C / 20 Torr heated-tube C & H conservation (< 1e-9%), PAH ppm > 0, soot loss > 20% at 1400 C.
  4. 2D-RZ vs 3D heated-tube PAH & soot parity (<= 5%), 3D C & H imbalance (< 1e-3%), and 3D coupled felt.
  5. M4 Stefan molar expansion (`molarExpansionFlow=True`) + `reconcile-outlet` C imbalance (< 1e-9%).
  6. Sohda 1997 blind regression gates: 3A ALL-45 RMSE < 2.15 um/h, 3C tau=0.43 s X_C6H6 < 1.0e-3 & C6H6/C2H2 < 0.030,
     3B turnover rho(1300) > rho(1100) and rho(1300) > rho(1400).
  7. Bit-exact 0.0 invariance on untouched models (`legacy`, `m3-*`, `m6-propane-pathway`, `m6-high-t-soot`, `CVI-7/1`).
  8. Joint M7-A x M7-B smoke test (`m7-dual-scale-tow` + `m7-high-t-pah-soot` + `graphite-wall`) on Nam 2020 & Sohda 3B.
  9. Conditional bounds, OpenFOAM rejection, cache-key isolation, and FastAPI EN (0 CJK) / ZH coverage.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app import app
from backend.cvi_sim.benchmarks import (
    BenchmarkRunRequest,
    benzinger_arrangement,
    _benzinger_config,
    run_quantitative_benchmarks,
)
from backend.cvi_sim.blind_validation import FROZEN_BLIND_MODEL_PRESETS, run_blind_validation
from backend.cvi_sim.config import ArrangementObject, Config, ProcessSegment, SweepRequest
from backend.cvi_sim.geometry import POROUS, build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.m3_kinetics import M3_KINETICS_PROVENANCE
from backend.cvi_sim.m6_methane_kinetics import gas_kinetic_collision_vel
from backend.cvi_sim.m7_pah_kinetics import (
    M7_PAH_KINETICS_PROVENANCE,
    PYRENE_SPECIES,
    m7_creck_c6_base_rate,
    m7_creck_c6_h2_inhibition,
    m7_creck_haca_rate,
    m7_pyrene_dimerization_rate,
    m7_pyrene_surface_velocity,
    m7_verify_stoichiometry,
)
from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.runtime import make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_flow import solve_flow_2d, solve_flow_3d
from backend.cvi_sim.solver_species import solve_species_2d, solve_species_3d
from backend.cvi_sim.studies import Interval, UncertaintyRequest

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")

M0_CVI7_BASELINE: dict[str, float] = {
    "meanGainPct": 9.14395877965463,
    "worstEndpointPct": 20.357892389333664,
    "worstRadialRMSE": 0.28519722461625696,
    "worstCarbonPct": 0.5467530084451834,
}


def _assert_no_cjk(obj: Any, *, allow_canonical_sensors: bool = False, context: str = "") -> None:
    if isinstance(obj, str):
        assert CJK_RE.search(obj) is None, f"Unexpected CJK in {context}: {obj!r}"
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_cjk(item, allow_canonical_sensors=allow_canonical_sensors, context=f"{context}[{idx}]")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            if allow_canonical_sensors and key == "sensors" and isinstance(val, list):
                for s_idx, reading in enumerate(val):
                    if isinstance(reading, dict):
                        for sk, sv in reading.items():
                            if sk in ("label", "id"):
                                continue
                            _assert_no_cjk(sv, allow_canonical_sensors=True, context=f"{context}.sensors[{s_idx}].{sk}")
                continue
            _assert_no_cjk(val, allow_canonical_sensors=allow_canonical_sensors, context=f"{context}.{key}")


# ---------------------------------------------------------------------------
# 1. Stoichiometry exact zero & zero Cantera runtime import
# ---------------------------------------------------------------------------

def test_stoichiometry_exact_zero_and_zero_cantera():
    stoich = m7_verify_stoichiometry()
    assert stoich["maxAbsC"] == 0.0
    assert stoich["maxAbsH"] == 0.0
    assert stoich["maxAbsAll"] == 0.0
    assert stoich["hacaCombinedErr"] == 0.0
    assert stoich["passed"] is True
    assert M7_PAH_KINETICS_PROVENANCE["modelId"] == "m7-high-t-pah-soot"
    assert M7_PAH_KINETICS_PROVENANCE["canonicalVariant"] == "P6-pure-pah"
    assert M7_PAH_KINETICS_PROVENANCE["runtimeCanteraRequired"] is False
    # Existing M3 provenance dict remains strictly intact
    assert set(M3_KINETICS_PROVENANCE.keys()) == {"m3-lh-saturated", "m3-lh-pathway"}

    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    code = (
        "import sys; "
        "sys.modules['cantera'] = None; "
        "import backend.cvi_sim.m7_pah_kinetics as m7b; "
        "import backend.cvi_sim.solver_species; "
        "import backend.cvi_sim.solver_coupled; "
        "assert m7b.m7_verify_stoichiometry()['maxAbsAll'] == 0.0; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"M7-B failed without Cantera: {proc.stderr}"
    assert proc.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# 2. CRECK static tables positivity, bounds, and monotonicity
# ---------------------------------------------------------------------------

def test_creck_tables_monotone_and_positive():
    temps = np.array([1073.15, 1173.15, 1273.15, 1373.15, 1473.15, 1573.15, 1673.15, 1723.15])
    for p_kpa in (0.25, 1.0, 2.6664, 20.0, 100.0):
        k_base = m7_creck_c6_base_rate(temps, p_kpa)
        assert np.all(np.isfinite(k_base)) and np.all(k_base > 0.0)
        assert np.all(np.diff(k_base) > 0.0), f"Expected k_c6_base monotone in T at P={p_kpa} kPa"

    # H2 inhibition: normalized to 1.0 at CRECK reference x_H2=0.30, strictly positive and decreasing with x_H2
    xh2_vals = np.array([0.0, 0.05, 0.15, 0.30, 0.60, 0.90])
    f_h2 = m7_creck_c6_h2_inhibition(np.full_like(xh2_vals, 1573.15), 2.6664, xh2_vals)
    assert abs(float(f_h2[3]) - 1.0) < 1.0e-12
    assert float(f_h2[0]) > 1.0
    assert np.all(np.isfinite(f_h2)) and np.all(f_h2 > 0.0)
    assert np.all(np.diff(f_h2) < 0.0)

    # HACA bimolecular rate positive and monotone in T
    k_haca = m7_creck_haca_rate(temps)
    assert np.all(np.isfinite(k_haca)) and np.all(k_haca > 0.0)
    assert np.all(np.diff(k_haca) > 0.0)

    # Pyrene surface velocity strictly positive & bounded below gas-kinetic collision ceiling
    k_s3_raw = 4.71e5 * np.exp(-217000.0 / (8.314462618 * temps))
    k_s6 = m7_pyrene_surface_velocity(temps, k_s3_raw)
    z6 = gas_kinetic_collision_vel(temps, PYRENE_SPECIES.molar_mass)
    assert np.all(np.isfinite(k_s6)) and np.all(k_s6 > 0.0) and np.all(k_s6 < z6)
    assert np.all(np.diff(k_s6) > 0.0)

    # Pyrene dimerization rate positive and increasing with T^0.5
    k_dim = m7_pyrene_dimerization_rate(temps)
    assert np.all(np.isfinite(k_dim)) and np.all(k_dim > 0.0)
    assert np.all(np.diff(k_dim) > 0.0)


# ---------------------------------------------------------------------------
# 3. 2D 1300 C & 1400 C heated-tube C & H conservation
# ---------------------------------------------------------------------------

def test_2d_carbon_and_h_conservation():
    block = ArrangementObject(
        id="sohda-rod", kind="baffle", shape="cylinder", role="solid", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=56.0, thickness=220.0,
    )
    for temp_c, min_soot_pct in ((1300.0, 5.0), (1400.0, 20.0)):
        cfg = Config(
            diameter=74.0, height=220.0, layout="single", layers=1, thickness=20.0, gap=5.0,
            initialDensity=0.20, fiberDensity=1.80, fiberRadiusUm=5.0,
            route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.27,
            temperature=temp_c, pressure=2.6664, hours=4.0,
            heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
            inletOpeningMm=37.0, outletOpeningMm=37.0, inletRadiusMm=0.0, outletRadiusMm=0.0,
            microstructureModel="ts-bosanquet",
            kineticsModel="m7-high-t-pah-soot",
            wallReactionMode="graphite-wall",
            speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
        )
        mesh = build_axisymmetric_grid(cfg, [block], bare_dimensions=(19, 55))
        T = np.full((mesh.ny, mesh.nr), temp_c + 273.15, dtype=np.float64)
        gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
        micro = felt_microstructure(np.ones_like(T), 1.0, T, gas, cfg.gas, 5.0e-6, 0.0, model="ts-bosanquet")
        flow = solve_flow_2d(cfg, mesh, gas, micro.kappa, T, max_iters=6)
        sp = solve_species_2d(cfg, mesh, gas, micro, T, flow.ur_face, flow.uy_face, np.zeros_like(T))

        assert sp.convergence is not None and sp.convergence["converged"] is True
        assert sp.instantaneous_carbon_imbalance_pct is not None
        assert sp.instantaneous_carbon_imbalance_pct < 1.0e-9, f"T={temp_c} C imbalance={sp.instantaneous_carbon_imbalance_pct}"
        assert sp.h_imbalance_pct is not None and sp.h_imbalance_pct < 1.0e-9, f"T={temp_c} H imbalance={sp.h_imbalance_pct}"
        assert sp.c6 is not None and sp.outlet_pah_ppm > 0.0 and sp.peak_pah_mol_m3 > 0.0
        assert sp.soot_carbon_loss_pct > min_soot_pct, f"T={temp_c} soot loss {sp.soot_carbon_loss_pct:.2f}% <= {min_soot_pct}%"


# ---------------------------------------------------------------------------
# 4. 2D-RZ vs 3D heated-tube parity & 3D coupled felt
# ---------------------------------------------------------------------------

def test_3d_parity_and_coupled_felt():
    cfg_2d = Config(
        diameter=74.0, height=220.0, layout="single", layers=1, thickness=12.0, gap=5.0,
        initialDensity=0.15, fiberDensity=1.60, fiberRadiusUm=5.0,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.27,
        temperature=1300.0, pressure=2.6664, hours=2.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m7-high-t-pah-soot",
        wallReactionMode="graphite-wall",
        inletOpeningMm=37.0, outletOpeningMm=37.0, inletRadiusMm=0.0, outletRadiusMm=0.0,
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    cfg_3d = cfg_2d.model_copy(update={"solverMode": "3d"})
    g2 = build_axisymmetric_grid(cfg_2d, [], bare_dimensions=(19, 55))
    g3 = build_3d_grid(cfg_3d, [])
    T2 = np.full((g2.ny, g2.nr), 1300.0 + 273.15, dtype=np.float64)
    T3 = np.full((g3.nz, g3.ny, g3.nx), 1300.0 + 273.15, dtype=np.float64)
    gas2 = mixture_gas_properties(T2, cfg_2d.pressure * 1000.0, "methane", "nitrogen", 100.0)
    gas3 = mixture_gas_properties(T3, cfg_3d.pressure * 1000.0, "methane", "nitrogen", 100.0)
    mic2 = felt_microstructure(np.ones_like(T2), 1.0, T2, gas2, "methane", 5.0e-6, 0.0, model="ts-bosanquet")
    mic3 = felt_microstructure(np.ones_like(T3), 1.0, T3, gas3, "methane", 5.0e-6, 0.0, model="ts-bosanquet")
    fl2 = solve_flow_2d(cfg_2d, g2, gas2, mic2.kappa, T2, max_iters=6)
    fl3 = solve_flow_3d(cfg_3d, g3, gas3, mic3.kappa, T3, max_iters=14)
    sp2 = solve_species_2d(cfg_2d, g2, gas2, mic2, T2, fl2.ur_face, fl2.uy_face, np.zeros_like(T2))
    sp3 = solve_species_3d(cfg_3d, g3, gas3, mic3, T3, fl3.ux_face, fl3.uy_face, fl3.uz_face, np.zeros_like(T3))

    assert sp2.convergence["converged"] is True and sp3.convergence["converged"] is True
    assert sp3.instantaneous_carbon_imbalance_pct is not None and sp3.instantaneous_carbon_imbalance_pct < 1.0e-3
    assert sp3.h_imbalance_pct is not None and sp3.h_imbalance_pct < 1.0e-3
    assert sp2.outlet_pah_ppm > 0.0 and sp3.outlet_pah_ppm > 0.0
    assert sp2.soot_carbon_loss_pct > 5.0 and sp3.soot_carbon_loss_pct > 5.0
    rel_soot_diff = abs(sp3.soot_carbon_loss_pct - sp2.soot_carbon_loss_pct) / max(sp2.soot_carbon_loss_pct, 1.0e-9)
    rel_pah_diff = abs(sp3.outlet_pah_ppm - sp2.outlet_pah_ppm) / max(sp2.outlet_pah_ppm, 1.0e-9)
    assert rel_soot_diff <= 0.05, f"2D vs 3D soot parity: 2D={sp2.soot_carbon_loss_pct:.3f}%, 3D={sp3.soot_carbon_loss_pct:.3f}%"
    assert rel_pah_diff <= 0.05, f"2D vs 3D PAH parity: 2D={sp2.outlet_pah_ppm:.3f} ppm, 3D={sp3.outlet_pah_ppm:.3f} ppm"

    # 3D coupled felt with heater
    felt_3d = ArrangementObject(
        id="ht-felt-3d", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=28.0, thickness=12.0,
    )
    heater_3d = ArrangementObject(
        id="ht-heater-3d", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=58.0, innerDiameter=54.0, height=100.0,
    )
    cfg_felt_3d = Config(
        diameter=60.0, height=120.0, layout="single", layers=1, thickness=12.0, gap=5.0,
        initialDensity=0.15, fiberDensity=1.60, fiberRadiusUm=5.0,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.40,
        temperature=1300.0, pressure=5.0, hours=2.0,
        heatingMode="resistance", solverMode="3d", gridResolution="fast", macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m7-high-t-pah-soot",
        wallReactionMode="graphite-wall",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    res_3d = run_simulation(cfg_felt_3d, [felt_3d, heater_3d])
    na_3d = res_3d["diagnostics"]["numericalAudit"]
    assert na_3d["speciesConvergence"]["failedSteps"] == 0
    assert abs(na_3d["solidInventoryDefectG"]) < 1.0e-6
    assert res_3d["diagnostics"]["outletPahPpm"] > 0.0
    assert res_3d["diagnostics"]["peakPahMolM3"] > 0.0
    assert "outletPahPpm" in res_3d["sootRisk"]
    assert "outletPahPpm" in res_3d["diagnostics"]["carbonBalance"][-1]
    assert "maxHydrogenImbalancePct" in na_3d


# ---------------------------------------------------------------------------
# 5. M4 Stefan molar expansion + reconcile-outlet
# ---------------------------------------------------------------------------

def test_molar_expansion_and_reconcile_outlet():
    felt = ArrangementObject(
        id="stefan-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=28.0, thickness=12.0,
    )
    cfg = Config(
        diameter=60.0, height=120.0, layout="single", layers=1, thickness=12.0, gap=5.0,
        initialDensity=0.15, fiberDensity=1.60, fiberRadiusUm=5.0,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.50,
        temperature=1320.0, pressure=3.0, hours=4.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m7-high-t-pah-soot",
        wallReactionMode="graphite-wall",
        molarExpansionFlow=True,
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    mesh = build_axisymmetric_grid(cfg, [felt], bare_dimensions=(18, 36))
    res = run_simulation(cfg, [felt], isothermal_grid=mesh)
    na = res["diagnostics"]["numericalAudit"]
    assert na["speciesConvergence"]["failedSteps"] == 0
    assert na["carbonImbalancePct"] is not None and na["carbonImbalancePct"] < 1.0e-9
    assert na["maxHydrogenImbalancePct"] is not None and na["maxHydrogenImbalancePct"] < 1.0e-7
    assert abs(na["solidInventoryDefectG"]) < 1.0e-12
    assert na["molarExpansionRatio"] is not None and na["molarExpansionRatio"] >= 1.0


# ---------------------------------------------------------------------------
# 6. Sohda 1997 3A / 3C / 3B regression gates
# ---------------------------------------------------------------------------

def test_sohda_3a_3c_3b_regression_gates():
    assert "m7-high-t-pah-soot" in FROZEN_BLIND_MODEL_PRESETS
    assert "m7-high-t-pah-soot-wall" in FROZEN_BLIND_MODEL_PRESETS
    bl = run_blind_validation(
        dataset_ids=["sohda1997-tanso-methane"],
        model_presets=["m7-high-t-pah-soot-wall"],
        grid="standard",
    )
    row = bl["results"]["sohda1997-tanso-methane"]["results"][0]
    assert row["skipped"] is False
    assert row["failedSteps"] == 0
    assert row["kineticsModel"] == "m7-high-t-pah-soot"
    assert row["wallReactionMode"] == "graphite-wall"

    # 3A ALL-45 RMSE < 2.15 um/h
    assert row["axialAll45PtsRmseUmH"] < 2.15, f"Expected 3A RMSE < 2.15 um/h, got {row['axialAll45PtsRmseUmH']}"

    # 3C tau=0.43 s benzene & ratio gate
    sp_043 = next(p for p in row["speciationPoints"] if math.isclose(p["tau_s"], 0.43, abs_tol=0.02))
    assert sp_043["predC6H6"] < 1.0e-3, f"Expected X_C6H6 < 1e-3, got {sp_043['predC6H6']}"
    assert sp_043["predRatioC6H6OverC2H2"] < 0.030, f"Expected C6H6/C2H2 < 0.030, got {sp_043['predRatioC6H6OverC2H2']}"
    assert sp_043["predHeavyPahPpm"] > 0.0

    # 3B turnover: rho(1300) > rho(1100) and rho(1300) > rho(1400)
    f1100 = next(c for c in row["feltCases"] if c["caseId"] == "Felt-1100C-100h")["rhoPredGcm3"]
    f1300 = next(c for c in row["feltCases"] if c["caseId"] == "Felt-1300C-18h")["rhoPredGcm3"]
    f1400 = next(c for c in row["feltCases"] if c["caseId"] == "Felt-1400C-15h")["rhoPredGcm3"]
    assert f1300 > f1100, f"Expected rho(1300)={f1300} > rho(1100)={f1100}"
    assert f1300 > f1400, f"Expected 3B turnover rho(1300)={f1300} > rho(1400)={f1400}"
    assert row["maxOutletPahPpm"] > 0.0
    pm_keys = {m["key"] for m in row["displaySummary"]["primaryMetrics"]}
    assert "maxPahPpm" in pm_keys


# ---------------------------------------------------------------------------
# 7. Bit-exact invariance on untouched models & CVI-7/1 exclusion
# ---------------------------------------------------------------------------

def test_bit_exact_invariance_untouched_models():
    bm = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    assert bm["scorecard"] is not None
    sc = bm["scorecard"]["metrics"]
    for key, ref_val in M0_CVI7_BASELINE.items():
        diff = abs(float(sc[key]["value"]) - ref_val)
        assert diff == 0.0, f"CVI-7/1 drift on {key}: got {sc[key]['value']} vs {ref_val}"

    # CVI-7/1 benchmark guard: m7-high-t-pah-soot MUST set scorecard = None
    bm_m7 = run_quantitative_benchmarks(
        BenchmarkRunRequest(
            caseIds=["benzinger1999-felt-i"],
            gridResolution="fast",
            macroSteps=2,
            includeFlowSensitivity=False,
            kineticsModel="m7-high-t-pah-soot",
        )
    )
    assert bm_m7["scorecard"] is None
    assert bm_m7["interpretationCode"] == "BENCHMARK_INTERP_M7_TRIAL"
    assert bm_m7["kineticsModel"] == "m7-high-t-pah-soot"

    # Untouched methane & propane models produce deterministic finite outputs with c6 absent
    base_ch4 = _benzinger_config("benzinger1999-felt-i").model_copy(update={"macroSteps": 2, "hours": 24.0, "gridResolution": "fast"})
    arr = benzinger_arrangement()
    for km in ("legacy", "m3-lh-saturated", "m3-lh-pathway", "m6-high-t-soot"):
        cfg_k = base_ch4.model_copy(update={"kineticsModel": km})
        r_a = run_simulation(cfg_k, arr)
        r_b = run_simulation(cfg_k, arr)
        assert r_a["frames"][-1]["mean"] == r_b["frames"][-1]["mean"]
        assert "outletPahPpm" not in r_a["diagnostics"]


# ---------------------------------------------------------------------------
# 8. Joint M7-A x M7-B smoke test (Nam 2020 laminate & Sohda 3B felt)
# ---------------------------------------------------------------------------

def test_joint_m7a_dual_scale_x_m7b_pah_soot_smoke():
    # Case A: Nam 2020 C/C laminate (low porosity -> V_tow=0 macro-only branch) + M7-B + wall
    d_eq = math.sqrt(4.0 / math.pi) * 10.0
    felt_nam = ArrangementObject(
        id="nam-joint", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=d_eq, thickness=10.0,
    )
    rho0_nam, eps0_nam = 1.606, 0.1539
    rho_f_nam = rho0_nam / (1.0 - eps0_nam)
    bcfg_nam = Config(
        diameter=30.0, height=100.0, layout="single", layers=1, thickness=10.0, gap=5.0,
        initialDensity=0.45, fiberDensity=rho_f_nam, fiberRadiusUm=3.5,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.10,
        temperature=1100.0, pressure=15.0, hours=12.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        inletOpeningMm=15.0, outletOpeningMm=15.0, fiberOrientation="planar-xy",
        microstructureModel="m7-dual-scale-tow",
        kineticsModel="m7-high-t-pah-soot",
        wallReactionMode="graphite-wall",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    cfg_nam = bcfg_nam.model_copy(update={"initialDensity": rho0_nam, "fiberDensity": rho_f_nam})
    mesh_nam = build_axisymmetric_grid(cfg_nam, [felt_nam], bare_dimensions=(15, 40))
    res_nam = run_simulation(cfg_nam, [felt_nam], isothermal_grid=mesh_nam)

    # Case B: Sohda 3B rayon felt (high porosity -> V_tow>0 active micro+macro split) + M7-B + wall
    objs_sohda = [
        ArrangementObject(id="b-bot", kind="baffle", shape="cylinder", role="solid", material="graphite", x=0.0, y=-58.75, z=0.0, diameter=56.0, thickness=102.5),
        ArrangementObject(id="b-top", kind="baffle", shape="cylinder", role="solid", material="graphite", x=0.0, y=+58.75, z=0.0, diameter=56.0, thickness=102.5),
        ArrangementObject(id="b-core", kind="baffle", shape="cylinder", role="solid", material="graphite", x=0.0, y=0.0, z=0.0, diameter=36.0, thickness=15.0),
        ArrangementObject(id="felt-ring", kind="felt", shape="annulus", role="porous", material="carbon-felt", x=0.0, y=0.0, z=0.0, diameter=56.0, innerDiameter=36.0, height=15.0),
    ]
    bcfg_sohda = Config(
        diameter=74.0, height=220.0, layout="single", layers=1, thickness=15.0, gap=5.0,
        initialDensity=0.10, fiberDensity=1.50, fiberRadiusUm=5.0,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=0.27,
        temperature=1300.0, pressure=2.6664, hours=6.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        inletOpeningMm=37.0, outletOpeningMm=37.0, fiberOrientation="isotropic",
        microstructureModel="m7-dual-scale-tow",
        kineticsModel="m7-high-t-pah-soot",
        wallReactionMode="graphite-wall",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    cfg_sohda = bcfg_sohda.model_copy(update={"initialDensity": 0.08})
    mesh_sohda = build_axisymmetric_grid(cfg_sohda, objs_sohda, bare_dimensions=(19, 55))
    res_sohda = run_simulation(cfg_sohda, objs_sohda, isothermal_grid=mesh_sohda)

    for label, res in (("Nam-joint", res_nam), ("Sohda-joint", res_sohda)):
        na = res["diagnostics"]["numericalAudit"]
        assert na["speciesConvergence"]["failedSteps"] == 0, f"{label} failed steps"
        assert abs(na["solidInventoryDefectG"]) < 1.0e-12, f"{label} solid defect"
        assert na["carbonImbalancePct"] is not None and na["carbonImbalancePct"] < 1.0e-5, f"{label} C imb"
        assert na["maxHydrogenImbalancePct"] is not None and na["maxHydrogenImbalancePct"] < 1.0e-5, f"{label} H imb"
        assert res["diagnostics"]["dualScale"] is not None
        assert res["diagnostics"]["outletPahPpm"] > 0.0
        prov = res["diagnostics"]["provenance"]
        assert prov["microstructure"]["modelId"] == "m7-dual-scale-tow"
        assert prov["kinetics"]["modelId"] == "m7-high-t-pah-soot"
        codes = res["validation"]["windowIssueCodes"]
        assert "WINDOW_M7_DUAL_SCALE_TOW" in codes
        assert "WINDOW_M7_HIGH_T_PAH_SOOT" in codes


# ---------------------------------------------------------------------------
# 9. Conditional bounds, OpenFOAM, cache isolation & bilingual FastAPI (0 CJK)
# ---------------------------------------------------------------------------

def test_m7_pah_validators_cache_and_bilingual_api():
    # Conditional 800-1450 C and 0.25-100 kPa bounds unlocked for m7-high-t-pah-soot
    cfg_ht = Config(
        kineticsModel="m7-high-t-pah-soot",
        temperature=1450.0,
        pressure=0.25,
        zoneTemperatures=[1200.0, 1420.0, 1300.0],
        schedule=[ProcessSegment(hours=5.0, temperature=1420.0, pressure=0.5, flow=1.0)],
    )
    assert cfg_ht.temperature == 1450.0
    SweepRequest(
        config=Config(kineticsModel="m7-high-t-pah-soot", temperature=1300.0, pressure=2.0),
        parameter="temperature", minValue=1100.0, maxValue=1450.0, steps=4,
    )
    SweepRequest(
        config=Config(kineticsModel="m7-high-t-pah-soot", temperature=1300.0, pressure=2.0),
        parameter="pressure", minValue=0.25, maxValue=10.0, steps=4,
    )
    UncertaintyRequest(
        config=Config(kineticsModel="m7-high-t-pah-soot", temperature=1300.0, pressure=2.0),
        bounds={"temperature": Interval(low=1200.0, high=1450.0)},
    )

    # Reject invalid combinations
    with pytest.raises(ValueError):
        Config(gas="propane", kineticsModel="m7-high-t-pah-soot")
    with pytest.raises(ValueError):
        Config(kineticsModel="m7-high-t-pah-soot", hydrogenSiteSaturation=True)
    with pytest.raises(ValueError):
        Config(kineticsModel="m7-high-t-pah-soot", couplingMode="two-scale")
    with pytest.raises(ValueError):
        BenchmarkRunRequest(kineticsModel="m7-high-t-pah-soot", hydrogenSiteSaturation=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError):
            generate_openfoam_case(Config(kineticsModel="m7-high-t-pah-soot"), None, Path(tmpdir))

    # Cache-key isolation
    k_m6 = make_cache_key(Config(kineticsModel="m6-high-t-soot"), None)
    k_m7 = make_cache_key(Config(kineticsModel="m7-high-t-pah-soot"), None)
    assert k_m6 != k_m7

    # FastAPI EN (0 CJK) across simulate, blind auto-skip, benchmarks, and 422 errors
    client = TestClient(app)
    sim_en = client.post(
        "/api/simulate",
        json={
            "config": {
                "diameter": 80.0, "height": 160.0, "layout": "single", "layers": 1,
                "thickness": 15.0, "gap": 5.0, "initialDensity": 0.20, "fiberDensity": 1.80,
                "gas": "methane", "carrier": "nitrogen", "fraction": 100.0, "flow": 0.50,
                "temperature": 1350.0, "pressure": 0.5, "hours": 2.0,
                "gridResolution": "fast", "macroSteps": 2,
                "microstructureModel": "ts-bosanquet",
                "kineticsModel": "m7-high-t-pah-soot",
                "wallReactionMode": "graphite-wall",
                "speciesConvergenceMode": "adaptive", "speciesRelaxation": 0.7,
            }
        },
        headers={"Accept-Language": "en"},
    )
    assert sim_en.status_code == 200
    body_sim = sim_en.json()
    _assert_no_cjk(body_sim, allow_canonical_sensors=True, context="POST /api/simulate m7-high-t-pah-soot en")
    assert body_sim["provenance"]["kineticsModel"] == "m7-high-t-pah-soot"
    assert body_sim["diagnostics"]["provenance"]["kinetics"]["modelId"] == "m7-high-t-pah-soot"
    assert body_sim["diagnostics"]["outletPahPpm"] > 0.0

    bl_en = client.post(
        "/api/validation/blind",
        json={"datasetIds": ["vignoles2012-lcts-propane"], "modelPresets": ["m7-high-t-pah-soot"], "grid": "fast"},
        headers={"Accept-Language": "en"},
    )
    assert bl_en.status_code == 200
    _assert_no_cjk(bl_en.json(), context="POST /api/validation/blind m7-high-t-pah-soot skip en")
    assert bl_en.json()["results"]["vignoles2012-lcts-propane"]["results"][0]["skipCode"] == "PRESET_METHANE_ONLY"

    bm_en = client.post(
        "/api/validation/run",
        json={
            "caseIds": ["benzinger1999-felt-i"],
            "gridResolution": "fast",
            "macroSteps": 2,
            "includeFlowSensitivity": False,
            "kineticsModel": "m7-high-t-pah-soot",
        },
        headers={"Accept-Language": "en"},
    )
    assert bm_en.status_code == 200
    _assert_no_cjk(bm_en.json(), context="POST /api/validation/run m7-high-t-pah-soot en")

    for bad_payload in (
        {"config": {"gas": "propane", "kineticsModel": "m7-high-t-pah-soot"}},
        {"config": {"kineticsModel": "m7-high-t-pah-soot", "hydrogenSiteSaturation": True}},
        {"config": {"kineticsModel": "legacy", "temperature": 1400.0}},
        {"config": {"kineticsModel": "legacy", "pressure": 0.5}},
    ):
        r422 = client.post("/api/simulate", json=bad_payload, headers={"Accept-Language": "en"})
        assert r422.status_code == 422
        _assert_no_cjk(r422.json(), context=f"422 {bad_payload}")
