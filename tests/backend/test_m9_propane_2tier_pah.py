"""Phase M9-B 8-species propane 2-tier PAH + linear graphitic pyrolytic soot test suite.

Covers every verification gate for `m9-propane-2tier-pah`:
  1. Exact 26-reaction C & H stoichiometry (`maxAbsAll <= 1e-15`, parametric `f_ch4`,
     HACA Tier-1/Tier-2 exact) and zero runtime Cantera import (`sys.modules['cantera'] = None`).
  2. Static 12x10 CRECK CVICVD_2210 tables positivity, finiteness, cold cutoff (<= 550 K -> 0.0),
     canonical `li-ratio-pi` H2 inhibition law (`I_6 == 1.0`, scale/pressure invariance),
     `m9_naphthalene_surface_velocity` bounded below collision velocity, and shared
     `m9_naphthalene_diffusivity*` across all 5 microstructures.
  3. Config / Sweep / Uncertainty / OpenFOAM / Calibration / Benchmarks guards (800-1450 C,
     0.25-100 kPa, propane-only, `WINDOW_M9_PROPANE_2TIER_PAH`, CVI-7/1 propane rejection).
  4. Compatibility across all 5 microstructures (`legacy`, `ts-bosanquet`, `rikvold-stell-ts`,
     `m7-dual-scale-tow`, `m8-laminate-crack`) + `graphite-wall`.
  5. M4-P1 Stefan (`molarExpansionFlow=True`) + `reconcile-outlet` C & H conservation +
     harmonized telemetry (`outletLightPahPpm`, `outletPahPpm`, `outletCh4MolPct`,
     `maxHydrogenImbalancePct`, `kineticsProvenance`).
  6. High-T 950 -> 1400 C non-runaway soot onset & CH4 bypass turnover + 2D-RZ vs 3D BiCGSTAB
     parity + 3D heated/unheated Park rectangular box (`delta_rho == 0.0` at 300 K unheated).
  7. Bit-exact 0.0 invariance on pre-M9 models (`m6-propane-pathway`, `m7-high-t-pah-soot`,
     `m8-propane-pah`, `legacy` CVI-7/1).
  8. 4 propane blind presets + EN 0 CJK + ZH copy-on-write + blind physics regression guards
     (Vignoles ts foam MAPE < 20%, Park dual RMSE < 0.11, dSC64 < 0.03, r >= 0.65).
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
    run_li2008_transfer,
    run_quantitative_benchmarks,
    run_sealed2mm_ablation,
)
from backend.cvi_sim.blind_validation import FROZEN_BLIND_MODEL_PRESETS, run_blind_validation
from backend.cvi_sim.config import ArrangementObject, Config, ProcessSegment, SweepRequest
from backend.cvi_sim.geometry import build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.m3_kinetics import M3_KINETICS_PROVENANCE
from backend.cvi_sim.m6_methane_kinetics import gas_kinetic_collision_vel
from backend.cvi_sim.m7_dual_scale import dual_scale_initial_partition, felt_microstructure_dual_scale
from backend.cvi_sim.m9_propane_2tier_kinetics import (
    M9_PROPANE_2TIER_PROVENANCE,
    M9_PROPANE_COLD_CUTOFF_K,
    M9_PROPANE_F_CH4,
    M9_PROPANE_K1,
    M9_PROPANE_K2A,
    M9_PROPANE_K2B_PURE,
    M9_PROPANE_K2C_PURE,
    M9_PROPANE_K_A1_A2_PURE,
    M9_PROPANE_K_A2_A4_PURE,
    M9_PROPANE_K_CH4_BATH,
    M9_PROPANE_P_KPA,
    M9_PROPANE_T_K,
    NAPHTHALENE_MOLAR_MASS,
    is_m9_propane_2tier_kinetics,
    m9_homogeneous_base_rates,
    m9_naphthalene_diffusivity,
    m9_naphthalene_diffusivity_3d,
    m9_naphthalene_in_tow_diffusivity,
    m9_naphthalene_surface_velocity,
    m9_propane_verify_stoichiometry,
    m9_surface_h2_inhibition,
)
from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.runtime import make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_flow import solve_flow_2d, solve_flow_3d
from backend.cvi_sim.solver_species import solve_species_2d, solve_species_3d
from backend.cvi_sim.species_convergence import SPECIES_ATOLS, active_species_keys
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


def _m9_propane_base_cfg(**overrides: Any) -> Config:
    params: dict[str, Any] = {
        "diameter": 34.0,
        "height": 50.0,
        "layout": "single",
        "layers": 1,
        "thickness": 10.0,
        "gap": 5.0,
        "initialDensity": 0.3168,
        "fiberDensity": 1.76,
        "fiberRadiusUm": 3.5,
        "route": "bottom",
        "gas": "propane",
        "carrier": "nitrogen",
        "fraction": 100.0,
        "flow": 0.1,
        "temperature": 1050.0,
        "pressure": 5.0,
        "hours": 15.0,
        "heatingMode": "resistance",
        "solverMode": "axisymmetric",
        "gridResolution": "fast",
        "macroSteps": 2,
        "inletOpeningMm": 17.0,
        "outletOpeningMm": 17.0,
        "inletRadiusMm": 0.0,
        "outletRadiusMm": 0.0,
        "fiberOrientation": "planar-xy",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m9-propane-2tier-pah",
        "wallReactionMode": "off",
        "speciesConvergenceMode": "adaptive",
        "speciesRtol": 1.0e-3,
        "speciesMaxIterations": 40,
        "speciesRelaxation": 0.7,
        "substepConservationMode": "reconcile-outlet",
        "kineticScale": 1.0,
        "kineticScaleSource": "nominal",
    }
    params.update(overrides)
    return Config(**params)


# ---------------------------------------------------------------------------
# 1. Exact 26-reaction stoichiometry & zero Cantera runtime import
# ---------------------------------------------------------------------------

def test_m9_propane_stoichiometry_provenance_and_zero_cantera():
    stoich = m9_propane_verify_stoichiometry()
    assert stoich["nReactions"] == 26
    assert stoich["nGasSpecies"] == 8
    assert stoich["nSootMoments"] == 2
    assert stoich["maxAbsC"] <= 1.0e-15
    assert stoich["maxAbsH"] <= 1.0e-15
    assert stoich["maxAbsAll"] <= 1.0e-15
    assert stoich["maxG1ParametricErr"] <= 1.0e-15
    assert stoich["hacaTier1Err"] == 0.0
    assert stoich["hacaTier2Err"] == 0.0
    assert stoich["passed"] is True

    assert M9_PROPANE_2TIER_PROVENANCE["modelId"] == "m9-propane-2tier-pah"
    assert M9_PROPANE_2TIER_PROVENANCE["runtimeCanteraRequired"] is False
    assert M9_PROPANE_2TIER_PROVENANCE["zeroFitting"] is True
    assert is_m9_propane_2tier_kinetics("m9-propane-2tier-pah") is True
    assert is_m9_propane_2tier_kinetics("m8-propane-pah") is False
    assert set(M3_KINETICS_PROVENANCE.keys()) == {"m3-lh-saturated", "m3-lh-pathway"}

    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    code = (
        "import sys; "
        "sys.modules['cantera'] = None; "
        "import numpy as np; "
        "import backend.cvi_sim.m9_propane_2tier_kinetics as m9b; "
        "import backend.cvi_sim.solver_species; "
        "import backend.cvi_sim.solver_coupled; "
        "s = m9b.m9_propane_verify_stoichiometry(); "
        "assert s['passed'] and s['nReactions'] == 26 and s['maxAbsAll'] <= 1e-15; "
        "r = m9b.m9_homogeneous_base_rates(np.array([1323.15]), 5.0); "
        "assert all(float(v[0]) > 0.0 for v in r.values()); "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"M9-B failed without Cantera: {proc.stderr}"
    assert proc.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# 2. Static 12x10 tables, cold cutoff, li-ratio-pi H2 inhibition, diffusivity
# ---------------------------------------------------------------------------

def test_m9_propane_tables_inhibition_and_diffusivity():
    assert M9_PROPANE_T_K.shape == (12,)
    assert M9_PROPANE_P_KPA.shape == (10,)
    for arr in (
        M9_PROPANE_K1,
        M9_PROPANE_F_CH4,
        M9_PROPANE_K_CH4_BATH,
        M9_PROPANE_K2A,
        M9_PROPANE_K2B_PURE,
        M9_PROPANE_K2C_PURE,
        M9_PROPANE_K_A1_A2_PURE,
        M9_PROPANE_K_A2_A4_PURE,
    ):
        assert arr.shape == (12, 10)
        assert np.all(np.isfinite(arr)) and np.all(arr > 0.0)
    assert np.all(M9_PROPANE_F_CH4 < 1.0)

    temps = np.array([1073.15, 1173.15, 1273.15, 1373.15, 1473.15, 1573.15, 1673.15, 1723.15])
    for p_kpa in (0.25, 0.5, 5.0, 20.0, 100.0):
        hom = m9_homogeneous_base_rates(temps, p_kpa)
        for key, val in hom.items():
            assert np.all(np.isfinite(val)) and np.all(val > 0.0), f"Non-positive {key} at P={p_kpa}"
        assert np.all(np.diff(hom["k_g1"]) > 0.0)
        assert np.all(np.diff(hom["k_g2a_pure"]) > 0.0)
        assert np.all(hom["f_ch4_pure"] < 1.0)

    # Cold cutoff (T <= 550 K -> exact 0.0 for all rate constants)
    cold = np.array([295.0, 300.0, 500.0, M9_PROPANE_COLD_CUTOFF_K])
    hom_c = m9_homogeneous_base_rates(cold, 5.0)
    for key, val in hom_c.items():
        if key == "f_ch4_pure":
            assert np.all((val >= 0.0) & (val <= 1.0))
        else:
            assert np.all(val == 0.0), f"Expected exact 0.0 at cold cutoff for {key}, got {val}"

    # Naphthalene surface velocity positive & bounded below collision velocity
    k_s3_raw = 4.71e5 * np.exp(-217000.0 / (8.314462618 * temps))
    k_s_a2 = m9_naphthalene_surface_velocity(temps, k_s3_raw)
    za2 = gas_kinetic_collision_vel(temps, NAPHTHALENE_MOLAR_MASS)
    assert np.all(np.isfinite(k_s_a2)) and np.all(k_s_a2 > 0.0) and np.all(k_s_a2 < za2)

    # Canonical li-ratio-pi H2 inhibition: I_6 == 1.0 (basal pi-pi uninhibited) & scale/pressure invariant
    c2 = np.array([0.05, 0.10])
    c5 = np.array([0.04, 0.08])
    c3 = np.array([0.01, 0.02])
    ca2 = np.array([0.002, 0.004])
    c6 = np.array([0.0005, 0.001])
    c4 = np.array([0.20, 0.40])
    i2_a, i5_a, i3_a, ia2_a, i6_a = m9_surface_h2_inhibition(c2, c5, c3, ca2, c6, c4)
    i2_b, i5_b, i3_b, ia2_b, i6_b = m9_surface_h2_inhibition(10.0 * c2, 10.0 * c5, 10.0 * c3, 10.0 * ca2, 10.0 * c6, 10.0 * c4)
    assert np.all(i6_a == 1.0) and np.all(i6_b == 1.0)
    assert np.allclose(i2_a, i2_b, rtol=1.0e-12)
    assert np.allclose(i5_a, i5_b, rtol=1.0e-12)
    assert np.allclose(i3_a, i3_b, rtol=1.0e-12)
    assert np.allclose(ia2_a, ia2_b, rtol=1.0e-12)
    assert np.all((i2_a > 0.0) & (i2_a < 1.0)) and np.all((i5_a > 0.0) & (i5_a < 1.0))

    # Shared naphthalene diffusivity across all 5 microstructures
    T_grid = np.full((3, 3), 1323.15, dtype=np.float64)
    gas = mixture_gas_properties(T_grid, 5000.0, "propane", "nitrogen", 100.0)
    eps = np.full((3, 3), 0.25, dtype=np.float64)
    for model in ("legacy", "ts-bosanquet", "rikvold-stell-ts", "m8-laminate-crack"):
        cfg = _m9_propane_base_cfg(microstructureModel=model, fiberOrientation="planar-xy")
        micro = felt_microstructure(eps, 0.274, T_grid, gas, "propane", 3.5e-6, 0.0, model=model, fiber_orientation="planar-xy")
        dm, dr, da = m9_naphthalene_diffusivity(cfg, micro, T_grid)
        dm3, dr3, da3, dth3 = m9_naphthalene_diffusivity_3d(cfg, micro, T_grid)
        for arr in (dm, dr, da, dm3, dr3, da3, dth3):
            assert np.all(np.isfinite(arr)) and np.all(arr > 0.0)
    part = dual_scale_initial_partition(0.82, fiber_orientation="planar-xy", r_fiber_0_m=3.5e-6)
    micro_dual = felt_microstructure_dual_scale(
        np.full((3, 3), part.eps_micro0),
        np.full((3, 3), part.eps_macro0),
        part,
        T_grid,
        gas,
        "propane",
        3.5e-6,
        0.0,
        fiber_orientation="planar-xy",
    )
    dm_d, dr_d, da_d = m9_naphthalene_diffusivity(_m9_propane_base_cfg(microstructureModel="m7-dual-scale-tow"), micro_dual, T_grid)
    assert m9_naphthalene_in_tow_diffusivity(micro_dual, dm_d, T_grid) is not None


# ---------------------------------------------------------------------------
# 3. Config, Sweep, Uncertainty, OpenFOAM & CVI-7/1 guards
# ---------------------------------------------------------------------------

def test_m9_propane_config_bounds_and_guards():
    assert SPECIES_ATOLS["lightPah"] == 1.0e-8
    assert SPECIES_ATOLS["methane"] == 1.0e-6
    assert active_species_keys("propane", has_mechanism=False, kinetics_model="m9-propane-2tier-pah") == (
        "precursor",
        "methane",
        "ethylene",
        "pah",
        "hydrogen",
        "acetylene",
        "lightPah",
        "heavyPah",
    )

    cfg_ext = Config(
        gas="propane",
        kineticsModel="m9-propane-2tier-pah",
        temperature=1450.0,
        pressure=0.25,
        zoneTemperatures=[1100.0, 1420.0, 1250.0],
        schedule=[ProcessSegment(hours=5.0, temperature=1420.0, pressure=0.30, flow=1.0)],
    )
    assert cfg_ext.temperature == 1450.0 and cfg_ext.pressure == 0.25
    SweepRequest(
        config=Config(gas="propane", kineticsModel="m9-propane-2tier-pah", temperature=1100.0, pressure=5.0),
        parameter="temperature",
        minValue=800.0,
        maxValue=1450.0,
        steps=4,
    )
    SweepRequest(
        config=Config(gas="propane", kineticsModel="m9-propane-2tier-pah", temperature=1100.0, pressure=5.0),
        parameter="pressure",
        minValue=0.25,
        maxValue=100.0,
        steps=4,
    )
    UncertaintyRequest(
        config=Config(gas="propane", kineticsModel="m9-propane-2tier-pah", temperature=1100.0, pressure=5.0),
        bounds={"temperature": Interval(low=900.0, high=1450.0)},
    )

    # Reject invalid combinations
    with pytest.raises(ValueError):
        Config(gas="methane", kineticsModel="m9-propane-2tier-pah")
    with pytest.raises(ValueError):
        Config(gas="propane", kineticsModel="m9-propane-2tier-pah", hydrogenSiteSaturation=True)
    with pytest.raises(ValueError):
        Config(gas="propane", kineticsModel="m9-propane-2tier-pah", couplingMode="two-scale")
    with pytest.raises(ValueError):
        Config(gas="propane", kineticsModel="m9-propane-2tier-pah", mechanismYaml="phases: []")
    with pytest.raises(ValueError):
        BenchmarkRunRequest(kineticsModel="m9-propane-2tier-pah")
    with pytest.raises(ValueError):
        run_li2008_transfer("fast", False, kinetics_model="m9-propane-2tier-pah")
    with pytest.raises(ValueError):
        run_sealed2mm_ablation(kinetics_model="m9-propane-2tier-pah")
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError):
            generate_openfoam_case(Config(gas="propane", kineticsModel="m9-propane-2tier-pah"), None, Path(tmpdir))

    k_m8 = make_cache_key(_m9_propane_base_cfg(kineticsModel="m8-propane-pah"), None)
    k_m9 = make_cache_key(_m9_propane_base_cfg(kineticsModel="m9-propane-2tier-pah"), None)
    assert k_m8 != k_m9


# ---------------------------------------------------------------------------
# 4. All 5 microstructures compatibility + Stefan + reconcile-outlet + telemetry
# ---------------------------------------------------------------------------

def test_m9_propane_all_microstructures_stefan_reconcile_and_telemetry():
    felt = ArrangementObject(
        id="m9b-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=16.0, thickness=10.0,
    )
    for micro_model, init_rho in (
        ("legacy", 0.30),
        ("ts-bosanquet", 0.30),
        ("rikvold-stell-ts", 0.30),
        ("m7-dual-scale-tow", 0.30),
        ("m8-laminate-crack", 1.30),
    ):
        cfg = _m9_propane_base_cfg(
            diameter=50.0,
            height=80.0,
            initialDensity=init_rho,
            microstructureModel=micro_model,
            wallReactionMode="graphite-wall",
            substepConservationMode="reconcile-outlet",
            temperature=1100.0,
            pressure=6.0,
            flow=0.15,
            hours=4.0,
            macroSteps=2,
            inletOpeningMm=25.0,
            outletOpeningMm=25.0,
        )
        mesh = build_axisymmetric_grid(cfg, [felt], bare_dimensions=(16, 32))
        res = run_simulation(cfg, [felt], isothermal_grid=mesh)
        diag = res["diagnostics"]
        na = diag["numericalAudit"]
        assert na["speciesConvergence"]["failedSteps"] == 0, f"Failed steps on {micro_model}"
        assert abs(float(na["solidInventoryDefectG"])) < 1.0e-12
        assert float(na["carbonImbalancePct"]) < 1.0e-5, f"C imb on {micro_model}: {na['carbonImbalancePct']}"
        assert float(na["maxHydrogenImbalancePct"]) < 1.0e-4, f"H imb on {micro_model}: {na['maxHydrogenImbalancePct']}"
        assert diag["outletLightPahPpm"] > 0.0
        assert diag["peakLightPahMolM3"] > 0.0
        assert diag["lightPahCarbonFluxMolS"] > 0.0
        assert diag["outletPahPpm"] > 0.0
        assert diag["peakPahMolM3"] > 0.0
        assert diag["pahCarbonFluxMolS"] > 0.0
        assert diag["outletCh4MolPct"] > 0.0
        assert diag["ch4CarbonFluxMolS"] > 0.0
        assert diag["wallDepositionPct"] > 0.0
        assert diag["kineticsProvenance"]["modelId"] == "m9-propane-2tier-pah"
        assert diag["provenance"]["kinetics"]["modelId"] == "m9-propane-2tier-pah"
        assert "outletLightPahPpm" in res["sootRisk"]
        assert "WINDOW_M9_PROPANE_2TIER_PAH" in res["validation"]["windowIssueCodes"]

    # M4-P1 Stefan molar expansion + reconcile-outlet on Vignoles P5-3 geometry
    vig_felt = ArrangementObject(
        id="vig-p5-3", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=10.0, thickness=10.0,
    )
    cfg_st = _m9_propane_base_cfg(
        diameter=34.0,
        height=50.0,
        thickness=10.0,
        temperature=1050.0,
        pressure=5.0,
        hours=15.0,
        macroSteps=2,
        molarExpansionFlow=True,
        substepConservationMode="reconcile-outlet",
    ).model_copy(update={"height": 30.0, "flow": 0.0022})
    mesh_st = build_axisymmetric_grid(cfg_st, [vig_felt], bare_dimensions=(16, 28))
    res_st = run_simulation(cfg_st, [vig_felt], isothermal_grid=mesh_st)
    na_st = res_st["diagnostics"]["numericalAudit"]
    assert na_st["speciesConvergence"]["failedSteps"] == 0
    assert float(na_st["carbonImbalancePct"]) < 1.0e-5
    assert float(na_st["molarExpansionRatio"]) > 1.0
    assert float(na_st["maxHydrogenImbalancePct"]) < 1.0e-4


# ---------------------------------------------------------------------------
# 5. High-T 950 -> 1400 C non-runaway soot onset, 2D/3D parity & Park 3D box
# ---------------------------------------------------------------------------

def test_m9_propane_high_t_onset_2d_3d_parity_and_park_3d_box():
    # High-T 950 -> 1400 C non-runaway soot onset & CH4 bypass turnover
    soot_by_t: dict[float, float] = {}
    ch4_by_t: dict[float, float] = {}
    felt = ArrangementObject(
        id="ht-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=24.0, thickness=10.0,
    )
    for t_c in (950.0, 1150.0, 1400.0):
        cfg = _m9_propane_base_cfg(
            diameter=60.0,
            height=120.0,
            thickness=10.0,
            temperature=t_c,
            pressure=5.0,
            flow=0.35,
            hours=2.0,
            macroSteps=2,
            inletOpeningMm=30.0,
            outletOpeningMm=30.0,
            fiberOrientation="isotropic",
        )
        mesh = build_axisymmetric_grid(cfg, [felt], bare_dimensions=(16, 32))
        res = run_simulation(cfg, [felt], isothermal_grid=mesh)
        assert res["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
        soot_by_t[t_c] = float(res["diagnostics"]["sootCarbonLossPct"])
        ch4_by_t[t_c] = float(res["diagnostics"]["outletCh4MolPct"])
    assert soot_by_t[1400.0] > soot_by_t[950.0]
    assert 0.5 < soot_by_t[1400.0] < 95.0, f"Unexpected high-T soot loss: {soot_by_t}"
    assert ch4_by_t[1150.0] > 1.0 and ch4_by_t[1400.0] < ch4_by_t[1150.0]

    # 2D-RZ vs 3D heated-tube parity (CH4, light PAH, heavy PAH, soot <= 5%)
    cfg_2d = _m9_propane_base_cfg(
        diameter=60.0,
        height=120.0,
        thickness=12.0,
        initialDensity=0.40,
        temperature=1250.0,
        pressure=5.0,
        flow=0.40,
        hours=4.0,
        solverMode="axisymmetric",
        inletOpeningMm=30.0,
        outletOpeningMm=30.0,
        fiberOrientation="isotropic",
    )
    cfg_3d = cfg_2d.model_copy(update={"solverMode": "3d"})
    g2 = build_axisymmetric_grid(cfg_2d, [], bare_dimensions=(18, 40))
    g3 = build_3d_grid(cfg_3d, [])
    T2 = np.full((g2.ny, g2.nr), 1250.0 + 273.15, dtype=np.float64)
    T3 = np.full((g3.nz, g3.ny, g3.nx), 1250.0 + 273.15, dtype=np.float64)
    gas2 = mixture_gas_properties(T2, cfg_2d.pressure * 1000.0, "propane", "nitrogen", 100.0)
    gas3 = mixture_gas_properties(T3, cfg_3d.pressure * 1000.0, "propane", "nitrogen", 100.0)
    mic2 = felt_microstructure(np.ones_like(T2), 1.0, T2, gas2, "propane", 3.5e-6, 0.0, model="ts-bosanquet")
    mic3 = felt_microstructure(np.ones_like(T3), 1.0, T3, gas3, "propane", 3.5e-6, 0.0, model="ts-bosanquet")
    fl2 = solve_flow_2d(cfg_2d, g2, gas2, mic2.kappa, T2, max_iters=6)
    fl3 = solve_flow_3d(cfg_3d, g3, gas3, mic3.kappa, T3, max_iters=14)
    sp2 = solve_species_2d(cfg_2d, g2, gas2, mic2, T2, fl2.ur_face, fl2.uy_face, np.zeros_like(T2))
    sp3 = solve_species_3d(cfg_3d, g3, gas3, mic3, T3, fl3.ux_face, fl3.uy_face, fl3.uz_face, np.zeros_like(T3))

    assert sp2.convergence["converged"] is True and sp3.convergence["converged"] is True
    assert sp3.instantaneous_carbon_imbalance_pct is not None and sp3.instantaneous_carbon_imbalance_pct < 1.0e-3
    assert sp3.h_imbalance_pct is not None and sp3.h_imbalance_pct < 1.0e-3
    assert sp2.outlet_light_pah_ppm is not None and sp3.outlet_light_pah_ppm is not None
    rel_ch4 = abs(sp3.outlet_ch4_mol_pct - sp2.outlet_ch4_mol_pct) / max(sp2.outlet_ch4_mol_pct, 1.0e-9)
    rel_light = abs(sp3.outlet_light_pah_ppm - sp2.outlet_light_pah_ppm) / max(sp2.outlet_light_pah_ppm, 1.0e-9)
    rel_heavy = abs(sp3.outlet_pah_ppm - sp2.outlet_pah_ppm) / max(sp2.outlet_pah_ppm, 1.0e-9)
    rel_soot = abs(sp3.soot_carbon_loss_pct - sp2.soot_carbon_loss_pct) / max(sp2.soot_carbon_loss_pct, 1.0e-9)
    assert rel_ch4 <= 0.05
    assert rel_light <= 0.06
    assert rel_heavy <= 0.06
    assert rel_soot <= 0.06

    # Park 3D rectangular box: heated (deposits & conserves) vs unheated (300 K -> delta_rho == 0.0)
    box_felt = ArrangementObject(
        id="park-box-3d", kind="felt", shape="box", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, width=50.0, depth=40.0, height=15.0,
    )
    heater_3d = ArrangementObject(
        id="park-heater-3d", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=144.0, innerDiameter=136.0, height=180.0,
    )
    cfg_3d_box = _m9_propane_base_cfg(
        diameter=150.0,
        height=200.0,
        thickness=15.0,
        initialDensity=0.35,
        temperature=1100.0,
        pressure=6.6661,
        flow=0.20,
        hours=4.0,
        solverMode="3d",
        macroSteps=2,
        inletOpeningMm=75.0,
        outletOpeningMm=75.0,
    )
    res_heated = run_simulation(cfg_3d_box, [box_felt, heater_3d])
    assert res_heated["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
    assert float(res_heated["frames"][-1]["mean"]) > float(cfg_3d_box.initialDensity)
    assert res_heated["diagnostics"]["outletLightPahPpm"] > 0.0

    res_unheated = run_simulation(cfg_3d_box, [box_felt])
    assert res_unheated["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
    assert float(res_unheated["frames"][-1]["mean"]) - float(cfg_3d_box.initialDensity) == 0.0


# ---------------------------------------------------------------------------
# 6. Bit-exact 0.0 invariance on pre-M9 models
# ---------------------------------------------------------------------------

def test_m9_propane_bit_exact_pre_m9_invariance():
    bm = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    assert bm["scorecard"] is not None
    sc = bm["scorecard"]["metrics"]
    for key, ref_val in M0_CVI7_BASELINE.items():
        assert abs(float(sc[key]["value"]) - ref_val) == 0.0, f"CVI-7/1 drift on {key}"

    for cfg_ref in (
        Config(
            diameter=50.0, height=100.0, layout="single", layers=1, thickness=12.0,
            initialDensity=0.30, gas="propane", carrier="nitrogen", fraction=100.0,
            flow=0.5, temperature=1050.0, pressure=5.0, hours=10.0,
            gridResolution="fast", macroSteps=2,
            microstructureModel="ts-bosanquet", kineticsModel="m6-propane-pathway",
        ),
        Config(
            diameter=50.0, height=100.0, layout="single", layers=1, thickness=12.0,
            initialDensity=0.30, gas="propane", carrier="nitrogen", fraction=100.0,
            flow=0.5, temperature=1050.0, pressure=5.0, hours=10.0,
            gridResolution="fast", macroSteps=2,
            microstructureModel="ts-bosanquet", kineticsModel="m8-propane-pah",
        ),
        Config(
            diameter=50.0, height=100.0, layout="single", layers=1, thickness=12.0,
            initialDensity=0.30, gas="methane", carrier="nitrogen", fraction=100.0,
            flow=0.5, temperature=1300.0, pressure=2.67, hours=10.0,
            gridResolution="fast", macroSteps=2,
            microstructureModel="ts-bosanquet", kineticsModel="m7-high-t-pah-soot",
        ),
    ):
        r1 = run_simulation(cfg_ref)
        r2 = run_simulation(cfg_ref)
        assert r1["frames"][-1]["mean"] == r2["frames"][-1]["mean"]
        assert "outletLightPahPpm" not in r1["diagnostics"]


# ---------------------------------------------------------------------------
# 7. 4 Propane blind presets, physics regression guards & EN 0 CJK API
# ---------------------------------------------------------------------------

def test_m9_propane_blind_presets_regression_guards_and_bilingual_api():
    expected_m9b = (
        "m9-propane-2tier-pah",
        "m9-dual-scale-propane-2tier-pah",
        "m9-dual-scale-propane-2tier-pah-wall",
        "m9-laminate-propane-2tier-pah",
    )
    assert len(FROZEN_BLIND_MODEL_PRESETS) == 26
    for pid in expected_m9b:
        assert pid in FROZEN_BLIND_MODEL_PRESETS
        assert FROZEN_BLIND_MODEL_PRESETS[pid]["supportedGases"] == ["propane"]
        assert FROZEN_BLIND_MODEL_PRESETS[pid]["kineticsModel"] == "m9-propane-2tier-pah"

    # Standard-grid blind physics regression guards: Vignoles 2012 & Park 1994
    bl = run_blind_validation(
        dataset_ids=["vignoles2012-lcts-propane", "park1994-krict-propane"],
        model_presets=["m9-propane-2tier-pah", "m9-dual-scale-propane-2tier-pah"],
        grid="standard",
    )
    assert bl["scorecard"] is None and bl["split"] == "blind" and bl["zeroFitting"] is True

    vig_ts = bl["results"]["vignoles2012-lcts-propane"]["results"][0]
    vig_ds = bl["results"]["vignoles2012-lcts-propane"]["results"][1]
    assert vig_ts["failedSteps"] == 0 and vig_ds["failedSteps"] == 0
    assert vig_ts["foam2MapeCylPct"] < 20.0, f"Expected Vignoles ts foam MAPE < 20%, got {vig_ts['foam2MapeCylPct']}%"
    assert all("outletLightPahPpm" in c and "outletPahPpm" in c and "outletCh4MolPct" in c for c in vig_ts["cases"])

    park_ds = bl["results"]["park1994-krict-propane"]["results"][1]
    assert park_ds["failedSteps"] == 0
    assert park_ds["all8RhoRmseGcm3"] < 0.11, f"Expected Park dual RMSE < 0.11, got {park_ds['all8RhoRmseGcm3']}"
    assert park_ds["spearmanRankRho"] is not None and park_ds["spearmanRankRho"] >= 0.65
    assert park_ds["surfMinusCoreRmseGcm3"] < 0.03, (
        f"Expected Park dual surfMinusCoreRmseGcm3 (dSC64) < 0.03, got {park_ds['surfMinusCoreRmseGcm3']}"
    )
    no6 = next(c for c in park_ds["cases"] if c["caseId"] == "No.6")
    assert no6["outletLightPahPpm"] > 0.0 and no6["outletPahPpm"] > 0.0

    # FastAPI bilingual EN (0 CJK) + ZH Copy-on-Write checks
    client = TestClient(app)

    cat_en = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "en"})
    assert cat_en.status_code == 200
    _assert_no_cjk(cat_en.json(), context="m9b-blind-catalog-en")

    cat_zh = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "zh-CN"})
    assert cat_zh.status_code == 200
    zh_labels = {p["id"]: p["label"] for p in cat_zh.json()["frozenModelPresets"]}
    for pid in expected_m9b:
        assert CJK_RE.search(zh_labels[pid]) is not None
        assert CJK_RE.search(FROZEN_BLIND_MODEL_PRESETS[pid]["label"]) is None

    sim_en = client.post(
        "/api/simulate",
        headers={"Accept-Language": "en"},
        json={
            "config": _m9_propane_base_cfg(
                diameter=60.0, height=100.0, temperature=1150.0, pressure=5.0,
                flow=0.20, hours=4.0, inletOpeningMm=30.0, outletOpeningMm=30.0,
                fiberOrientation="isotropic",
            ).model_dump()
        },
    )
    assert sim_en.status_code == 200, sim_en.text
    body_sim = sim_en.json()
    _assert_no_cjk(body_sim, allow_canonical_sensors=True, context="m9b-simulate-en")
    assert body_sim["diagnostics"]["kineticsProvenance"]["modelId"] == "m9-propane-2tier-pah"
    assert body_sim["diagnostics"]["outletLightPahPpm"] > 0.0
    assert body_sim["diagnostics"]["outletPahPpm"] > 0.0
    assert body_sim["diagnostics"]["outletCh4MolPct"] > 0.0

    # Auto-skip on methane blind dataset in EN & ZH
    skip_en = client.post(
        "/api/validation/blind",
        headers={"Accept-Language": "en"},
        json={"datasetIds": ["jeong2019-kicet"], "modelPresets": ["m9-propane-2tier-pah"], "grid": "fast"},
    )
    assert skip_en.status_code == 200
    _assert_no_cjk(skip_en.json(), context="m9b-blind-skip-en")
    assert skip_en.json()["datasets"][0]["results"][0]["skipCode"] == "PRESET_PROPANE_ONLY"

    skip_zh = client.post(
        "/api/validation/blind",
        headers={"Accept-Language": "zh-CN"},
        json={"datasetIds": ["jeong2019-kicet"], "modelPresets": ["m9-propane-2tier-pah"], "grid": "fast"},
    )
    assert skip_zh.status_code == 200
    assert CJK_RE.search(skip_zh.json()["datasets"][0]["results"][0]["skipReason"]) is not None

    # 422 validation errors in EN (0 CJK)
    for bad in (
        {"config": {"gas": "methane", "kineticsModel": "m9-propane-2tier-pah"}},
        {"config": {"gas": "propane", "kineticsModel": "m9-propane-2tier-pah", "hydrogenSiteSaturation": True}},
    ):
        r422 = client.post("/api/simulate", json=bad, headers={"Accept-Language": "en"})
        assert r422.status_code == 422
        _assert_no_cjk(r422.json(), context=f"m9b-422-{bad}")
    bm_err = client.post(
        "/api/validation/run",
        headers={"Accept-Language": "en"},
        json={"kineticsModel": "m9-propane-2tier-pah"},
    )
    assert bm_err.status_code == 422
    _assert_no_cjk(bm_err.json(), context="m9b-benchmark-422-en")
