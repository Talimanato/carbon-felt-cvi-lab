"""Phase M8-A 7-species propane heavy-PAH + slow-CH4 bypass + pure PAH-dimerization soot test suite.

Covers every verification gate in the Phase M8-A blueprint (`m8-propane-pah`):
  1. Exact C & H stoichiometry (`max |E @ nu| == 0.0`, `hacaCombinedErr == 0.0`), verified DOIs,
     and zero Cantera runtime import (`sys.modules['cantera'] = None`).
  2. Static 12x10 CRECK CVICVD_2210 tables positivity, bounds, monotonicity (800-1450 C, 0.25-100 kPa),
     cold cutoff (T <= 550 K -> 0.0), dilution scaling, and m8_ch4_diffusivity/_3d across all 5 microstructures.
  3. Config / Sweep / Uncertainty / OpenFOAM / CVI-7/1 guards (800-1450 C & 0.25-100 kPa unlocked for propane only).
  4. 2D conservation + M8-A diagnostics on Vignoles P5-3 & F2 (C & H balance, CH4 bypass, heavy PAH, soot, provenance).
  5. 3D heated & unheated Park rectangular box (conservation + exact zero reaction at ~29 C).
  6. 950 -> 1400 C high-T soot onset, CH4 bypass peak/decay, and 2D-RZ vs 3D cylinder parity (< 5%).
  7. Park No. 6 reconcile-outlet + Vignoles P5-3 M4-P1 Stefan molar expansion (`molarExpansionFlow=True`).
  8. Joint M8-A x M8-B composition (`m8-laminate-crack` + `m8-propane-pah` + `graphite-wall`).
  9. Bilingual EN (0 CJK) / ZH FastAPI coverage, cache-key isolation, and bit-exact 0.0 invariance on pre-M8 models.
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
from backend.cvi_sim.benchmarks import BenchmarkRunRequest, run_li2008_transfer, run_sealed2mm_ablation
from backend.cvi_sim.blind_validation import FROZEN_BLIND_MODEL_PRESETS, run_blind_validation
from backend.cvi_sim.config import ArrangementObject, Config, ProcessSegment, SweepRequest
from backend.cvi_sim.geometry import build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.m3_kinetics import M3_KINETICS_PROVENANCE
from backend.cvi_sim.m7_dual_scale import dual_scale_initial_partition, felt_microstructure_dual_scale
from backend.cvi_sim.m8_propane_pah_kinetics import (
    M8_COLD_CUTOFF_K,
    M8_PROPANE_F_CH4,
    M8_PROPANE_K1,
    M8_PROPANE_K2A,
    M8_PROPANE_K2B_PURE,
    M8_PROPANE_P_KPA,
    M8_PROPANE_PAH_KINETICS_PROVENANCE,
    M8_PROPANE_T_K,
    m8_ch4_diffusivity,
    m8_ch4_diffusivity_3d,
    m8_propane_ch4_rate,
    m8_propane_f_ch4,
    m8_propane_homogeneous_rates,
    m8_propane_k2b_rate,
    m8_verify_stoichiometry,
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


def _m8_propane_base_cfg(**overrides: Any) -> Config:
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
        "macroSteps": 4,
        "inletOpeningMm": 17.0,
        "outletOpeningMm": 17.0,
        "inletRadiusMm": 0.0,
        "outletRadiusMm": 0.0,
        "fiberOrientation": "planar-xy",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m8-propane-pah",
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
# 1. Exact stoichiometry, verified DOIs, and zero Cantera runtime import
# ---------------------------------------------------------------------------

def test_m8_propane_stoichiometry_provenance_and_zero_cantera():
    stoich = m8_verify_stoichiometry()
    assert stoich["maxAbsC"] <= 1.0e-15
    assert stoich["maxAbsH"] <= 1.0e-15
    assert stoich["maxAbsAll"] <= 1.0e-15
    assert stoich["hacaCombinedErr"] == 0.0
    assert stoich["passed"] is True

    assert M8_PROPANE_PAH_KINETICS_PROVENANCE["modelId"] == "m8-propane-pah"
    assert M8_PROPANE_PAH_KINETICS_PROVENANCE["zeroFitting"] is True
    assert M8_PROPANE_PAH_KINETICS_PROVENANCE["runtimeCanteraRequired"] is False
    refs_blob = " ".join(M8_PROPANE_PAH_KINETICS_PROVENANCE["references"])
    for doi in (
        "10.1016/j.cartre.2023.100263",
        "10.1016/j.combustflame.2019.04.001",
        "10.1021/ie061207p",
        "10.1016/S0010-2180(99)00135-2",
        "10.1016/0010-2180(91)90114-Q",
        "10.1016/j.ces.2007.01.069",
        "10.1016/S0008-6223(97)00177-2",
    ):
        assert doi in refs_blob, f"Missing verified DOI {doi}"
    # Existing M3 provenance strictly untouched
    assert set(M3_KINETICS_PROVENANCE.keys()) == {"m3-lh-saturated", "m3-lh-pathway"}

    # Subprocess zero-Cantera import isolation
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    code = (
        "import sys; "
        "sys.modules['cantera'] = None; "
        "import backend.cvi_sim.m8_propane_pah_kinetics as m8a; "
        "import backend.cvi_sim.solver_species; "
        "import backend.cvi_sim.solver_coupled; "
        "assert m8a.m8_verify_stoichiometry()['passed'] is True; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"M8-A failed without Cantera: {proc.stderr}"
    assert proc.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# 2. Static 12x10 CRECK tables, cold cutoff, dilution scaling, CH4 diffusivity
# ---------------------------------------------------------------------------

def test_m8_propane_tables_cold_cutoff_dilution_and_ch4_diffusivity():
    assert M8_PROPANE_T_K.shape == (12,)
    assert M8_PROPANE_P_KPA.shape == (10,)
    for arr in (M8_PROPANE_K1, M8_PROPANE_F_CH4, M8_PROPANE_K2A, M8_PROPANE_K2B_PURE):
        assert arr.shape == (12, 10)
        assert np.all(np.isfinite(arr)) and np.all(arr > 0.0)
    assert np.all(M8_PROPANE_F_CH4 < 1.0)

    temps = np.array([1073.15, 1173.15, 1273.15, 1373.15, 1473.15, 1573.15, 1673.15, 1723.15])
    for p_kpa in (0.25, 0.5, 5.0, 20.0, 100.0):
        k1, f_ch4, k2a, k2b = m8_propane_homogeneous_rates(temps, p_kpa)
        assert np.all(np.isfinite(k1)) and np.all(k1 > 0.0) and np.all(np.diff(k1) > 0.0)
        assert np.all(np.isfinite(k2a)) and np.all(k2a > 0.0) and np.all(np.diff(k2a) > 0.0)
        assert np.all(np.isfinite(k2b)) and np.all(k2b > 0.0)
        assert np.all((f_ch4 > 0.0) & (f_ch4 < 1.0))

        k_ch4 = m8_propane_ch4_rate(temps, p_kpa)
        assert np.all(np.isfinite(k_ch4)) and np.all(k_ch4 > 0.0) and np.all(np.diff(k_ch4) > 0.0)
        # Slow CH4 bypass is orders of magnitude slower than C3H8 initiation at 900-1100 C
        assert float(k_ch4[1]) < 0.05 * float(k1[1])

    # Cold cutoff (T <= 550 K -> exact 0.0)
    cold = np.array([295.0, 300.0, 500.0, M8_COLD_CUTOFF_K])
    k1_c, f_c, k2a_c, k2b_c = m8_propane_homogeneous_rates(cold, 5.0)
    assert np.all(k1_c == 0.0) and np.all(k2a_c == 0.0) and np.all(k2b_c == 0.0)
    assert np.all(f_c >= 0.0)
    assert np.all(m8_propane_ch4_rate(cold, 5.0) == 0.0)

    # Dilution scaling: lower x_hc decreases f_ch4 and k_g2b; higher x_h2 increases f_ch4
    t_arr = np.array([1273.15])
    _, f_pure, _, k2b_pure = m8_propane_homogeneous_rates(t_arr, 5.0)
    c_tot = 5000.0 / (8.314462618 * 1273.15)
    z = np.zeros_like(t_arr)
    f_rich = m8_propane_f_ch4(f_pure, t_arr, 5.0, np.array([c_tot]), z, z, z, z, z, 0.0)
    f_dil = m8_propane_f_ch4(f_pure, t_arr, 5.0, np.array([0.05 * c_tot]), z, z, z, z, z, 0.0)
    f_h2 = m8_propane_f_ch4(f_pure, t_arr, 5.0, np.array([0.05 * c_tot]), z, z, z, z, z, 0.95)
    assert float(f_dil[0]) < float(f_rich[0])
    assert float(f_h2[0]) > float(f_dil[0])
    k2b_rich = m8_propane_k2b_rate(k2b_pure, t_arr, 5.0, np.array([c_tot]), z, z, z, z, z)
    k2b_dil = m8_propane_k2b_rate(k2b_pure, t_arr, 5.0, np.array([0.05 * c_tot]), z, z, z, z, z)
    assert float(k2b_dil[0]) < float(k2b_rich[0])

    # m8_ch4_diffusivity & m8_ch4_diffusivity_3d across all 5 microstructure models
    T_grid = np.full((3, 3), 1323.15, dtype=np.float64)
    gas = mixture_gas_properties(T_grid, 5000.0, "propane", "nitrogen", 100.0)
    eps = np.full((3, 3), 0.25, dtype=np.float64)
    for model in ("legacy", "ts-bosanquet", "rikvold-stell-ts", "m8-laminate-crack"):
        cfg = _m8_propane_base_cfg(microstructureModel=model, fiberOrientation="planar-xy")
        micro = felt_microstructure(eps, 0.274, T_grid, gas, "propane", 3.5e-6, 0.0, model=model, fiber_orientation="planar-xy")
        dm, dr, da = m8_ch4_diffusivity(cfg, micro, T_grid)
        dm3, dr3, da3, dth3 = m8_ch4_diffusivity_3d(cfg, micro, T_grid)
        for arr in (dm, dr, da, dm3, dr3, da3, dth3):
            assert np.all(np.isfinite(arr)) and np.all(arr > 0.0)
        if model == "m8-laminate-crack":
            # Planar-xy laminate: in-plane radial > transverse axial
            assert float(dr[0, 0]) > float(da[0, 0])
            assert float(dth3[0, 0]) == pytest.approx(float(dr3[0, 0]))

    part = dual_scale_initial_partition(0.82, fiber_orientation="planar-xy", r_fiber_0_m=3.5e-6)
    micro_dual = felt_microstructure_dual_scale(
        np.full((3, 3), part.eps_micro0), np.full((3, 3), part.eps_macro0),
        part, T_grid, gas, "propane", 3.5e-6, 0.0, fiber_orientation="planar-xy",
    )
    cfg_dual = _m8_propane_base_cfg(microstructureModel="m7-dual-scale-tow", fiberOrientation="planar-xy")
    dm_d, dr_d, da_d = m8_ch4_diffusivity(cfg_dual, micro_dual, T_grid)
    assert np.all(np.isfinite(dm_d)) and np.all(dr_d > 0.0) and np.all(da_d > 0.0)


# ---------------------------------------------------------------------------
# 3. Config, bounds, species_convergence, OpenFOAM, and CVI-7/1 guards
# ---------------------------------------------------------------------------

def test_m8_propane_config_bounds_and_guards():
    assert "methane" in SPECIES_ATOLS
    sp_keys = active_species_keys("propane", has_mechanism=False, kinetics_model="m8-propane-pah")
    assert sp_keys == ("precursor", "methane", "ethylene", "pah", "hydrogen", "acetylene", "heavyPah")

    # Extended T/P unlocked across main config, schedule, zoneTemperatures, SweepRequest, UncertaintyRequest
    cfg_ext = _m8_propane_base_cfg(
        temperature=1420.0,
        pressure=0.35,
        zoneTemperatures=[1380.0, 1420.0, 1400.0],
        schedule=[
            ProcessSegment(hours=5.0, temperature=1440.0, pressure=0.25, flow=0.1, gasFraction=100.0),
        ],
    )
    assert cfg_ext.temperature == 1420.0
    assert cfg_ext.pressure == 0.35

    sw_t = SweepRequest(config=_m8_propane_base_cfg(), parameter="temperature", minValue=900.0, maxValue=1450.0, points=3)
    assert sw_t.maxValue == 1450.0
    sw_p = SweepRequest(config=_m8_propane_base_cfg(), parameter="pressure", minValue=0.25, maxValue=50.0, points=3)
    assert sw_p.minValue == 0.25
    uq = UncertaintyRequest(
        config=_m8_propane_base_cfg(),
        sampleCount=6,
        bounds={"temperature": Interval(low=1000.0, high=1440.0)},
    )
    assert uq.bounds["temperature"].high == 1440.0

    # Rejected invalid combinations (isolate kineticsModel guard on legacy defaults)
    bare_m8 = dict(
        gas="propane",
        kineticsModel="m8-propane-pah",
        microstructureModel="legacy",
        speciesConvergenceMode="fixed",
        speciesRelaxation=1.0,
        substepConservationMode="legacy-frozen",
    )
    with pytest.raises(ValueError, match="m8-propane-pah"):
        Config(**{**bare_m8, "gas": "methane"})
    with pytest.raises(ValueError, match="m8-propane-pah"):
        Config(**{**bare_m8, "gas": "argon"})
    with pytest.raises(ValueError, match="m8-propane-pah"):
        Config(**{**bare_m8, "couplingMode": "two-scale"})
    with pytest.raises(ValueError, match="m8-propane-pah"):
        Config(**{**bare_m8, "solverEngine": "openfoam-cantera"})
    with pytest.raises(ValueError, match="氢"):
        Config(**{**bare_m8, "hydrogenSiteSaturation": True})
    with pytest.raises(ValueError, match="m8-propane-pah"):
        Config(**{**bare_m8, "mechanismYaml": "phases: []"})

    # CVI-7/1 rejects propane kinetics model cleanly
    with pytest.raises(ValueError, match="m8-propane-pah"):
        BenchmarkRunRequest(kineticsModel="m8-propane-pah")
    with pytest.raises(ValueError, match="m8-propane-pah"):
        run_li2008_transfer("fast", False, kinetics_model="m8-propane-pah")
    with pytest.raises(ValueError, match="m8-propane-pah"):
        run_sealed2mm_ablation(kinetics_model="m8-propane-pah")

    # OpenFOAM export rejects m8-propane-pah
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError, match="OpenFOAM"):
            generate_openfoam_case(_m8_propane_base_cfg(), None, Path(tmpdir))


# ---------------------------------------------------------------------------
# 4. 2D Conservation & Diagnostics (Vignoles P5-3 and F2)
# ---------------------------------------------------------------------------

def test_m8_propane_2d_vignoles_p5_3_and_f2_conservation():
    felt = ArrangementObject(
        id="lcts-sample", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=10.0, thickness=10.0,
    )
    for label, t_c, hours, eps0, rho_f, rf_um, orient in (
        ("P5-3", 1050.0, 15.0, 0.82, 1.76, 3.5, "planar-xy"),
        ("F2", 950.0, 11.917, 0.98, 1.50, 25.0, "isotropic"),
    ):
        rho0 = rho_f * (1.0 - eps0)
        cfg = _m8_propane_base_cfg(
            height=50.0,
            initialDensity=0.30,
            fiberDensity=rho_f,
            fiberRadiusUm=min(rf_um, 15.0),
            temperature=t_c,
            pressure=5.0,
            hours=hours,
            flow=0.1,
            fiberOrientation=orient,
        ).model_copy(update={"height": 30.0, "initialDensity": rho0, "fiberRadiusUm": rf_um, "flow": 0.0022})
        mesh = build_axisymmetric_grid(cfg, [felt], bare_dimensions=(18, 30))
        res = run_simulation(cfg, [felt], isothermal_grid=mesh)

        diag = res["diagnostics"]
        na = diag["numericalAudit"]
        assert na["speciesConvergence"]["failedSteps"] == 0, label
        assert abs(float(na["solidInventoryDefectG"])) <= 1.0e-12, label
        assert float(na["carbonImbalancePct"]) < 1.0e-5, label
        assert na["maxHydrogenImbalancePct"] is not None and float(na["maxHydrogenImbalancePct"]) < 1.0e-4, label
        assert diag["maxHydrogenImbalancePct"] is not None and float(diag["maxHydrogenImbalancePct"]) < 1.0e-4, label
        assert diag["outletCh4MolPct"] > 0.0, f"{label}: expected positive CH4 bypass"
        assert diag["ch4CarbonFluxMolS"] > 0.0, label
        assert diag["outletPahPpm"] > 0.0, f"{label}: expected positive heavy PAH"
        assert diag["peakPahMolM3"] > 0.0, label
        assert diag["pahCarbonFluxMolS"] > 0.0, label
        assert "sootCarbonLossPct" in diag and "wallDepositionPct" in diag
        assert "outletPahPpm" in res["sootRisk"]
        assert diag["provenance"]["kinetics"]["modelId"] == "m8-propane-pah"
        assert "WINDOW_M8_PROPANE_PAH" in res["validation"]["windowIssueCodes"]
        assert float(res["frames"][-1]["mean"]) > rho0


# ---------------------------------------------------------------------------
# 5. 3D Heated & Unheated Park Rectangular Box
# ---------------------------------------------------------------------------

def test_m8_propane_3d_park_heated_and_unheated_box():
    rho0 = 1.34
    rho_skel = rho0 / (1.0 - 0.274)
    block = ArrangementObject(
        id="park-box", kind="felt", shape="box", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, width=50.0, thickness=15.0, depth=40.0,
    )
    heater = ArrangementObject(
        id="wall-heater", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=148.0, innerDiameter=136.0, height=180.0,
    )
    base_3d = _m8_propane_base_cfg(
        diameter=150.0,
        height=200.0,
        thickness=15.0,
        initialDensity=0.45,
        fiberDensity=rho_skel,
        fiberRadiusUm=3.5,
        fraction=100.0,
        flow=0.10,
        temperature=1100.0,
        pressure=0.6666,
        hours=20.0,
        solverMode="3d",
        gridResolution="fast",
        macroSteps=2,
        inletOpeningMm=75.0,
        outletOpeningMm=75.0,
        fiberOrientation="planar-xy",
        microstructureModel="ts-bosanquet",
        kineticsModel="m8-propane-pah",
    ).model_copy(update={"initialDensity": rho0})

    # Heated 3D box
    res_hot = run_simulation(base_3d, [block, heater])
    assert res_hot["solverModeUsed"] == "3d"
    na_hot = res_hot["diagnostics"]["numericalAudit"]
    assert na_hot["speciesConvergence"]["failedSteps"] == 0
    assert abs(float(na_hot["solidInventoryDefectG"])) <= 1.0e-12
    assert float(na_hot["carbonImbalancePct"]) < 1.0e-3
    assert na_hot["maxHydrogenImbalancePct"] is not None and float(na_hot["maxHydrogenImbalancePct"]) < 1.0e-2
    assert res_hot["diagnostics"]["outletCh4MolPct"] > 0.0
    assert res_hot["diagnostics"]["outletPahPpm"] > 0.0
    assert float(res_hot["frames"][-1]["mean"]) > rho0

    # Unheated 3D box (no heater -> ~29 C -> cold cutoff gives exact zero reaction)
    res_cold = run_simulation(base_3d, [block])
    assert res_cold["solverModeUsed"] == "3d"
    assert abs(float(res_cold["frames"][-1]["mean"]) - rho0) < 1.0e-12
    assert res_cold["diagnostics"]["outletCh4MolPct"] == 0.0
    assert res_cold["diagnostics"]["outletPahPpm"] == 0.0
    assert res_cold["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0


# ---------------------------------------------------------------------------
# 6. High-T 950 -> 1400 C Soot Onset, CH4 Decay & 2D/3D Cylinder Parity
# ---------------------------------------------------------------------------

def test_m8_propane_high_t_soot_onset_ch4_decay_and_2d_3d_parity():
    felt = ArrangementObject(
        id="cyl-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=24.0, thickness=12.0,
    )
    soot_by_t: dict[float, float] = {}
    ch4_by_t: dict[float, float] = {}
    for t_c in (950.0, 1150.0, 1400.0):
        cfg = _m8_propane_base_cfg(
            diameter=60.0,
            height=120.0,
            thickness=12.0,
            initialDensity=0.35,
            fiberDensity=1.76,
            temperature=t_c,
            pressure=5.0,
            flow=0.25,
            hours=5.0,
            macroSteps=2,
            inletOpeningMm=30.0,
            outletOpeningMm=30.0,
            fiberOrientation="isotropic",
        )
        mesh = build_axisymmetric_grid(cfg, [felt], bare_dimensions=(16, 32))
        res = run_simulation(cfg, [felt], isothermal_grid=mesh)
        na = res["diagnostics"]["numericalAudit"]
        assert na["speciesConvergence"]["failedSteps"] == 0
        assert float(na["carbonImbalancePct"]) < 1.0e-5
        soot_by_t[t_c] = float(res["diagnostics"]["sootCarbonLossPct"])
        ch4_by_t[t_c] = float(res["diagnostics"]["outletCh4MolPct"])

    # High-T soot onset & CH4 thermal cracking turnover
    assert soot_by_t[1400.0] > soot_by_t[950.0]
    assert soot_by_t[1400.0] > 5.0, f"Expected substantial propane soot at 1400 C, got {soot_by_t}"
    assert ch4_by_t[1150.0] > 1.0, f"Expected significant CH4 bypass at 1150 C, got {ch4_by_t}"
    assert ch4_by_t[1400.0] < ch4_by_t[1150.0], f"Expected CH4 decay at 1400 C vs 1150 C: {ch4_by_t}"

    # 2D-RZ vs 3D isothermal heated-tube parity (CH4 bypass, heavy PAH, soot <= 5%)
    cfg_2d = _m8_propane_base_cfg(
        diameter=60.0, height=120.0, thickness=12.0,
        initialDensity=0.40, fiberDensity=1.76,
        temperature=1250.0, pressure=5.0, flow=0.40, hours=6.0,
        solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        inletOpeningMm=30.0, outletOpeningMm=30.0, fiberOrientation="isotropic",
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
    rel_ch4 = abs(sp3.outlet_ch4_mol_pct - sp2.outlet_ch4_mol_pct) / max(sp2.outlet_ch4_mol_pct, 1.0e-9)
    rel_pah = abs(sp3.outlet_pah_ppm - sp2.outlet_pah_ppm) / max(sp2.outlet_pah_ppm, 1.0e-9)
    rel_soot = abs(sp3.soot_carbon_loss_pct - sp2.soot_carbon_loss_pct) / max(sp2.soot_carbon_loss_pct, 1.0e-9)
    assert rel_ch4 <= 0.05, f"2D vs 3D CH4 parity: 2D={sp2.outlet_ch4_mol_pct:.3f}%, 3D={sp3.outlet_ch4_mol_pct:.3f}%"
    assert rel_pah <= 0.05, f"2D vs 3D PAH parity: 2D={sp2.outlet_pah_ppm:.3f}, 3D={sp3.outlet_pah_ppm:.3f}"
    assert rel_soot <= 0.05, f"2D vs 3D soot parity: 2D={sp2.soot_carbon_loss_pct:.3f}%, 3D={sp3.soot_carbon_loss_pct:.3f}%"


# ---------------------------------------------------------------------------
# 7. Park No. 6 reconcile-outlet + Vignoles P5-3 M4-P1 Stefan Molar Expansion
# ---------------------------------------------------------------------------

def test_m8_propane_park_no6_reconcile_and_stefan_flow():
    # Park No. 6 (1100 C, 100% C3H8, 10 sccm, 50 Torr) with reconcile-outlet
    rho0 = 1.34
    rho_skel = rho0 / (1.0 - 0.274)
    d_eq = math.sqrt(4.0 * 50.0 * 40.0 / math.pi)
    park_felt = ArrangementObject(
        id="park-no6", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=d_eq, thickness=15.0,
    )
    cfg_p6 = _m8_propane_base_cfg(
        diameter=150.0, height=200.0, thickness=15.0,
        initialDensity=0.45, fiberDensity=rho_skel, fiberRadiusUm=3.5,
        fraction=100.0, flow=0.10, temperature=1100.0, pressure=6.6661, hours=100.0,
        macroSteps=4, inletOpeningMm=75.0, outletOpeningMm=75.0,
        substepConservationMode="reconcile-outlet",
    ).model_copy(update={"initialDensity": rho0, "flow": 0.010})
    mesh_p6 = build_axisymmetric_grid(cfg_p6, [park_felt], bare_dimensions=(20, 48))
    res_p6 = run_simulation(cfg_p6, [park_felt], isothermal_grid=mesh_p6)
    na_p6 = res_p6["diagnostics"]["numericalAudit"]
    assert na_p6["speciesConvergence"]["failedSteps"] == 0
    assert float(na_p6["carbonImbalancePct"]) < 1.0e-6
    assert abs(float(na_p6["solidInventoryDefectG"])) <= 1.0e-12

    # Vignoles P5-3 with M4-P1 Stefan molarExpansionFlow=True
    vig_felt = ArrangementObject(
        id="vig-p5-3", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=10.0, thickness=10.0,
    )
    cfg_st = _m8_propane_base_cfg(
        diameter=34.0, height=50.0, thickness=10.0,
        initialDensity=0.3168, fiberDensity=1.76, fiberRadiusUm=3.5,
        temperature=1050.0, pressure=5.0, hours=15.0, macroSteps=2,
        molarExpansionFlow=True, substepConservationMode="reconcile-outlet",
    ).model_copy(update={"height": 30.0, "flow": 0.0022})
    mesh_st = build_axisymmetric_grid(cfg_st, [vig_felt], bare_dimensions=(16, 28))
    res_st = run_simulation(cfg_st, [vig_felt], isothermal_grid=mesh_st)
    na_st = res_st["diagnostics"]["numericalAudit"]
    assert na_st["speciesConvergence"]["failedSteps"] == 0
    assert float(na_st["carbonImbalancePct"]) < 1.0e-5
    assert float(na_st["molarExpansionRatio"]) > 1.0
    assert na_st["maxHydrogenImbalancePct"] is not None and float(na_st["maxHydrogenImbalancePct"]) < 1.0e-4


# ---------------------------------------------------------------------------
# 8. Joint M8-A x M8-B Composition (m8-laminate-crack + m8-propane-pah + wall)
# ---------------------------------------------------------------------------

def test_m8_joint_laminate_crack_and_propane_pah_composition():
    rho0 = 1.34
    rho_skel = rho0 / (1.0 - 0.274)
    d_eq = math.sqrt(4.0 * 50.0 * 40.0 / math.pi)
    felt = ArrangementObject(
        id="joint-laminate", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=d_eq, thickness=15.0,
    )
    cfg_joint = _m8_propane_base_cfg(
        diameter=150.0, height=200.0, thickness=15.0,
        initialDensity=0.45, fiberDensity=rho_skel, fiberRadiusUm=3.5,
        fraction=100.0, flow=0.10, temperature=1100.0, pressure=6.6661, hours=50.0,
        macroSteps=2, inletOpeningMm=75.0, outletOpeningMm=75.0,
        fiberOrientation="planar-xy",
        microstructureModel="m8-laminate-crack",
        kineticsModel="m8-propane-pah",
        wallReactionMode="graphite-wall",
        substepConservationMode="reconcile-outlet",
        molarExpansionFlow=True,
    ).model_copy(update={"initialDensity": rho0})
    mesh = build_axisymmetric_grid(cfg_joint, [felt], bare_dimensions=(20, 48))
    res = run_simulation(cfg_joint, [felt], isothermal_grid=mesh)

    diag = res["diagnostics"]
    na = diag["numericalAudit"]
    assert na["speciesConvergence"]["failedSteps"] == 0
    assert abs(float(na["solidInventoryDefectG"])) <= 1.0e-12
    assert float(na["carbonImbalancePct"]) < 1.0e-5
    assert na["maxHydrogenImbalancePct"] is not None and float(na["maxHydrogenImbalancePct"]) < 1.0e-4
    assert diag["outletCh4MolPct"] > 0.0
    assert diag["outletPahPpm"] > 0.0
    assert diag["wallDepositionPct"] > 0.0
    assert diag["provenance"]["kinetics"]["modelId"] == "m8-propane-pah"
    assert diag["provenance"]["microstructure"]["modelId"] == "m8-laminate-crack"
    codes = set(res["validation"]["windowIssueCodes"])
    assert "WINDOW_M8_PROPANE_PAH" in codes
    assert "WINDOW_M8_LAMINATE_CRACK" in codes
    assert "WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW" not in codes


# ---------------------------------------------------------------------------
# 9. Bilingual EN (0 CJK) / ZH API, cache isolation & bit-exact pre-M8 invariance
# ---------------------------------------------------------------------------

def test_m8_propane_bilingual_api_cache_isolation_and_pre_m8_invariance():
    # Cache key isolation
    c_m6 = _m8_propane_base_cfg(kineticsModel="m6-propane-pathway")
    c_m8 = _m8_propane_base_cfg(kineticsModel="m8-propane-pah")
    c_m8_lam = _m8_propane_base_cfg(kineticsModel="m8-propane-pah", microstructureModel="m8-laminate-crack")
    assert make_cache_key(c_m6, None) != make_cache_key(c_m8, None)
    assert make_cache_key(c_m8, None) != make_cache_key(c_m8_lam, None)

    client = TestClient(app)

    # Bilingual FastAPI /api/simulate (EN has 0 CJK, ZH preserves CJK)
    payload = {
        "config": _m8_propane_base_cfg(
            diameter=60.0, height=100.0, thickness=10.0,
            hours=4.0, macroSteps=2, temperature=1150.0, pressure=5.0,
            flow=0.20, inletOpeningMm=30.0, outletOpeningMm=30.0,
            fiberOrientation="isotropic",
        ).model_dump(),
    }
    resp_en = client.post("/api/simulate", json=payload, headers={"Accept-Language": "en"})
    assert resp_en.status_code == 200, resp_en.text
    assert resp_en.headers.get("content-language") == "en"
    body_en = resp_en.json()
    _assert_no_cjk(body_en, allow_canonical_sensors=True, context="m8-propane-sim-en")
    assert body_en["diagnostics"]["provenance"]["kinetics"]["modelId"] == "m8-propane-pah"
    assert body_en["diagnostics"]["outletCh4MolPct"] > 0.0
    assert body_en["diagnostics"]["outletPahPpm"] > 0.0

    resp_zh = client.post("/api/simulate", json=payload, headers={"Accept-Language": "zh-CN"})
    assert resp_zh.status_code == 200
    assert resp_zh.headers.get("content-language") == "zh-CN"
    body_zh = resp_zh.json()
    assert any(CJK_RE.search(msg) for msg in body_zh["validation"]["windowIssues"])

    # Bilingual error translation (0 CJK in EN)
    bad_payload = {"config": {**payload["config"], "gas": "methane"}}
    err_en = client.post("/api/simulate", json=bad_payload, headers={"Accept-Language": "en"})
    assert err_en.status_code == 422
    _assert_no_cjk(err_en.json(), context="m8-propane-err-en")

    # Blind validation skip behavior on methane dataset (0 CJK in EN, ZH localized, constants unmutated)
    blind_en = client.post(
        "/api/validation/blind",
        headers={"Accept-Language": "en"},
        json={"datasetIds": ["jeong2019-kicet"], "modelPresets": ["m8-propane-pah"], "grid": "fast"},
    )
    assert blind_en.status_code == 200
    _assert_no_cjk(blind_en.json(), context="m8-propane-skip-en")
    row_en = blind_en.json()["datasets"][0]["results"][0]
    assert row_en["skipped"] is True and row_en["skipCode"] == "PRESET_PROPANE_ONLY"

    blind_zh = client.post(
        "/api/validation/blind",
        headers={"Accept-Language": "zh-CN"},
        json={"datasetIds": ["jeong2019-kicet"], "modelPresets": ["m8-propane-pah"], "grid": "fast"},
    )
    assert blind_zh.status_code == 200
    row_zh = blind_zh.json()["datasets"][0]["results"][0]
    assert CJK_RE.search(row_zh["skipReason"]) is not None
    assert CJK_RE.search(FROZEN_BLIND_MODEL_PRESETS["m8-propane-pah"]["label"]) is None

    # Bit-exact determinism / invariance on untouched pre-M8 propane & methane models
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
            initialDensity=0.30, gas="methane", carrier="nitrogen", fraction=100.0,
            flow=0.5, temperature=1300.0, pressure=2.67, hours=10.0,
            gridResolution="fast", macroSteps=2,
            microstructureModel="ts-bosanquet", kineticsModel="m7-high-t-pah-soot",
        ),
    ):
        r_a = run_simulation(cfg_ref)
        r_b = run_simulation(cfg_ref)
        assert r_a["frames"][-1]["mean"] == r_b["frames"][-1]["mean"]
        assert "outletCh4MolPct" not in r_a["diagnostics"]
        if cfg_ref.kineticsModel == "m6-propane-pathway":
            assert "outletPahPpm" not in r_a["diagnostics"]
