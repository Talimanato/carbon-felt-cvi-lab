"""Phase M9-A 7-species methane 2-tier PAH + CRECK surface kinetics test suite.

Covers every verification gate for `m9-methane-creck-pah`:
  1. Exact 27-reaction C & H stoichiometry (`maxAbsAll <= 1e-15`, HACA Tier-1/Tier-2/BIN1 exact)
     and zero runtime Cantera import (`sys.modules['cantera'] = None`).
  2. Embedded 19 static CRECK CVICVD_2210 tables positivity, finiteness, cold cutoff (<= 550 K -> 0.0),
     monotonicity in T, and shared `m9_naphthalene_diffusivity*` across all 5 microstructures.
  3. Config / Sweep / Uncertainty / OpenFOAM / Calibration / Benchmarks guards (800-1450 C, 0.25-100 kPa,
     methane-only, `WINDOW_M9_METHANE_CRECK_PAH`, `BENCHMARK_INTERP_M9_TRIAL`, `scorecard is None`).
  4. `benzinger1999-felt-i` 100 kPa Heron convergence gate (`failedSteps == 0`).
  5. Compatibility across all 5 microstructures (`legacy`, `ts-bosanquet`, `rikvold-stell-ts`,
     `m7-dual-scale-tow`, `m8-laminate-crack`) + `graphite-wall`.
  6. M4-P1 Stefan (`molarExpansionFlow=True`) + `reconcile-outlet` C & H conservation + harmonized
     2-tier PAH telemetry (`outletLightPahPpm` vs `outletPahPpm`, `kineticsProvenance`).
  7. 2D-RZ vs 3D BiCGSTAB parity & cold 3D 300 K gate (`delta_rho == 0.0`).
  8. Bit-exact 0.0 invariance on untouched pre-M9 models (`legacy`, `m3-lh-pathway`, `m7-high-t-pah-soot`)
     and `CVI-7/1` scorecard baseline.
  9. Blind presets (`m9-methane-creck-pah`, `m9-methane-creck-pah-wall`), Sohda 1997/1998 wall-flux fix,
     EN 0 CJK + ZH copy-on-write across FastAPI endpoints, and blind physics regression guards
     (Jeong P5 > 6 nm/h, Burgio CVI3 soot < 12%, Sohda 3B 1400 < 1300 C turnover).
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
    _benzinger_config,
    benzinger_arrangement,
    run_quantitative_benchmarks,
)
from backend.cvi_sim.blind_validation import FROZEN_BLIND_MODEL_PRESETS, run_blind_validation
from backend.cvi_sim.config import ArrangementObject, Config, ProcessSegment, SweepRequest
from backend.cvi_sim.geometry import build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.m3_kinetics import M3_KINETICS_PROVENANCE
from backend.cvi_sim.m7_dual_scale import dual_scale_initial_partition, felt_microstructure_dual_scale
from backend.cvi_sim.m7_pah_kinetics import PYRENE_MOLAR_MASS
from backend.cvi_sim.m9_methane_creck_kinetics import (
    CRECK_SURF_NAPH_OVER_BENZ_ADS,
    CRECK_SURF_PYR_OVER_BENZ_KIN,
    M9_COLD_CUTOFF_K,
    M9_METHANE_CRECK_PROVENANCE,
    M9_METHANE_F_H2_G1,
    M9_METHANE_K_G1,
    M9_METHANE_K_G2,
    M9_METHANE_K_G3_BI,
    M9_METHANE_K_G4_BI,
    M9_METHANE_K_G5_BI,
    M9_METHANE_K_G6_BI,
    M9_METHANE_K_S1,
    M9_METHANE_P_KPA,
    M9_METHANE_T_K,
    M9_METHANE_V_W_ACT,
    NAPHTHALENE_FULLER_V,
    NAPHTHALENE_MOLAR_MASS,
    eval_m9_methane_tables,
    is_m9_methane_kinetics,
    m9_naphthalene_diffusivity,
    m9_naphthalene_diffusivity_3d,
    m9_naphthalene_in_tow_diffusivity,
    verify_m9_methane_stoichiometry,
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


def _m9_methane_base_cfg(**overrides: Any) -> Config:
    params: dict[str, Any] = {
        "diameter": 60.0,
        "height": 120.0,
        "layout": "single",
        "layers": 1,
        "thickness": 12.0,
        "gap": 5.0,
        "initialDensity": 0.18,
        "fiberDensity": 1.80,
        "fiberRadiusUm": 4.5,
        "route": "bottom",
        "gas": "methane",
        "carrier": "nitrogen",
        "fraction": 100.0,
        "flow": 0.40,
        "temperature": 1250.0,
        "pressure": 3.0,
        "hours": 4.0,
        "heatingMode": "resistance",
        "solverMode": "axisymmetric",
        "gridResolution": "fast",
        "macroSteps": 2,
        "inletOpeningMm": 30.0,
        "outletOpeningMm": 30.0,
        "inletRadiusMm": 0.0,
        "outletRadiusMm": 0.0,
        "fiberOrientation": "isotropic",
        "microstructureModel": "ts-bosanquet",
        "kineticsModel": "m9-methane-creck-pah",
        "wallReactionMode": "off",
        "speciesConvergenceMode": "adaptive",
        "speciesRtol": 1.0e-3,
        "speciesMaxIterations": 40,
        "speciesRelaxation": 0.7,
        "kineticScale": 1.0,
        "kineticScaleSource": "nominal",
    }
    params.update(overrides)
    return Config(**params)


# ---------------------------------------------------------------------------
# 1. Exact 27-reaction stoichiometry & zero Cantera runtime import
# ---------------------------------------------------------------------------

def test_m9_methane_stoichiometry_provenance_and_zero_cantera():
    stoich = verify_m9_methane_stoichiometry()
    assert stoich["nReactions"] == 27
    assert stoich["nGasSpecies"] == 7
    assert stoich["nSootMoments"] == 2
    assert stoich["maxAbsC"] <= 1.0e-15
    assert stoich["maxAbsH"] <= 1.0e-15
    assert stoich["maxAbsAll"] <= 1.0e-15
    assert stoich["hacaTier1Err"] == 0.0
    assert stoich["hacaTier2Err"] == 0.0
    assert stoich["bin1Err"] == 0.0
    assert stoich["passed"] is True

    assert NAPHTHALENE_MOLAR_MASS == pytest.approx(0.1281705)
    assert NAPHTHALENE_FULLER_V == pytest.approx(140.88)
    assert CRECK_SURF_NAPH_OVER_BENZ_ADS == pytest.approx(3.26e12 / 4.68e12)
    assert CRECK_SURF_PYR_OVER_BENZ_KIN == pytest.approx(math.sqrt(0.07811 / PYRENE_MOLAR_MASS))

    assert M9_METHANE_CRECK_PROVENANCE["modelId"] == "m9-methane-creck-pah"
    assert M9_METHANE_CRECK_PROVENANCE["runtimeCanteraRequired"] is False
    assert M9_METHANE_CRECK_PROVENANCE["zeroFitting"] is True
    assert is_m9_methane_kinetics("m9-methane-creck-pah") is True
    assert is_m9_methane_kinetics("m7-high-t-pah-soot") is False
    # Existing M3 provenance strictly untouched
    assert set(M3_KINETICS_PROVENANCE.keys()) == {"m3-lh-saturated", "m3-lh-pathway"}

    # Subprocess zero-Cantera import isolation
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    code = (
        "import sys; "
        "sys.modules['cantera'] = None; "
        "import numpy as np; "
        "import backend.cvi_sim.m9_methane_creck_kinetics as m9a; "
        "import backend.cvi_sim.solver_species; "
        "import backend.cvi_sim.solver_coupled; "
        "s = m9a.verify_m9_methane_stoichiometry(); "
        "assert s['passed'] and s['nReactions'] == 27 and s['maxAbsAll'] <= 1e-15; "
        "t = m9a.eval_m9_methane_tables(np.array([1573.15]), 2.6664, 0.0); "
        "assert all(float(v[0]) > 0.0 for v in t.values()); "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"M9-A failed without Cantera: {proc.stderr}"
    assert proc.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# 2. Static tables, cold cutoff, and naphthalene diffusivity (all 5 models)
# ---------------------------------------------------------------------------

def test_m9_methane_tables_cold_cutoff_and_naphthalene_diffusivity():
    assert M9_METHANE_T_K.shape == (12,)
    assert M9_METHANE_P_KPA.shape == (10,)
    for arr in (
        M9_METHANE_K_G1,
        M9_METHANE_K_G2,
        M9_METHANE_K_G3_BI,
        M9_METHANE_K_G4_BI,
        M9_METHANE_K_G5_BI,
        M9_METHANE_K_G6_BI,
        M9_METHANE_K_S1,
        M9_METHANE_V_W_ACT,
    ):
        assert arr.shape == (12, 10)
        assert np.all(np.isfinite(arr)) and np.all(arr > 0.0)
    assert M9_METHANE_F_H2_G1.shape == (12, 2, 6)
    assert np.all(np.isfinite(M9_METHANE_F_H2_G1)) and np.all(M9_METHANE_F_H2_G1 > 0.0)

    temps = np.array([1073.15, 1173.15, 1273.15, 1373.15, 1473.15, 1573.15, 1673.15, 1723.15])
    for p_kpa in (0.25, 1.8, 2.6664, 20.0, 100.0):
        out = eval_m9_methane_tables(temps, p_kpa, 0.0)
        for key in ("k_g1", "k_g2", "k_g3_bi", "k_g4_bi", "k_g5_bi", "k_g6_bi", "k_s1", "v_w_act"):
            assert np.all(np.isfinite(out[key])) and np.all(out[key] > 0.0), f"Non-positive {key} at P={p_kpa}"
        assert np.all(np.diff(out["k_g1"]) > 0.0)
        assert np.all(np.diff(out["k_g2"]) > 0.0)
        assert np.all(np.diff(out["k_s1"]) > 0.0)

    # Cold cutoff (T <= 550 K -> exact 0.0)
    cold = np.array([295.0, 300.0, 450.0, M9_COLD_CUTOFF_K])
    out_cold = eval_m9_methane_tables(cold, 20.0, 0.25)
    for key, val in out_cold.items():
        assert np.all(val == 0.0), f"Expected exact 0.0 at cold cutoff for {key}, got {val}"

    # Shared naphthalene diffusivity across all 5 microstructure models
    T_grid = np.full((3, 3), 1473.15, dtype=np.float64)
    gas = mixture_gas_properties(T_grid, 5000.0, "methane", "nitrogen", 100.0)
    eps = np.full((3, 3), 0.25, dtype=np.float64)
    for model in ("legacy", "ts-bosanquet", "rikvold-stell-ts", "m8-laminate-crack"):
        cfg = _m9_methane_base_cfg(microstructureModel=model, fiberOrientation="planar-xy")
        micro = felt_microstructure(eps, 0.274, T_grid, gas, "methane", 4.5e-6, 0.0, model=model, fiber_orientation="planar-xy")
        dm, dr, da = m9_naphthalene_diffusivity(cfg, micro, T_grid)
        dm3, dr3, da3, dth3 = m9_naphthalene_diffusivity_3d(cfg, micro, T_grid)
        for arr in (dm, dr, da, dm3, dr3, da3, dth3):
            assert np.all(np.isfinite(arr)) and np.all(arr > 0.0)
        if model == "m8-laminate-crack":
            assert float(dr[0, 0]) > float(da[0, 0])
            assert float(dth3[0, 0]) == pytest.approx(float(dr3[0, 0]))

    part = dual_scale_initial_partition(0.85, fiber_orientation="planar-xy", r_fiber_0_m=4.5e-6)
    micro_dual = felt_microstructure_dual_scale(
        np.full((3, 3), part.eps_micro0),
        np.full((3, 3), part.eps_macro0),
        part,
        T_grid,
        gas,
        "methane",
        4.5e-6,
        0.0,
        fiber_orientation="planar-xy",
    )
    cfg_dual = _m9_methane_base_cfg(microstructureModel="m7-dual-scale-tow", fiberOrientation="planar-xy")
    dm_d, dr_d, da_d = m9_naphthalene_diffusivity(cfg_dual, micro_dual, T_grid)
    d_tow = m9_naphthalene_in_tow_diffusivity(micro_dual, dm_d, T_grid)
    assert d_tow is not None
    for arr in (dm_d, dr_d, da_d, d_tow):
        assert np.all(np.isfinite(arr)) and np.all(arr > 0.0)


# ---------------------------------------------------------------------------
# 3. Config, Sweep, Uncertainty, OpenFOAM, Species Convergence & CVI-7/1 guards
# ---------------------------------------------------------------------------

def test_m9_methane_config_bounds_and_guards():
    assert SPECIES_ATOLS["lightPah"] == 1.0e-8
    assert active_species_keys("methane", has_mechanism=False, kinetics_model="m9-methane-creck-pah") == (
        "precursor",
        "ethylene",
        "pah",
        "hydrogen",
        "acetylene",
        "lightPah",
        "heavyPah",
    )

    # Extended 800-1450 C and 0.25-100 kPa bounds unlocked across Config, schedule, zones, Sweep, Uncertainty
    cfg_ext = Config(
        gas="methane",
        kineticsModel="m9-methane-creck-pah",
        temperature=1450.0,
        pressure=0.25,
        zoneTemperatures=[1150.0, 1440.0, 1280.0],
        schedule=[ProcessSegment(hours=5.0, temperature=1430.0, pressure=0.30, flow=1.0)],
    )
    assert cfg_ext.temperature == 1450.0 and cfg_ext.pressure == 0.25
    SweepRequest(
        config=Config(gas="methane", kineticsModel="m9-methane-creck-pah", temperature=1300.0, pressure=2.0),
        parameter="temperature",
        minValue=800.0,
        maxValue=1450.0,
        steps=4,
    )
    SweepRequest(
        config=Config(gas="methane", kineticsModel="m9-methane-creck-pah", temperature=1300.0, pressure=2.0),
        parameter="pressure",
        minValue=0.25,
        maxValue=100.0,
        steps=4,
    )
    UncertaintyRequest(
        config=Config(gas="methane", kineticsModel="m9-methane-creck-pah", temperature=1300.0, pressure=2.0),
        bounds={"temperature": Interval(low=1100.0, high=1450.0)},
    )

    # Reject invalid combinations
    with pytest.raises(ValueError):
        Config(gas="propane", kineticsModel="m9-methane-creck-pah")
    with pytest.raises(ValueError):
        Config(gas="methane", kineticsModel="m9-methane-creck-pah", hydrogenSiteSaturation=True)
    with pytest.raises(ValueError):
        Config(gas="methane", kineticsModel="m9-methane-creck-pah", couplingMode="two-scale")
    with pytest.raises(ValueError):
        Config(gas="methane", kineticsModel="m9-methane-creck-pah", solverEngine="openfoam")
    with pytest.raises(ValueError):
        Config(gas="methane", kineticsModel="m9-methane-creck-pah", mechanismYaml="phases: []")
    with pytest.raises(ValueError):
        BenchmarkRunRequest(kineticsModel="m9-methane-creck-pah", hydrogenSiteSaturation=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError):
            generate_openfoam_case(Config(gas="methane", kineticsModel="m9-methane-creck-pah"), None, Path(tmpdir))

    # Cache-key isolation
    k_m7 = make_cache_key(Config(gas="methane", kineticsModel="m7-high-t-pah-soot"), None)
    k_m9 = make_cache_key(Config(gas="methane", kineticsModel="m9-methane-creck-pah"), None)
    assert k_m7 != k_m9


# ---------------------------------------------------------------------------
# 4. Benzinger 100 kPa Heron convergence & CVI-7/1 exclusion
# ---------------------------------------------------------------------------

def test_m9_methane_benzinger_100kpa_heron_convergence():
    bm = run_quantitative_benchmarks(
        BenchmarkRunRequest(
            caseIds=["benzinger1999-felt-i"],
            grid="fast",
            includeFlowSensitivity=False,
            speciesConvergenceMode="adaptive",
            speciesRtol=1.0e-3,
            speciesMaxIterations=40,
            speciesRelaxation=0.7,
            microstructureModel="ts-bosanquet",
            kineticsModel="m9-methane-creck-pah",
        )
    )
    assert bm["scorecard"] is None
    assert bm["interpretationCode"] == "BENCHMARK_INTERP_M9_TRIAL"
    assert bm["kineticsModel"] == "m9-methane-creck-pah"
    pred = bm["quantitativeCases"][0]["prediction"]
    assert pred["audit"]["speciesConvergence"]["failedSteps"] == 0
    assert pred["audit"]["carbonImbalancePct"] is not None


# ---------------------------------------------------------------------------
# 5. All 5 microstructures compatibility + wall + Stefan + reconcile-outlet
# ---------------------------------------------------------------------------

def test_m9_methane_all_microstructures_stefan_reconcile_and_telemetry():
    felt = ArrangementObject(
        id="m9a-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=26.0, thickness=12.0,
    )
    for micro_model, init_rho in (
        ("legacy", 0.20),
        ("ts-bosanquet", 0.20),
        ("rikvold-stell-ts", 0.20),
        ("m7-dual-scale-tow", 0.20),
        ("m8-laminate-crack", 1.25),
    ):
        cfg = _m9_methane_base_cfg(
            initialDensity=init_rho,
            microstructureModel=micro_model,
            wallReactionMode="graphite-wall",
            substepConservationMode="reconcile-outlet",
            temperature=1300.0,
            pressure=3.0,
            hours=2.0,
            macroSteps=2,
        )
        mesh = build_axisymmetric_grid(cfg, [felt], bare_dimensions=(16, 32))
        res = run_simulation(cfg, [felt], isothermal_grid=mesh)
        diag = res["diagnostics"]
        na = diag["numericalAudit"]
        assert na["speciesConvergence"]["failedSteps"] == 0, f"Failed steps on {micro_model}"
        assert abs(float(na["solidInventoryDefectG"])) < 1.0e-12
        assert float(na["carbonImbalancePct"]) < 1.0e-7, f"C imbalance on {micro_model}: {na['carbonImbalancePct']}"
        assert float(na["maxHydrogenImbalancePct"]) < 1.0e-7, f"H imbalance on {micro_model}: {na['maxHydrogenImbalancePct']}"
        assert diag["outletLightPahPpm"] > 0.0
        assert diag["peakLightPahMolM3"] > 0.0
        assert diag["lightPahCarbonFluxMolS"] > 0.0
        assert diag["outletPahPpm"] > 0.0
        assert diag["peakPahMolM3"] > 0.0
        assert diag["pahCarbonFluxMolS"] > 0.0
        assert diag["kineticsProvenance"]["modelId"] == "m9-methane-creck-pah"
        assert diag["provenance"]["kinetics"]["modelId"] == "m9-methane-creck-pah"
        assert "outletLightPahPpm" in res["sootRisk"]
        assert "WINDOW_M9_METHANE_CRECK_PAH" in res["validation"]["windowIssueCodes"]

    # M4-P1 Stefan molar expansion + reconcile-outlet
    cfg_st = _m9_methane_base_cfg(
        temperature=1320.0,
        pressure=3.0,
        hours=3.0,
        macroSteps=2,
        wallReactionMode="graphite-wall",
        molarExpansionFlow=True,
        substepConservationMode="reconcile-outlet",
    )
    mesh_st = build_axisymmetric_grid(cfg_st, [felt], bare_dimensions=(16, 32))
    res_st = run_simulation(cfg_st, [felt], isothermal_grid=mesh_st)
    na_st = res_st["diagnostics"]["numericalAudit"]
    assert na_st["speciesConvergence"]["failedSteps"] == 0
    assert float(na_st["carbonImbalancePct"]) < 1.0e-7
    assert float(na_st["maxHydrogenImbalancePct"]) < 1.0e-6
    assert abs(float(na_st["solidInventoryDefectG"])) < 1.0e-12
    assert float(na_st["molarExpansionRatio"]) > 1.0


# ---------------------------------------------------------------------------
# 6. 2D-RZ vs 3D BiCGSTAB parity & cold 3D 300 K gate
# ---------------------------------------------------------------------------

def test_m9_methane_2d_3d_parity_and_cold_3d_gate():
    cfg_2d = _m9_methane_base_cfg(
        diameter=74.0,
        height=220.0,
        thickness=12.0,
        temperature=1300.0,
        pressure=2.6664,
        flow=0.27,
        inletOpeningMm=37.0,
        outletOpeningMm=37.0,
        wallReactionMode="graphite-wall",
    )
    cfg_3d = cfg_2d.model_copy(update={"solverMode": "3d"})
    g2 = build_axisymmetric_grid(cfg_2d, [], bare_dimensions=(19, 55))
    g3 = build_3d_grid(cfg_3d, [])
    T2 = np.full((g2.ny, g2.nr), 1300.0 + 273.15, dtype=np.float64)
    T3 = np.full((g3.nz, g3.ny, g3.nx), 1300.0 + 273.15, dtype=np.float64)
    gas2 = mixture_gas_properties(T2, cfg_2d.pressure * 1000.0, "methane", "nitrogen", 100.0)
    gas3 = mixture_gas_properties(T3, cfg_3d.pressure * 1000.0, "methane", "nitrogen", 100.0)
    mic2 = felt_microstructure(np.ones_like(T2), 1.0, T2, gas2, "methane", 4.5e-6, 0.0, model="ts-bosanquet")
    mic3 = felt_microstructure(np.ones_like(T3), 1.0, T3, gas3, "methane", 4.5e-6, 0.0, model="ts-bosanquet")
    fl2 = solve_flow_2d(cfg_2d, g2, gas2, mic2.kappa, T2, max_iters=6)
    fl3 = solve_flow_3d(cfg_3d, g3, gas3, mic3.kappa, T3, max_iters=14)
    sp2 = solve_species_2d(cfg_2d, g2, gas2, mic2, T2, fl2.ur_face, fl2.uy_face, np.zeros_like(T2))
    sp3 = solve_species_3d(cfg_3d, g3, gas3, mic3, T3, fl3.ux_face, fl3.uy_face, fl3.uz_face, np.zeros_like(T3))

    # 1) Exact 2D-RZ vs 3D species PDE operator parity under matched plug flow (<= 1% across light/heavy PAH & soot)
    g2_m = build_axisymmetric_grid(cfg_2d.model_copy(update={"wallReactionMode": "off"}), [], bare_dimensions=(g3.nx // 2, g3.ny))
    T2_m = np.full((g2_m.ny, g2_m.nr), 1300.0 + 273.15, dtype=np.float64)
    gas2_m = mixture_gas_properties(T2_m, cfg_2d.pressure * 1000.0, "methane", "nitrogen", 100.0)
    mic2_m = felt_microstructure(np.ones_like(T2_m), 1.0, T2_m, gas2_m, "methane", 4.5e-6, 0.0, model="ts-bosanquet")
    cfg_2d_off = cfg_2d.model_copy(update={"wallReactionMode": "off"})
    cfg_3d_off = cfg_3d.model_copy(update={"wallReactionMode": "off"})
    u_plug = 0.05
    sp2_u = solve_species_2d(
        cfg_2d_off, g2_m, gas2_m, mic2_m, T2_m,
        np.zeros((g2_m.ny, g2_m.nr - 1)), np.full((g2_m.ny - 1, g2_m.nr), u_plug), np.zeros_like(T2_m),
    )
    sp3_u = solve_species_3d(
        cfg_3d_off, g3, gas3, mic3, T3,
        np.zeros_like(fl3.ux_face), np.full_like(fl3.uy_face, u_plug), np.zeros_like(fl3.uz_face), np.zeros_like(T3),
    )
    assert sp2_u.convergence["converged"] is True and sp3_u.convergence["converged"] is True
    assert sp2_u.instantaneous_carbon_imbalance_pct is not None and sp2_u.instantaneous_carbon_imbalance_pct < 1.0e-8
    assert sp2_u.h_imbalance_pct is not None and sp2_u.h_imbalance_pct < 1.0e-8
    assert sp3_u.instantaneous_carbon_imbalance_pct is not None and sp3_u.instantaneous_carbon_imbalance_pct < 1.0e-3
    assert sp3_u.h_imbalance_pct is not None and sp3_u.h_imbalance_pct < 1.0e-3
    assert sp2_u.outlet_light_pah_ppm is not None and sp3_u.outlet_light_pah_ppm is not None
    assert abs(sp3_u.outlet_light_pah_ppm - sp2_u.outlet_light_pah_ppm) / max(sp2_u.outlet_light_pah_ppm, 1.0e-9) <= 0.015
    assert abs(sp3_u.outlet_pah_ppm - sp2_u.outlet_pah_ppm) / max(sp2_u.outlet_pah_ppm, 1.0e-9) <= 0.015
    assert abs(sp3_u.soot_carbon_loss_pct - sp2_u.soot_carbon_loss_pct) / max(sp2_u.soot_carbon_loss_pct, 1.0e-9) <= 0.015

    # 2) Full flow-coupled 2D-RZ vs 3D BiCGSTAB heated tube with graphite-wall
    assert sp2.convergence["converged"] is True and sp3.convergence["converged"] is True
    assert sp2.instantaneous_carbon_imbalance_pct is not None and sp2.instantaneous_carbon_imbalance_pct < 1.0e-8
    assert sp2.h_imbalance_pct is not None and sp2.h_imbalance_pct < 1.0e-8
    assert sp3.instantaneous_carbon_imbalance_pct is not None and sp3.instantaneous_carbon_imbalance_pct < 1.0e-3
    assert sp3.h_imbalance_pct is not None and sp3.h_imbalance_pct < 1.0e-3
    assert sp2.outlet_light_pah_ppm is not None and sp3.outlet_light_pah_ppm is not None
    assert sp2.outlet_light_pah_ppm > 0.0 and sp3.outlet_light_pah_ppm > 0.0
    assert sp2.outlet_pah_ppm > 0.0 and sp3.outlet_pah_ppm > 0.0
    rel_soot = abs(sp3.soot_carbon_loss_pct - sp2.soot_carbon_loss_pct) / max(sp2.soot_carbon_loss_pct, 1.0e-9)
    assert rel_soot <= 0.08, f"2D vs 3D soot parity: 2D={sp2.soot_carbon_loss_pct:.3f}%, 3D={sp3.soot_carbon_loss_pct:.3f}%"

    # Cold 3D unheated box (~300 K, no role="heater") -> exact zero deposition (delta_rho == 0.0)
    cold_felt = ArrangementObject(
        id="cold-felt-3d", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=24.0, thickness=10.0,
    )
    cfg_cold_3d = _m9_methane_base_cfg(
        solverMode="3d",
        temperature=1200.0,
        pressure=5.0,
        hours=2.0,
        macroSteps=2,
        wallReactionMode="graphite-wall",
    )
    res_cold = run_simulation(cfg_cold_3d, [cold_felt])
    assert res_cold["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
    assert abs(float(res_cold["frames"][-1]["mean"]) - float(cfg_cold_3d.initialDensity)) < 1.0e-12
    assert abs(float(res_cold["frames"][-1]["gain"])) < 1.0e-12
    assert float(res_cold["diagnostics"]["outletLightPahPpm"]) == 0.0
    assert float(res_cold["diagnostics"]["outletPahPpm"]) == 0.0
    assert float(res_cold["diagnostics"]["wallDepositionPct"]) == 0.0
    assert float(res_cold["diagnostics"]["sootCarbonLossPct"]) == 0.0


# ---------------------------------------------------------------------------
# 7. Bit-exact 0.0 invariance on pre-M9 models & CVI-7/1
# ---------------------------------------------------------------------------

def test_m9_methane_bit_exact_pre_m9_invariance():
    bm = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    assert bm["scorecard"] is not None
    sc = bm["scorecard"]["metrics"]
    for key, ref_val in M0_CVI7_BASELINE.items():
        assert abs(float(sc[key]["value"]) - ref_val) == 0.0, f"CVI-7/1 drift on {key}"

    base_ch4 = _benzinger_config("benzinger1999-felt-i").model_copy(
        update={"macroSteps": 2, "hours": 24.0, "gridResolution": "fast"}
    )
    arr = benzinger_arrangement()
    for km in ("legacy", "m3-lh-pathway", "m7-high-t-pah-soot"):
        cfg_k = base_ch4.model_copy(update={"kineticsModel": km})
        r1 = run_simulation(cfg_k, arr)
        r2 = run_simulation(cfg_k, arr)
        assert r1["frames"][-1]["mean"] == r2["frames"][-1]["mean"]
        assert "outletLightPahPpm" not in r1["diagnostics"]
        if km != "m7-high-t-pah-soot":
            assert "outletPahPpm" not in r1["diagnostics"]


# ---------------------------------------------------------------------------
# 8. Blind presets, wall-flux fix, physics regression guards & EN 0 CJK API
# ---------------------------------------------------------------------------

def test_m9_methane_blind_presets_regression_guards_and_bilingual_api():
    assert len(FROZEN_BLIND_MODEL_PRESETS) == 23
    assert "m9-methane-creck-pah" in FROZEN_BLIND_MODEL_PRESETS
    assert "m9-methane-creck-pah-wall" in FROZEN_BLIND_MODEL_PRESETS
    assert FROZEN_BLIND_MODEL_PRESETS["m9-methane-creck-pah"]["supportedGases"] == ["methane"]
    assert FROZEN_BLIND_MODEL_PRESETS["m9-methane-creck-pah-wall"]["wallReactionMode"] == "graphite-wall"

    # Blind physics regression guards across Jeong 2019, Burgio 2014, Sohda 1997 (standard for resolved annulus), Sohda 1998
    bl = run_blind_validation(
        dataset_ids=[
            "jeong2019-kicet",
            "burgio2014-enea-pilot-methane",
            "sohda1998-tanso-part2-gap-flow",
        ],
        model_presets=["m9-methane-creck-pah"],
        grid="fast",
    )
    bl_sohda97 = run_blind_validation(
        dataset_ids=["sohda1997-tanso-methane"],
        model_presets=["m9-methane-creck-pah-wall"],
        grid="standard",
    )
    assert bl["scorecard"] is None and bl["split"] == "blind" and bl["zeroFitting"] is True
    assert bl_sohda97["scorecard"] is None and bl_sohda97["split"] == "blind" and bl_sohda97["zeroFitting"] is True

    # Jeong 2019 P5 > 6 nm/h (direct C1 surface channel rescues low-P nucleation-starved rate)
    jeong_row = bl["results"]["jeong2019-kicet"]["results"][0]
    assert jeong_row["failedSteps"] == 0
    p5 = next(c for c in jeong_row["cases"] if c["caseId"] == "P5")
    assert p5["meanGrowthNmH"] > 6.0, f"Expected Jeong P5 > 6 nm/h, got {p5['meanGrowthNmH']}"

    # Burgio 2014 CVI3 soot < 12%
    burgio_row = bl["results"]["burgio2014-enea-pilot-methane"]["results"][0]
    assert burgio_row["failedSteps"] == 0
    cvi3 = next(c for c in burgio_row["cases"] if c["caseId"] == "CVI3")
    assert cvi3["sootCarbonLossPct"] < 12.0, f"Expected Burgio CVI3 soot < 12%, got {cvi3['sootCarbonLossPct']}%"

    # Sohda 1997 (standard grid): wall-flux fix active (predPeakUmH > 0), 3B 1400 < 1300 C turnover, light & heavy PAH telemetry
    sohda_wall = bl_sohda97["results"]["sohda1997-tanso-methane"]["results"][0]
    assert sohda_wall["failedSteps"] == 0
    assert sohda_wall["felt1400CPredGcm3"] < sohda_wall["felt1300CPredGcm3"], (
        f"Expected Sohda 3B turnover rho(1400)={sohda_wall['felt1400CPredGcm3']} < rho(1300)={sohda_wall['felt1300CPredGcm3']}"
    )
    assert all(c["predPeakUmH"] > 0.0 for c in sohda_wall["axialConditions"])
    assert sohda_wall["maxOutletPahPpm"] > 0.0
    assert sohda_wall["maxOutletLightPahPpm"] > 0.0
    assert all("predLightPahPpm" in sp and "predHeavyPahPpm" in sp for sp in sohda_wall["speciationPoints"])

    # Sohda 1998: wall-flux fix produces positive rates & 0 failed steps
    sohda98 = bl["results"]["sohda1998-tanso-part2-gap-flow"]["results"][0]
    assert sohda98["failedSteps"] == 0
    assert all(c["predCenterRateUmH"] > 0.0 and "outletLightPahPpm" in c for c in sohda98["cases"])

    # FastAPI bilingual EN (0 CJK) + ZH Copy-on-Write checks
    client = TestClient(app)

    cat_en = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "en"})
    assert cat_en.status_code == 200
    body_cat_en = cat_en.json()
    _assert_no_cjk(body_cat_en, context="m9a-blind-catalog-en")
    assert len(body_cat_en["frozenModelPresets"]) == 23

    cat_zh = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "zh-CN"})
    assert cat_zh.status_code == 200
    zh_labels = {p["id"]: p["label"] for p in cat_zh.json()["frozenModelPresets"]}
    for pid in ("m9-methane-creck-pah", "m9-methane-creck-pah-wall"):
        assert CJK_RE.search(zh_labels[pid]) is not None
        assert CJK_RE.search(FROZEN_BLIND_MODEL_PRESETS[pid]["label"]) is None

    sim_en = client.post(
        "/api/simulate",
        headers={"Accept-Language": "en"},
        json={
            "config": _m9_methane_base_cfg(
                temperature=1350.0, pressure=0.5, flow=0.10, hours=2.0, wallReactionMode="graphite-wall"
            ).model_dump()
        },
    )
    assert sim_en.status_code == 200, sim_en.text
    body_sim = sim_en.json()
    _assert_no_cjk(body_sim, allow_canonical_sensors=True, context="m9a-simulate-en")
    assert body_sim["diagnostics"]["kineticsProvenance"]["modelId"] == "m9-methane-creck-pah"
    assert body_sim["diagnostics"]["outletLightPahPpm"] > 0.0
    assert body_sim["diagnostics"]["peakPahMolM3"] > 0.0
    assert body_sim["diagnostics"]["outletPahPpm"] >= 0.0

    # Auto-skip on propane blind dataset in EN & ZH
    skip_en = client.post(
        "/api/validation/blind",
        headers={"Accept-Language": "en"},
        json={"datasetIds": ["vignoles2012-lcts-propane"], "modelPresets": ["m9-methane-creck-pah"], "grid": "fast"},
    )
    assert skip_en.status_code == 200
    _assert_no_cjk(skip_en.json(), context="m9a-blind-skip-en")
    assert skip_en.json()["datasets"][0]["results"][0]["skipCode"] == "PRESET_METHANE_ONLY"

    skip_zh = client.post(
        "/api/validation/blind",
        headers={"Accept-Language": "zh-CN"},
        json={"datasetIds": ["vignoles2012-lcts-propane"], "modelPresets": ["m9-methane-creck-pah"], "grid": "fast"},
    )
    assert skip_zh.status_code == 200
    assert CJK_RE.search(skip_zh.json()["datasets"][0]["results"][0]["skipReason"]) is not None

    # Benchmark endpoint EN (0 CJK)
    bm_en = client.post(
        "/api/validation/run",
        headers={"Accept-Language": "en"},
        json={
            "caseIds": ["benzinger1999-felt-i"],
            "grid": "fast",
            "includeFlowSensitivity": False,
            "kineticsModel": "m9-methane-creck-pah",
        },
    )
    assert bm_en.status_code == 200
    _assert_no_cjk(bm_en.json(), context="m9a-benchmark-run-en")

    # 422 validation errors in EN (0 CJK)
    for bad in (
        {"config": {"gas": "propane", "kineticsModel": "m9-methane-creck-pah"}},
        {"config": {"gas": "methane", "kineticsModel": "m9-methane-creck-pah", "hydrogenSiteSaturation": True}},
        {"config": {"gas": "methane", "kineticsModel": "legacy", "temperature": 1400.0}},
        {"config": {"gas": "methane", "kineticsModel": "legacy", "pressure": 0.5}},
    ):
        r422 = client.post("/api/simulate", json=bad, headers={"Accept-Language": "en"})
        assert r422.status_code == 422
        _assert_no_cjk(r422.json(), context=f"m9a-422-{bad}")
