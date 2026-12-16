"""Phase M7-A coupled dual-scale tow + inter-tow macropore (`m7-dual-scale-tow`) test suite.

Covers every verification gate in the Phase M7-A blueprint:
  1. Partition, stereological identities, foam guard, Coindreau & Vignoles CC0-CC2 CMT S_v,
     and zero runtime Cantera import.
  2. Exact 2D-RZ & 3D conservation (`solidInventoryDefectG < 1e-12`,
     `max|eps - (eps_micro + eps_macro)| < 1e-14`, `reconcile-outlet` C% < 1e-6%, `failedSteps == 0`).
  3. Process-feature compatibility (Stefan molar expansion, texture-density coupling, flip,
     surface strip, regeometryStrip, pfr-damped, two-scale rejection, OpenFOAM rejection,
     intake_audit consistency, CVI-7/1 benchmark scorecard exclusion).
  4. Physical signatures (Vignoles P5-1 intra-tow sealing `closedMicroFraction > 0.95` and
     `meanMacroCoatingUm > 10 um`, Park No. 5 reduced surface-core contrast vs ts-bosanquet,
     Park 3D heated `No. 5 > No. 1` and unheated `No. 1 == 1.3400 g/cm^3`).
  5. Bit-exact 0.0 invariance on untouched models & CVI-7/1, cache-key isolation, and
     bilingual EN (0 CJK) / ZH FastAPI coverage.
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
from backend.cvi_sim.config import ArrangementObject, Config, ProcessSegment
from backend.cvi_sim.geometry import POROUS, build_axisymmetric_grid
from backend.cvi_sim.intake_audit import audit_campaign_intake
from backend.cvi_sim.m3_kinetics import M3_KINETICS_PROVENANCE
from backend.cvi_sim.m7_dual_scale import (
    EPS_IN_TOW_CLOSED_CMT,
    M7_DUAL_SCALE_PROVENANCE,
    PHI_F_TOW_CMT,
    dual_scale_geometry,
    dual_scale_initial_partition,
    felt_microstructure_dual_scale,
)
from backend.cvi_sim.materials import mixture_gas_properties
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.runtime import make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation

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
# 1. Partition, stereology, CMT S_v, foam guard, and zero runtime Cantera
# ---------------------------------------------------------------------------

def test_m7_dual_scale_partition_edge_cases_and_coindreau_cmt():
    assert M7_DUAL_SCALE_PROVENANCE["modelId"] == "m7-dual-scale-tow"
    assert M7_DUAL_SCALE_PROVENANCE["canonicalVariant"] == "D3_cmt_cc2_ec06"
    assert M7_DUAL_SCALE_PROVENANCE["zeroFitting"] is True
    assert M7_DUAL_SCALE_PROVENANCE["runtimeCanteraRequired"] is False
    # Existing M3 provenance dict remains strictly intact
    assert set(M3_KINETICS_PROVENANCE.keys()) == {"m3-lh-saturated", "m3-lh-pathway"}

    T_grid = np.full((3, 3), 1273.15, dtype=np.float64)
    gas = mixture_gas_properties(T_grid, 10000.0, "propane", "nitrogen", 100.0)

    for eps0 in (0.08, 0.15, 0.274, 0.71, 0.82, 0.98, 0.99):
        for rf_um in (3.5, 25.0, 50.0):
            for orient in ("isotropic", "planar-xy", "axial-y", "cylindrical-radial"):
                part = dual_scale_initial_partition(eps0, fiber_orientation=orient, r_fiber_0_m=rf_um * 1.0e-6)
                assert abs((part.eps_micro0 + part.eps_macro0) - part.eps0) < 1.0e-15
                if (1.0 - eps0) >= PHI_F_TOW_CMT:
                    assert part.v_tow == 0.0
                    assert part.eps_micro0 == 0.0
                    assert abs(part.eps_macro0 - eps0) < 1.0e-15
                else:
                    assert part.v_tow > 0.0
                    assert part.eps_micro0 > 0.0

                em = np.full((3, 3), part.eps_micro0, dtype=np.float64)
                eM = np.full((3, 3), part.eps_macro0, dtype=np.float64)
                micro = felt_microstructure_dual_scale(
                    em, eM, part, T_grid, gas, "propane",
                    fiber_radius_m=rf_um * 1.0e-6, fiber_orientation=orient,
                )
                assert micro.microstructure_model == "m7-dual-scale-tow"
                assert micro.eps_micro is not None and micro.eps_macro is not None
                assert float(np.max(np.abs(micro.eps - (micro.eps_micro + micro.eps_macro)))) < 1.0e-14
                assert np.all(np.isfinite(micro.kappa)) and np.all(micro.kappa > 0.0)
                assert np.all(np.isfinite(micro.s_v)) and np.all(micro.s_v >= 0.0)
                assert micro.d_in_tow_trans is not None and len(micro.d_in_tow_trans) == 5
                for arr in micro.d_eff + micro.d_in_tow_trans:
                    assert np.all(np.isfinite(arr)) and np.all(arr > 0.0)

    # Foam zero-blowup guard (Vignoles 60 PPI foam: eps0=0.98, r_f=25 um)
    part_foam = dual_scale_initial_partition(0.98, fiber_orientation="isotropic", r_fiber_0_m=25.0e-6)
    g_foam = dual_scale_geometry(np.array([part_foam.eps_micro0]), np.array([part_foam.eps_macro0]), part_foam, 25.0e-6)
    sv_fiber_foam = 2.0 * (1.0 - 0.98) / 25.0e-6
    assert float(g_foam["sv_macro_geom"][0]) <= 0.5 * sv_fiber_foam + 1.0e-6
    assert abs(float(g_foam["sv_micro_geom"][0] + g_foam["sv_macro_geom"][0]) - sv_fiber_foam) / sv_fiber_foam < 0.05

    # Exact stereological coating identity: d(-eps_macro)/d(delta_macro) == sv_macro_geom
    part_25d = dual_scale_initial_partition(0.82, fiber_orientation="planar-xy", r_fiber_0_m=3.5e-6)
    eM_probe = 0.30
    de = 1.0e-6
    g_lo = dual_scale_geometry(np.array([part_25d.eps_micro_closed]), np.array([eM_probe - de]), part_25d, 3.5e-6)
    g_hi = dual_scale_geometry(np.array([part_25d.eps_micro_closed]), np.array([eM_probe + de]), part_25d, 3.5e-6)
    g_mid = dual_scale_geometry(np.array([part_25d.eps_micro_closed]), np.array([eM_probe]), part_25d, 3.5e-6)
    ddelta_m = float(g_lo["delta_macro_um"][0] - g_hi["delta_macro_um"][0]) * 1.0e-6
    sv_fd = (2.0 * de) / ddelta_m
    assert abs(sv_fd - float(g_mid["sv_macro_geom"][0])) / float(g_mid["sv_macro_geom"][0]) < 1.0e-6

    # Coindreau & Vignoles (2005) CMT CC0 (eps=0.71) -> CC2 (eps=0.228, intra-tow sealed) Sv anchor
    part_cc0 = dual_scale_initial_partition(0.71, fiber_orientation="planar-xy", r_fiber_0_m=3.5e-6)
    assert abs(part_cc0.eps_macro0 - 0.50) < 1.0e-9
    g_cc2 = dual_scale_geometry(np.array([part_cc0.eps_micro_closed]), np.array([0.228]), part_cc0, 3.5e-6)
    sv_cc2 = float(g_cc2["sv_macro_geom"][0])
    assert 29500.0 <= sv_cc2 <= 32500.0, f"Expected CC2 Sv ~ 31,000 m^-1, got {sv_cc2:.1f}"


def test_m7_dual_scale_zero_cantera_runtime_import():
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    code = (
        "import sys; "
        "sys.modules['cantera'] = None; "
        "import backend.cvi_sim.m7_dual_scale as m7a; "
        "import backend.cvi_sim.solver_species; "
        "import backend.cvi_sim.solver_coupled; "
        "assert m7a.dual_scale_initial_partition(0.82).eps_macro0 > 0.6; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"M7-A failed without Cantera: {proc.stderr}"
    assert proc.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# 2. Exact conservation (2D-RZ & 3D) and Park 3D heated vs unheated check
# ---------------------------------------------------------------------------

def test_m7_dual_scale_exact_conservation_2d_and_3d():
    # 2D-RZ reconcile-outlet conservation
    felt_2d = ArrangementObject(
        id="m7-cons-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=36.0, thickness=15.0,
    )
    cfg_2d = Config(
        diameter=80.0, height=160.0, layout="single", layers=1, thickness=15.0, gap=5.0,
        initialDensity=0.3168, fiberDensity=1.76, fiberRadiusUm=3.5,
        route="bottom", gas="propane", carrier="nitrogen", fraction=100.0, flow=0.5,
        temperature=1000.0, pressure=2.0, hours=20.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=4,
        fiberOrientation="planar-xy",
        microstructureModel="m7-dual-scale-tow",
        kineticsModel="m6-propane-pathway",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )
    mesh_2d = build_axisymmetric_grid(cfg_2d, [felt_2d], bare_dimensions=(20, 40))
    res_2d = run_simulation(cfg_2d, [felt_2d], isothermal_grid=mesh_2d)
    na_2d = res_2d["diagnostics"]["numericalAudit"]
    assert na_2d["speciesConvergence"]["failedSteps"] == 0
    assert abs(na_2d["solidInventoryDefectG"]) < 1.0e-12
    assert na_2d["carbonImbalancePct"] is not None and na_2d["carbonImbalancePct"] < 1.0e-6

    ds_2d = res_2d["diagnostics"]["dualScale"]
    assert ds_2d["meanEpsMicro"] >= 0.0 and ds_2d["meanEpsMacro"] >= 0.0
    eps_tot_pct = float(res_2d["frames"][-1]["porosity"])
    # meanEpsMicro and meanEpsMacro are rounded to 5 decimal places in JSON diagnostics (max sum rounding <= 0.001 pct pts)
    assert abs((ds_2d["meanEpsMicro"] + ds_2d["meanEpsMacro"]) * 100.0 - eps_tot_pct) < 2.0e-3
    assert res_2d["diagnostics"]["provenance"]["microstructure"]["modelId"] == "m7-dual-scale-tow"
    assert "WINDOW_M7_DUAL_SCALE_TOW" in res_2d["validation"]["windowIssueCodes"]
    assert "deltaMacroUm" in res_2d["slice2d"]["stages"][-1]

    # 3D Park 1994 heated box No. 5 > No. 1 AND unheated No. 1 == 1.3400 g/cm^3
    rho0, eps_open0 = 1.34, 0.274
    rho_skel = rho0 / (1.0 - eps_open0)
    felt_3d = ArrangementObject(
        id="park-box-3d", kind="felt", shape="box", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, width=50.0, depth=40.0, height=15.0,
    )
    heater_3d = ArrangementObject(
        id="park-heater-3d", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=149.0, innerDiameter=145.0, height=190.0,
    )

    def _run_park_3d(temp_c: float, p_kpa: float, frac_pct: float, flow_slm: float, objs: list[ArrangementObject]) -> dict[str, Any]:
        bcfg = Config(
            diameter=150.0, height=200.0, layout="single", layers=1, thickness=15.0, gap=5.0,
            initialDensity=0.45, fiberDensity=rho_skel, fiberRadiusUm=3.5, route="bottom",
            gas="propane", carrier="nitrogen", fraction=frac_pct, flow=max(flow_slm, 0.1),
            temperature=temp_c, pressure=max(p_kpa, 1.0), hours=100.0,
            heatingMode="resistance", solverMode="3d", gridResolution="fast", macroSteps=3,
            inletOpeningMm=75.0, outletOpeningMm=75.0, fiberOrientation="planar-xy",
            microstructureModel="m7-dual-scale-tow", kineticsModel="m6-propane-pathway",
            substepConservationMode="reconcile-outlet",
            speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
        )
        cfg = bcfg.model_copy(update={"initialDensity": rho0, "fiberDensity": rho_skel, "flow": flow_slm, "pressure": p_kpa})
        return run_simulation(cfg, objs)

    # Exact Park (1994) No. 1 (900 C, 50 torr, 100% C3H8, 100 sccm) and No. 5 (1100 C, 5 torr, 100% C3H8, 100 sccm)
    r_no1_heat = _run_park_3d(900.0, 6.6661, 100.0, 0.10, [felt_3d, heater_3d])
    r_no5_heat = _run_park_3d(1100.0, 0.6666, 100.0, 0.10, [felt_3d, heater_3d])
    r_no1_cold = _run_park_3d(900.0, 6.6661, 100.0, 0.10, [felt_3d])

    for label, rr in (("No.1-heat", r_no1_heat), ("No.5-heat", r_no5_heat), ("No.1-cold", r_no1_cold)):
        na = rr["diagnostics"]["numericalAudit"]
        assert na["speciesConvergence"]["failedSteps"] == 0, f"{label} failed steps"
        assert abs(na["solidInventoryDefectG"]) < 1.0e-12, f"{label} solid defect"
        assert rr["diagnostics"]["dualScale"] is not None

    rho_no1 = float(r_no1_heat["frames"][-1]["mean"])
    rho_no5 = float(r_no5_heat["frames"][-1]["mean"])
    rho_cold = float(r_no1_cold["frames"][-1]["mean"])
    assert rho_no5 > rho_no1, f"Expected 3D heated No.5 ({rho_no5:.4f}) > No.1 ({rho_no1:.4f})"
    assert abs(rho_cold - 1.3400) < 1.0e-4, f"Expected unheated No.1 == 1.3400, got {rho_cold:.4f}"


# ---------------------------------------------------------------------------
# 3. Process-feature compatibility, validators, OpenFOAM, intake_audit & CVI-7/1
# ---------------------------------------------------------------------------

def test_m7_dual_scale_process_features_and_validators():
    felt = ArrangementObject(
        id="proc-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=40.0, thickness=16.0,
    )
    base_kw: dict[str, Any] = dict(
        diameter=80.0, height=160.0, layout="single", layers=1, thickness=16.0, gap=5.0,
        initialDensity=0.20, fiberDensity=1.80, fiberRadiusUm=4.5,
        route="bottom", gas="methane", carrier="nitrogen", fraction=100.0, flow=1.0,
        temperature=1100.0, pressure=20.0, hours=24.0,
        heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=2,
        microstructureModel="m7-dual-scale-tow",
        kineticsModel="m3-lh-pathway",
        speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
    )

    # 1) Stefan molar expansion + textureDensityCoupling + pfr-damped
    cfg_feat = Config(
        **base_kw,
        molarExpansionFlow=True,
        textureDensityCoupling=True,
        textureDensityModel="zhang2002-h2-ch4",
        substepConservationMode="pfr-damped",
    )
    res_feat = run_simulation(cfg_feat, [felt])
    na_feat = res_feat["diagnostics"]["numericalAudit"]
    assert na_feat["speciesConvergence"]["failedSteps"] == 0
    assert abs(na_feat["solidInventoryDefectG"]) < 1.0e-12
    assert res_feat["diagnostics"]["dualScale"] is not None

    # 2) Multi-stage flip + surface strip (sub-cell & full) + regeometryStrip
    cfg_sched = Config(
        **{
            **base_kw,
            "schedule": [
                ProcessSegment(hours=10.0, temperature=1100.0, pressure=20.0, flow=1.0),
                ProcessSegment(hours=10.0, temperature=1100.0, pressure=20.0, flow=1.0, flip=True, stripDepthMm=2.0),
                ProcessSegment(hours=10.0, temperature=1100.0, pressure=20.0, flow=1.0, stripDepthMm=4.0, regeometryStrip=True),
            ],
        },
        substepConservationMode="reconcile-outlet",
    )
    res_sched = run_simulation(cfg_sched, [felt])
    assert res_sched["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
    assert len(res_sched["diagnostics"]["stageOperations"]) == 2
    assert res_sched["diagnostics"]["dualScale"] is not None

    # 3) Reject couplingMode="two-scale" and solverEngine="openfoam-cantera"
    with pytest.raises(ValueError):
        Config(microstructureModel="m7-dual-scale-tow", couplingMode="two-scale")
    with pytest.raises(ValueError):
        Config(microstructureModel="m7-dual-scale-tow", solverEngine="openfoam-cantera")
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError):
            generate_openfoam_case(Config(microstructureModel="m7-dual-scale-tow"), None, Path(tmpdir))

    # 4) intake_audit accepts consistent M7-A campaign and flags mixed physics
    ok_camp = {
        "runId": "m7-train-1",
        "config": {
            "diameter": 600.0, "height": 900.0, "thickness": 25.0, "pressure": 20.0,
            "gas": "methane", "fraction": 45.0, "flow": 15.0,
            "microstructureModel": "m7-dual-scale-tow", "kineticsModel": "m3-lh-pathway",
        },
        "points": [{"timeHours": 20.0, "meanDensity": 0.45}],
        "specimenIds": ["S1"],
        "batchId": "B1",
        "provenance": {"gasFlowBasis": "STP (273.15 K, 101.325 kPa)", "measurementMethod": "gravimetric"},
        "holdoutRuns": [
            {
                "runId": "m7-hold-1",
                "config": {
                    "diameter": 600.0, "height": 900.0, "thickness": 25.0, "pressure": 20.0,
                    "gas": "methane", "fraction": 45.0, "flow": 15.0,
                    "microstructureModel": "m7-dual-scale-tow", "kineticsModel": "m3-lh-pathway",
                },
                "points": [{"timeHours": 40.0, "meanDensity": 0.65}],
                "specimenIds": ["S2"],
                "batchId": "B2",
            }
        ],
    }
    rep_ok = audit_campaign_intake(ok_camp, raw_dict=ok_camp, locale="en")
    assert rep_ok["valid"] is True
    assert rep_ok["strictReady"] is True

    bad_camp = {
        **ok_camp,
        "holdoutRuns": [
            {
                **ok_camp["holdoutRuns"][0],
                "config": {**ok_camp["holdoutRuns"][0]["config"], "microstructureModel": "legacy"},
            }
        ],
    }
    rep_bad = audit_campaign_intake(bad_camp, raw_dict=bad_camp, locale="en")
    assert rep_bad["valid"] is False
    assert "INTAKE_PHYSICS_MISMATCH" in rep_bad["errorCodes"]

    # 5) CVI-7/1 benchmark exclusion guard
    bm = run_quantitative_benchmarks(
        BenchmarkRunRequest(
            caseIds=["benzinger1999-felt-i"],
            gridResolution="fast",
            macroSteps=2,
            includeFlowSensitivity=False,
            microstructureModel="m7-dual-scale-tow",
        )
    )
    assert bm["scorecard"] is None
    assert bm["interpretationCode"] == "BENCHMARK_INTERP_M7_TRIAL"
    assert bm["microstructureModel"] == "m7-dual-scale-tow"


# ---------------------------------------------------------------------------
# 4. Physical signatures: Vignoles P5-1 intra-tow sealing & Park No. 5 contrast
# ---------------------------------------------------------------------------

def test_m7_dual_scale_physical_signatures_vignoles_and_park():
    # 1) Vignoles 2012 blind run with m7-dual-scale-propane
    bl_vig = run_blind_validation(
        dataset_ids=["vignoles2012-lcts-propane"],
        model_presets=["m7-dual-scale-propane"],
        grid="fast",
    )
    vig_row = bl_vig["results"]["vignoles2012-lcts-propane"]["results"][0]
    assert vig_row["skipped"] is False
    assert vig_row["failedSteps"] == 0
    assert "fibrous5BorderMapeMacroPct" in vig_row
    assert "fibrous5CenterMapeMacroPct" in vig_row
    pm_keys = {m["key"] for m in vig_row["displaySummary"]["primaryMetrics"]}
    assert {"borderMapeMacro", "centerMapeMacro"}.issubset(pm_keys)

    p51 = next(c for c in vig_row["cases"] if c["caseId"] == "P5-1")
    ds_p51 = p51["dualScale"]
    assert ds_p51["closedMicroFraction"] > 0.95, f"Expected intra-tow sealing > 0.95, got {ds_p51['closedMicroFraction']}"
    assert ds_p51["meanMacroCoatingUm"] > 10.0, f"Expected macro coating > 10 um (breaking 4.5 um cap), got {ds_p51['meanMacroCoatingUm']}"
    assert p51["borderPredMacroUm"] > 10.0

    # 2) Park 1994 No. 5: m7-dual-scale-tow reduces surface-core contrast vs ts-bosanquet
    d_eq = math.sqrt(4.0 * 50.0 * 40.0 / math.pi)
    rho0, eps_open0 = 1.34, 0.274
    rho_skel = rho0 / (1.0 - eps_open0)
    felt_ax = ArrangementObject(
        id="park-eq", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=d_eq, thickness=15.0,
    )
    contrasts: dict[str, float] = {}
    for mm in ("ts-bosanquet", "m7-dual-scale-tow"):
        bcfg = Config(
            diameter=150.0, height=200.0, layout="single", layers=1, thickness=15.0, gap=5.0,
            initialDensity=0.45, fiberDensity=rho_skel, fiberRadiusUm=3.5, route="bottom",
            gas="propane", carrier="nitrogen", fraction=30.0, flow=0.25,
            temperature=1050.0, pressure=13.332, hours=100.0,
            heatingMode="resistance", solverMode="axisymmetric", gridResolution="fast", macroSteps=4,
            inletOpeningMm=75.0, outletOpeningMm=75.0, fiberOrientation="planar-xy",
            microstructureModel=mm, kineticsModel="m6-propane-pathway",
            speciesConvergenceMode="adaptive", speciesRtol=1.0e-3, speciesMaxIterations=40, speciesRelaxation=0.7,
        )
        cfg = bcfg.model_copy(update={"initialDensity": rho0, "fiberDensity": rho_skel})
        mesh = build_axisymmetric_grid(cfg, [felt_ax], bare_dimensions=(20, 80))
        res = run_simulation(cfg, [felt_ax], isothermal_grid=mesh)
        assert res["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
        contrasts[mm] = float(res["thicknessProfiles"][-1]["crustingRatio"])
    assert contrasts["m7-dual-scale-tow"] < contrasts["ts-bosanquet"], (
        f"Expected dual-scale crustingRatio ({contrasts['m7-dual-scale-tow']:.4f}) < ts-bosanquet ({contrasts['ts-bosanquet']:.4f})"
    )


# ---------------------------------------------------------------------------
# 5. Bit-exact invariance, cache isolation, and bilingual EN/ZH FastAPI checks
# ---------------------------------------------------------------------------

def test_m7_dual_scale_bit_exact_invariance_and_bilingual_api():
    # 1) CVI-7/1 bit-exact invariance
    bm = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    assert bm["scorecard"] is not None
    sc = bm["scorecard"]["metrics"]
    for key, ref_val in M0_CVI7_BASELINE.items():
        diff = abs(float(sc[key]["value"]) - ref_val)
        assert diff == 0.0, f"CVI-7/1 drift on {key}: got {sc[key]['value']} vs {ref_val} (diff={diff})"

    # 2) Cache-key isolation and locale neutrality
    k_ts = make_cache_key(Config(microstructureModel="ts-bosanquet"), None)
    k_ds = make_cache_key(Config(microstructureModel="m7-dual-scale-tow"), None)
    assert k_ts != k_ds
    assert k_ds == make_cache_key(Config(microstructureModel="m7-dual-scale-tow"), None)

    # 3) FastAPI bilingual endpoints & 422 errors (0 CJK in en)
    client = TestClient(app)
    cat_en = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "en"})
    assert cat_en.status_code == 200
    body_cat_en = cat_en.json()
    _assert_no_cjk(body_cat_en, context="GET /api/validation/blind-catalog en")
    preset_ids = {p["id"] for p in body_cat_en["frozenModelPresets"]}
    assert len(preset_ids) == 12
    assert {
        "m7-dual-scale-propane",
        "m7-dual-scale-methane",
        "m7-high-t-pah-soot",
        "m7-high-t-pah-soot-wall",
    }.issubset(preset_ids)

    cat_zh = client.get("/api/validation/blind-catalog", headers={"Accept-Language": "zh-CN"})
    assert cat_zh.status_code == 200
    labels_zh = {p["id"]: p["label"] for p in cat_zh.json()["frozenModelPresets"]}
    for pid in ("m7-dual-scale-propane", "m7-dual-scale-methane", "m7-high-t-pah-soot", "m7-high-t-pah-soot-wall"):
        assert CJK_RE.search(labels_zh[pid]) is not None, f"Missing zh-CN label for {pid}"

    # POST /api/simulate with m7-dual-scale-tow in en -> 0 CJK
    sim_en = client.post(
        "/api/simulate",
        json={
            "config": {
                "diameter": 80.0, "height": 160.0, "layout": "single", "layers": 1,
                "thickness": 15.0, "gap": 5.0, "initialDensity": 0.25, "fiberDensity": 1.80,
                "gas": "methane", "carrier": "nitrogen", "fraction": 100.0, "flow": 1.0,
                "temperature": 1100.0, "pressure": 20.0, "hours": 4.0,
                "gridResolution": "fast", "macroSteps": 2,
                "microstructureModel": "m7-dual-scale-tow",
                "kineticsModel": "m3-lh-pathway",
                "speciesConvergenceMode": "adaptive", "speciesRelaxation": 0.7,
            }
        },
        headers={"Accept-Language": "en"},
    )
    assert sim_en.status_code == 200
    sim_body = sim_en.json()
    _assert_no_cjk(sim_body, allow_canonical_sensors=True, context="POST /api/simulate m7-dual-scale-tow en")
    assert sim_body["provenance"]["microstructureModel"] == "m7-dual-scale-tow"
    assert sim_body["diagnostics"]["dualScale"] is not None

    # POST /api/validation/blind auto-skip check in en (0 CJK) and zh-CN
    bl_en = client.post(
        "/api/validation/blind",
        json={"datasetIds": ["jeong2019-kicet"], "modelPresets": ["m7-dual-scale-propane"], "grid": "fast"},
        headers={"Accept-Language": "en"},
    )
    assert bl_en.status_code == 200
    _assert_no_cjk(bl_en.json(), context="POST /api/validation/blind m7-dual-scale-propane skip en")
    assert bl_en.json()["results"]["jeong2019-kicet"]["results"][0]["skipCode"] == "PRESET_PROPANE_ONLY"

    bl_zh = client.post(
        "/api/validation/blind",
        json={"datasetIds": ["vignoles2012-lcts-propane"], "modelPresets": ["m7-dual-scale-methane"], "grid": "fast"},
        headers={"Accept-Language": "zh-CN"},
    )
    assert bl_zh.status_code == 200
    skip_zh = bl_zh.json()["results"]["vignoles2012-lcts-propane"]["results"][0]
    assert skip_zh["skipCode"] == "PRESET_METHANE_ONLY"
    assert CJK_RE.search(skip_zh["skipReason"]) is not None

    # 422 validation error for m7-dual-scale-tow + two-scale in en -> 0 CJK
    err_resp = client.post(
        "/api/simulate",
        json={"config": {"microstructureModel": "m7-dual-scale-tow", "couplingMode": "two-scale"}},
        headers={"Accept-Language": "en"},
    )
    assert err_resp.status_code == 422
    _assert_no_cjk(err_resp.json(), context="422 m7-dual-scale-tow two-scale en")
