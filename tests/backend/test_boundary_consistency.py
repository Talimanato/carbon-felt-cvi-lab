"""M2 (P0 Boundary Consistency) unit, integration, bug-fix, and invariance tests."""

from __future__ import annotations

import base64
from dataclasses import replace
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import app
from backend.cvi_sim import benchmarks, materials, solver_coupled
from backend.cvi_sim.benchmarks import (
    BenchmarkRunRequest,
    _li2008_reactor,
    _li_reactor_config,
    run_li2008_transfer,
    run_quantitative_benchmarks,
    run_sealed2mm_ablation,
)
from backend.cvi_sim.boundary_audit import (
    P_STD_KPA,
    P_STD_PA,
    R_GAS,
    SLM_TO_STD_M3_S,
    STP_MOLAR_VOLUME_M3_PER_MOL,
    T_STD_K,
    slm_standard_metadata,
    slm_to_actual_volumetric_flow,
    slm_to_carbon_molar_flow,
    slm_to_mass_flow,
    slm_to_molar_flow,
    velocity_to_slm,
)
from backend.cvi_sim.config import ArrangementObject, Config, SweepRequest
from backend.cvi_sim.digital_twin import TwinReplayRequest, replay_furnace_run
from backend.cvi_sim.geometry import (
    GRATE,
    POROUS,
    SOLID_GRAPHITE,
    build_3d_grid,
    build_axisymmetric_grid,
)
from backend.cvi_sim.materials import SPECIES_DB, felt_microstructure, mixture_gas_properties
from backend.cvi_sim.mechanism import HAS_CANTERA, GasMechanism
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.optimizer import OptimizationRequest, OptimizationVariable
from backend.cvi_sim.runtime import SimulationRuntime, make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_flow import solve_flow_2d
from backend.cvi_sim.solver_species import solve_species_2d
from backend.cvi_sim.studies import UncertaintyRequest

client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. Single STP source (273.15 K / 101.325 kPa / CODATA R_GAS)
# ---------------------------------------------------------------------------


def test_stp_constants_and_conversion_identities():
    assert materials.T_STD_K == T_STD_K == 273.15
    assert materials.P_STD_PA == P_STD_PA == 101325.0
    assert materials.P_STD_KPA == P_STD_KPA == 101.325
    assert materials.R_GAS == R_GAS == 8.314462618
    assert materials.SLM_TO_STD_M3_S == SLM_TO_STD_M3_S == pytest.approx(1.0 / 60000.0, rel=1e-15)
    assert materials.STP_MOLAR_VOLUME_M3_PER_MOL == STP_MOLAR_VOLUME_M3_PER_MOL == pytest.approx(
        R_GAS * 273.15 / 101325.0, rel=1e-15
    )

    meta = slm_standard_metadata()
    assert meta == {
        "temperatureK": 273.15,
        "pressureKpa": 101.325,
        "gasConstantJMolK": 8.314462618,
        "molarVolumeLPerMol": 22.41397,
    }

    # Exact velocity <-> SLM round-trip across diverse P, T, A
    for u, area, p_pa, temp_k in (
        (0.45, math.pi * (0.022**2 - 0.020**2), 22500.0, 1368.0),
        (0.45, math.pi * (0.025**2 - 0.020**2), 20000.0, 1368.0),
        (1.25, 1.5e-2, 10000.0, 300.0),
    ):
        slm = velocity_to_slm(u, area, p_pa, temp_k)
        q_act = slm_to_actual_volumetric_flow(slm, p_pa, temp_k)
        assert q_act / area == pytest.approx(u, rel=1e-13)

    # Molar, carbon, and mass flows
    assert slm_to_molar_flow(1.0) == pytest.approx((1.0 / 60000.0) / STP_MOLAR_VOLUME_M3_PER_MOL, rel=1e-14)
    assert slm_to_carbon_molar_flow(2.0, "methane", 50.0) == pytest.approx(slm_to_molar_flow(1.0), rel=1e-14)
    assert slm_to_carbon_molar_flow(2.0, "propane", 50.0) == pytest.approx(3.0 * slm_to_molar_flow(1.0), rel=1e-14)
    assert slm_to_carbon_molar_flow(2.0, "argon", 100.0) == 0.0
    assert slm_to_mass_flow(1.0, SPECIES_DB["methane"].molar_mass) == pytest.approx(
        slm_to_molar_flow(1.0) * SPECIES_DB["methane"].molar_mass, rel=1e-14
    )


# ---------------------------------------------------------------------------
# 2. Mutually exclusive flow vs velocity inlet control & scope / cache guards
# ---------------------------------------------------------------------------


def test_inlet_control_mutual_exclusivity_validation_and_roundtrip():
    # Default legacy config unchanged
    default_cfg = Config()
    assert default_cfg.inletControlMode == "flow"
    assert default_cfg.flow == 15.0
    assert default_cfg.inletVelocityMs is None
    assert default_cfg.inletVelocityTemperatureBasis == "hot-setpoint"
    assert default_cfg.inletAreaBasis == "open-grid"

    # Reject dual specification in flow mode and velocity mode
    with pytest.raises(ValidationError, match="不得同时强制指定"):
        Config(flow=5.0, inletVelocityMs=0.45)
    with pytest.raises(ValidationError, match="不得同时强制指定"):
        Config(inletControlMode="flow", inletVelocityMs=0.45)
    with pytest.raises(ValidationError, match="不得同时强制指定"):
        Config(inletControlMode="velocity", flow=5.0, inletVelocityMs=0.45)

    # Reject missing required control value
    with pytest.raises(ValidationError, match="标准流量"):
        Config(inletControlMode="flow", flow=None)
    with pytest.raises(ValidationError, match="入口速度"):
        Config(inletControlMode="velocity")

    # Reject out-of-range / non-finite velocity
    for bad_vel in (0.0, -0.1, 50.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Config(inletControlMode="velocity", inletVelocityMs=bad_vel)

    # Lossless dict and JSON round-trip in velocity mode (flow stays None)
    vel_cfg = Config(
        inletControlMode="velocity",
        inletVelocityMs=0.45,
        inletVelocityTemperatureBasis="inlet",
        inletAreaBasis="nominal",
    )
    assert vel_cfg.flow is None
    dumped = vel_cfg.model_dump()
    assert dumped["flow"] is None
    assert Config(**dumped) == vel_cfg
    assert Config.model_validate_json(vel_cfg.model_dump_json()) == vel_cfg

    # FastAPI 422 on dual specification
    resp = client.post(
        "/api/simulate",
        json={"config": {"inletControlMode": "velocity", "flow": 1.0, "inletVelocityMs": 0.45, "hours": 0}},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "VALIDATION_ERROR"

    # Scope refusals for velocity mode
    with pytest.raises(ValidationError, match="Python FVM"):
        Config(inletControlMode="velocity", inletVelocityMs=0.45, solverEngine="openfoam-cantera")
    with pytest.raises(ValidationError, match="双向耦合"):
        Config(inletControlMode="velocity", inletVelocityMs=0.45, layout="single", couplingMode="two-scale")
    with pytest.raises(ValidationError, match="工艺时间表"):
        Config(
            inletControlMode="velocity",
            inletVelocityMs=0.45,
            schedule=[{"hours": 1.0, "temperature": 1050.0, "pressure": 20.0, "flow": 5.0}],
        )

    # SweepRequest and UncertaintyRequest guards
    with pytest.raises(ValidationError, match="速度控制模式"):
        SweepRequest(config=vel_cfg, parameter="flow", minValue=1.0, maxValue=5.0, steps=3)
    # Non-flow sweep in velocity mode is permitted
    ok_sweep = SweepRequest(config=vel_cfg, parameter="temperature", minValue=950.0, maxValue=1100.0, steps=3)
    assert ok_sweep.config.flow is None

    with pytest.raises(ValidationError, match="速度控制模式"):
        UncertaintyRequest(config=vel_cfg, bounds={"flow": {"low": 1.0, "high": 5.0}})

    # OptimizationRequest rejects "flow" variable in velocity mode (at validation & API boundary)
    with pytest.raises(ValidationError, match="速度控制模式"):
        OptimizationRequest(
            config=vel_cfg,
            variables=[
                OptimizationVariable(name="temperature", minValue=950.0, maxValue=1150.0),
                OptimizationVariable(name="flow", minValue=2.0, maxValue=20.0),
            ],
        )
    opt_resp = client.post(
        "/api/optimize",
        json={
            "config": {"inletControlMode": "velocity", "inletVelocityMs": 0.45},
            "variables": [
                {"name": "temperature", "minValue": 950.0, "maxValue": 1150.0},
                {"name": "flow", "minValue": 2.0, "maxValue": 20.0},
            ],
        },
    )
    assert opt_resp.status_code == 422
    assert opt_resp.json()["code"] == "VALIDATION_ERROR"
    # Non-flow optimization variables remain allowed in velocity mode
    ok_opt = OptimizationRequest(
        config=vel_cfg,
        variables=[
            OptimizationVariable(name="temperature", minValue=950.0, maxValue=1150.0),
            OptimizationVariable(name="pressure", minValue=5.0, maxValue=30.0),
        ],
    )
    assert ok_opt.config.flow is None

    # Digital twin PLC replay normalizes velocity-mode base config into validated flow-mode schedule
    plc_csv = "time_h,temp_C,pressure_kPa,flow_SLM\n0,1000,15,6.0\n2,1050,20,9.5\n"
    seen_replay_cfgs: list[Config] = []

    def _capture_runner(cfg: Config, _arr, _cancel):
        seen_replay_cfgs.append(cfg)
        return {
            "frames": [{"time": cfg.hours, "mean": 0.5, "layerStats": [{"mean": 0.5}]}],
            "diagnostics": {},
        }

    replay_furnace_run(
        TwinReplayRequest(config=vel_cfg, plcCsv=plc_csv, saveToArchive=False),
        _capture_runner,
    )
    assert len(seen_replay_cfgs) == 1
    rcfg = seen_replay_cfgs[0]
    assert rcfg.inletControlMode == "flow"
    assert rcfg.inletVelocityMs is None
    assert rcfg.flow == pytest.approx(rcfg.schedule[0].flow)
    assert Config(**rcfg.model_dump()) == rcfg


def test_velocity_mode_cache_isolation_provenance_and_cvi7_exclusion():
    c_flow = Config(layout="single", solverMode="axisymmetric", gridResolution="fast", hours=0.0, flow=5.0)
    c_vel_hot = Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", hours=0.0,
        inletControlMode="velocity", inletVelocityMs=0.45,
        inletVelocityTemperatureBasis="hot-setpoint", inletAreaBasis="open-grid",
    )
    c_vel_cold = Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", hours=0.0,
        inletControlMode="velocity", inletVelocityMs=0.45,
        inletVelocityTemperatureBasis="inlet", inletAreaBasis="open-grid",
    )
    c_vel_nom = Config(
        layout="single", solverMode="axisymmetric", gridResolution="fast", hours=0.0,
        inletControlMode="velocity", inletVelocityMs=0.45,
        inletVelocityTemperatureBasis="hot-setpoint", inletAreaBasis="nominal",
    )
    keys = {make_cache_key(c, None) for c in (c_flow, c_vel_hot, c_vel_cold, c_vel_nom)}
    assert len(keys) == 4

    rt = SimulationRuntime()
    try:
        res_vel, hit1 = rt.run_cached_simulation(c_vel_hot, None)
        res_vel2, hit2 = rt.run_cached_simulation(c_vel_hot, None)
        res_cold, hit3 = rt.run_cached_simulation(c_vel_cold, None)
        assert hit1 is False and hit2 is True and hit3 is False
        assert res_vel["provenance"]["inletControlMode"] == "velocity"
        assert res_vel["diagnostics"]["boundaryAudit"]["controlMode"] == "velocity"
        assert res_vel["diagnostics"]["boundaryAudit"]["flowAndVelocity"]["specifiedFlowSlm"] is None
        assert res_vel["diagnostics"]["boundaryAudit"]["flowAndVelocity"]["specifiedVelocityMs"] == pytest.approx(0.45)
        assert res_vel2["diagnostics"]["cacheHit"] is True
        assert res_cold["diagnostics"]["boundaryAudit"]["flowAndVelocity"]["effectiveFlowSlm"] > (
            res_vel["diagnostics"]["boundaryAudit"]["flowAndVelocity"]["effectiveFlowSlm"] * 3.0
        )
    finally:
        rt.shutdown()

    # Velocity mode NEVER yields a CVI-7/1 passing scorecard
    vel_bench = run_quantitative_benchmarks(
        BenchmarkRunRequest(
            caseIds=["benzinger1999-felt-i"],
            gridResolution="fast",
            macroSteps=2,
            includeFlowSensitivity=False,
            inletControlMode="velocity",
        )
    )
    json.dumps(vel_bench, allow_nan=False)
    assert vel_bench["inletControlMode"] == "velocity"
    assert vel_bench["scorecard"] is None
    assert vel_bench["quantitativeCases"][0]["prediction"]["boundaryAudit"]["controlMode"] == "velocity"


# ---------------------------------------------------------------------------
# 3. Exact equivalence (A0 vs A6a) and 4.56x thermal basis contrast (A2 vs A6b)
# ---------------------------------------------------------------------------


def test_sealed2mm_velocity_equivalence_and_nonisothermal_thermal_basis_contrast():
    ablation = run_sealed2mm_ablation(
        ["A0", "A2", "A6a", "A6b", "H0"],
        site_models=(False,),
        fiber_pcts=(7.1,),
        macro_steps=4,
    )
    json.dumps(ablation, allow_nan=False)
    by_id = {row["caseId"]: row for row in ablation["rows"]}

    # A0 vs A6a: exact equivalence (< 1e-6) between flow=0.315918 SLM and velocity=0.45 m/s (hot-setpoint, open-grid)
    a0, a6a = by_id["A0"], by_id["A6a"]
    expected_a0_slm = velocity_to_slm(0.45, math.pi * (0.022**2 - 0.020**2), 22500.0, 1368.0)
    assert a0["boundaryAudit"]["controlMode"] == "flow"
    assert a6a["boundaryAudit"]["controlMode"] == "velocity"
    assert a0["boundaryAudit"]["flowAndVelocity"]["effectiveFlowSlm"] == pytest.approx(expected_a0_slm, rel=1e-10)
    assert a6a["boundaryAudit"]["flowAndVelocity"]["effectiveFlowSlm"] == pytest.approx(
        a0["boundaryAudit"]["flowAndVelocity"]["effectiveFlowSlm"], rel=1e-10
    )
    assert a6a["finalMeanDensityGcm3"] == pytest.approx(a0["finalMeanDensityGcm3"], abs=1e-6)
    assert a6a["massGainG"] == pytest.approx(a0["massGainG"], abs=1e-6)
    assert a6a["boundaryAudit"]["flowAndVelocity"]["hotEquivalentVelocityOpenGridMs"] == pytest.approx(0.45, rel=1e-9)
    assert a6a["boundaryAudit"]["flowAndVelocity"]["hotToActualVelocityRatio"] == pytest.approx(1.0, rel=1e-9)

    # A2: non-isothermal bare sealed-2mm heats felt cleanly near 1368 K while pinning T_in = 300 K
    a2 = by_id["A2"]
    assert a2["boundaryAudit"]["isothermal"] is False
    assert a2["boundaryAudit"]["thermalState"]["inletTempMeanK"] == pytest.approx(300.0, abs=0.1)
    assert a2["feltMeanTempC"] > 1050.0  # ~1085 C (NOT collapsed to 27 C!)
    assert a2["boundaryAudit"]["flowAndVelocity"]["hotToActualVelocityRatio"] == pytest.approx(1368.0 / 300.0, rel=1e-3)

    # A6b: velocity=0.45 m/s with inlet temperature basis on A2 gives exact 4.56x flow & u_hot contrast
    a6b = by_id["A6b"]
    assert a6b["boundaryAudit"]["inletVelocityTemperatureBasis"] == "inlet"
    assert a6b["boundaryAudit"]["thermalState"]["inletTempMeanK"] == pytest.approx(300.0, abs=0.1)
    assert a6b["boundaryAudit"]["flowAndVelocity"]["actualInletVelocityMs"] == pytest.approx(0.45, rel=1e-3)
    ratio_flow = (
        a6b["boundaryAudit"]["flowAndVelocity"]["effectiveFlowSlm"]
        / a2["boundaryAudit"]["flowAndVelocity"]["effectiveFlowSlm"]
    )
    assert ratio_flow == pytest.approx(1368.0 / 300.0, rel=1e-3)
    assert a6b["boundaryAudit"]["flowAndVelocity"]["hotEquivalentVelocityOpenGridMs"] == pytest.approx(
        0.45 * 1368.0 / 300.0, rel=1e-3
    )

    # H0 (proxy) vs A0 (sealed-2mm): B5 tangential outlet warning contrast
    h0 = by_id["H0"]
    assert h0["boundaryAudit"]["fluxConservation"]["outletTangentialFlowFractionPct"] > 10.0
    assert any("切向汇流" in w for w in h0["boundaryAudit"]["warnings"])
    assert a0["boundaryAudit"]["fluxConservation"]["outletTangentialFlowFractionPct"] == pytest.approx(0.0, abs=1e-6)
    assert not any("切向汇流" in w for w in a0["boundaryAudit"]["warnings"])


# ---------------------------------------------------------------------------
# 4. Cross-route, 3 grids, annular 2D & 3D, occlusion, blockage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid_res", ["fast", "standard", "fine"])
def test_routes_and_grids_flux_conservation_and_annular_2d_3d(grid_res):
    # 2D bottom & top
    for route in ("bottom", "top"):
        cfg = Config(
            layout="single", route=route, solverMode="axisymmetric",
            gridResolution=grid_res, hours=0.0, flow=8.0,
        )
        res = run_simulation(cfg)
        json.dumps(res, allow_nan=False)
        ba = res["diagnostics"]["boundaryAudit"]
        assert ba["route"] == route
        assert ba["solverModeUsed"] == "axisymmetric"
        assert ba["geometry"]["blockageStatus"] == "open"
        assert ba["geometry"]["openGridAreaMm2"] > 0.0
        assert abs(ba["fluxConservation"]["discreteFlowMassRelErrPct"]) < 1e-9
        assert abs(ba["fluxConservation"]["discreteSpeciesCarbonRelErrPct"]) < 1e-9

    # 3D bottom, top, side (use fast/standard for speed; check 3D grid build on fine too)
    if grid_res != "fine":
        for route in ("bottom", "top", "side"):
            cfg = Config(
                layout="single", route=route, solverMode="3d",
                gridResolution=grid_res, hours=0.0, flow=8.0,
            )
            res = run_simulation(cfg)
            json.dumps(res, allow_nan=False)
            ba = res["diagnostics"]["boundaryAudit"]
            assert ba["route"] == route
            assert ba["solverModeUsed"] == "3d"
            assert ba["geometry"]["openGridAreaMm2"] > 0.0
            assert abs(ba["fluxConservation"]["discreteFlowMassRelErrPct"]) < 1e-9
            assert abs(ba["fluxConservation"]["discreteSpeciesCarbonRelErrPct"]) < 1e-9
    else:
        for route in ("bottom", "top", "side"):
            g3 = build_3d_grid(Config(layout="single", route=route, solverMode="3d", gridResolution="fine"))
            assert g3.inlet_area > 0.0 and g3.outlet_area > 0.0

    # B7b: Annular inlet (inletRadiusMm > 0) works in BOTH 2D and 3D across all 3 grids!
    base_li = _li_reactor_config(20.0, 0.0, 0.071)
    li_arr = benchmarks.li2006_arrangement(base_li)
    g2_ann = build_axisymmetric_grid(base_li.model_copy(update={"gridResolution": grid_res}), li_arr)
    g3_ann = build_3d_grid(base_li.model_copy(update={"gridResolution": grid_res, "solverMode": "3d"}), li_arr)
    assert g2_ann.inlet_area > 0.0 and int(g2_ann.inlet_mask.sum()) >= 2
    assert g3_ann.inlet_area > 0.0 and int(g3_ann.inlet_mask.sum()) >= 4

    if grid_res == "fast":
        sim_3d_ann = run_simulation(
            base_li.model_copy(update={"gridResolution": "fast", "solverMode": "3d", "hours": 0.0}),
            li_arr,
        )
        ba3 = sim_3d_ann["diagnostics"]["boundaryAudit"]
        assert "annular-band" in ba3["geometry"]["nominalApertureBasis"]
        assert ba3["geometry"]["inletCellCount"] >= 4
        assert abs(ba3["fluxConservation"]["discreteFlowMassRelErrPct"]) < 1e-9
        assert abs(ba3["fluxConservation"]["discreteSpeciesCarbonRelErrPct"]) < 1e-9


def test_partial_occlusion_warning_and_full_blockage_rejection_2d_and_3d():
    # Partial occlusion 2D: bottom plate blocking inner half of nozzle
    cfg_2d = Config(
        diameter=200.0, height=200.0, layout="single", thickness=20.0,
        solverMode="axisymmetric", gridResolution="standard", hours=0.0, flow=5.0,
        inletOpeningMm=50.0,
    )
    felt_2d = ArrangementObject(
        id="f1", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=80.0, thickness=20.0,
    )
    partial_plate = ArrangementObject(
        id="part-occ", kind="baffle", shape="cylinder", role="solid", material="graphite",
        x=0.0, y=-97.5, z=0.0, diameter=60.0, thickness=5.0,
    )
    res_part_2d = run_simulation(cfg_2d, [felt_2d, partial_plate])
    ba_p2 = res_part_2d["diagnostics"]["boundaryAudit"]
    assert ba_p2["geometry"]["blockageStatus"] == "partially-occluded"
    assert ba_p2["geometry"]["occludedAreaFraction"] > 0.2
    assert any("固体遮挡" in w for w in ba_p2["warnings"])

    # Partial occlusion 3D: half-nozzle blocker
    cfg_3d = Config(
        diameter=200.0, height=200.0, layout="single", thickness=20.0,
        solverMode="3d", gridResolution="fast", hours=0.0, flow=5.0,
        inletOpeningMm=50.0,
    )
    half_blocker = ArrangementObject(
        id="half-occ", kind="baffle", shape="box", role="solid", material="graphite",
        x=30.0, y=-96.0, z=0.0, width=60.0, depth=120.0, height=12.0,
    )
    res_part_3d = run_simulation(cfg_3d, [felt_2d, half_blocker])
    ba_p3 = res_part_3d["diagnostics"]["boundaryAudit"]
    assert ba_p3["geometry"]["blockageStatus"] == "partially-occluded"
    assert ba_p3["geometry"]["occludedAreaFraction"] > 0.2
    assert any("固体遮挡" in w for w in ba_p3["warnings"])

    # B7a + B3: Full blockage with inletOpeningMm == 0 in 2D MUST reject cleanly (NO silent teleport!)
    cfg_block_2d = Config(
        diameter=600.0, height=400.0, layout="single", thickness=20.0,
        solverMode="axisymmetric", gridResolution="fast", hours=0.0, flow=5.0,
        inletOpeningMm=0.0,
    )
    full_plate_2d = ArrangementObject(
        id="full-block", kind="baffle", shape="cylinder", role="solid", material="graphite",
        x=0.0, y=-195.0, z=0.0, diameter=200.0, thickness=12.0,
    )
    blocked_2d_grid = build_axisymmetric_grid(cfg_block_2d, [felt_2d, full_plate_2d])
    assert blocked_2d_grid.inlet_area == 0.0
    assert int(blocked_2d_grid.inlet_mask.sum()) == 0
    assert blocked_2d_grid.inlet_fallback_relocated is False
    with pytest.raises(ValueError, match="进气口完全"):
        run_simulation(cfg_block_2d, [felt_2d, full_plate_2d])

    # Full blockage 3D also stores inlet_area == 0.0 (unclamped!) and rejects cleanly
    cfg_block_3d = cfg_block_2d.model_copy(update={"solverMode": "3d"})
    blocked_3d_grid = build_3d_grid(cfg_block_3d, [felt_2d, full_plate_2d])
    assert blocked_3d_grid.inlet_area == 0.0
    with pytest.raises(ValueError, match="进气口完全"):
        run_simulation(cfg_block_3d, [felt_2d, full_plate_2d])


# ---------------------------------------------------------------------------
# 5. Tier-1 Bug Fixes: B3, B1, B4, B2, B6b, B7c & Tier-2 B6a audit
# ---------------------------------------------------------------------------


def test_b3_tiny_inlet_below_1mm2_preserves_exact_mass_and_carbon_flux():
    cfg = Config(
        diameter=30.0, height=60.0, layout="single", thickness=10.0,
        solverMode="axisymmetric", gridResolution="fine", hours=0.0,
        flow=0.2, inletOpeningMm=0.3,
    )
    felt = ArrangementObject(
        id="tiny-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=20.0, thickness=10.0,
    )
    grid = build_axisymmetric_grid(cfg, [felt])
    assert 0.0 < grid.inlet_area < 1.0e-6  # Unclamped (< 1 mm^2)!

    res = run_simulation(cfg, [felt])
    ba = res["diagnostics"]["boundaryAudit"]
    assert ba["geometry"]["openGridAreaMm2"] < 1.0
    assert abs(ba["fluxConservation"]["discreteFlowMassRelErrPct"]) < 1e-6
    assert abs(ba["fluxConservation"]["discreteSpeciesCarbonRelErrPct"]) < 1e-6


def test_b1_3d_porous_and_grate_inlet_pins_inlet_temperature_to_300k():
    # Case A: POROUS felt touching bottom 3D inlet
    cfg_porous = Config(
        diameter=80.0, height=80.0, layout="single", layers=1, thickness=65.0,
        solverMode="3d", gridResolution="fast", hours=0.0, flow=2.0,
    )
    felt_touch = ArrangementObject(
        id="touch-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=-20.0, z=0.0, diameter=60.0, thickness=40.0,
    )
    res_p = run_simulation(cfg_porous, [felt_touch])
    ba_p = res_p["diagnostics"]["boundaryAudit"]
    assert "POROUS" in ba_p["geometry"]["inletRegionCounts"]
    assert ba_p["thermalState"]["inletTempMaxK"] == pytest.approx(300.0, abs=1.0)
    assert ba_p["thermalState"]["inletTempUniform"] is True
    assert ba_p["flowAndVelocity"]["actualInletVelocityMs"] < ba_p["flowAndVelocity"]["hotEquivalentVelocityOpenGridMs"]

    # Case B: GRATE tray sitting directly on bottom 3D inlet
    cfg_grate = Config(
        diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0,
        solverMode="3d", gridResolution="fast", hours=0.0, flow=2.0,
    )
    grate_tray = ArrangementObject(
        id="bottom-grate", kind="tray", shape="grate-disc", role="solid", material="graphite",
        x=0.0, y=-50.0, z=0.0, diameter=70.0, thickness=4.0,
    )
    felt_above = ArrangementObject(
        id="felt-above", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=40.0, thickness=20.0,
    )
    res_g = run_simulation(cfg_grate, [felt_above, grate_tray])
    ba_g = res_g["diagnostics"]["boundaryAudit"]
    assert "GRATE" in ba_g["geometry"]["inletRegionCounts"]
    assert ba_g["thermalState"]["inletTempMaxK"] == pytest.approx(300.0, abs=1.0)
    assert ba_g["thermalState"]["inletTempUniform"] is True


def test_b4_hot_species_export_and_sensor_vol_pct_and_mechanism_local_ctot():
    # Near-inert non-isothermal pure CH4 (800 C -> negligible cracking): hot felt c1 vol% should be near 100%, NOT ~28%!
    cfg = Config(
        diameter=80.0, height=200.0, layout="single", thickness=20.0,
        solverMode="axisymmetric", gridResolution="fast", hours=0.0,
        gas="methane", carrier="nitrogen", fraction=100.0,
        temperature=800.0, pressure=20.0, flow=5.0,
        sensorLayout="load",
    )
    res = run_simulation(cfg)
    stage = res["slice2d"]["stages"][-1]
    c1_slice = np.frombuffer(base64.b64decode(stage["c1"]), dtype=np.float32)
    c_sum = sum(
        np.frombuffer(base64.b64decode(stage[k]), dtype=np.float32)
        for k in ("c1", "c2", "c3", "c4", "c5")
    )
    # Sum must never exceed 100%
    assert float(np.max(c_sum)) <= 100.0 + 1e-4
    # Hot interior CH4 vol% must be physical (> 85%, previously ~28% due to 300 K normalization bug!)
    assert float(np.percentile(c1_slice[c1_slice > 0.0], 75)) > 85.0

    # Virtual sensor concentration in the hot load must also report physical hot vol% (> 80%)
    conc_sensors = [s for s in res["sensors"] if s["quantity"] == "concentration"]
    assert conc_sensors and all(s["truth"] > 80.0 for s in conc_sensors)
    assert all(s["truth"] <= 100.0 + 1e-6 for s in conc_sensors)

    # Mechanism linearize accepts local ndarray c_tot_local (zero fake N2 dilution at hot T)
    if HAS_CANTERA:
        fixture = Path(__file__).resolve().parents[2] / "examples/methane_mechanism_demo.yaml"
        mech = GasMechanism(fixture.read_text(), "methane", "nitrogen")
        p_pa = 20000.0
        temp = np.array([[300.0, 1368.0]])
        c_tot_local = p_pa / (R_GAS * temp)
        # Pure CH4 at local ideal-gas density
        fields = [c_tot_local.copy(), *[np.zeros_like(temp) for _ in range(4)]]
        mech.linearize(temp, p_pa, c_tot_local, fields, np.ones_like(temp))
        np.testing.assert_allclose(mech.state("CH4").X[:, 0], 1.0, atol=1e-12)
        np.testing.assert_allclose(mech.state("N2").X[:, 0], 0.0, atol=1e-12)


@pytest.mark.parametrize("route", ["bottom", "top", "side"])
def test_b2_openfoam_inlet_flux_conservation_and_manifest_audit(route):
    cfg = Config(
        solverEngine="openfoam-cantera",
        route=route,
        diameter=600.0,
        height=900.0,
        gas="methane",
        carrier="hydrogen",
        fraction=80.0,
        temperature=1050.0,
        pressure=20.0,
        flow=15.0,
    )
    with tempfile.TemporaryDirectory() as tmp:
        case_dir = Path(tmp) / "case"
        manifest = generate_openfoam_case(cfg, None, case_dir)
        ba = manifest["boundaryAudit"]
        assert ba["slmStandard"] == slm_standard_metadata()
        assert ba["inletTempK"] == 300.0
        assert ba["route"] == route

        # Parse written 0/T, 0/U, 0/CH4, 0/H2
        t_text = (case_dir / "0" / "T").read_text()
        u_text = (case_dir / "0" / "U").read_text()
        ch4_text = (case_dir / "0" / "CH4").read_text()
        h2_text = (case_dir / "0" / "H2").read_text()

        t_in = float(re.search(r"inlet\s*\{\s*type fixedValue;\s*value uniform\s+([0-9eE.+\-]+);", t_text).group(1))
        assert t_in == pytest.approx(300.0)
        u_match = re.search(
            r"inlet\s*\{\s*type fixedValue;\s*value uniform\s+\(([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\);",
            u_text,
        )
        ux, uy, uz = (float(u_match.group(i)) for i in (1, 2, 3))
        u_mag = math.sqrt(ux * ux + uy * uy + uz * uz)
        c_ch4_in = float(re.search(r"inlet\s*\{\s*type fixedValue;\s*value uniform\s+([0-9eE.+\-]+);", ch4_text).group(1))
        c_h2_in = float(re.search(r"inlet\s*\{\s*type fixedValue;\s*value uniform\s+([0-9eE.+\-]+);", h2_text).group(1))

        a_patch = ba["inletPatchAreaMm2"] * 1e-6
        p_pa = cfg.pressure * 1000.0
        m_mix = 0.8 * SPECIES_DB["methane"].molar_mass + 0.2 * SPECIES_DB["hydrogen"].molar_mass
        rho_in = p_pa * m_mix / (R_GAS * t_in)

        mass_in = rho_in * u_mag * a_patch
        carbon_in = c_ch4_in * u_mag * a_patch
        h2_in = c_h2_in * u_mag * a_patch

        assert mass_in == pytest.approx(slm_to_mass_flow(cfg.flow, m_mix), rel=1e-4)
        assert carbon_in == pytest.approx(slm_to_carbon_molar_flow(cfg.flow, cfg.gas, cfg.fraction), rel=1e-4)
        assert h2_in == pytest.approx(slm_to_molar_flow(cfg.flow) * 0.2, rel=1e-4)


def test_b6b_schedule_temperature_jump_resyncs_flow_density():
    cfg = Config(
        layout="single",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=4,
        temperature=850.0,
        pressure=20.0,
        flow=4.0,
        schedule=[
            {"hours": 1.0, "temperature": 850.0, "pressure": 20.0, "flow": 4.0},
            {"hours": 1.0, "temperature": 1200.0, "pressure": 20.0, "flow": 4.0},
        ],
    )
    res = run_simulation(cfg)
    json.dumps(res, allow_nan=False)
    ba = res["diagnostics"]["boundaryAudit"]
    # Final outlet volumetric flow must match 1200 C (~1473 K) thermal expansion, not lagged 850 C (~1123 K)
    expected_q_hot = slm_to_actual_volumetric_flow(4.0, 20000.0, ba["thermalState"]["outletTempMeanK"])
    actual_q_out = ba["fluxConservation"]["outletNetDivergenceOutflowM3S"]
    assert actual_q_out == pytest.approx(expected_q_hot, rel=0.05)
    assert abs(ba["fluxConservation"]["flowVsSpeciesInletVolRelDiffPct"]) < 0.05


def test_b7c_area_weighted_inlet_density_on_nonuniform_inlet_temp():
    cfg = Config(layout="single", solverMode="axisymmetric", gridResolution="fast", flow=5.0, pressure=20.0)
    grid = build_axisymmetric_grid(cfg)
    T = np.full((grid.ny, grid.nr), cfg.temperature + 273.15)
    in_cols = np.where(grid.inlet_mask[0])[0]
    # Assign strongly varying temperatures across unequal-area annular inlet cells
    T[0, in_cols] = np.linspace(300.0, 900.0, len(in_cols))
    gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
    micro = felt_microstructure(np.full_like(T, 0.88), 0.88, T, gas, cfg.gas)

    flow = solve_flow_2d(cfg, grid, gas, micro.kappa, T)
    spec = solve_species_2d(cfg, grid, gas, micro, T, flow.ur_face, flow.uy_face, np.zeros_like(T), picard_iters=2)

    m_anal = slm_to_mass_flow(cfg.flow, gas.molar_mass)
    assert flow.inlet_mass_flow_kg_s == pytest.approx(m_anal, rel=1e-12)
    assert flow.inlet_vol_flow_m3_s == pytest.approx(spec.inlet_vol_flow_m3_s, rel=1e-12)
    assert spec.discrete_inlet_c_flux == pytest.approx(slm_to_carbon_molar_flow(cfg.flow, cfg.gas, cfg.fraction), rel=1e-12)


def test_b6a_3d_step0_flow_vs_species_diff_audited_and_gas_mixtures():
    # 3D step-0 run audits the B6a thermal under-relaxation diff (> 0.05%)
    sim_3d = run_simulation(Config(layout="single", solverMode="3d", gridResolution="fast", hours=0.0, flow=8.0))
    json.dumps(sim_3d, allow_nan=False)
    ba3 = sim_3d["diagnostics"]["boundaryAudit"]
    diff_pct = ba3["fluxConservation"]["flowVsSpeciesInletVolRelDiffPct"]
    assert diff_pct is not None and abs(diff_pct) > 0.05
    assert any("B6a" in w for w in ba3["warnings"])

    # Added H2, propane, and inert argon carbon flux conservation (0.00% analytical vs discrete error)
    for gas_name, carrier, frac in (
        ("methane", "hydrogen", 75.0),
        ("propane", "hydrogen", 35.0),
        ("argon", "argon", 0.0),
    ):
        sim = run_simulation(
            Config(
                layout="single", solverMode="axisymmetric", gridResolution="fast",
                hours=0.0, gas=gas_name, carrier=carrier, fraction=frac, flow=4.0, pressure=20.0,
            )
        )
        json.dumps(sim, allow_nan=False)
        fc = sim["diagnostics"]["boundaryAudit"]["fluxConservation"]
        assert abs(fc["discreteFlowMassRelErrPct"]) < 1e-9
        assert abs(fc["discreteSpeciesCarbonRelErrPct"]) < 1e-9


def test_b6a_3d_warning_deduplicated_single_and_later_steps(monkeypatch):
    # 1. Single-step 3D run (hours=0.0): exactly 1 step-indexed B6a warning, no generic duplicate
    sim_3d_single = run_simulation(
        Config(layout="single", solverMode="3d", gridResolution="fast", hours=0.0, flow=8.0)
    )
    ba_single = sim_3d_single["diagnostics"]["boundaryAudit"]
    diff_single = ba_single["fluxConservation"]["flowVsSpeciesInletVolRelDiffPct"]
    assert diff_single is not None and abs(diff_single) > 0.05
    b6a_single = [w for w in ba_single["warnings"] if "B6a" in w]
    assert len(b6a_single) == 1
    assert b6a_single[0].startswith("第 0 步")
    assert len(ba_single["warnings"]) == len(set(ba_single["warnings"]))

    # 2. Multi-step 3D run where only step 0 triggers B6a: still exactly 1 step-indexed B6a warning
    sim_3d_multi = run_simulation(
        Config(layout="single", solverMode="3d", gridResolution="fast", hours=2.0, macroSteps=2, flow=8.0)
    )
    ba_multi = sim_3d_multi["diagnostics"]["boundaryAudit"]
    b6a_multi = [w for w in ba_multi["warnings"] if "B6a" in w]
    assert len(b6a_multi) == 1
    assert b6a_multi[0].startswith("第 0 步")
    assert len(ba_multi["warnings"]) == len(set(ba_multi["warnings"]))

    # 3. Step > 0 (final step) triggers B6a: emits exactly 1 step-indexed warning for that step
    orig_build = solver_coupled.build_boundary_audit
    call_idx = 0

    def _inject_step2_b6a(config, grid, gas, T_K, flow_res, spec_res, **kwargs):
        nonlocal call_idx
        if call_idx == 2:
            flow_res = replace(flow_res, inlet_vol_flow_m3_s=spec_res.inlet_vol_flow_m3_s * 1.001)
        call_idx += 1
        return orig_build(config, grid, gas, T_K, flow_res, spec_res, **kwargs)

    monkeypatch.setattr(solver_coupled, "build_boundary_audit", _inject_step2_b6a)
    sim_step2 = run_simulation(
        Config(layout="single", solverMode="axisymmetric", gridResolution="fast", hours=2.0, macroSteps=2, flow=5.0)
    )
    ba_step2 = sim_step2["diagnostics"]["boundaryAudit"]
    assert ba_step2["fluxConservation"]["flowVsSpeciesInletVolRelDiffPct"] == pytest.approx(0.1, abs=1e-6)
    b6a_step2 = [w for w in ba_step2["warnings"] if "B6a" in w]
    assert len(b6a_step2) == 1
    assert b6a_step2[0].startswith("第 2 步")
    assert len(ba_step2["warnings"]) == len(set(ba_step2["warnings"]))


# ---------------------------------------------------------------------------
# 6. Exact CVI-7/1 & historical Li 2008 proxy invariance
# ---------------------------------------------------------------------------


def test_cvi7_and_li2008_proxy_exact_invariance_with_boundary_audit(monkeypatch):
    monkeypatch.setenv("CVI_BENCHMARK_SERIAL", "1")
    fixed = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    json.dumps(fixed, allow_nan=False)
    assert fixed["scorecard"]["protocol"] == "CVI-7/1"
    m = fixed["scorecard"]["metrics"]
    assert m["meanGainPct"]["value"] == pytest.approx(9.14395877965463, rel=0.0, abs=1e-12)
    assert m["worstEndpointPct"]["value"] == pytest.approx(20.357892389333664, rel=0.0, abs=1e-12)
    assert m["worstRadialRMSE"]["value"] == pytest.approx(0.28519722461625696, rel=0.0, abs=1e-12)
    assert m["worstCarbonPct"]["value"] == pytest.approx(0.5467530084451834, rel=0.0, abs=1e-12)
    for row in fixed["quantitativeCases"]:
        ba = row["prediction"]["boundaryAudit"]
        assert ba is not None
        assert ba["controlMode"] == "flow"
        assert ba["slmStandard"]["temperatureK"] == 273.15
        assert ba["slmStandard"]["pressureKpa"] == 101.325

    li_proxy = run_li2008_transfer("standard", False, steps=8, boundary="proxy", min_iterations=3)
    json.dumps(li_proxy, allow_nan=False)
    low, high = li_proxy["cases"]
    assert low["flowSLM"] == pytest.approx(0.846, abs=1e-12)
    expected_proxy_area_mm2 = math.pi * (21.875**2 - 20.0**2)
    expected_proxy_u_hot = (
        slm_to_actual_volumetric_flow(0.846, 22500.0, 1368.0) / (expected_proxy_area_mm2 * 1e-6)
    )
    assert low["inletAreaMm2"] == pytest.approx(expected_proxy_area_mm2, abs=1e-6)
    assert low["hotEquivalentVelocityMS"] == pytest.approx(expected_proxy_u_hot, abs=1e-9)
    assert low["boundaryAudit"]["geometry"]["openGridAreaMm2"] == pytest.approx(low["inletAreaMm2"], abs=1e-9)
    assert high["boundaryAudit"] is not None
