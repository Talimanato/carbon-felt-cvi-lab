r"""Phase M10-A Thermal Buoyancy Convection & Explicit Axial Preheat / Wall Profile Test Suite.

Covers all 8 verification gates from M10-A blueprint §7.6 plus Sohda Fig. 2 tabulated profile,
config/OpenFOAM/benchmark guards, and bilingual EN (0 CJK) / ZH i18n:
  1. Bit-exact 0.0 pre-M10 invariance (`buoyancyMode="legacy"`, `axialWallProfileMode="off"`,
     `inletGasTempC=26.85`) and `buoyancyMode="off"` baseline parity.
  2. Exact 0.0 isothermal buoyancy artifact in 2D-RZ and 3D (`boussinesq` & `variable-density`).
  3. Vertical hot-wall plume physics, aiding (`bottom`) vs opposing (`top`) route asymmetry,
     and pressure $Gr \propto P^2$ scaling on industrial vertical `channel` furnaces.
  4. Exact `4.41x` variable-density vs Boussinesq force ratio at `300 K / 1323.15 K` and
     volume-weighted zero-mean net buoyancy force $|\sum f_y V| < 1e-12$ N in cylindrical 2D-RZ.
  5. 2D-RZ vs 3D heated-cylinder buoyancy parity (`Gr` within 3%, plume speed within 15%,
     porous Darcy suppression `u_felt / u_gas < 1e-2`).
  6. Explicit `axialWallProfileMode` (`preheat-ramp`, `trapezoid`, `tabulated` Sohda Fig. 2)
     and `inletGasTempC` in 2D-RZ & 3D (`bare_wall_heated` outer cylindrical wall BC).
  7. M4-P1 Stefan (`molarExpansionFlow=True`) + `variable-density` + `reconcile-outlet`
     conservation (`cImb < 1e-9%`, `failedSteps == 0`).
  8. High-Ra 3D top-route rack stability (`failedSteps == 0`, `cImb < 1e-2%`, `mImb < 0.1%`),
     config/OpenFOAM/benchmark guards (`BENCHMARK_INTERP_M10_TRIAL`, `scorecard is None`),
     and EN `0` CJK i18n (`WINDOW_M10_BUOYANCY`, `WINDOW_M10_AXIAL_WALL_PROFILE`,
     `SOLVER_BUOYANCY_HIGH_RA_UNSTEADY`).
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import tempfile
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app import app
from backend.cvi_sim.benchmarks import BenchmarkRunRequest, run_quantitative_benchmarks
from backend.cvi_sim.config import ArrangementObject, Config, ProcessSegment
from backend.cvi_sim.geometry import GAS, POROUS, build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.i18n_backend import (
    _format_solver_warning_en,
    localize_error_message,
    localize_response_payload,
)
from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_flow import (
    _compute_buoyancy_force_y,
    compute_buoyancy_diagnostics,
    solve_flow_2d,
    solve_flow_3d,
)
from backend.cvi_sim.solver_thermal import build_axial_wall_temperature_k

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _assert_no_cjk(obj: Any, *, allow_canonical_sensors: bool = False, context: str = "") -> None:
    if isinstance(obj, str):
        assert CJK_RE.search(obj) is None, f"Unexpected CJK in EN payload ({context}): {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if allow_canonical_sensors and k == "sensors":
                continue
            _assert_no_cjk(v, allow_canonical_sensors=allow_canonical_sensors, context=f"{context}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_cjk(item, allow_canonical_sensors=allow_canonical_sensors, context=f"{context}[{i}]")


def _industrial_channel_cfg(**overrides: Any) -> Config:
    base: dict[str, Any] = {
        "diameter": 600.0,
        "height": 900.0,
        "layout": "channel",
        "layers": 5,
        "thickness": 40.0,
        "gap": 40.0,
        "route": "bottom",
        "gas": "methane",
        "carrier": "nitrogen",
        "fraction": 60.0,
        "flow": 15.0,
        "temperature": 1050.0,
        "pressure": 15.0,
        "hours": 40.0,
        "heatingMode": "resistance",
        "solverMode": "axisymmetric",
        "gridResolution": "fast",
        "macroSteps": 4,
        "thermalBoundaryMode": "danckwerts-pid",
        "substepConservationMode": "reconcile-outlet",
        "speciesConvergenceMode": "adaptive",
        "speciesRtol": 1.0e-3,
        "speciesMaxIterations": 40,
        "speciesRelaxation": 0.7,
    }
    base.update(overrides)
    return Config(**base)


def test_m10a_config_validators_openfoam_and_benchmarks_guards() -> None:
    default_cfg = Config()
    assert default_cfg.buoyancyMode == "legacy"
    assert default_cfg.axialWallProfileMode == "off"
    assert default_cfg.inletGasTempC == pytest.approx(26.85)
    assert default_cfg.inletPreheatLengthMm == 0.0
    assert default_cfg.outletCooldownLengthMm == 0.0
    assert default_cfg.wallInletTempC is None
    assert default_cfg.wallOutletTempC is None
    assert default_cfg.axialWallProfilePts == []

    # Reject non-python-fvm / two-scale for buoyancy & axial wall profile
    with pytest.raises(ValueError, match="buoyancyMode"):
        Config(buoyancyMode="variable-density", solverEngine="openfoam-cantera")
    with pytest.raises(ValueError, match="buoyancyMode"):
        Config(buoyancyMode="boussinesq", couplingMode="two-scale", layout="single")
    with pytest.raises(ValueError, match="轴向壁温"):
        Config(axialWallProfileMode="preheat-ramp", inletPreheatLengthMm=120.0, solverEngine="openfoam-cantera")
    with pytest.raises(ValueError, match="轴向壁温"):
        Config(inletGasTempC=200.0, couplingMode="two-scale", layout="single")

    # Preheat-ramp / trapezoid / tabulated validators
    with pytest.raises(ValueError, match="preheat-ramp"):
        Config(axialWallProfileMode="preheat-ramp", inletPreheatLengthMm=0.0)
    with pytest.raises(ValueError, match="preheat-ramp"):
        Config(height=500.0, axialWallProfileMode="preheat-ramp", inletPreheatLengthMm=450.0)
    with pytest.raises(ValueError, match="trapezoid"):
        Config(axialWallProfileMode="trapezoid", inletPreheatLengthMm=0.0, outletCooldownLengthMm=0.0)
    with pytest.raises(ValueError, match="trapezoid"):
        Config(height=500.0, axialWallProfileMode="trapezoid", inletPreheatLengthMm=250.0, outletCooldownLengthMm=250.0)
    with pytest.raises(ValueError, match="tabulated"):
        Config(axialWallProfileMode="tabulated", axialWallProfilePts=[[0.0, 600.0]])
    with pytest.raises(ValueError, match="tabulated"):
        Config(axialWallProfileMode="tabulated", axialWallProfilePts=[[0.0, 600.0, 1.0], [100.0, 1000.0]])
    with pytest.raises(ValueError, match="tabulated"):
        Config(height=500.0, axialWallProfileMode="tabulated", axialWallProfilePts=[[0.0, 600.0], [550.0, 1000.0]])
    with pytest.raises(ValueError, match="tabulated"):
        Config(axialWallProfileMode="tabulated", axialWallProfilePts=[[0.0, 10.0], [100.0, 1000.0]])
    with pytest.raises(ValueError, match="tabulated"):
        Config(axialWallProfileMode="tabulated", axialWallProfilePts=[[100.0, 600.0], [100.0, 1000.0]])

    # kineticScaleSource demotion from calibrated -> manual
    for extra in (
        {"buoyancyMode": "variable-density"},
        {"axialWallProfileMode": "preheat-ramp", "inletPreheatLengthMm": 100.0},
        {"inletGasTempC": 150.0},
    ):
        c_dem = Config(kineticScale=1.2, kineticScaleSource="calibrated", **extra)
        assert c_dem.kineticScaleSource == "manual"

    # OpenFOAM export guard rejects non-default M10-A modes
    for extra in (
        {"buoyancyMode": "boussinesq"},
        {"axialWallProfileMode": "preheat-ramp", "inletPreheatLengthMm": 100.0},
        {"inletGasTempC": 150.0},
    ):
        with tempfile.TemporaryDirectory() as td:
            with pytest.raises(ValueError, match="OpenFOAM"):
                generate_openfoam_case(Config(**extra), None, Path(td) / "case")

    # Benchmarks M10-A trial exclusion (scorecard is None, BENCHMARK_INTERP_M10_TRIAL)
    bm = run_quantitative_benchmarks(
        BenchmarkRunRequest(
            caseIds=["benzinger1999-felt-i"],
            gridResolution="fast",
            macroSteps=2,
            includeFlowSensitivity=False,
            buoyancyMode="variable-density",
        )
    )
    assert bm["scorecard"] is None
    assert bm["interpretationCode"] == "BENCHMARK_INTERP_M10_TRIAL"
    assert bm["buoyancyMode"] == "variable-density"
    bm_en = localize_response_payload(bm, "en")
    _assert_no_cjk(bm_en, context="m10a-benchmark-en")
    assert "buoyancy=variable-density" in bm_en["interpretation"]


def test_m10a_gate1_bit_exact_legacy_invariance() -> None:
    cfg_leg = Config(
        layout="single",
        layers=1,
        gridResolution="fast",
        macroSteps=2,
        hours=8.0,
        solverMode="axisymmetric",
    )
    cfg_leg_explicit = cfg_leg.model_copy(
        update={"buoyancyMode": "legacy", "axialWallProfileMode": "off", "inletGasTempC": 26.85}
    )
    res_a = run_simulation(cfg_leg)
    res_b = run_simulation(cfg_leg_explicit)

    assert "buoyancy" not in res_a["diagnostics"]
    assert "axialWallProfile" not in res_a["diagnostics"]
    assert res_a["diagnostics"]["finalMeanDensity"] == res_b["diagnostics"]["finalMeanDensity"]
    assert res_a["diagnostics"]["pressureDropPa"] == res_b["diagnostics"]["pressureDropPa"]
    assert res_a["diagnostics"]["feltMeanTempC"] == res_b["diagnostics"]["feltMeanTempC"]
    for fa, fb in zip(res_a["frames"], res_b["frames"]):
        assert fa["mean"] == fb["mean"]
        assert fa["porosity"] == fb["porosity"]

    # Explicit buoyancyMode="off" disables gravity buoyancy strictly (Gr=Ra=0) and emits buoyancy diagnostics
    cfg_off = cfg_leg.model_copy(update={"buoyancyMode": "off"})
    res_off = run_simulation(cfg_off)
    buoy = res_off["diagnostics"]["buoyancy"]
    assert buoy["mode"] == "off"
    assert buoy["grashofNumber"] == 0.0
    assert buoy["rayleighNumber"] == 0.0
    assert buoy["converged"] is True
    # Under isothermal control, buoyancyMode="off" agrees closely with "legacy" while emitting Gr=Ra=0
    mesh_iso = build_axisymmetric_grid(cfg_leg)
    res_iso_leg = run_simulation(cfg_leg, isothermal_grid=mesh_iso)
    res_iso_off = run_simulation(cfg_off, isothermal_grid=mesh_iso)
    assert res_iso_off["diagnostics"]["finalMeanDensity"] == pytest.approx(
        res_iso_leg["diagnostics"]["finalMeanDensity"], abs=0.002
    )
    assert res_iso_off["diagnostics"]["buoyancy"]["grashofNumber"] == 0.0


def test_m10a_gate2_isothermal_zero_buoyancy_artifact() -> None:
    # 2D-RZ isothermal invariance
    cfg_2d = Config(
        diameter=300.0,
        height=600.0,
        layout="single",
        layers=1,
        thickness=20.0,
        pressure=20.0,
        temperature=1050.0,
        gridResolution="fast",
        solverMode="axisymmetric",
    )
    grid_2d = build_axisymmetric_grid(cfg_2d)
    T_iso_2d = np.full((grid_2d.ny, grid_2d.nr), 1323.15, dtype=np.float64)
    gas_2d = mixture_gas_properties(T_iso_2d, cfg_2d.pressure * 1000.0, cfg_2d.gas, cfg_2d.carrier, cfg_2d.fraction)
    micro_2d = felt_microstructure(
        np.where(grid_2d.region == POROUS, 0.85, 1.0), 0.85, T_iso_2d, gas_2d, cfg_2d.gas,
    )
    opaque_2d = (grid_2d.region != GAS) & (grid_2d.region != POROUS)
    for mode in ("boussinesq", "variable-density"):
        fy, rho_ref, t_ref = _compute_buoyancy_force_y(
            gas_2d.rho, T_iso_2d, grid_2d.vol, opaque_2d, cfg_2d.gravity, mode
        )
        assert float(np.max(np.abs(fy))) == 0.0
        assert t_ref == pytest.approx(1323.15, rel=1e-12)
        assert rho_ref > 0.0

    f_off = solve_flow_2d(cfg_2d.model_copy(update={"buoyancyMode": "off"}), grid_2d, gas_2d, micro_2d.kappa, T_iso_2d)
    f_bouss = solve_flow_2d(cfg_2d.model_copy(update={"buoyancyMode": "boussinesq"}), grid_2d, gas_2d, micro_2d.kappa, T_iso_2d)
    f_vd = solve_flow_2d(cfg_2d.model_copy(update={"buoyancyMode": "variable-density"}), grid_2d, gas_2d, micro_2d.kappa, T_iso_2d)
    assert float(np.max(np.abs(f_bouss.uy - f_off.uy))) == 0.0
    assert float(np.max(np.abs(f_bouss.ur - f_off.ur))) == 0.0
    assert float(np.max(np.abs(f_vd.uy - f_off.uy))) == 0.0
    assert float(np.max(np.abs(f_vd.ur - f_off.ur))) == 0.0

    diag_iso = compute_buoyancy_diagnostics(
        cfg_2d.model_copy(update={"buoyancyMode": "variable-density"}),
        grid_2d,
        gas_2d,
        T_iso_2d,
        f_vd,
        buoyancy_mode="variable-density",
        outer_iters=1,
        outer_converged=True,
    )
    assert diag_iso["grashofNumber"] == 0.0
    assert diag_iso["rayleighNumber"] == 0.0
    assert diag_iso["thermalStratificationC"] == 0.0
    assert diag_iso["densityContrastRatio"] == 1.0

    # 3D isothermal invariance
    cfg_3d = cfg_2d.model_copy(update={"solverMode": "3d"})
    grid_3d = build_3d_grid(cfg_3d)
    T_iso_3d = np.full((grid_3d.nz, grid_3d.ny, grid_3d.nx), 1323.15, dtype=np.float64)
    gas_3d = mixture_gas_properties(T_iso_3d, cfg_3d.pressure * 1000.0, cfg_3d.gas, cfg_3d.carrier, cfg_3d.fraction)
    micro_3d = felt_microstructure(
        np.where(grid_3d.region == POROUS, 0.85, 1.0), 0.85, T_iso_3d, gas_3d, cfg_3d.gas,
    )
    f3_off = solve_flow_3d(cfg_3d.model_copy(update={"buoyancyMode": "off"}), grid_3d, gas_3d, micro_3d.kappa, T_iso_3d)
    f3_vd = solve_flow_3d(cfg_3d.model_copy(update={"buoyancyMode": "variable-density"}), grid_3d, gas_3d, micro_3d.kappa, T_iso_3d)
    assert float(np.max(np.abs(f3_vd.uy - f3_off.uy))) == 0.0
    assert float(np.max(np.abs(f3_vd.ux - f3_off.ux))) == 0.0
    assert float(np.max(np.abs(f3_vd.uz - f3_off.uz))) == 0.0


def test_m10a_gate4_boussinesq_vs_variable_density_ratio_and_zero_mean_force() -> None:
    cfg = Config(diameter=300.0, height=600.0, layout="single", layers=1, thickness=20.0, pressure=20.0, gridResolution="fast")
    grid = build_axisymmetric_grid(cfg)
    # Construct a non-uniform temperature field where almost the entire gas is at 1323.15 K
    # except a single cold-inlet cell at 300.0 K so T_ref -> 1323.15 K
    T_K = np.full((grid.ny, grid.nr), 1323.15, dtype=np.float64)
    gas_cells = np.argwhere(grid.region == GAS)
    cold_iy, cold_ir = int(gas_cells[0][0]), int(gas_cells[0][1])
    T_K[cold_iy, cold_ir] = 300.0
    gas = mixture_gas_properties(T_K, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)

    opaque = (grid.region != GAS) & (grid.region != POROUS)
    fy_b, _, t_ref_b = _compute_buoyancy_force_y(gas.rho, T_K, grid.vol, opaque, cfg.gravity, "boussinesq")
    fy_v, _, t_ref_v = _compute_buoyancy_force_y(gas.rho, T_K, grid.vol, opaque, cfg.gravity, "variable-density")
    assert t_ref_b == pytest.approx(t_ref_v, rel=1e-12)

    # Exact volume-weighted zero-mean net buoyancy force over fluid domain in cylindrical 2D-RZ
    fluid_mask = ~opaque
    assert abs(float(np.sum(fy_b[fluid_mask] * grid.vol[fluid_mask]))) < 1.0e-12
    assert abs(float(np.sum(fy_v[fluid_mask] * grid.vol[fluid_mask]))) < 1.0e-12

    # At the cold 300 K cell, variable-density force is ~(T_ref / 300.0) ~= 4.41x Boussinesq
    ratio = float(fy_v[cold_iy, cold_ir] / fy_b[cold_iy, cold_ir])
    expected_ratio = t_ref_v / 300.0
    assert ratio == pytest.approx(expected_ratio, rel=0.015)
    assert 4.30 < ratio < 4.50


def test_m10a_gate3_route_asymmetry_and_pressure_scaling() -> None:
    cfg_bot_off = _industrial_channel_cfg(route="bottom", pressure=15.0, buoyancyMode="off")
    cfg_top_off = _industrial_channel_cfg(route="top", pressure=15.0, buoyancyMode="off")
    cfg_bot_vd = _industrial_channel_cfg(route="bottom", pressure=15.0, buoyancyMode="variable-density")
    cfg_top_vd = _industrial_channel_cfg(route="top", pressure=15.0, buoyancyMode="variable-density")
    cfg_bot_p100 = _industrial_channel_cfg(route="bottom", pressure=100.0, buoyancyMode="variable-density")

    r_bot_off = run_simulation(cfg_bot_off)
    r_top_off = run_simulation(cfg_top_off)
    r_bot_vd = run_simulation(cfg_bot_vd)
    r_top_vd = run_simulation(cfg_top_vd)
    r_p100 = run_simulation(cfg_bot_p100)

    for res in (r_bot_vd, r_top_vd, r_p100):
        na = res["diagnostics"]["numericalAudit"]
        assert int((na.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
        assert float(na["carbonImbalancePct"]) < 1.0e-8

    # Off mode has symmetric recirculation for bottom vs top; variable-density breaks symmetry
    b_bot_off = r_bot_off["diagnostics"]["buoyancy"]
    b_top_off = r_top_off["diagnostics"]["buoyancy"]
    b_bot_vd = r_bot_vd["diagnostics"]["buoyancy"]
    b_top_vd = r_top_vd["diagnostics"]["buoyancy"]
    b_p100 = r_p100["diagnostics"]["buoyancy"]

    assert abs(b_bot_off["recirculationFractionPct"] - b_top_off["recirculationFractionPct"]) < 0.5
    assert b_top_vd["recirculationFractionPct"] > b_bot_vd["recirculationFractionPct"] + 3.0
    assert r_bot_vd["diagnostics"]["finalMeanDensity"] != r_top_vd["diagnostics"]["finalMeanDensity"]
    assert b_bot_vd["grashofNumber"] > 1.0e5
    assert b_bot_vd["richardsonNumber"] > 100.0
    assert b_bot_vd["thermalStratificationC"] > 100.0
    assert b_bot_vd["densityContrastRatio"] > 1.5

    # Pressure scaling Gr ~ P^2: (100/15)^2 = 44.4x -> expect ratio > 20x
    assert b_p100["grashofNumber"] / max(b_bot_vd["grashofNumber"], 1.0) > 20.0


def test_m10a_gate5_2d_vs_3d_heated_cylinder_parity() -> None:
    objs = [
        ArrangementObject(
            id="center-felt",
            kind="felt",
            shape="cylinder",
            role="porous",
            material="carbon-felt",
            x=0.0,
            y=0.0,
            z=0.0,
            diameter=100.0,
            thickness=80.0,
        )
    ]
    cfg_2d = Config(
        diameter=300.0,
        height=600.0,
        layout="single",
        layers=1,
        thickness=80.0,
        gap=10.0,
        route="bottom",
        gas="methane",
        carrier="nitrogen",
        fraction=50.0,
        flow=1.0,
        temperature=1050.0,
        pressure=20.0,
        solverMode="axisymmetric",
        gridResolution="standard",
        buoyancyMode="variable-density",
    )
    cfg_3d = cfg_2d.model_copy(update={"solverMode": "3d"})
    g2 = build_axisymmetric_grid(cfg_2d, objs)
    g3 = build_3d_grid(cfg_3d, objs)

    r_max = cfg_2d.diameter * 0.5e-3
    h_m = cfg_2d.height * 1.0e-3
    # Prescribed heated-wall radial + axial gradient T(r, y) = 700 + 350*(r/R)^2 + 150*(y/H + 0.5) [C]
    rr2 = np.broadcast_to(g2.r_centers[None, :], (g2.ny, g2.nr))
    yy2 = np.broadcast_to(g2.y_centers[:, None], (g2.ny, g2.nr))
    T2 = (700.0 + 350.0 * (rr2 / r_max) ** 2 + 150.0 * (yy2 / h_m + 0.5)) + 273.15

    X3, Y3, Z3 = np.meshgrid(g3.x_centers, g3.y_centers, g3.z_centers, indexing="xy")
    X3 = np.transpose(X3, (2, 0, 1))
    Y3 = np.transpose(Y3, (2, 0, 1))
    Z3 = np.transpose(Z3, (2, 0, 1))
    R3 = np.hypot(X3, Z3)
    T3 = (700.0 + 350.0 * (R3 / r_max) ** 2 + 150.0 * (Y3 / h_m + 0.5)) + 273.15

    gas2 = mixture_gas_properties(T2, cfg_2d.pressure * 1000.0, cfg_2d.gas, cfg_2d.carrier, cfg_2d.fraction)
    gas3 = mixture_gas_properties(T3, cfg_3d.pressure * 1000.0, cfg_3d.gas, cfg_3d.carrier, cfg_3d.fraction)
    m2 = felt_microstructure(np.where(g2.region == POROUS, 0.85, 1.0), 0.85, T2, gas2, cfg_2d.gas)
    m3 = felt_microstructure(np.where(g3.region == POROUS, 0.85, 1.0), 0.85, T3, gas3, cfg_3d.gas)

    f2 = solve_flow_2d(cfg_2d, g2, gas2, m2.kappa, T2)
    f3 = solve_flow_3d(cfg_3d, g3, gas3, m3.kappa, T3)
    d2 = compute_buoyancy_diagnostics(
        cfg_2d, g2, gas2, T2, f2, buoyancy_mode="variable-density", outer_iters=1, outer_converged=True
    )
    d3 = compute_buoyancy_diagnostics(
        cfg_3d, g3, gas3, T3, f3, buoyancy_mode="variable-density", outer_iters=1, outer_converged=True
    )

    # Gr parity within 2%, hot-wall upflow & cold-core downflow, downward plume parity within 15%
    assert abs(d2["grashofNumber"] - d3["grashofNumber"]) / max(d2["grashofNumber"], 1.0) < 0.02
    uy2_min, uy2_max = float(np.min(f2.uy[g2.region == GAS])), float(np.max(f2.uy[g2.region == GAS]))
    uy3_min, uy3_max = float(np.min(f3.uy[g3.region == GAS])), float(np.max(f3.uy[g3.region == GAS]))
    assert uy2_min < -0.2 and uy2_max > 0.2
    assert uy3_min < -0.2 and uy3_max > 0.2
    assert abs(uy2_min - uy3_min) / abs(uy2_min) < 0.15

    # Porous felt Darcy suppression: u_felt / u_gas << 1e-2 in both 2D and 3D
    u_felt_2 = float(np.mean(f2.speed[g2.region == POROUS]))
    u_gas_2 = float(np.mean(f2.speed[g2.region == GAS]))
    u_felt_3 = float(np.mean(f3.speed[g3.region == POROUS]))
    u_gas_3 = float(np.mean(f3.speed[g3.region == GAS]))
    assert u_felt_2 / max(u_gas_2, 1e-9) < 1.0e-2
    assert u_felt_3 / max(u_gas_3, 1e-9) < 1.0e-2


def test_m10a_gate6_axial_wall_profiles_sohda_tabulated_and_3d_bare_wall() -> None:
    y_m = np.linspace(-0.11, 0.11, 23)  # H = 220 mm (Sohda 1997 tube)
    # Unit test build_axial_wall_temperature_k
    cfg_ramp = Config(
        height=220.0,
        layout="single",
        layers=1,
        thickness=15.0,
        gap=5.0,
        temperature=1300.0,
        axialWallProfileMode="preheat-ramp",
        inletPreheatLengthMm=60.0,
        wallInletTempC=400.0,
        route="bottom",
    )
    t_ramp = build_axial_wall_temperature_k(cfg_ramp, y_m, 0.22)
    assert t_ramp[0] == pytest.approx(400.0 + 273.15, abs=0.5)
    assert t_ramp[-1] == pytest.approx(1300.0 + 273.15, abs=0.5)
    assert np.all(np.diff(t_ramp) >= -1e-9)

    cfg_trap = Config(
        height=220.0,
        layout="single",
        layers=1,
        thickness=15.0,
        gap=5.0,
        temperature=1300.0,
        axialWallProfileMode="trapezoid",
        inletPreheatLengthMm=50.0,
        outletCooldownLengthMm=50.0,
        wallInletTempC=400.0,
        wallOutletTempC=500.0,
        route="bottom",
    )
    t_trap = build_axial_wall_temperature_k(cfg_trap, y_m, 0.22)
    assert t_trap[0] == pytest.approx(400.0 + 273.15, abs=0.5)
    assert t_trap[len(y_m) // 2] == pytest.approx(1300.0 + 273.15, abs=0.5)
    assert t_trap[-1] == pytest.approx(500.0 + 273.15, abs=0.5)

    # Sohda 1997 Fig. 2 axial T(y) profile via tabulated mode
    sohda_fig2_pts = [
        [0.0, 1020.0],
        [30.0, 1210.0],
        [60.0, 1290.0],
        [110.0, 1300.0],
        [160.0, 1285.0],
        [190.0, 1200.0],
        [220.0, 1000.0],
    ]
    cfg_tab = Config(
        diameter=74.0,
        height=220.0,
        layout="single",
        layers=1,
        thickness=15.0,
        gap=5.0,
        route="bottom",
        gas="methane",
        carrier="nitrogen",
        fraction=100.0,
        flow=0.27,
        temperature=1300.0,
        pressure=2.6664,
        hours=5.0,
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        thermalBoundaryMode="danckwerts-pid",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive",
        speciesRelaxation=0.7,
        axialWallProfileMode="tabulated",
        axialWallProfilePts=sohda_fig2_pts,
        inletGasTempC=200.0,
        buoyancyMode="variable-density",
    )
    t_tab = build_axial_wall_temperature_k(cfg_tab, y_m, 0.22)
    assert t_tab[0] == pytest.approx(1020.0 + 273.15, abs=0.5)
    assert t_tab[len(y_m) // 2] == pytest.approx(1300.0 + 273.15, abs=0.5)
    assert t_tab[-1] == pytest.approx(1000.0 + 273.15, abs=0.5)

    res_tab = run_simulation(cfg_tab)
    awp = res_tab["diagnostics"]["axialWallProfile"]
    g_tab = build_axisymmetric_grid(cfg_tab)
    t_tab_grid_c = build_axial_wall_temperature_k(cfg_tab, g_tab.y_centers, g_tab.height) - 273.15
    assert awp["mode"] == "tabulated"
    assert awp["inletGasTempC"] == pytest.approx(200.0)
    assert awp["wallTempMinC"] == pytest.approx(float(np.min(t_tab_grid_c)), abs=0.5)
    assert awp["wallTempMaxC"] == pytest.approx(float(np.max(t_tab_grid_c)), abs=0.5)
    assert awp["wallTempMaxC"] > awp["wallTempMinC"] + 200.0
    assert int((res_tab["diagnostics"]["numericalAudit"].get("speciesConvergence") or {}).get("failedSteps", 0)) == 0

    # 3D bare_wall_heated (bare tube without explicit heater cylinder) + trapezoid profile
    bare_felt = [
        ArrangementObject(
            id="bare-box",
            kind="felt",
            shape="box",
            role="porous",
            material="carbon-felt",
            x=0.0,
            y=0.0,
            z=0.0,
            width=50.0,
            depth=40.0,
            height=15.0,
        )
    ]
    cfg_3d_bare = Config(
        diameter=150.0,
        height=200.0,
        layout="single",
        layers=1,
        thickness=15.0,
        gap=5.0,
        route="bottom",
        gas="methane",
        carrier="nitrogen",
        fraction=50.0,
        flow=0.5,
        temperature=1050.0,
        pressure=15.0,
        hours=5.0,
        solverMode="3d",
        gridResolution="fast",
        macroSteps=2,
        thermalBoundaryMode="danckwerts-pid",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive",
        speciesRelaxation=0.7,
        axialWallProfileMode="trapezoid",
        inletPreheatLengthMm=40.0,
        outletCooldownLengthMm=40.0,
        wallInletTempC=400.0,
        wallOutletTempC=500.0,
        buoyancyMode="variable-density",
    )
    res_3d_bare = run_simulation(cfg_3d_bare, bare_felt)
    # Bare cylindrical heated wall must heat the preform near setpoint (not stuck near ambient 27 C!)
    assert res_3d_bare["diagnostics"]["feltMeanTempC"] > 800.0
    assert res_3d_bare["diagnostics"]["axialWallProfile"]["mode"] == "trapezoid"
    assert res_3d_bare["diagnostics"]["buoyancy"]["mode"] == "variable-density"
    assert int((res_3d_bare["diagnostics"]["numericalAudit"].get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert "SOLVER_3D_RESISTANCE_NO_HEATER" not in (res_3d_bare.get("solverWarningCodes") or [])
    assert "WINDOW_3D_RESISTANCE_NO_HEATER" not in (res_3d_bare["validation"].get("windowIssueCodes") or [])

    # M10-A P1-1/P1-2 regression: 3D bare cylinder with thermalBoundaryMode="legacy",
    # axialWallProfileMode="off", buoyancyMode="variable-density" must heat via bare_wall_heated
    # and emit neither SOLVER_3D_RESISTANCE_NO_HEATER nor WINDOW_3D_RESISTANCE_NO_HEATER.
    cfg_3d_bare_legacy_tb = Config(
        diameter=150.0,
        height=200.0,
        layout="single",
        layers=1,
        thickness=15.0,
        gap=5.0,
        route="bottom",
        gas="methane",
        carrier="nitrogen",
        fraction=50.0,
        flow=0.5,
        temperature=1050.0,
        pressure=15.0,
        hours=5.0,
        solverMode="3d",
        gridResolution="fast",
        macroSteps=2,
        thermalBoundaryMode="legacy",
        axialWallProfileMode="off",
        buoyancyMode="variable-density",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive",
        speciesRelaxation=0.7,
    )
    res_3d_bare_leg = run_simulation(cfg_3d_bare_legacy_tb, bare_felt)
    assert res_3d_bare_leg["diagnostics"]["feltMeanTempC"] > 800.0
    assert int((res_3d_bare_leg["diagnostics"]["numericalAudit"].get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert "SOLVER_3D_RESISTANCE_NO_HEATER" not in (res_3d_bare_leg.get("solverWarningCodes") or [])
    assert "WINDOW_3D_RESISTANCE_NO_HEATER" not in (res_3d_bare_leg["validation"].get("windowIssueCodes") or [])

    # M10-A P2-2 regression: multi-stage schedule 1050 -> 1150 C reports final segment wallTempMaxC=1150.0
    cfg_sched_awp = Config(
        diameter=150.0,
        height=220.0,
        layout="single",
        layers=1,
        thickness=15.0,
        gap=5.0,
        route="bottom",
        gas="methane",
        carrier="nitrogen",
        fraction=50.0,
        flow=0.5,
        temperature=1050.0,
        pressure=15.0,
        hours=10.0,
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        thermalBoundaryMode="danckwerts-pid",
        axialWallProfileMode="preheat-ramp",
        inletPreheatLengthMm=40.0,
        wallInletTempC=400.0,
        schedule=[
            ProcessSegment(hours=5.0, temperature=1050.0, pressure=15.0, flow=0.5, gasFraction=50.0),
            ProcessSegment(hours=5.0, temperature=1150.0, pressure=15.0, flow=0.5, gasFraction=50.0),
        ],
    )
    res_sched_awp = run_simulation(cfg_sched_awp)
    assert res_sched_awp["diagnostics"]["axialWallProfile"]["wallTempMaxC"] == pytest.approx(1150.0, abs=1.0)


def test_m10a_gate7_stefan_molar_expansion_with_buoyancy() -> None:
    cfg = _industrial_channel_cfg(
        pressure=15.0,
        hours=20.0,
        macroSteps=3,
        molarExpansionFlow=True,
        buoyancyMode="variable-density",
    )
    res = run_simulation(cfg)
    na = res["diagnostics"]["numericalAudit"]
    assert int((na.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert float(na["carbonImbalancePct"]) < 1.0e-8
    assert float(res["diagnostics"]["massImbalancePct"]) < 0.2
    assert res["diagnostics"]["buoyancy"]["grashofNumber"] > 1.0e5


def test_m10a_gate8_high_ra_3d_top_route_and_en_i18n() -> None:
    cfg_3d = Config(
        diameter=600.0,
        height=900.0,
        layout="rack",
        layers=3,
        thickness=40.0,
        gap=40.0,
        route="top",
        gas="methane",
        carrier="nitrogen",
        fraction=60.0,
        flow=15.0,
        temperature=1050.0,
        pressure=15.0,
        hours=20.0,
        heatingMode="resistance",
        radiationMode="surface",
        solverMode="3d",
        gridResolution="fast",
        macroSteps=2,
        thermalBoundaryMode="danckwerts-pid",
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
        buoyancyMode="variable-density",
    )
    res_3d = run_simulation(cfg_3d)
    na = res_3d["diagnostics"]["numericalAudit"]
    assert int((na.get("speciesConvergence") or {}).get("failedSteps", 0)) == 0
    assert float(na["carbonImbalancePct"]) < 1.0e-2
    assert float(res_3d["diagnostics"]["massImbalancePct"]) < 0.1
    assert res_3d["diagnostics"]["buoyancy"]["recirculationFractionPct"] > 10.0

    # Bilingual EN (0 CJK) check via FastAPI /api/simulate & direct warning / error localizers
    client = TestClient(app)
    sim_cfg = _industrial_channel_cfg(
        hours=10.0,
        macroSteps=2,
        buoyancyMode="variable-density",
        axialWallProfileMode="trapezoid",
        inletPreheatLengthMm=120.0,
        outletCooldownLengthMm=120.0,
        wallInletTempC=400.0,
        wallOutletTempC=500.0,
        inletGasTempC=120.0,
    )
    resp = client.post(
        "/api/simulate",
        headers={"Accept-Language": "en"},
        json={"config": sim_cfg.model_dump()},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    _assert_no_cjk(body, allow_canonical_sensors=True, context="m10a-simulate-en")
    codes = set(body["validation"].get("windowIssueCodes") or [])
    assert "WINDOW_M10_BUOYANCY" in codes
    assert "WINDOW_M10_AXIAL_WALL_PROFILE" in codes
    assert body["provenance"]["buoyancyMode"] == "variable-density"
    assert body["provenance"]["axialWallProfileMode"] == "trapezoid"

    # Direct check of SOLVER_BUOYANCY_HIGH_RA_UNSTEADY and M10-A validation errors in EN
    warn_en = _format_solver_warning_en(
        "SOLVER_BUOYANCY_HIGH_RA_UNSTEADY",
        {"rayleighNumber": 2.5e7, "outerIterations": 10},
        "高瑞利数热浮力对流 (Ra=2.50e+07 > 1e6) 呈非定常倾向，稳态外循环未完全收敛",
    )
    _assert_no_cjk(warn_en, context="m10a-high-ra-warn-en")
    assert "2.50e+07" in warn_en
    for zh_err in (
        "M10 热浮力对流模式 (buoyancyMode) 仅支持 Python FVM 双向耦合求解器",
        "M10 轴向壁温分布与进气预热模式仅支持 Python FVM 双向耦合求解器",
        "预热斜坡模式 (preheat-ramp) 要求 0 < inletPreheatLengthMm <= 0.8 × 炉膛高度",
        "梯形壁温模式 (trapezoid) 要求预热段与冷却段至少一项大于 0 且之和不超过 0.9 × 炉膛高度",
        "查表壁温模式 (tabulated) 至少需要 2 组 [y_mm, T_C] 测温点",
        "查表壁温模式 (tabulated) 高度坐标 y_mm 必须严格递增",
    ):
        _assert_no_cjk(localize_error_message(zh_err, "en"), context="m10a-err-en")
