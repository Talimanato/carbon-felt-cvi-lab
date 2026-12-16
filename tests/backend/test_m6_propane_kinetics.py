"""Phase M6-A atom-balanced propane CVI kinetics (`m6-propane-pathway`) verification suite.

Covers:
  1. Analytical stoichiometry (`max |E @ nu| < 1e-15`), CRECK C1–C3 HT static table sanity,
     cold cutoff (T <= 550 K -> 0), Norinaga low-P floor (0.45 kPa), provenance, zero Cantera runtime import.
  2. 2D-RZ & 3D discrete C and H conservation (< 1e-6% 2D, < 1e-3% 3D), explicit C2H2 (`c5 > 0`),
     zero failed steps (`failedSteps == 0`).
  3. 3D unheated zero-reaction check (custom 3D arrangement without heater -> rho == rho0, failedSteps == 0).
  4. M4-P1 Stefan / molar expansion flow check (`0.90 <= feltCSumOverCIdeal <= 1.10`, H/C imbalance < 1e-6%).
  5. Vignoles (F2 > F1, positive border-center gradients) & Park blind validation routing +
     `PRESET_PROPANE_ONLY` auto-skip on Jeong (both `en` with 0 CJK and `zh-CN`).
  6. Bit-exact `0.0` legacy propane invariance (`kineticsModel="legacy"`, `gas="propane"`).
  7. Gas-scoping 422 validators, OpenFOAM export rejection, `kineticScaleSource` downgrade,
     and 0 CJK in `Accept-Language: en` error responses.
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
from backend.cvi_sim.benchmarks import BenchmarkRunRequest
from backend.cvi_sim.blind_validation import FROZEN_BLIND_MODEL_PRESETS, run_blind_validation
from backend.cvi_sim.config import ArrangementObject, Config
from backend.cvi_sim.geometry import build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.m6_propane_kinetics import (
    M6_PROPANE_COLD_CUTOFF_K,
    M6_PROPANE_ELEMENT_MATRIX,
    M6_PROPANE_K1,
    M6_PROPANE_K2A,
    M6_PROPANE_K2B_PURE,
    M6_PROPANE_KINETICS_PROVENANCE,
    M6_PROPANE_P_KPA,
    M6_PROPANE_STOICH_MATRIX,
    M6_PROPANE_T_K,
    is_m6_propane_kinetics,
    m6_propane_homogeneous_rates,
    m6_propane_k2b_rate,
    m6_propane_lh_site_fraction,
    m6_propane_norinaga_k3_rate,
)
from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
from backend.cvi_sim.openfoam_engine import generate_openfoam_case
from backend.cvi_sim.runtime import make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_flow import solve_flow_2d, solve_flow_3d
from backend.cvi_sim.solver_species import solve_species_2d, solve_species_3d
from backend.cvi_sim.species_convergence import active_species_keys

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


def _discrete_h_imbalance_2d(cfg: Config, grid, flow_res, spec_res) -> float:
    """Compute exact discrete FVM hydrogen atom imbalance (%) for 2D-RZ propane solve."""
    q_n = flow_res.uy_face * grid.area_y[1:-1, :]
    q_out = np.zeros((grid.ny, grid.nr), dtype=np.float64)
    if cfg.route == "bottom":
        q_out[-1, :] = np.maximum(q_n[-1, :], 0.0)
    else:
        q_out[0, :] = np.maximum(-q_n[0, :], 0.0)
    x_prec = cfg.fraction / 100.0
    x_h2 = (1.0 - x_prec) if cfg.carrier == "hydrogen" else 0.0
    inlet_c3h8 = spec_res.inlet_c_flux / 3.0
    inlet_h2 = inlet_c3h8 * (x_h2 / max(x_prec, 1.0e-12)) if x_h2 > 0.0 else 0.0
    inlet_h = 8.0 * inlet_c3h8 + 2.0 * inlet_h2
    c5 = spec_res.c5 if spec_res.c5 is not None else np.zeros_like(spec_res.c1)
    outlet_h = float(
        np.sum((q_out * (8.0 * spec_res.c1 + 4.0 * spec_res.c2 + 2.0 * c5 + 6.0 * spec_res.c3 + 2.0 * spec_res.c4))[grid.outlet_mask])
    )
    return 100.0 * abs(inlet_h - outlet_h) / max(inlet_h, 1.0e-30)


def _discrete_h_imbalance_3d(cfg: Config, grid, flow_res, spec_res) -> float:
    """Compute exact discrete FVM hydrogen atom imbalance (%) for 3D propane solve."""
    face_xz = grid.dx * grid.dz
    q_y = flow_res.uy_face * face_xz
    q_out = np.zeros((grid.nz, grid.ny, grid.nx), dtype=np.float64)
    if cfg.route == "bottom":
        q_out[:, -1, :] = np.maximum(q_y[:, -1, :], 0.0)
    else:
        q_out[:, 0, :] = np.maximum(-q_y[:, 0, :], 0.0)
    x_prec = cfg.fraction / 100.0
    x_h2 = (1.0 - x_prec) if cfg.carrier == "hydrogen" else 0.0
    inlet_c3h8 = spec_res.inlet_c_flux / 3.0
    inlet_h2 = inlet_c3h8 * (x_h2 / max(x_prec, 1.0e-12)) if x_h2 > 0.0 else 0.0
    inlet_h = 8.0 * inlet_c3h8 + 2.0 * inlet_h2
    c5 = spec_res.c5 if spec_res.c5 is not None else np.zeros_like(spec_res.c1)
    outlet_h = float(
        np.sum((q_out * (8.0 * spec_res.c1 + 4.0 * spec_res.c2 + 2.0 * c5 + 6.0 * spec_res.c3 + 2.0 * spec_res.c4))[grid.outlet_mask])
    )
    return 100.0 * abs(inlet_h - outlet_h) / max(inlet_h, 1.0e-30)


# ---------------------------------------------------------------------------
# 1. Analytical stoichiometry, CRECK tables, cold cutoff, zero Cantera import
# ---------------------------------------------------------------------------

def test_m6_propane_exact_stoichiometry_and_tables():
    residual = np.max(np.abs(M6_PROPANE_ELEMENT_MATRIX @ M6_PROPANE_STOICH_MATRIX))
    assert residual < 1.0e-15, f"Atom balance violated: max |E @ nu| = {residual}"
    assert M6_PROPANE_T_K.shape == (10,)
    assert M6_PROPANE_P_KPA.shape == (5,)
    assert M6_PROPANE_K1.shape == (10, 5)
    assert M6_PROPANE_K2A.shape == (10, 5)
    assert M6_PROPANE_K2B_PURE.shape == (10, 5)
    assert np.all(np.isfinite(M6_PROPANE_K1)) and np.all(M6_PROPANE_K1 > 0.0)
    assert np.all(np.isfinite(M6_PROPANE_K2A)) and np.all(M6_PROPANE_K2A > 0.0)
    assert np.all(np.isfinite(M6_PROPANE_K2B_PURE)) and np.all(M6_PROPANE_K2B_PURE > 0.0)
    # Monotonic increase with temperature along every pressure column
    assert np.all(np.diff(M6_PROPANE_K1, axis=0) > 0.0)
    assert np.all(np.diff(M6_PROPANE_K2A, axis=0) > 0.0)

    # Cold cutoff (T <= 550 K -> exactly 0.0)
    t_test = np.array([300.0, M6_PROPANE_COLD_CUTOFF_K, 1173.15, 1323.15])
    k1, k2a, k2b_pure = m6_propane_homogeneous_rates(t_test, 2.0)
    assert k1[0] == 0.0 and k1[1] == 0.0
    assert k2a[0] == 0.0 and k2a[1] == 0.0
    assert k2b_pure[0] == 0.0 and k2b_pure[1] == 0.0
    assert k1[3] > k1[2] > 0.0
    assert k2a[3] > k2a[2] > 0.0

    # Dilution sensitivity on k2b (x_HC^0.38): lower x_HC -> lower k2b
    c_pure = np.array([0.0, 0.0, 0.2, 0.2])
    c_dil = np.array([0.0, 0.0, 0.02, 0.02])
    z = np.zeros_like(t_test)
    k2b_hi = m6_propane_k2b_rate(k2b_pure, t_test, 2.0, c_pure, z, z, z)
    k2b_lo = m6_propane_k2b_rate(k2b_pure, t_test, 2.0, c_dil, z, z, z)
    assert k2b_hi[0] == 0.0 and k2b_hi[1] == 0.0
    assert k2b_hi[2] > k2b_lo[2] > 0.0

    # Norinaga k3 low-P floor (0.015 = 0.45 kPa): rates at 0.3 kPa and 0.45 kPa match the floor
    c5 = np.array([0.0, 0.0, 0.01, 0.01])
    k3_03 = m6_propane_norinaga_k3_rate(t_test, 0.30, c5)
    k3_045 = m6_propane_norinaga_k3_rate(t_test, 0.45, c5)
    k3_20 = m6_propane_norinaga_k3_rate(t_test, 2.0, c5)
    assert k3_03[0] == 0.0 and k3_03[1] == 0.0
    assert np.allclose(k3_03[2:], k3_045[2:], rtol=1.0e-12)
    assert np.all(k3_20[2:] > k3_045[2:])

    # LH site fraction bounds & H2 inhibition monotonicity
    th_low = m6_propane_lh_site_fraction(np.array([0.01]), np.array([0.0]), np.array([0.01]))
    th_hi = m6_propane_lh_site_fraction(np.array([0.01]), np.array([1.0]), np.array([0.01]))
    assert 0.0 < th_hi[0] < th_low[0] <= 1.0

    # Provenance metadata & active species keys
    prov = M6_PROPANE_KINETICS_PROVENANCE
    assert prov["modelId"] == "m6-propane-pathway"
    assert prov["stoichiometry"]["maxAbsElementalDefect"] == 0.0
    assert prov["gasPhase"]["runtimeCanteraRequired"] is False
    assert any("10.1016/j.cartre.2023.100263" in ref for ref in prov["gasPhase"]["references"])
    assert is_m6_propane_kinetics("m6-propane-pathway") is True
    assert is_m6_propane_kinetics("legacy") is False
    assert active_species_keys("propane", False, "m6-propane-pathway") == (
        "precursor", "ethylene", "pah", "hydrogen", "acetylene"
    )
    assert active_species_keys("propane", False, "legacy") == (
        "precursor", "ethylene", "pah", "hydrogen"
    )


def test_m6_propane_zero_cantera_runtime_import():
    code = (
        "import sys; "
        "sys.modules['cantera'] = None; "
        "import backend.cvi_sim.m6_propane_kinetics as m6p; "
        "import backend.cvi_sim.solver_species; "
        "import backend.cvi_sim.solver_coupled; "
        "k1, k2a, k2b = m6p.m6_propane_homogeneous_rates(1273.15, 2.0); "
        "assert float(k1) > 0.0 and float(k2a) > 0.0 and float(k2b) > 0.0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"M6 propane failed without Cantera: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. 2D-RZ & 3D discrete C/H conservation, explicit C2H2, failedSteps == 0
# ---------------------------------------------------------------------------

def test_m6_propane_2d_and_3d_atom_conservation_and_c2h2():
    # 2D-RZ isothermal propane reactor
    cfg_2d = Config(
        diameter=34.0,
        height=50.0,
        layout="single",
        layers=1,
        thickness=10.0,
        gap=5.0,
        initialDensity=0.3168,
        fiberDensity=1.76,
        fiberRadiusUm=3.5,
        route="bottom",
        gas="propane",
        carrier="nitrogen",
        fraction=100.0,
        flow=0.25,
        temperature=1000.0,
        pressure=2.0,
        hours=2.0,
        heatingMode="resistance",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m6-propane-pathway",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
    )
    felt = ArrangementObject(
        id="p-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=10.0, thickness=10.0,
    )
    grid_2d = build_axisymmetric_grid(cfg_2d, [felt], bare_dimensions=(17, 30))
    T_2d = np.full((grid_2d.ny, grid_2d.nr), cfg_2d.temperature + 273.15, dtype=np.float64)
    eps_2d = np.where(grid_2d.region == 1, 1.0 - cfg_2d.initialDensity / cfg_2d.fiberDensity, 1.0)
    gas_2d = mixture_gas_properties(T_2d, cfg_2d.pressure * 1000.0, cfg_2d.gas, cfg_2d.carrier, cfg_2d.fraction)
    micro_2d = felt_microstructure(
        eps_2d, 1.0 - cfg_2d.initialDensity / cfg_2d.fiberDensity, T_2d, gas_2d,
        cfg_2d.gas, cfg_2d.fiberRadiusUm * 1.0e-6, cfg_2d.poreDiameterLogStd,
        model=cfg_2d.microstructureModel, fiber_orientation=cfg_2d.fiberOrientation,
    )
    flow_2d = solve_flow_2d(cfg_2d, grid_2d, gas_2d, micro_2d.kappa, T_2d, max_iters=6)
    sp_2d = solve_species_2d(
        cfg_2d, grid_2d, gas_2d, micro_2d, T_2d,
        flow_2d.ur_face, flow_2d.uy_face, np.zeros_like(T_2d),
    )
    assert sp_2d.convergence["converged"] is True
    assert float(np.max(sp_2d.c5)) > 0.0, "Explicit C2H2 intermediate must be non-zero in M6-A propane"
    assert sp_2d.instantaneous_carbon_imbalance_pct is not None
    assert sp_2d.instantaneous_carbon_imbalance_pct < 1.0e-6
    h_imb_2d = _discrete_h_imbalance_2d(cfg_2d, grid_2d, flow_2d, sp_2d)
    assert h_imb_2d < 1.0e-6, f"2D-RZ H imbalance too high: {h_imb_2d:.3e}%"

    # Full coupled 2D-RZ run checks provenance + windowIssues + zero failedSteps
    res_2d = run_simulation(cfg_2d, [felt], isothermal_grid=grid_2d)
    na_2d = res_2d["diagnostics"]["numericalAudit"]
    assert na_2d["speciesConvergence"]["failedSteps"] == 0
    assert na_2d["maxInstantaneousCarbonImbalancePct"] < 1.0e-6
    assert "WINDOW_M6_PROPANE_PATHWAY" in res_2d["validation"]["windowIssueCodes"]
    assert res_2d["diagnostics"]["provenance"]["kinetics"]["modelId"] == "m6-propane-pathway"

    # 3D propane species solve (C & H conservation < 1e-3%, c5 > 0, converged)
    cfg_3d = cfg_2d.model_copy(update={"solverMode": "3d", "diameter": 60.0, "height": 80.0})
    felt_3d = ArrangementObject(
        id="p-felt-3d", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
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
    assert float(np.max(sp_3d.c5)) > 0.0
    assert sp_3d.instantaneous_carbon_imbalance_pct is not None
    assert sp_3d.instantaneous_carbon_imbalance_pct < 1.0e-3
    h_imb_3d = _discrete_h_imbalance_3d(cfg_3d, grid_3d, flow_3d, sp_3d)
    assert h_imb_3d < 1.0e-3, f"3D H imbalance too high: {h_imb_3d:.3e}%"


# ---------------------------------------------------------------------------
# 3. 3D unheated zero-reaction check
# ---------------------------------------------------------------------------

def test_m6_propane_3d_unheated_zero_reaction():
    cfg = Config(
        diameter=120.0,
        height=160.0,
        layout="single",
        layers=1,
        thickness=15.0,
        gap=5.0,
        initialDensity=0.20,
        fiberDensity=1.80,
        route="bottom",
        gas="propane",
        carrier="nitrogen",
        fraction=50.0,
        flow=1.0,
        temperature=1000.0,
        pressure=5.0,
        hours=4.0,
        heatingMode="resistance",
        solverMode="3d",
        gridResolution="fast",
        macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m6-propane-pathway",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
    )
    # Custom arrangement WITHOUT any role="heater" object -> preform stays cold (below 550 K cutoff)
    felt_only = [
        ArrangementObject(
            id="unheated-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
            x=0.0, y=0.0, z=0.0, diameter=40.0, thickness=15.0,
        )
    ]
    res = run_simulation(cfg, felt_only)
    assert abs(float(res["frames"][-1]["mean"]) - cfg.initialDensity) < 1.0e-9
    assert res["diagnostics"]["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
    assert "WINDOW_3D_RESISTANCE_NO_HEATER" in res["validation"]["windowIssueCodes"]


# ---------------------------------------------------------------------------
# 4. M4-P1 Stefan / molar expansion flow check
# ---------------------------------------------------------------------------

def test_m6_propane_m4_stefan_molar_expansion_check():
    cfg = Config(
        diameter=34.0,
        height=50.0,
        layout="single",
        layers=1,
        thickness=10.0,
        gap=5.0,
        initialDensity=0.3168,
        fiberDensity=1.76,
        fiberRadiusUm=3.5,
        route="bottom",
        gas="propane",
        carrier="nitrogen",
        fraction=100.0,
        flow=0.25,
        temperature=1000.0,
        pressure=2.0,
        hours=2.0,
        heatingMode="resistance",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m6-propane-pathway",
        molarExpansionFlow=True,
        substepConservationMode="reconcile-outlet",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
    )
    felt = ArrangementObject(
        id="stefan-felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, diameter=10.0, thickness=10.0,
    )
    mesh = build_axisymmetric_grid(cfg, [felt], bare_dimensions=(17, 30))
    res = run_simulation(cfg, [felt], isothermal_grid=mesh)
    na = res["diagnostics"]["numericalAudit"]
    assert na["speciesConvergence"]["failedSteps"] == 0
    assert na["maxInstantaneousCarbonImbalancePct"] < 1.0e-6
    assert na["carbonImbalancePct"] < 1.0e-6
    assert na["molarExpansionRatio"] > 1.0
    c_ratio = na["feltCSumOverCIdeal"]
    assert c_ratio is not None and 0.90 <= c_ratio <= 1.10, f"Unexpected feltCSumOverCIdeal={c_ratio}"


# ---------------------------------------------------------------------------
# 5. Vignoles & Park blind validation routing + PRESET_PROPANE_ONLY auto-skip
# ---------------------------------------------------------------------------

def test_m6_propane_blind_validation_routing_and_auto_skip():
    assert "m6-propane-pathway" in FROZEN_BLIND_MODEL_PRESETS
    assert FROZEN_BLIND_MODEL_PRESETS["m6-propane-pathway"]["supportedGases"] == ["propane"]

    # Vignoles: compare ts-bosanquet (legacy propane) vs m6-propane-pathway (actually routed, not hardcoded legacy!)
    out_vig = run_blind_validation(
        dataset_ids=["vignoles2012-lcts-propane"],
        model_presets=["ts-bosanquet", "m6-propane-pathway"],
        grid="fast",
    )
    vig_by_p = {r["modelPreset"]: r for r in out_vig["results"]["vignoles2012-lcts-propane"]["results"]}
    vig_leg = vig_by_p["ts-bosanquet"]
    vig_m6 = vig_by_p["m6-propane-pathway"]
    assert vig_m6["skipped"] is False
    assert vig_m6["kineticsModel"] == "m6-propane-pathway"
    assert vig_m6["failedSteps"] == 0
    # Must NOT be identical to legacy propane (proves hardcoded kineticsModel="legacy" bug is fixed!)
    assert vig_m6["fibrous5BorderMapeCylPct"] != vig_leg["fibrous5BorderMapeCylPct"]
    cases_m6 = {c["caseId"]: c for c in vig_m6["cases"]}
    # Physical trend F2 (tau=3 s) > F1 (tau=0.2 s) and positive border-center gradients on dense preforms
    assert cases_m6["F2"]["borderPredCylUm"] > cases_m6["F1"]["borderPredCylUm"]
    for cid in ("P5-1", "P5-2", "P5-3", "P2-3"):
        assert cases_m6[cid]["predGradUm"] > 0.0

    # Park: verify routing (m6-propane-pathway runs and differs from legacy)
    out_park = run_blind_validation(
        dataset_ids=["park1994-krict-propane"],
        model_presets=["ts-bosanquet", "m6-propane-pathway"],
        grid="fast",
    )
    park_by_p = {r["modelPreset"]: r for r in out_park["results"]["park1994-krict-propane"]["results"]}
    assert park_by_p["m6-propane-pathway"]["skipped"] is False
    assert park_by_p["m6-propane-pathway"]["kineticsModel"] == "m6-propane-pathway"
    assert park_by_p["m6-propane-pathway"]["failedSteps"] == 0
    assert park_by_p["m6-propane-pathway"]["all8RhoRmseGcm3"] != park_by_p["ts-bosanquet"]["all8RhoRmseGcm3"]

    # Jeong (methane dataset): m6-propane-pathway auto-skips with PRESET_PROPANE_ONLY
    client = TestClient(app)
    r_en = client.post(
        "/api/validation/blind",
        json={"datasetIds": ["jeong2019-kicet"], "modelPresets": ["m6-propane-pathway"], "grid": "fast"},
        headers={"Accept-Language": "en"},
    )
    assert r_en.status_code == 200
    body_en = r_en.json()
    _assert_no_cjk(body_en, context="blind jeong m6-propane-pathway en")
    row_en = body_en["results"]["jeong2019-kicet"]["results"][0]
    assert row_en["skipped"] is True
    assert row_en["skipCode"] == "PRESET_PROPANE_ONLY"
    assert "C3H8" in row_en["skipReason"]

    r_zh = client.post(
        "/api/validation/blind",
        json={"datasetIds": ["jeong2019-kicet"], "modelPresets": ["m6-propane-pathway"], "grid": "fast"},
        headers={"Accept-Language": "zh-CN"},
    )
    assert r_zh.status_code == 200
    row_zh = r_zh.json()["results"]["jeong2019-kicet"]["results"][0]
    assert row_zh["skipped"] is True
    assert row_zh["skipCode"] == "PRESET_PROPANE_ONLY"
    assert CJK_RE.search(row_zh["skipReason"]) is not None


# ---------------------------------------------------------------------------
# 6. Bit-exact legacy propane invariance
# ---------------------------------------------------------------------------

def test_legacy_propane_bit_exact_invariance():
    cfg_leg = Config(
        diameter=60.0,
        height=100.0,
        layout="single",
        layers=1,
        thickness=12.0,
        gap=5.0,
        initialDensity=0.20,
        fiberDensity=1.80,
        route="bottom",
        gas="propane",
        carrier="nitrogen",
        fraction=50.0,
        flow=1.0,
        temperature=1000.0,
        pressure=5.0,
        hours=6.0,
        heatingMode="resistance",
        solverMode="axisymmetric",
        gridResolution="fast",
        macroSteps=2,
        kineticsModel="legacy",
        wallReactionMode="off",
    )
    # Deterministic bit-exact repeatability and legacy lumped 4-species behavior (c5 == 0, wall/soot == 0)
    res_a = run_simulation(cfg_leg)
    res_b = run_simulation(cfg_leg)
    assert res_a["frames"][-1]["mean"] == res_b["frames"][-1]["mean"]
    assert res_a["frames"][-1]["porosity"] == res_b["frames"][-1]["porosity"]
    assert res_a["diagnostics"]["numericalAudit"]["wallDepositedG"] == 0.0
    assert res_a["diagnostics"]["numericalAudit"]["sootAerosolG"] == 0.0
    assert "provenance" not in res_a["diagnostics"]

    # Direct species check confirms legacy propane retains zero c5 (lumped 4-species)
    grid = build_axisymmetric_grid(cfg_leg)
    T = np.full((grid.ny, grid.nr), cfg_leg.temperature + 273.15, dtype=np.float64)
    eps = np.where(grid.region == 1, 1.0 - cfg_leg.initialDensity / cfg_leg.fiberDensity, 1.0)
    gas = mixture_gas_properties(T, cfg_leg.pressure * 1000.0, cfg_leg.gas, cfg_leg.carrier, cfg_leg.fraction)
    micro = felt_microstructure(
        eps, 1.0 - cfg_leg.initialDensity / cfg_leg.fiberDensity, T, gas,
        cfg_leg.gas, cfg_leg.fiberRadiusUm * 1.0e-6, cfg_leg.poreDiameterLogStd,
    )
    flow = solve_flow_2d(cfg_leg, grid, gas, micro.kappa, T, max_iters=6)
    sp = solve_species_2d(cfg_leg, grid, gas, micro, T, flow.ur_face, flow.uy_face, np.zeros_like(T))
    assert float(np.max(np.abs(sp.c5))) == 0.0
    assert sp.wall_c_rate == 0.0
    assert sp.soot_c_flux == 0.0


# ---------------------------------------------------------------------------
# 7. Gas-scoping 422 checks, OpenFOAM rejection, cache key, kineticScaleSource, EN 0-CJK
# ---------------------------------------------------------------------------

def test_m6_propane_validators_openfoam_cache_and_i18n(tmp_path):
    # Wrong gas combinations
    with pytest.raises(ValidationError):
        Config(gas="methane", kineticsModel="m6-propane-pathway")
    with pytest.raises(ValidationError):
        Config(gas="argon", kineticsModel="m6-propane-pathway")
    with pytest.raises(ValidationError):
        Config(gas="propane", kineticsModel="m3-lh-pathway")
    with pytest.raises(ValidationError):
        Config(gas="propane", kineticsModel="m6-high-t-soot")
    with pytest.raises(ValidationError):
        Config(gas="propane", kineticsModel="m6-propane-pathway", hydrogenSiteSaturation=True)
    with pytest.raises(ValidationError):
        Config(gas="propane", kineticsModel="m6-propane-pathway", couplingMode="two-scale")
    with pytest.raises(ValidationError):
        Config(gas="propane", kineticsModel="m6-propane-pathway", temperature=1350.0)
    with pytest.raises(ValidationError):
        Config(gas="propane", kineticsModel="m6-propane-pathway", pressure=0.5)

    # CVI-7/1 BenchmarkRunRequest rejects propane kinetics
    with pytest.raises(ValidationError):
        BenchmarkRunRequest(kineticsModel="m6-propane-pathway")

    # kineticScaleSource calibrated -> manual downgrade
    cfg_cal = Config(gas="propane", kineticsModel="m6-propane-pathway", kineticScaleSource="calibrated")
    assert cfg_cal.kineticScaleSource == "manual"

    # OpenFOAM export rejection
    with pytest.raises(ValueError):
        generate_openfoam_case(cfg_cal, None, tmp_path / "of_case")

    # Cache key separation
    cfg_leg = Config(gas="propane", kineticsModel="legacy")
    cfg_m6 = Config(gas="propane", kineticsModel="m6-propane-pathway")
    assert make_cache_key(cfg_leg, None) != make_cache_key(cfg_m6, None)

    # HTTP 422 errors with Accept-Language: en must contain 0 CJK
    client = TestClient(app)
    r1 = client.post(
        "/api/simulate",
        json={"config": {"gas": "methane", "kineticsModel": "m6-propane-pathway"}},
        headers={"Accept-Language": "en"},
    )
    assert r1.status_code == 422
    _assert_no_cjk(r1.json(), context="422 methane + m6-propane-pathway en")

    r2 = client.post(
        "/api/validation/run",
        json={"kineticsModel": "m6-propane-pathway"},
        headers={"Accept-Language": "en"},
    )
    assert r2.status_code == 422
    _assert_no_cjk(r2.json(), context="422 CVI-7/1 + m6-propane-pathway en")
