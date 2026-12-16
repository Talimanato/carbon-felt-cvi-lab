"""Phase M3 opt-in microstructure and reaction kinetics verification suite."""
from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import app
from backend.cvi_sim import benchmarks
from backend.cvi_sim.benchmarks import (
    BenchmarkRunRequest,
    run_li2008_transfer,
    run_m3_ablation,
    run_quantitative_benchmarks,
)
from backend.cvi_sim.calibration import simulation_validation_metadata
from backend.cvi_sim.config import KINETIC_MODEL_VERSION, Config
from backend.cvi_sim.geometry import POROUS, build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.m3_kinetics import (
    GRI_C2H4_1PCT_K30_S,
    GRI_C2H4_1PCT_PEXP,
    GRI_C2H4_1PCT_T_K,
    M3_KINETICS_PROVENANCE,
    gri_1pct_c2h4_rate,
    m3_lh_site_fraction,
    m3_wall_saturated_ch4_rate,
    uses_m3_c2h4_pathway,
)
from backend.cvi_sim.materials import (
    EPS_CLOSED,
    M4_P2_CLOSURE_BAND,
    R_GAS,
    felt_microstructure,
    felt_surface_area,
    mixture_gas_properties,
)
from backend.cvi_sim.openfoam_engine import create_openfoam_case_archive
from backend.cvi_sim.runtime import SimulationRuntime, make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_flow import solve_flow_2d, solve_flow_3d
from backend.cvi_sim.solver_species import (
    _directional_diffusion_3d,
    _reaction_rates,
    _species_iterations,
    _surface_terms,
    solve_species_2d,
)
from examples.layout_audit import audit_layout


# ---------------------------------------------------------------------------
# 1. Bit-exact legacy invariance (maxAbsDiff == 0.0)
# ---------------------------------------------------------------------------


def test_legacy_defaults_and_materials_bit_exact():
    cfg_default = Config()
    assert cfg_default.microstructureModel == "legacy"
    assert cfg_default.kineticsModel == "legacy"
    assert KINETIC_MODEL_VERSION == "methane-li2008-split-v3"

    eps = np.array([0.929, 0.72, 0.48, 0.15, EPS_CLOSED], dtype=np.float64)
    T = np.full_like(eps, 1368.0)
    gas = mixture_gas_properties(T, 22500.0, "methane", "nitrogen", 100.0)

    sv_g0, sv_0 = felt_surface_area(eps, 0.929, 4.3e-6)
    sv_g1, sv_1 = felt_surface_area(eps, 0.929, 4.3e-6, model="legacy")
    assert float(np.max(np.abs(sv_g0 - sv_g1))) == 0.0
    assert float(np.max(np.abs(sv_0 - sv_1))) == 0.0

    m0 = felt_microstructure(eps, 0.929, T, gas, "methane", 4.3e-6, pore_log_std=0.4)
    m1 = felt_microstructure(
        eps, 0.929, T, gas, "methane", 4.3e-6, pore_log_std=0.4,
        model="legacy", fiber_orientation="cylindrical-radial",
    )
    assert m0.microstructure_model == "legacy"
    assert m1.microstructure_model == "legacy"
    assert m0.d_eff_radial is None and m1.d_eff_radial is None
    assert m0.d_eff_axial is None and m1.d_eff_axial is None
    assert m0.d_eff_theta is None and m1.d_eff_theta is None
    assert m0.kappa_radial is None and m1.kappa_radial is None
    assert m0.kappa_axial is None and m1.kappa_axial is None
    assert m0.kappa_theta is None and m1.kappa_theta is None
    for attr in ("eps", "eps_eff", "f_open", "r_f", "s_v", "d_p", "kappa", "tau", "k_eff", "sigma"):
        assert float(np.max(np.abs(getattr(m0, attr) - getattr(m1, attr)))) == 0.0
    for d0, d1 in zip(m0.d_eff, m1.d_eff):
        assert float(np.max(np.abs(d0 - d1))) == 0.0


def test_legacy_solver_species_and_cvi71_single_case_bit_exact():
    cfg_a = Config(
        diameter=80.0, height=120.0, layout="single", layers=1, thickness=20.0,
        hours=2.0, gridResolution="fast", solverMode="axisymmetric", macroSteps=2,
        temperature=1095.0, pressure=22.5, fraction=100.0, flow=1.0,
    )
    cfg_b = cfg_a.model_copy(update={
        "microstructureModel": "legacy",
        "kineticsModel": "legacy",
        "fiberOrientation": "cylindrical-radial",
    })
    grid = build_axisymmetric_grid(cfg_a)
    T = np.full((grid.ny, grid.nr), 1368.0, dtype=np.float64)
    gas = mixture_gas_properties(T, cfg_a.pressure * 1000.0, cfg_a.gas, cfg_a.carrier, cfg_a.fraction)
    eps = np.where(grid.region == POROUS, 0.88, 1.0)
    micro_a = felt_microstructure(eps, 0.88, T, gas, cfg_a.gas, cfg_a.fiberRadiusUm * 1.0e-6)
    micro_b = felt_microstructure(
        eps, 0.88, T, gas, cfg_b.gas, cfg_b.fiberRadiusUm * 1.0e-6,
        model=cfg_b.microstructureModel, fiber_orientation=cfg_b.fiberOrientation,
    )
    flow_a = solve_flow_2d(cfg_a, grid, gas, micro_a.kappa, T, max_iters=3)
    flow_b = solve_flow_2d(
        cfg_b, grid, gas, micro_b.kappa, T, max_iters=3,
        kappa_radial=micro_b.kappa_radial, kappa_axial=micro_b.kappa_axial,
    )
    assert float(np.max(np.abs(flow_a.ur_face - flow_b.ur_face))) == 0.0
    assert float(np.max(np.abs(flow_a.uy_face - flow_b.uy_face))) == 0.0

    j_zero = np.zeros_like(T)
    spec_a = solve_species_2d(cfg_a, grid, gas, micro_a, T, flow_a.ur_face, flow_a.uy_face, j_zero)
    spec_b = solve_species_2d(cfg_b, grid, gas, micro_b, T, flow_b.ur_face, flow_b.uy_face, j_zero)
    for field_name in ("c1", "c2", "c3", "c4", "c5", "r_c"):
        assert float(np.max(np.abs(getattr(spec_a, field_name) - getattr(spec_b, field_name)))) == 0.0
    assert spec_a.total_c_rate == spec_b.total_c_rate
    assert spec_a.outlet_c_flux == spec_b.outlet_c_flux
    assert spec_a.byproduct_c_rate == spec_b.byproduct_c_rate
    assert spec_a.byproduct_c_flux == spec_b.byproduct_c_flux

    # CVI-7/1 single case bit-exact invariance (including V4 legacy fiberOrientation ignored)
    row_default = benchmarks._evaluate_case_row("li2006-felt-h2-0kpa", "fast", 2, 1.0, 1.0)
    row_explicit = benchmarks._evaluate_case_row(
        "li2006-felt-h2-0kpa", "fast", 2, 1.0, 1.0,
        microstructure_model="legacy", kinetics_model="legacy", fiber_orientation="planar-xy",
    )
    assert abs(row_default["prediction"]["finalDensityGcm3"] - row_explicit["prediction"]["finalDensityGcm3"]) == 0.0
    assert abs(row_default["prediction"]["finalPorosityPct"] - row_explicit["prediction"]["finalPorosityPct"]) == 0.0
    assert abs(row_default["error"]["densityGainRelativePct"] - row_explicit["error"]["densityGainRelativePct"]) == 0.0


# ---------------------------------------------------------------------------
# 2. Rikvold-Stell & TS Table I analytical accuracy, Tang bounds, poreDiameterLogStd
# ---------------------------------------------------------------------------


def test_rikvold_stell_analytical_accuracy_and_derivative_identity():
    r0 = 4.3e-6
    for eps0 in (0.929, 0.858, 0.72):
        # Exact S_v(eps0) = 2 * (1 - eps0) / r0 at delta = 1
        sv_g0, sv_0 = felt_surface_area(np.array([eps0]), eps0, r0, model="rikvold-stell-ts")
        expected_sv0 = 2.0 * (1.0 - eps0) / r0
        assert float(sv_g0[0]) == pytest.approx(expected_sv0, rel=1e-13, abs=0.0)
        assert float(sv_0[0]) == pytest.approx(expected_sv0, rel=1e-13, abs=0.0)

        # Verify Coindreau-Vignoles (2005) Eq. (4-6) directly from parametric delta >= 1
        a = 1.0 - 1.0 / eps0
        deltas = np.array([1.0, 1.25, 1.8, 2.6, 3.8], dtype=np.float64)
        eps_exact = eps0 * np.exp((deltas**2 - 1.0) * a - ((deltas - 1.0) ** 2) * (a**2))
        mask = eps_exact >= EPS_CLOSED + 0.01
        eps_test = eps_exact[mask]
        d_test = deltas[mask]
        sv_exact = (2.0 * eps_test / r0) * a * ((1.0 - d_test) / eps0 - 1.0)

        sv_g, sv_open = felt_surface_area(eps_test, eps0, r0, model="rikvold-stell-ts")
        np.testing.assert_allclose(sv_g, sv_exact, rtol=1e-12, atol=0.0)
        # Zero f_open**0.35 suppression above the M4-P2 percolation smoothstep closure band
        above_band = eps_test >= EPS_CLOSED + M4_P2_CLOSURE_BAND
        in_band = (eps_test > EPS_CLOSED) & (~above_band)
        np.testing.assert_allclose(sv_open[above_band], sv_g[above_band], rtol=1e-14, atol=0.0)
        if np.any(in_band):
            assert np.all((sv_open[in_band] > 0.0) & (sv_open[in_band] < sv_g[in_band]))

        # Verify S_v = -d(eps)/dr via centered finite difference in delta
        h = 1.0e-6
        eps_p = eps0 * np.exp(((d_test + h) ** 2 - 1.0) * a - (((d_test + h) - 1.0) ** 2) * (a**2))
        eps_m = eps0 * np.exp(((d_test - h) ** 2 - 1.0) * a - (((d_test - h) - 1.0) ** 2) * (a**2))
        sv_fd = -(eps_p - eps_m) / (2.0 * h * r0)
        np.testing.assert_allclose(sv_g[1:], sv_fd[1:], rtol=1e-7)

    # Smooth closure gate at EPS_CLOSED stops reaction in sealed pores
    sv_closed_g, sv_closed = felt_surface_area(np.array([EPS_CLOSED]), 0.929, r0, model="rikvold-stell-ts")
    assert float(sv_closed_g[0]) > 0.0
    assert float(sv_closed[0]) == 0.0


def test_ts_bosanquet_table1_and_tr_permeability_all_orientations():
    eps = np.array([0.929, 0.70, 0.45, 0.20, 0.11, EPS_CLOSED], dtype=np.float64)
    eps0 = 0.929
    r0 = 4.5e-6
    T = np.full_like(eps, 1368.0)
    gas = mixture_gas_properties(T, 22500.0, "methane", "nitrogen", 100.0)

    table1 = {
        "3d": (0.037, 1.0, 0.661, 1.444, 0.921),
        "2d_par": (0.11, 1.0, 0.521, 1.149, 0.954),
        "2d_trans": (0.11, 1.0, 0.785, 1.780, 1.005),
        "1d_par": (0.0, 1.0, 0.0, 0.549, 0.0),
        "1d_trans": (0.33, 1.0, 0.707, 1.747, 1.099),
    }
    expected_map = {
        "isotropic": ("3d", "3d", "3d"),
        "planar-xy": ("2d_par", "2d_trans", "2d_par"),
        "axial-y": ("1d_trans", "1d_par", "1d_trans"),
        "cylindrical-radial": ("2d_trans", "2d_par", "2d_par"),
    }

    def ref_transport(mode_key: str, d_p: np.ndarray, r_f: np.ndarray):
        ep, eta_b, ab, eta_k, ak = table1[mode_key]
        inv_r = np.maximum((1.0 - ep) / np.maximum(eps - ep, 1.0e-4), 1.0)
        tb = eta_b * (inv_r ** ab)
        tk = eta_k * (inv_r ** ak)
        d_kn0 = (1.0 / 3.0) * d_p * np.sqrt(8.0 * R_GAS * T / (math.pi * 0.016043))
        d_b_eff = np.maximum((eps / tb) * gas.d_mol[0], 1.0e-12)
        d_k_eff = np.maximum((eps / tk) * d_kn0, 1.0e-12)
        deff0 = 1.0 / (1.0 / d_b_eff + 1.0 / d_k_eff)

        e = np.clip(eps, ep + 1.0e-4, 0.999)
        num = e * (r_f ** 2) * ((e - ep) ** (ab + 2.0))
        den = 8.0 * (np.log(e) ** 2) * ((1.0 - ep) ** ab) * (((ab + 1.0) * e - ep) ** 2)
        kappa = np.maximum(num / np.maximum(den, 1.0e-30), 1.0e-17)
        return deff0, kappa

    for orient, (k_r, k_y, k_t) in expected_map.items():
        micro = felt_microstructure(
            eps, eps0, T, gas, "methane", r0, model="ts-bosanquet", fiber_orientation=orient,
        )
        assert micro.microstructure_model == "ts-bosanquet"
        assert micro.d_eff_radial is not None
        assert micro.d_eff_axial is not None
        assert micro.d_eff_theta is not None
        assert micro.kappa_radial is not None
        assert micro.kappa_axial is not None
        assert micro.kappa_theta is not None

        dr_ref, kr_ref = ref_transport(k_r, micro.d_p, micro.r_f)
        dy_ref, ky_ref = ref_transport(k_y, micro.d_p, micro.r_f)
        dt_ref, kt_ref = ref_transport(k_t, micro.d_p, micro.r_f)

        np.testing.assert_allclose(micro.d_eff_radial[0], dr_ref, rtol=1e-12)
        np.testing.assert_allclose(micro.d_eff_axial[0], dy_ref, rtol=1e-12)
        np.testing.assert_allclose(micro.d_eff_theta[0], dt_ref, rtol=1e-12)
        np.testing.assert_allclose(micro.kappa_radial, kr_ref, rtol=1e-12)
        np.testing.assert_allclose(micro.kappa_axial, ky_ref, rtol=1e-12)
        np.testing.assert_allclose(micro.kappa_theta, kt_ref, rtol=1e-12)

        # Scalar fields equal geometric mean of radial & axial
        np.testing.assert_allclose(micro.d_eff[0], np.sqrt(dr_ref * dy_ref), rtol=1e-12)
        np.testing.assert_allclose(micro.kappa, np.sqrt(kr_ref * ky_ref), rtol=1e-12)

        # All values strictly finite and positive, including 1D parallel (eps_p=0, alpha_b=0)
        assert np.all(np.isfinite(micro.kappa_radial)) and np.all(micro.kappa_radial >= 1.0e-17)
        assert np.all(np.isfinite(micro.kappa_axial)) and np.all(micro.kappa_axial >= 1.0e-17)
        assert np.all(np.isfinite(micro.d_eff_radial[0])) and np.all(micro.d_eff_radial[0] > 0.0)
        assert np.all(np.isfinite(micro.d_eff_axial[0])) and np.all(micro.d_eff_axial[0] > 0.0)

    # Directional physics ordering: in-plane > transverse, 1D-parallel > 1D-transverse
    m_planar = felt_microstructure(np.array([0.75]), eps0, np.array([1368.0]), mixture_gas_properties(np.array([1368.0]), 22500.0, "methane", "nitrogen", 100.0), "methane", r0, model="ts-bosanquet", fiber_orientation="planar-xy")
    assert m_planar.d_eff_radial[0][0] > m_planar.d_eff_axial[0][0]
    assert m_planar.kappa_radial[0] > m_planar.kappa_axial[0]

    m_axial = felt_microstructure(np.array([0.75]), eps0, np.array([1368.0]), mixture_gas_properties(np.array([1368.0]), 22500.0, "methane", "nitrogen", 100.0), "methane", r0, model="ts-bosanquet", fiber_orientation="axial-y")
    assert m_axial.d_eff_axial[0][0] > m_axial.d_eff_radial[0][0]
    assert m_axial.kappa_axial[0] > m_axial.kappa_radial[0]


@pytest.mark.parametrize("model", ["ts-bosanquet", "rikvold-stell-ts"])
def test_tang_geodict_bounds_and_pore_diameter_log_std(model):
    temp = np.array([1343.0])
    gas = mixture_gas_properties(temp, 30000.0, "methane", "nitrogen", 100.0)
    initial = felt_microstructure(np.array([0.93]), 0.93, temp, gas, "methane", 6.5e-6, model=model)
    mid = felt_microstructure(np.array([0.48]), 0.93, temp, gas, "methane", 6.5e-6, model=model)
    dense = felt_microstructure(np.array([0.10]), 0.93, temp, gas, "methane", 6.5e-6, model=model)

    # Tang 2018 Fig. 3 & Fig. 6 GeoDict bands
    assert 1.5e4 < initial.s_v[0] < 3.0e4
    assert initial.s_v[0] < mid.s_v[0] < 5.0e4
    assert dense.s_v[0] < mid.s_v[0]
    assert 6.0e-4 < initial.d_eff[0][0] < 1.1e-3
    assert 1.0e-4 < mid.d_eff[0][0] < 2.8e-4

    # V7 Gauss-Hermite lognormal poreDiameterLogStd quadrature compatibility
    eps_arr = np.array([0.88, 0.35, 0.14])
    T_arr = np.full_like(eps_arr, 1343.0)
    gas_arr = mixture_gas_properties(T_arr, 20000.0, "methane", "nitrogen", 50.0)
    m0 = felt_microstructure(eps_arr, 0.88, T_arr, gas_arr, "methane", 4.5e-6, pore_log_std=0.0, model=model, fiber_orientation="planar-xy")
    m1 = felt_microstructure(eps_arr, 0.88, T_arr, gas_arr, "methane", 4.5e-6, pore_log_std=0.4, model=model, fiber_orientation="planar-xy")
    m2 = felt_microstructure(eps_arr, 0.88, T_arr, gas_arr, "methane", 4.5e-6, pore_log_std=0.8, model=model, fiber_orientation="planar-xy")
    for idx in range(5):
        assert np.all((m0.d_eff_radial[idx] < m1.d_eff_radial[idx]) & (m1.d_eff_radial[idx] < m2.d_eff_radial[idx]))
        assert np.all(m2.d_eff_radial[idx] < gas_arr.d_mol[idx])
        assert np.all((m0.d_eff_axial[idx] < m1.d_eff_axial[idx]) & (m1.d_eff_axial[idx] < m2.d_eff_axial[idx]))
        assert np.all(m2.d_eff_axial[idx] < gas_arr.d_mol[idx])
    np.testing.assert_array_equal(m0.kappa, m2.kappa)


# ---------------------------------------------------------------------------
# 3. Validators V1-V8 & kineticScaleSource downgrade
# ---------------------------------------------------------------------------


def test_validators_v1_through_v8_and_scale_source_downgrade():
    # Pruned enum literals must be rejected
    for bad_kin in ("m3-lh-surface", "m3-lh-autocatalytic", "li-ratio"):
        with pytest.raises(ValidationError):
            Config(kineticsModel=bad_kin)
        with pytest.raises(ValidationError):
            BenchmarkRunRequest(kineticsModel=bad_kin)
    with pytest.raises(ValidationError):
        Config(microstructureModel="unknown")

    # V1: M3 microstructure requires python-fvm + coupled
    for micro_model in ("ts-bosanquet", "rikvold-stell-ts"):
        with pytest.raises(ValidationError):
            Config(microstructureModel=micro_model, solverEngine="openfoam-cantera")
        with pytest.raises(ValidationError):
            Config(microstructureModel=micro_model, layout="single", couplingMode="two-scale")

    # V2: M3 kinetics requires python-fvm + coupled + methane + no mechanismYaml
    for kin_model in ("m3-lh-saturated", "m3-lh-pathway"):
        with pytest.raises(ValidationError):
            Config(kineticsModel=kin_model, solverEngine="openfoam-cantera")
        with pytest.raises(ValidationError):
            Config(kineticsModel=kin_model, layout="single", couplingMode="two-scale")
        with pytest.raises(ValidationError):
            Config(kineticsModel=kin_model, gas="propane")
        with pytest.raises(ValidationError):
            Config(kineticsModel=kin_model, gas="argon")
        with pytest.raises(ValidationError):
            Config(kineticsModel=kin_model, mechanismYaml="description: dummy")

    # V3: M3 kinetics mutually exclusive with hydrogenSiteSaturation
    for kin_model in ("m3-lh-saturated", "m3-lh-pathway"):
        for sat in (True, "local"):
            with pytest.raises(ValidationError):
                Config(kineticsModel=kin_model, hydrogenSiteSaturation=sat)

    # V4: legacy microstructure allows all fiberOrientations
    for orient in ("isotropic", "planar-xy", "axial-y", "cylindrical-radial"):
        c = Config(microstructureModel="legacy", fiberOrientation=orient)
        assert c.fiberOrientation == orient

    # V5: non-legacy microstructure or kinetics downgrades kineticScaleSource -> manual
    c_legacy_cal = Config(
        kineticScale=1.1, kineticScaleSource="calibrated", kineticScaleModelVersion=KINETIC_MODEL_VERSION,
    )
    assert c_legacy_cal.kineticScaleSource == "calibrated"
    for upd in (
        {"microstructureModel": "ts-bosanquet"},
        {"microstructureModel": "rikvold-stell-ts"},
        {"kineticsModel": "m3-lh-saturated"},
        {"kineticsModel": "m3-lh-pathway"},
    ):
        for src in ("calibrated", "multi-calibrated"):
            c = Config(
                kineticScale=1.1,
                kineticScaleSource=src,
                kineticScaleModelVersion=KINETIC_MODEL_VERSION,
                **upd,
            )
            assert c.kineticScaleSource == "manual"

    # V6: M3 kinetics + textureDensityCoupling allowed as explicit opt-in
    c_v6 = Config(kineticsModel="m3-lh-pathway", textureDensityCoupling=True)
    assert c_v6.textureDensityCoupling is True

    # V7: M3 microstructure + poreDiameterLogStd allowed
    c_v7 = Config(microstructureModel="ts-bosanquet", poreDiameterLogStd=0.5)
    assert c_v7.poreDiameterLogStd == 0.5

    # V8: BenchmarkRunRequest rejects M3 kinetics + hydrogenSiteSaturation
    for kin_model in ("m3-lh-saturated", "m3-lh-pathway"):
        for sat in (True, "local"):
            with pytest.raises(ValidationError):
                BenchmarkRunRequest(kineticsModel=kin_model, hydrogenSiteSaturation=sat)


def test_openfoam_export_refuses_m3_configs():
    client = TestClient(app)
    for upd in (
        {"microstructureModel": "ts-bosanquet"},
        {"microstructureModel": "rikvold-stell-ts"},
        {"kineticsModel": "m3-lh-saturated"},
        {"kineticsModel": "m3-lh-pathway"},
    ):
        cfg = Config(**upd)
        with pytest.raises(ValueError, match="OpenFOAM"):
            create_openfoam_case_archive(cfg, None)
        resp = client.post("/api/openfoam/export-case", json={"config": cfg.model_dump()})
        assert resp.status_code == 400
        assert "OpenFOAM" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# 4. Cache key isolation, provenance, and validation.windowIssues
# ---------------------------------------------------------------------------


def test_cache_key_isolation_provenance_and_window_issues():
    base = Config(
        diameter=80.0, height=120.0, layout="single", layers=1, thickness=20.0,
        hours=0.0, gridResolution="fast", solverMode="axisymmetric", macroSteps=2,
    )
    k_leg = make_cache_key(base, None)
    k_ts = make_cache_key(base.model_copy(update={"microstructureModel": "ts-bosanquet"}), None)
    k_rs = make_cache_key(base.model_copy(update={"microstructureModel": "rikvold-stell-ts"}), None)
    k_f1 = make_cache_key(base.model_copy(update={"kineticsModel": "m3-lh-saturated"}), None)
    k_f4 = make_cache_key(base.model_copy(update={"kineticsModel": "m3-lh-pathway"}), None)
    k_orient = make_cache_key(
        base.model_copy(update={"microstructureModel": "ts-bosanquet", "fiberOrientation": "cylindrical-radial"}),
        None,
    )
    assert len({k_leg, k_ts, k_rs, k_f1, k_f4, k_orient}) == 6

    rt = SimulationRuntime()
    try:
        cfg_m3 = base.model_copy(update={
            "microstructureModel": "ts-bosanquet",
            "kineticsModel": "m3-lh-pathway",
            "fiberOrientation": "cylindrical-radial",
        })
        res, hit = rt.run_cached_simulation(cfg_m3, None)
        assert hit is False
        prov = res["provenance"]
        assert prov["microstructureModel"] == "ts-bosanquet"
        assert prov["kineticsModel"] == "m3-lh-pathway"
        assert prov["fiberOrientation"] == "cylindrical-radial"
        # Cache hit on exact same config
        _, hit2 = rt.run_cached_simulation(cfg_m3, None)
        assert hit2 is True
    finally:
        rt.shutdown()

    # Window issues disclosures
    in_window_legacy = Config(
        temperature=1095.0, pressure=22.5, initialDensity=1.8 * 0.10, hours=100.0,
    )
    assert simulation_validation_metadata(in_window_legacy)["windowIssues"] == []

    w_ts = simulation_validation_metadata(
        in_window_legacy.model_copy(update={"microstructureModel": "ts-bosanquet", "fiberOrientation": "planar-xy"})
    )["windowIssues"]
    assert any("ts-bosanquet" in msg for msg in w_ts)
    assert any("planar-xy" in msg for msg in w_ts)

    w_rs = simulation_validation_metadata(
        in_window_legacy.model_copy(update={"microstructureModel": "rikvold-stell-ts"})
    )["windowIssues"]
    assert any("rikvold-stell-ts" in msg and ("逾渗" in msg or "4 宏步" in msg) for msg in w_rs)

    w_f1 = simulation_validation_metadata(
        in_window_legacy.model_copy(update={"kineticsModel": "m3-lh-saturated"})
    )["windowIssues"]
    assert any("m3-lh-saturated" in msg for msg in w_f1)

    w_f4_tex = simulation_validation_metadata(
        in_window_legacy.model_copy(update={"kineticsModel": "m3-lh-pathway", "textureDensityCoupling": True})
    )["windowIssues"]
    assert any("m3-lh-pathway" in msg for msg in w_f4_tex)
    assert any("织构" in msg for msg in w_f4_tex)


# ---------------------------------------------------------------------------
# 5. CVI-7/1 scorecard is None guard & API response echo
# ---------------------------------------------------------------------------


def test_cvi71_scorecard_none_guard_for_all_m3_trials(monkeypatch):
    monkeypatch.setenv("CVI_BENCHMARK_SERIAL", "1")
    fake_rows = [
        {
            "id": case["id"],
            "target": case["target"],
            "prediction": {
                "finalPorosityPct": case["target"]["finalTotalPorosityPct"],
                "audit": {"carbonImbalancePct": 0.2},
                "boundaryAudit": {"controlMode": "flow"},
            },
            "error": {
                "densityGainRelativePct": 2.0,
                "transientMeanAbsDensityGainRelativePct": 2.0 if case["target"].get("transientDensityGcm3") else None,
                "radialRmsDensityErrorGcm3": 0.05 if case["target"].get("radialDensityGcm3") else None,
            },
        }
        for case in benchmarks.QUANTITATIVE_BENCHMARKS
    ]
    monkeypatch.setattr(benchmarks, "_evaluate_rows", lambda req, scale, flow_multiplier=1.0: (fake_rows, 2.0))

    # Nominal legacy still produces CVI-7/1 scorecard
    leg = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    assert leg["scorecard"] is not None and leg["scorecard"]["protocol"] == "CVI-7/1"
    assert leg["developmentMetrics"] is None
    assert leg["microstructureModel"] == "legacy"
    assert leg["kineticsModel"] == "legacy"
    assert leg["fiberOrientation"] == "isotropic"

    # Every non-default M3 option MUST force scorecard = None and populate developmentMetrics
    trial_kwargs_list = [
        {"microstructureModel": "ts-bosanquet"},
        {"microstructureModel": "rikvold-stell-ts"},
        {"kineticsModel": "m3-lh-saturated"},
        {"kineticsModel": "m3-lh-pathway"},
        {"fiberOrientation": "cylindrical-radial"},
        {"microstructureModel": "ts-bosanquet", "kineticsModel": "m3-lh-pathway", "fiberOrientation": "planar-xy"},
    ]
    for kwargs in trial_kwargs_list:
        out = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False, **kwargs))
        assert out["scorecard"] is None, f"scorecard must be None for {kwargs}"
        assert out["developmentMetrics"] is not None
        assert "不计入固定 CVI-7/1 验收" in out["interpretation"]
        for k, v in kwargs.items():
            assert out[k] == v


def test_li2008_transfer_echoes_m3_fields():
    out = run_li2008_transfer(
        "fast", False, steps=4, boundary="sealed-2mm",
        species_convergence_mode="adaptive", species_rtol=1.0e-3, species_max_iterations=40, species_relaxation=0.7,
        microstructure_model="ts-bosanquet", kinetics_model="m3-lh-pathway", fiber_orientation="cylindrical-radial",
    )
    assert out["microstructureModel"] == "ts-bosanquet"
    assert out["kineticsModel"] == "m3-lh-pathway"
    assert out["fiberOrientation"] == "cylindrical-radial"
    assert len(out["cases"]) == 2
    for case in out["cases"]:
        assert case["speciesConvergence"]["failedSteps"] == 0
        assert case["audit"]["byproductFormedG"] == 0.0
        assert case["audit"]["byproductOutletG"] == 0.0


# ---------------------------------------------------------------------------
# 6. M3 kinetics pure formulas, zero-byproduct conservation & adaptive ω=0.7
# ---------------------------------------------------------------------------


def test_m3_kinetics_formulas_and_provenance():
    assert set(M3_KINETICS_PROVENANCE.keys()) == {"m3-lh-saturated", "m3-lh-pathway"}
    assert uses_m3_c2h4_pathway("legacy") is False
    assert uses_m3_c2h4_pathway("m3-lh-saturated") is False
    assert uses_m3_c2h4_pathway("m3-lh-pathway") is True

    # Exact GRI-3.0 1% C2H4 table values & pressure exponent
    k_30 = gri_1pct_c2h4_rate(GRI_C2H4_1PCT_T_K, 30.0)
    np.testing.assert_allclose(k_30, GRI_C2H4_1PCT_K30_S, rtol=1e-12)
    k_225 = gri_1pct_c2h4_rate(np.array([1368.0]), 22.5)
    assert float(k_225[0]) == pytest.approx(1.0406 * ((22.5 / 30.0) ** GRI_C2H4_1PCT_PEXP), rel=1e-12)

    # Exact LH free-site fractions
    c2 = np.array([0.05, 0.2])
    c4 = np.array([0.5, 1.5])
    c5 = np.array([0.02, 0.1])
    theta_f1 = m3_lh_site_fraction("m3-lh-saturated", c2, c4, c5, hydrogen_inhibition_scale=2.0)
    np.testing.assert_allclose(theta_f1, 1.0 / (1.0 + (4.0 / 2.0) * c4), rtol=1e-14)
    theta_f4 = m3_lh_site_fraction("m3-lh-pathway", c2, c4, c5, hydrogen_inhibition_scale=1.0)
    np.testing.assert_allclose(theta_f4, 1.0 / (1.0 + 3.8 * c4 + 2.5 * (c2 + c5)), rtol=1e-14)

    # Wall-saturated CH4 rate: bounded as S_v -> inf, zero outside porous mask
    T = np.array([1368.0, 1368.0])
    s_v = np.array([25000.0, 1.0e9])
    mask = np.array([1.0, 1.0])
    k_f1 = m3_wall_saturated_ch4_rate("m3-lh-saturated", T, s_v, mask, activation_scale=1.0)
    assert float(k_f1[0]) == pytest.approx(2.1, rel=1e-12)
    assert float(k_f1[1]) == pytest.approx(4.2, rel=1e-4)
    k_f4 = m3_wall_saturated_ch4_rate("m3-lh-pathway", np.array([1368.0]), np.array([18000.0]), np.array([1.0]), activation_scale=1.0)
    assert float(k_f4[0]) == pytest.approx(1.4, rel=1e-12)


@pytest.mark.parametrize("kinetics_model", ["m3-lh-saturated", "m3-lh-pathway"])
def test_m3_kinetics_coupled_conservation_and_adaptive_convergence(kinetics_model):
    cfg = Config(
        diameter=80.0, height=160.0, layout="single", layers=1, thickness=25.0,
        hours=20.0, temperature=1095.0, pressure=22.5, gas="methane", carrier="nitrogen",
        fraction=100.0, flow=1.0, gridResolution="fast", solverMode="axisymmetric", macroSteps=4,
        microstructureModel="ts-bosanquet",
        kineticsModel=kinetics_model,
        fiberOrientation="cylindrical-radial",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
    )
    res = run_simulation(cfg)
    audit = res["diagnostics"]["numericalAudit"]
    sc = audit["speciesConvergence"]
    assert sc["failedSteps"] == 0
    assert sc["speciesConverged"] is True
    assert audit["carbonImbalancePct"] is not None and audit["carbonImbalancePct"] <= 1.0
    assert audit["maxInstantaneousCarbonImbalancePct"] is not None and audit["maxInstantaneousCarbonImbalancePct"] <= 0.1
    assert abs(audit["solidInventoryDefectG"]) < 1.0e-6
    assert res["frames"][-1]["mean"] > cfg.initialDensity
    if kinetics_model == "m3-lh-pathway":
        assert audit["byproductFormedG"] == 0.0
        assert audit["byproductOutletG"] == 0.0
    else:
        assert audit["byproductFormedG"] > 0.0
        assert audit["byproductOutletG"] == pytest.approx(audit["byproductFormedG"], rel=1e-3)


def test_run_m3_ablation_helper_returns_full_residuals():
    ab = run_m3_ablation(
        ["legacy-baseline", "m3-staged-f1", "m3-staged-f4"],
        case_id="A4a",
        fiber_pcts=(7.1, 14.2),
        macro_steps=4,
    )
    assert ab["protocol"] == "M3-microstructure-kinetics-ablation"
    assert len(ab["results"]) == 3
    by_id = {item["presetId"]: item for item in ab["results"]}
    for pid in ("legacy-baseline", "m3-staged-f1", "m3-staged-f4"):
        entry = by_id[pid]
        m = entry["metrics"]
        assert m["failedSteps"] == 0
        for key in (
            "vf071CurveRmseGcm3", "vf071CurveMaxAbsGcm3",
            "vf142CurveRmseGcm3", "vf142CurveMaxAbsGcm3",
            "profile30hRmseGcm3", "profile30hMaxAbsGcm3", "delta30hPredictedGcm3",
            "profile90hRmseGcm3", "profile90hMaxAbsGcm3", "delta90hPredictedGcm3",
            "maxCarbonImbalancePct",
        ):
            assert m[key] is not None and math.isfinite(m[key]), f"{pid}:{key}"
        pts = entry["pointwiseResiduals"]
        assert len(pts["vf071Curve"]) == 6
        assert len(pts["vf142Curve"]) == 5
        assert len(pts["profile30h"]) == 12
        assert len(pts["profile90h"]) == 16
    # Staged F4 dramatically reduces 14.2% Vf curve RMSE vs legacy baseline
    assert by_id["m3-staged-f4"]["metrics"]["vf142CurveRmseGcm3"] < by_id["legacy-baseline"]["metrics"]["vf142CurveRmseGcm3"]


# ---------------------------------------------------------------------------
# 7. 2D-RZ vs 3D directional parity across all 4 fiberOrientation modes
# ---------------------------------------------------------------------------


def test_3d_cylindrical_radial_projection_tensor():
    cfg = Config(
        diameter=100.0, height=120.0, layout="single", layers=1, thickness=25.0,
        hours=2.0, gridResolution="fast", solverMode="3d",
        microstructureModel="ts-bosanquet", fiberOrientation="cylindrical-radial",
    )
    grid = build_3d_grid(cfg)
    T = np.full((grid.nz, grid.ny, grid.nx), 1343.0, dtype=np.float64)
    gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
    eps = np.where(grid.region == POROUS, 0.72, 1.0)
    micro = felt_microstructure(
        eps, 0.88, T, gas, cfg.gas, cfg.fiberRadiusUm * 1.0e-6,
        model="ts-bosanquet", fiber_orientation="cylindrical-radial",
    )
    diff_x, diff_y, diff_z = _directional_diffusion_3d(cfg, grid, gas, micro)
    porous = grid.region == POROUS
    assert np.any(porous)
    # Near x-axis (|x| >> |z|): x is radial (2D trans < 2D in-plane), z is theta (2D in-plane)
    iy_mid = grid.ny // 2
    x_abs = np.abs(grid.x_centers)[None, :]
    z_abs = np.abs(grid.z_centers)[:, None]
    p_mid = porous[:, iy_mid, :]
    near_x = p_mid & (x_abs > 3.0 * z_abs)
    near_z = p_mid & (z_abs > 3.0 * x_abs)
    assert np.any(near_x) and np.any(near_z)
    assert float(np.mean(diff_x[0][:, iy_mid, :][near_x])) < float(np.mean(diff_z[0][:, iy_mid, :][near_x]))
    assert float(np.mean(diff_z[0][:, iy_mid, :][near_z])) < float(np.mean(diff_x[0][:, iy_mid, :][near_z]))
    # Diagonal symmetry inside the axisymmetric cylindrical felt: Dx and Dz swap under x <-> z
    np.testing.assert_array_equal(p_mid, p_mid.T)
    np.testing.assert_allclose(diff_x[0][:, iy_mid, :][p_mid], diff_z[0][:, iy_mid, :].T[p_mid], rtol=1e-12)
    # Axial y uses 2D in-plane (same as theta, greater than radial 2D transverse)
    assert float(np.mean(diff_y[0][porous])) > float(np.mean(diff_x[0][:, iy_mid, :][near_x]))
    # 3D flow solver also consumes directional (kappa_radial, kappa_axial, kappa_theta) cleanly
    flow_3d = solve_flow_3d(
        cfg, grid, gas, micro.kappa, T, max_iters=14,
        kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial, kappa_theta=micro.kappa_theta,
    )
    assert np.all(np.isfinite(flow_3d.speed))
    assert flow_3d.mass_imbalance < 0.05


@pytest.mark.parametrize("orientation", ["isotropic", "planar-xy", "axial-y", "cylindrical-radial"])
def test_2d_vs_3d_directional_parity_all_orientations(orientation):
    common = dict(
        diameter=100.0, height=160.0, layout="single", layers=1, thickness=25.0,
        hours=6.0, temperature=1080.0, pressure=20.0, gas="methane", carrier="nitrogen",
        fraction=60.0, flow=2.0, gridResolution="fast", macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m3-lh-saturated",
        fiberOrientation=orientation,
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
    )
    res_2d = run_simulation(Config(**common, solverMode="axisymmetric"))
    res_3d = run_simulation(Config(**common, solverMode="3d"))
    assert res_2d["solverModeUsed"] == "axisymmetric"
    assert res_3d["solverModeUsed"] == "3d"
    for label, res in (("2d", res_2d), ("3d", res_3d)):
        audit = res["diagnostics"]["numericalAudit"]
        assert audit["speciesConvergence"]["failedSteps"] == 0, f"{orientation}:{label}"
        assert audit["maxFlowImbalancePct"] < 5.0, f"{orientation}:{label}"
        assert audit["carbonImbalancePct"] < 1.0, f"{orientation}:{label}"
        assert audit["maxInstantaneousCarbonImbalancePct"] < 0.1, f"{orientation}:{label}"
    rho_2d = float(res_2d["frames"][-1]["mean"])
    rho_3d = float(res_3d["frames"][-1]["mean"])
    assert abs(rho_2d - rho_3d) / max(rho_2d, 1.0e-6) < 0.12


# ---------------------------------------------------------------------------
# 8. 3D rack & tube convergence with M3 microstructure & kinetics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["rack", "tube"])
@pytest.mark.parametrize("kinetics_model", ["m3-lh-saturated", "m3-lh-pathway"])
def test_3d_rack_and_tube_convergence_with_m3(layout, kinetics_model):
    cfg = Config(
        layout=layout,
        gridResolution="fast",
        macroSteps=4,
        microstructureModel="ts-bosanquet",
        kineticsModel=kinetics_model,
        fiberOrientation="cylindrical-radial" if layout == "tube" else "planar-xy",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
    )
    report = audit_layout(cfg)
    assert report["solver"] == "3d"
    assert report["speciesConvergence"]["failedSteps"] == 0
    assert report["checks"]["layersResolved"] is True
    assert report["checks"]["layerVolumeClosed"] is True
    assert report["checks"]["layerGainClosed"] is True
    assert report["checks"]["solidInventoryClosed"] is True
    assert report["checks"]["flowBalanced"] is True
    assert report["checks"]["carbonBalanced"] is True
    assert report["checks"]["speciesConvergenceOk"] is True


def test_fixed_mode_species_iterations_floor_for_m3_kinetics():
    assert _species_iterations(Config(), None, 4) == 4
    assert _species_iterations(Config(), None, 3) == 3
    assert _species_iterations(Config(kineticsModel="m3-lh-saturated"), None, 4) == 8
    assert _species_iterations(Config(kineticsModel="m3-lh-pathway"), None, 3) == 8
    assert _species_iterations(Config(kineticsModel="m3-lh-pathway"), None, 12) == 12


def test_3d_m3_lh_pathway_zero_byproduct_conservation():
    cfg = Config(
        diameter=100.0, height=160.0, layout="single", layers=1, thickness=25.0,
        hours=6.0, temperature=1080.0, pressure=20.0, gas="methane", carrier="nitrogen",
        fraction=60.0, flow=2.0, gridResolution="fast", solverMode="3d", macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m3-lh-pathway",
        fiberOrientation="cylindrical-radial",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
    )
    res = run_simulation(cfg)
    assert res["solverModeUsed"] == "3d"
    audit = res["diagnostics"]["numericalAudit"]
    assert audit["speciesConvergence"]["failedSteps"] == 0
    assert audit["byproductFormedG"] == 0.0
    assert audit["byproductOutletG"] == 0.0
    assert audit["carbonImbalancePct"] is not None and audit["carbonImbalancePct"] < 1.0
    assert audit["maxInstantaneousCarbonImbalancePct"] is not None and audit["maxInstantaneousCarbonImbalancePct"] < 0.1
