"""Phase M4-A & M4-B comprehensive backend verification suite.

Covers:
  1. Bit-exact 0.0 legacy invariance across materials, flow, thermal, species, coupled, and CVI-7/1.
  2. V-M4 validators, kineticScaleSource downgrade, OpenFOAM export rejection, provenance, cache keys, windowIssues.
  3. CVI-7/1 scorecard is None guard for all M4 trials + response echoes.
  4. M4-A: 3D rack danckwerts-pid std->fine convergence, post-2 exact x-mirror symmetry,
     dominant layer ownership when gap < dy, tube subgrid alignment, and 4-step 3D tube
     rikvold-stell-ts substepConservationMode (reconcile-outlet & pfr-damped) C% < 0.01%.
  5. M4-B: M4-P2 percolation closure (minEps > 0.11), M4-P3 zhang2002-h2-ch4 (Li 0 kPa RL retention),
     and M4-P1 molarExpansionFlow (2D & 3D c_sum/c_ideal ~ 1.0, instC < 1e-2%, failedSteps == 0).
  6. Independent international-journal blind validation catalog metadata integrity & API smoke test.
"""
from __future__ import annotations

import base64
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import app
from backend.cvi_sim import benchmarks
from backend.cvi_sim.benchmarks import (
    CONTEXTUAL_PAPER_DATA,
    QUANTITATIVE_BENCHMARKS,
    BenchmarkRunRequest,
    run_li2008_transfer,
    run_quantitative_benchmarks,
    run_sealed2mm_ablation,
)
from backend.cvi_sim.blind_validation import (
    BLIND_DATASETS,
    list_blind_datasets,
    run_blind_validation,
)
from backend.cvi_sim.calibration import simulation_validation_metadata
from backend.cvi_sim.config import KINETIC_MODEL_VERSION, Config, generate_arrangement
from backend.cvi_sim.geometry import POROUS, SOLID_GRAPHITE, build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.materials import (
    EPS_CLOSED,
    M4_P2_CLOSURE_BAND,
    R_GAS,
    effective_closure_porosity,
    felt_microstructure,
    felt_surface_area,
    mixture_gas_properties,
    smoothstep_closure_gate,
)
from backend.cvi_sim.openfoam_engine import create_openfoam_case_archive
from backend.cvi_sim.p0_physics import (
    texture_coupled_pyrocarbon_density,
    texture_coupled_pyrocarbon_density_zhang2002,
)
from backend.cvi_sim.runtime import SimulationRuntime, make_cache_key
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_flow import solve_flow_2d
from backend.cvi_sim.solver_species import (
    _reaction_rates,
    _tube_subgrid_mask,
    solve_species_2d,
)
from backend.cvi_sim.solver_thermal import solve_thermal_2d


# ---------------------------------------------------------------------------
# 1. Bit-exact 0.0 legacy invariance
# ---------------------------------------------------------------------------


def test_m4_defaults_and_legacy_bit_exact_invariance():
    cfg_default = Config()
    assert cfg_default.thermalBoundaryMode == "legacy"
    assert cfg_default.substepConservationMode == "legacy-frozen"
    assert cfg_default.textureDensityModel == "legacy"
    assert cfg_default.molarExpansionFlow is False

    # Materials bit-exact for legacy and ts-bosanquet across orientations
    eps = np.array([0.929, 0.72, 0.45, 0.14, 0.09, EPS_CLOSED], dtype=np.float64)
    T = np.full_like(eps, 1368.0)
    gas = mixture_gas_properties(T, 22500.0, "methane", "nitrogen", 100.0)
    for model in ("legacy", "ts-bosanquet"):
        assert effective_closure_porosity(model, "cylindrical-radial") == EPS_CLOSED
        sv_g_a, sv_a = felt_surface_area(eps, 0.929, 4.3e-6, model=model)
        sv_g_b, sv_b = felt_surface_area(eps, 0.929, 4.3e-6, model=model, fiber_orientation="cylindrical-radial")
        assert float(np.max(np.abs(sv_g_a - sv_g_b))) == 0.0
        assert float(np.max(np.abs(sv_a - sv_b))) == 0.0

    # Flow, thermal, species 2D-RZ bit-exact with explicit legacy M4 flags
    cfg_a = Config(
        diameter=80.0, height=120.0, layout="single", layers=1, thickness=20.0,
        hours=2.0, gridResolution="fast", solverMode="axisymmetric", macroSteps=2,
        temperature=1095.0, pressure=22.5, fraction=100.0, flow=1.0,
    )
    cfg_b = cfg_a.model_copy(update={
        "thermalBoundaryMode": "legacy",
        "substepConservationMode": "legacy-frozen",
        "textureDensityModel": "legacy",
        "molarExpansionFlow": False,
    })
    grid = build_axisymmetric_grid(cfg_a)
    T_grid = np.full((grid.ny, grid.nr), 1368.0, dtype=np.float64)
    gas_g = mixture_gas_properties(T_grid, cfg_a.pressure * 1000.0, cfg_a.gas, cfg_a.carrier, cfg_a.fraction)
    eps_g = np.where(grid.region == POROUS, 0.88, 1.0)
    micro = felt_microstructure(eps_g, 0.88, T_grid, gas_g, cfg_a.gas, cfg_a.fiberRadiusUm * 1.0e-6)

    flow_a = solve_flow_2d(cfg_a, grid, gas_g, micro.kappa, T_grid, max_iters=3)
    flow_b = solve_flow_2d(cfg_b, grid, gas_g, micro.kappa, T_grid, max_iters=3, molar_source_mol_m3_s=None)
    assert float(np.max(np.abs(flow_a.ur_face - flow_b.ur_face))) == 0.0
    assert float(np.max(np.abs(flow_a.uy_face - flow_b.uy_face))) == 0.0
    assert flow_a.expansion_ratio == 1.0 and flow_b.expansion_ratio == 1.0

    therm_a = solve_thermal_2d(cfg_a, grid, gas_g, micro.k_eff, flow_a.ur, flow_a.uy)
    therm_b = solve_thermal_2d(cfg_b, grid, gas_g, micro.k_eff, flow_b.ur, flow_b.uy)
    assert float(np.max(np.abs(therm_a.temperature_k - therm_b.temperature_k))) == 0.0

    spec_a = solve_species_2d(cfg_a, grid, gas_g, micro, therm_a.temperature_k, flow_a.ur_face, flow_a.uy_face, np.zeros_like(T_grid))
    spec_b = solve_species_2d(cfg_b, grid, gas_g, micro, therm_b.temperature_k, flow_b.ur_face, flow_b.uy_face, np.zeros_like(T_grid))
    for field_name in ("c1", "c2", "c3", "c4", "c5", "r_c"):
        assert float(np.max(np.abs(getattr(spec_a, field_name) - getattr(spec_b, field_name)))) == 0.0

    # CVI-7/1 single case bit-exact invariance
    row_default = benchmarks._evaluate_case_row("li2006-felt-h2-0kpa", "fast", 2, 1.0, 1.0)
    row_explicit = benchmarks._evaluate_case_row(
        "li2006-felt-h2-0kpa", "fast", 2, 1.0, 1.0,
        thermal_boundary_mode="legacy",
        substep_conservation_mode="legacy-frozen",
        texture_density_coupling=False,
        texture_density_model="legacy",
        molar_expansion_flow=False,
    )
    assert abs(row_default["prediction"]["finalDensityGcm3"] - row_explicit["prediction"]["finalDensityGcm3"]) == 0.0
    assert abs(row_default["prediction"]["finalPorosityPct"] - row_explicit["prediction"]["finalPorosityPct"]) == 0.0
    assert abs(row_default["error"]["densityGainRelativePct"] - row_explicit["error"]["densityGainRelativePct"]) == 0.0


# ---------------------------------------------------------------------------
# 2. V-M4 validators, kineticScaleSource downgrade, OpenFOAM rejection, guards
# ---------------------------------------------------------------------------


def test_m4_validators_scale_downgrade_and_openfoam_rejection():
    # Invalid literal values rejected
    with pytest.raises(ValidationError):
        Config(thermalBoundaryMode="invalid")
    with pytest.raises(ValidationError):
        Config(substepConservationMode="invalid")
    with pytest.raises(ValidationError):
        Config(textureDensityModel="invalid")

    # thermalBoundaryMode requires python-fvm + coupled
    with pytest.raises(ValidationError):
        Config(thermalBoundaryMode="danckwerts-pid", solverEngine="openfoam-cantera")
    with pytest.raises(ValidationError):
        Config(thermalBoundaryMode="danckwerts-pid", layout="single", couplingMode="two-scale")

    # substepConservationMode requires python-fvm + coupled
    for mode in ("reconcile-outlet", "pfr-damped"):
        with pytest.raises(ValidationError):
            Config(substepConservationMode=mode, solverEngine="openfoam-cantera")
        with pytest.raises(ValidationError):
            Config(substepConservationMode=mode, layout="single", couplingMode="two-scale")

    # textureDensityModel requires python-fvm + coupled + methane + textureDensityCoupling=True
    with pytest.raises(ValidationError):
        Config(textureDensityModel="zhang2002-h2-ch4", textureDensityCoupling=False)
    with pytest.raises(ValidationError):
        Config(textureDensityModel="zhang2002-h2-ch4", textureDensityCoupling=True, solverEngine="openfoam-cantera")
    with pytest.raises(ValidationError):
        Config(textureDensityModel="zhang2002-h2-ch4", textureDensityCoupling=True, layout="single", couplingMode="two-scale")
    with pytest.raises(ValidationError):
        Config(textureDensityModel="zhang2002-h2-ch4", textureDensityCoupling=True, gas="propane")
    with pytest.raises(ValidationError):
        Config(textureDensityModel="zhang2002-h2-ch4", textureDensityCoupling=True, gas="argon")
    with pytest.raises(ValidationError):
        Config(textureDensityModel="zhang2002-h2-ch4", textureDensityCoupling=True, hydrogenSiteSaturation="local")

    # molarExpansionFlow requires python-fvm + coupled + not mechanismYaml
    with pytest.raises(ValidationError):
        Config(molarExpansionFlow=True, solverEngine="openfoam-cantera")
    with pytest.raises(ValidationError):
        Config(molarExpansionFlow=True, layout="single", couplingMode="two-scale")
    with pytest.raises(ValidationError):
        Config(molarExpansionFlow=True, mechanismYaml="description: dummy")

    # BenchmarkRunRequest rejects invalid M4 combinations
    with pytest.raises(ValidationError):
        BenchmarkRunRequest(textureDensityModel="zhang2002-h2-ch4", textureDensityCoupling=False)
    with pytest.raises(ValidationError):
        BenchmarkRunRequest(textureDensityCoupling=True, hydrogenSiteSaturation=True)

    # kineticScaleSource downgrade on every non-default M4 option
    m4_updates = [
        {"thermalBoundaryMode": "danckwerts-pid"},
        {"substepConservationMode": "reconcile-outlet"},
        {"substepConservationMode": "pfr-damped"},
        {"textureDensityCoupling": True, "textureDensityModel": "zhang2002-h2-ch4"},
        {"molarExpansionFlow": True},
    ]
    for upd in m4_updates:
        for src in ("calibrated", "multi-calibrated"):
            cfg = Config(
                kineticScale=1.1,
                kineticScaleSource=src,
                kineticScaleModelVersion=KINETIC_MODEL_VERSION,
                **upd,
            )
            assert cfg.kineticScaleSource == "manual", f"Expected downgrade for {upd} ({src})"

    # OpenFOAM export rejects every non-default M4 option (both direct & HTTP 400)
    client = TestClient(app)
    for upd in m4_updates:
        cfg = Config(**upd)
        with pytest.raises(ValueError, match="OpenFOAM"):
            create_openfoam_case_archive(cfg, None)
        resp = client.post("/api/openfoam/export-case", json={"config": cfg.model_dump()})
        assert resp.status_code == 400
        assert "OpenFOAM" in resp.json()["detail"]


def test_m4_cache_key_provenance_and_window_issues():
    base = Config(
        diameter=80.0, height=120.0, layout="single", layers=1, thickness=20.0,
        hours=0.0, gridResolution="fast", solverMode="axisymmetric", macroSteps=2,
    )
    keys = {
        make_cache_key(base, None),
        make_cache_key(base.model_copy(update={"thermalBoundaryMode": "danckwerts-pid"}), None),
        make_cache_key(base.model_copy(update={"substepConservationMode": "reconcile-outlet"}), None),
        make_cache_key(base.model_copy(update={"substepConservationMode": "pfr-damped"}), None),
        make_cache_key(base.model_copy(update={"textureDensityCoupling": True, "textureDensityModel": "zhang2002-h2-ch4"}), None),
        make_cache_key(base.model_copy(update={"molarExpansionFlow": True}), None),
    }
    assert len(keys) == 6

    rt = SimulationRuntime()
    try:
        cfg_m4 = base.model_copy(update={
            "thermalBoundaryMode": "danckwerts-pid",
            "substepConservationMode": "reconcile-outlet",
            "textureDensityCoupling": True,
            "textureDensityModel": "zhang2002-h2-ch4",
            "molarExpansionFlow": True,
        })
        res, hit = rt.run_cached_simulation(cfg_m4, None)
        assert hit is False
        prov = res["provenance"]
        assert prov["thermalBoundaryMode"] == "danckwerts-pid"
        assert prov["substepConservationMode"] == "reconcile-outlet"
        assert prov["textureDensityModel"] == "zhang2002-h2-ch4"
        assert prov["molarExpansionFlow"] is True
        _, hit2 = rt.run_cached_simulation(cfg_m4, None)
        assert hit2 is True
    finally:
        rt.shutdown()

    in_window_legacy = Config(
        temperature=1095.0, pressure=22.5, initialDensity=1.8 * 0.10, hours=100.0,
    )
    assert simulation_validation_metadata(in_window_legacy)["windowIssues"] == []

    w_tb = simulation_validation_metadata(in_window_legacy.model_copy(update={"thermalBoundaryMode": "danckwerts-pid"}))["windowIssues"]
    assert any("danckwerts-pid" in msg for msg in w_tb)

    w_sc = simulation_validation_metadata(in_window_legacy.model_copy(update={"substepConservationMode": "pfr-damped"}))["windowIssues"]
    assert any("pfr-damped" in msg for msg in w_sc)

    w_tx = simulation_validation_metadata(
        in_window_legacy.model_copy(update={"textureDensityCoupling": True, "textureDensityModel": "zhang2002-h2-ch4"})
    )["windowIssues"]
    assert any("zhang2002-h2-ch4" in msg and "1050" in msg and "15–35 kPa" in msg for msg in w_tx)

    w_me = simulation_validation_metadata(in_window_legacy.model_copy(update={"molarExpansionFlow": True}))["windowIssues"]
    assert any("molarExpansionFlow" in msg and "3.5" in msg for msg in w_me)


# ---------------------------------------------------------------------------
# 3. CVI-7/1 scorecard is None guard for all M4 trials
# ---------------------------------------------------------------------------


def test_cvi71_scorecard_none_guard_for_all_m4_trials(monkeypatch):
    monkeypatch.setenv("CVI_BENCHMARK_SERIAL", "1")
    fake_rows = [
        {
            "id": case["id"],
            "target": case["target"],
            "prediction": {
                "finalPorosityPct": case["target"]["finalTotalPorosityPct"],
                "audit": {"carbonImbalancePct": 0.15},
                "boundaryAudit": {"controlMode": "flow"},
            },
            "error": {
                "densityGainRelativePct": 1.5,
                "transientMeanAbsDensityGainRelativePct": 1.5 if case["target"].get("transientDensityGcm3") else None,
                "radialRmsDensityErrorGcm3": 0.04 if case["target"].get("radialDensityGcm3") else None,
            },
        }
        for case in QUANTITATIVE_BENCHMARKS
    ]
    monkeypatch.setattr(benchmarks, "_evaluate_rows", lambda req, scale, flow_multiplier=1.0: (fake_rows, 1.5))

    leg = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
    assert leg["scorecard"] is not None and leg["scorecard"]["protocol"] == "CVI-7/1"
    assert leg["thermalBoundaryMode"] == "legacy"
    assert leg["substepConservationMode"] == "legacy-frozen"
    assert leg["textureDensityCoupling"] is False
    assert leg["textureDensityModel"] == "legacy"
    assert leg["molarExpansionFlow"] is False

    m4_trials = [
        {"thermalBoundaryMode": "danckwerts-pid"},
        {"substepConservationMode": "reconcile-outlet"},
        {"substepConservationMode": "pfr-damped"},
        {"textureDensityCoupling": True},
        {"textureDensityCoupling": True, "textureDensityModel": "zhang2002-h2-ch4"},
        {"molarExpansionFlow": True},
    ]
    for kwargs in m4_trials:
        out = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False, **kwargs))
        assert out["scorecard"] is None, f"scorecard must be None for {kwargs}"
        assert out["developmentMetrics"] is not None
        assert "不计入固定 CVI-7/1 验收" in out["interpretation"]
        for k, v in kwargs.items():
            assert out[k] == v


def test_li2008_and_sealed2mm_echo_m4_fields():
    out = run_li2008_transfer(
        "fast", False, steps=4, boundary="sealed-2mm",
        species_convergence_mode="adaptive", species_rtol=1.0e-3, species_max_iterations=40, species_relaxation=0.7,
        microstructure_model="ts-bosanquet", kinetics_model="m3-lh-pathway", fiber_orientation="cylindrical-radial",
        substep_conservation_mode="reconcile-outlet",
        texture_density_coupling=True, texture_density_model="zhang2002-h2-ch4",
    )
    assert out["substepConservationMode"] == "reconcile-outlet"
    assert out["textureDensityCoupling"] is True
    assert out["textureDensityModel"] == "zhang2002-h2-ch4"
    assert out["thermalBoundaryMode"] == "legacy"
    assert out["molarExpansionFlow"] is False
    assert len(out["cases"]) == 2

    ab = run_sealed2mm_ablation(
        case_ids=["A4a"], site_models=(False,), fiber_pcts=(7.1,), macro_steps=4,
        microstructure_model="ts-bosanquet", kinetics_model="m3-lh-pathway", fiber_orientation="cylindrical-radial",
        substep_conservation_mode="reconcile-outlet",
        texture_density_coupling=True, texture_density_model="zhang2002-h2-ch4",
    )
    assert ab["solver"]["textureDensityModel"] == "zhang2002-h2-ch4"
    assert ab["solver"]["substepConservationMode"] == "reconcile-outlet"
    assert ab["rows"][0]["textureDensityModel"] == "zhang2002-h2-ch4"


# ---------------------------------------------------------------------------
# 4. M4-A: 3D geometry symmetry, dominant layer ownership, tube subgrid,
#          danckwerts-pid convergence, and 4-step rikvold-stell-ts C% < 0.01%
# ---------------------------------------------------------------------------


def test_post2_snap_and_exact_x_mirror_symmetry_on_rack_fine():
    cfg = Config(layout="rack", gridResolution="fine", macroSteps=2, hours=2.0)
    objs = generate_arrangement(cfg)
    post2 = next(o for o in objs if o.id == "post-2")
    assert post2.x == 0.0

    grid = build_3d_grid(cfg, objs)
    # Exact x -> -x mirror symmetry in SOLID_GRAPHITE (posts), HEATER, and POROUS masks
    np.testing.assert_array_equal(grid.region == SOLID_GRAPHITE, (grid.region == SOLID_GRAPHITE)[:, :, ::-1])
    np.testing.assert_array_equal(grid.region == POROUS, (grid.region == POROUS)[:, :, ::-1])
    np.testing.assert_allclose(grid.porous_frac, grid.porous_frac[:, :, ::-1], atol=1e-12)

    # Coupled 3D rack fine run maintains exact x-mirror symmetry in density field
    res = run_simulation(cfg, objs)
    vox = res["voxel"]
    rho = np.frombuffer(base64.b64decode(vox["densityStagesB64"][-1]), dtype=np.float32).reshape(
        vox["nz"], vox["ny"], vox["nx"]
    )
    mirror_x = float(np.max(np.abs(rho - rho[:, :, ::-1])))
    assert mirror_x < 1.0e-4


def test_dominant_layer_ownership_preserves_all_layers_when_gap_lt_dy():
    # gap = 15 mm < dy = 21.43 mm < pitch = 25 mm on fine (and gap=15 < dy=32.14 < pitch=35 on fast):
    # adjacent layers share y-planes, so dominant-fraction ownership must preserve every layer.
    for kw in (
        dict(layout="stack", layers=10, thickness=10.0, gap=15.0, gridResolution="fine"),
        dict(layout="stack", layers=5, thickness=20.0, gap=15.0, gridResolution="fast"),
    ):
        cfg = Config(**kw)
        grid = build_3d_grid(cfg)
        assert cfg.gap < grid.dy * 1000.0 < cfg.thickness + cfg.gap
        porous = grid.region == POROUS
        owned_layers = set(int(v) for v in np.unique(grid.owner_layer[porous]))
        assert owned_layers == set(range(cfg.layers))
        vols = np.bincount(grid.owner_layer[porous], weights=grid.porous_frac[porous])
        assert np.all(vols > 0.0)


def test_tube_subgrid_threshold_aligned_under_danckwerts_pid():
    # On tube fine (dx = 21.43 mm, wall = 25 mm): 25 < 1.2 * 21.43 (True) vs 25 < 21.43 (False)
    cfg_leg = Config(layout="tube", gridResolution="fine", thermalBoundaryMode="legacy")
    cfg_m4 = Config(layout="tube", gridResolution="fine", thermalBoundaryMode="danckwerts-pid")
    grid = build_3d_grid(cfg_leg)
    assert bool(np.any(_tube_subgrid_mask(cfg_leg, grid))) is True
    assert bool(np.any(_tube_subgrid_mask(cfg_m4, grid))) is False
    # On tube standard (dx = 27.27 mm, wall = 25 mm): both active
    cfg_std = Config(layout="tube", gridResolution="standard", thermalBoundaryMode="danckwerts-pid")
    assert bool(np.any(_tube_subgrid_mask(cfg_std, build_3d_grid(cfg_std)))) is True


def test_m4a_3d_rack_danckwerts_pid_std_to_fine_convergence():
    results = {}
    for res_name in ("standard", "fine"):
        cfg = Config(
            layout="rack",
            gridResolution=res_name,
            macroSteps=4,
            hydrogenSiteSaturation="local",
            thermalBoundaryMode="danckwerts-pid",
        )
        r = run_simulation(cfg)
        assert r["solverModeUsed"] == "3d"
        results[res_name] = r
        # Hot-zone PID keeps felt mean temperature close to 1050 C setpoint
        assert 1030.0 <= r["diagnostics"]["feltMeanTempC"] <= 1070.0

    gain_std = float(results["standard"]["frames"][-1]["gain"])
    gain_fine = float(results["fine"]["frames"][-1]["gain"])
    gain_shift_pct = abs(100.0 * (gain_fine / gain_std - 1.0))
    layers_std = [float(row["mean"]) for row in results["standard"]["frames"][-1]["layerStats"]]
    layers_fine = [float(row["mean"]) for row in results["fine"]["frames"][-1]["layerStats"]]
    max_layer_diff = max(abs(a - b) for a, b in zip(layers_std, layers_fine))

    assert gain_shift_pct <= 2.0, f"std->fine gain shift {gain_shift_pct:.3f}% exceeded 2%"
    assert max_layer_diff <= 0.012, f"std->fine max layer diff {max_layer_diff:.5f} g/cm^3 exceeded 0.012"


def test_m4a_2d_danckwerts_thermal_inlet_smoke():
    cfg = Config(
        diameter=80.0, height=160.0, layout="single", layers=1, thickness=20.0,
        hours=4.0, gridResolution="fast", solverMode="axisymmetric", macroSteps=2,
        thermalBoundaryMode="danckwerts-pid",
    )
    res = run_simulation(cfg)
    assert res["solverModeUsed"] == "axisymmetric"
    assert 980.0 < res["diagnostics"]["feltMeanTempC"] < 1100.0
    assert res["diagnostics"]["numericalAudit"]["maxFlowImbalancePct"] < 1.0


def test_m4a_3d_danckwerts_pid_three_zone_temperatures_tracks_mean():
    # Regression guard: 3-zone zoneTemperatures must keep relative axial profile AND run 2-pass PID
    # targeting t_zone_mean rather than collapsing by ~-90 C under kx_base / heater_scale.
    cfg_up = Config(
        layout="rack",
        gridResolution="standard",
        macroSteps=2,
        hours=8.0,
        temperature=1050.0,
        zoneTemperatures=[990.0, 1020.0, 1050.0],
        thermalBoundaryMode="danckwerts-pid",
    )
    cfg_dn = Config(
        layout="rack",
        gridResolution="standard",
        macroSteps=2,
        hours=8.0,
        temperature=1050.0,
        zoneTemperatures=[1050.0, 1020.0, 990.0],
        thermalBoundaryMode="danckwerts-pid",
    )
    res_up = run_simulation(cfg_up)
    res_dn = run_simulation(cfg_dn)
    assert res_up["solverModeUsed"] == "3d"
    felt_mean_up = float(res_up["diagnostics"]["feltMeanTempC"])
    felt_mean_dn = float(res_dn["diagnostics"]["feltMeanTempC"])
    # Tracks t_zone_mean = 1020 C (not collapsed ~930 C, and distinct from config.temperature = 1050 C)
    assert 1005.0 <= felt_mean_up <= 1035.0, f"3-zone danckwerts-pid feltMeanTempC={felt_mean_up:.2f} C"
    assert 1005.0 <= felt_mean_dn <= 1035.0, f"3-zone danckwerts-pid feltMeanTempC={felt_mean_dn:.2f} C"

    def _top_minus_bot(res: dict) -> float:
        vox = res["voxel"]
        shape = (vox["nz"], vox["ny"], vox["nx"])
        temp_3d = np.frombuffer(base64.b64decode(vox["temperatureStagesB64"][-1]), dtype=np.float32).reshape(shape)
        rho_3d = np.frombuffer(base64.b64decode(vox["densityStagesB64"][-1]), dtype=np.float32).reshape(shape)
        porous = rho_3d > 0.0
        y_norm = np.linspace(-0.5, 0.5, vox["ny"], dtype=np.float64)
        y_bot = np.broadcast_to((y_norm < -0.1)[None, :, None], shape) & porous
        y_top = np.broadcast_to((y_norm > 0.1)[None, :, None], shape) & porous
        assert np.any(y_bot) and np.any(y_top)
        return float(np.mean(temp_3d[y_top]) - np.mean(temp_3d[y_bot]))

    # Preserves relative axial profile sign: upward ramp has warmer top-minus-bottom than downward ramp
    assert _top_minus_bot(res_up) > _top_minus_bot(res_dn) + 1.0


def test_m4a_4step_3d_tube_rikvold_substep_conservation():
    base_kw = dict(
        layout="tube",
        gridResolution="standard",
        macroSteps=4,
        microstructureModel="rikvold-stell-ts",
        kineticsModel="m3-lh-pathway",
        fiberOrientation="cylindrical-radial",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
    )
    r_rec = run_simulation(Config(**base_kw, substepConservationMode="reconcile-outlet"))
    r_pfr = run_simulation(Config(**base_kw, substepConservationMode="pfr-damped"))

    for label, res in (("reconcile-outlet", r_rec), ("pfr-damped", r_pfr)):
        audit = res["diagnostics"]["numericalAudit"]
        assert audit["speciesConvergence"]["failedSteps"] == 0, label
        assert audit["carbonImbalancePct"] is not None and audit["carbonImbalancePct"] < 0.01, (
            f"{label}: C%={audit['carbonImbalancePct']}"
        )
        assert abs(audit["solidInventoryDefectG"]) < 1.0e-6, label
        # Instantaneous PDE residual is preserved (non-zero finite numerical residual, never zeroed out)
        assert audit["maxInstantaneousCarbonImbalancePct"] is not None
        assert audit["maxInstantaneousCarbonImbalancePct"] < 0.01

    # PFR damping reduces coarse 4-step overshoot relative to undamped reconcile-outlet
    assert float(r_pfr["frames"][-1]["gain"]) < float(r_rec["frames"][-1]["gain"])


# ---------------------------------------------------------------------------
# 5. M4-B Physics Upgrades: M4-P2, M4-P3, M4-P1
# ---------------------------------------------------------------------------


def test_m4p2_percolation_consistent_pore_closure():
    assert effective_closure_porosity("rikvold-stell-ts", "cylindrical-radial") == pytest.approx(0.11)
    assert effective_closure_porosity("rikvold-stell-ts", "planar-xy") == pytest.approx(0.11)
    assert effective_closure_porosity("rikvold-stell-ts", "isotropic") == pytest.approx(EPS_CLOSED)
    assert effective_closure_porosity("rikvold-stell-ts", "axial-y") == pytest.approx(EPS_CLOSED)
    assert effective_closure_porosity("ts-bosanquet", "cylindrical-radial") == pytest.approx(EPS_CLOSED)
    assert effective_closure_porosity("legacy", "cylindrical-radial") == pytest.approx(EPS_CLOSED)

    # Smoothstep vanishes at eps <= 0.11 and reaches 1.0 at eps >= 0.11 + 0.04 = 0.15
    eps = np.array([0.06, 0.10, 0.11, 0.13, 0.15, 0.50], dtype=np.float64)
    sv_g, sv_open = felt_surface_area(
        eps, 0.929, 4.3e-6, model="rikvold-stell-ts", fiber_orientation="cylindrical-radial",
    )
    assert np.all(sv_open[:3] == 0.0)
    assert 0.0 < sv_open[3] < sv_g[3]
    np.testing.assert_allclose(sv_open[4:], sv_g[4:], rtol=1e-14)

    # Porous k_g1 and k_g1_surface are also gated smoothly to 0 at eps <= 0.11
    T = np.full_like(eps, 1368.0)
    gas = mixture_gas_properties(T, 22500.0, "methane", "nitrogen", 100.0)
    micro = felt_microstructure(
        eps, 0.929, T, gas, "methane", 4.3e-6,
        model="rikvold-stell-ts", fiber_orientation="cylindrical-radial",
    )
    cfg = Config(
        temperature=1095.0, pressure=22.5,
        microstructureModel="rikvold-stell-ts",
        kineticsModel="m3-lh-pathway",
        fiberOrientation="cylindrical-radial",
    )
    porous_mask = np.ones_like(eps, dtype=bool)
    kin = _reaction_rates(cfg, T, micro, np.zeros_like(eps), porous_mask=porous_mask)
    assert np.all(kin["k_g1"][:3] == 0.0)
    assert np.all(kin["k_g1_surface"][:3] == 0.0)
    assert kin["k_g1"][3] > 0.0 and kin["k_g1"][4] > kin["k_g1"][3]

    # Real coupled dense-felt run (A4a 14.2% Vf) never crosses below eps_p = 0.11
    ab = run_sealed2mm_ablation(
        case_ids=["A4a"], site_models=(False,), fiber_pcts=(14.2,), macro_steps=8,
        species_convergence_mode="adaptive", species_rtol=1.0e-3,
        species_max_iterations=40, species_relaxation=0.7,
        microstructure_model="rikvold-stell-ts",
        kinetics_model="m3-lh-pathway",
        fiber_orientation="cylindrical-radial",
    )
    row = ab["rows"][0]
    assert row["numericalAudit"]["speciesConvergence"]["failedSteps"] == 0
    assert row["finalPorosityPct"] > 11.0


def test_m4p3_zhang2002_texture_density_law_and_li2006_retention():
    T = np.array([1368.15, 1368.15, 1368.15], dtype=np.float64)
    c_ideal = np.array([2.0, 2.2, 2.6], dtype=np.float64)
    # Pure CH4 (low H2/CH4 & p_H2) vs moderate H2 vs high H2
    c_ch4 = np.array([1.4, 1.1, 0.9], dtype=np.float64)
    c_h2 = np.array([0.4, 0.85, 1.45], dtype=np.float64)
    rho = texture_coupled_pyrocarbon_density_zhang2002(c_ch4, c_h2, c_ideal, T, base_density_gcm3=2.10)
    assert rho[0] > 2.04  # RL retained in pure CH4
    assert rho[0] > rho[1] > rho[2]
    assert rho[2] < 1.85  # DL/ISO transition under high H2

    # Disabled returns exact base density
    rho_off = texture_coupled_pyrocarbon_density_zhang2002(c_ch4, c_h2, c_ideal, T, base_density_gcm3=2.10, enabled=False)
    np.testing.assert_allclose(rho_off, 2.10)

    # Regularized denominator floor prevents c_ch4 -> 0 collapse at moderate p_H2
    rho_zero_ch4 = texture_coupled_pyrocarbon_density_zhang2002(
        np.array([0.0]), np.array([0.2]), np.array([2.0]), np.array([1368.15]), base_density_gcm3=2.10,
    )
    assert np.all(np.isfinite(rho_zero_ch4)) and float(rho_zero_ch4[0]) > 2.0

    # Existing legacy p0 function remains intact
    rho_leg = texture_coupled_pyrocarbon_density(np.array([1.0]), np.array([0.1]), np.array([0.1]), base_density_gcm3=2.10)
    assert float(rho_leg[0]) > 2.0

    # Real coupled Li 2006 0 kPa H2 (pure CH4): zhang2002-h2-ch4 retains dense RL (no pure-CH4 collapse!)
    common = dict(
        species_convergence_mode="adaptive",
        species_rtol=1.0e-3,
        species_max_iterations=40,
        species_relaxation=0.7,
        microstructure_model="ts-bosanquet",
        kinetics_model="m3-lh-pathway",
        fiber_orientation="cylindrical-radial",
    )
    li0_leg_tex = benchmarks._evaluate_case_row(
        "li2006-felt-h2-0kpa", "fast", 4, 1.0, 1.0,
        texture_density_coupling=True, texture_density_model="legacy", **common,
    )
    li0_z2002 = benchmarks._evaluate_case_row(
        "li2006-felt-h2-0kpa", "fast", 4, 1.0, 1.0,
        texture_density_coupling=True, texture_density_model="zhang2002-h2-ch4", **common,
    )
    # Zhang 2002 preserves RL density (~1.84-1.90 g/cm^3) instead of collapsing below 1.72 g/cm^3 like legacy-p0
    assert li0_z2002["prediction"]["finalDensityGcm3"] > 1.80
    assert li0_z2002["prediction"]["finalDensityGcm3"] > li0_leg_tex["prediction"]["finalDensityGcm3"] + 0.08
    assert li0_z2002["error"]["radialRmsDensityErrorGcm3"] < li0_leg_tex["error"]["radialRmsDensityErrorGcm3"]


def test_m4p1_molar_expansion_flow_2d_and_3d():
    # 2D-RZ methane (sealed-2mm A4a fast, 4 steps): c_sum/c_ideal relaxes toward ~1.0 with exact carbon conservation
    ab_base = run_sealed2mm_ablation(
        case_ids=["A4a"], site_models=(False,), fiber_pcts=(7.1,), macro_steps=4,
        microstructure_model="ts-bosanquet", kinetics_model="m3-lh-pathway",
        fiber_orientation="cylindrical-radial", molar_expansion_flow=False,
    )
    ab_p1 = run_sealed2mm_ablation(
        case_ids=["A4a"], site_models=(False,), fiber_pcts=(7.1,), macro_steps=4,
        microstructure_model="ts-bosanquet", kinetics_model="m3-lh-pathway",
        fiber_orientation="cylindrical-radial", molar_expansion_flow=True,
    )
    audit_base = ab_base["rows"][0]["numericalAudit"]
    audit_p1 = ab_p1["rows"][0]["numericalAudit"]

    assert audit_base["molarExpansionRatio"] == pytest.approx(1.0)
    assert audit_p1["molarExpansionRatio"] > 1.05
    assert audit_p1["feltCSumOverCIdeal"] is not None
    assert 0.90 <= audit_p1["feltCSumOverCIdeal"] <= 1.12
    assert abs(audit_p1["feltCSumOverCIdeal"] - 1.0) < abs(audit_base["feltCSumOverCIdeal"] - 1.0)
    assert audit_p1["maxInstantaneousCarbonImbalancePct"] < 1.0e-2
    assert audit_p1["maxFlowImbalancePct"] < 1.0
    assert audit_p1["speciesConvergence"]["failedSteps"] == 0

    # 3D rack (fast, 2 steps) with M4-P1 molarExpansionFlow
    cfg_3d = Config(
        layout="rack",
        gridResolution="fast",
        macroSteps=2,
        microstructureModel="ts-bosanquet",
        kineticsModel="m3-lh-pathway",
        fiberOrientation="planar-xy",
        speciesConvergenceMode="adaptive",
        speciesRtol=1.0e-3,
        speciesMaxIterations=40,
        speciesRelaxation=0.7,
        molarExpansionFlow=True,
    )
    res_3d = run_simulation(cfg_3d)
    assert res_3d["solverModeUsed"] == "3d"
    audit_3d = res_3d["diagnostics"]["numericalAudit"]
    assert audit_3d["speciesConvergence"]["failedSteps"] == 0
    assert audit_3d["molarExpansionRatio"] > 1.01
    assert audit_3d["feltCSumOverCIdeal"] is not None
    assert 0.90 <= audit_3d["feltCSumOverCIdeal"] <= 1.12
    assert audit_3d["maxInstantaneousCarbonImbalancePct"] < 1.0e-2
    assert audit_3d["maxFlowImbalancePct"] < 1.0

    # Argon (no reaction) under molarExpansionFlow stays cleanly at 1.0
    cfg_ar = Config(
        diameter=80.0, height=120.0, layout="single", layers=1, thickness=20.0,
        hours=2.0, gas="argon", gridResolution="fast", solverMode="axisymmetric",
        macroSteps=2, molarExpansionFlow=True,
    )
    res_ar = run_simulation(cfg_ar)
    assert res_ar["diagnostics"]["numericalAudit"]["molarExpansionRatio"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 6. Independent Blind Validation Catalog Metadata & Fast API Smoke Test
# ---------------------------------------------------------------------------


def test_blind_catalog_metadata_integrity_and_zero_overlap():
    cat = list_blind_datasets()
    assert cat["status"] == "ok"
    assert cat["split"] == "blind"
    assert cat["scored"] is False
    assert cat["scorecard"] is None
    assert cat["frozenParameters"] is True
    assert cat["zeroFitting"] is True

    ds_by_id = {d["sourceId"]: d for d in cat["datasets"]}
    assert set(ds_by_id.keys()) == {
        "jeong2019-kicet",
        "nam2020-vast",
        "benzinger1998-1999-part23",
        "vignoles2012-lcts-propane",
        "park1994-krict-propane",
        "sohda1997-tanso-methane",
        "burgio2014-enea-pilot-methane",
        "sohda1998-tanso-part2-gap-flow",
    }

    required_fields = (
        "sourceId", "doi", "lab", "furnace", "specimens", "material", "fixture",
        "gasBasis", "tpHistory", "measurementMethod", "uncertainty",
        "digitizedFlag", "missingItems", "duplicateCheck", "split",
    )
    for ds_id, card in ds_by_id.items():
        assert card["split"] == "blind", ds_id
        for key in required_fields:
            assert key in card, f"{ds_id} missing {key}"
            if key != "digitizedFlag":
                assert card[key], f"{ds_id} empty {key}"
    assert ds_by_id["jeong2019-kicet"]["digitizedFlag"] is False
    assert ds_by_id["nam2020-vast"]["digitizedFlag"] is False
    assert ds_by_id["benzinger1998-1999-part23"]["digitizedFlag"] is True
    assert ds_by_id["benzinger1998-1999-part23"]["substrate"] == "sintered-al2o3-domain-boundary"

    # Zero overlap with CVI-7/1 and CONTEXTUAL_PAPER_DATA
    in_repo_ids = {c["id"] for c in QUANTITATIVE_BENCHMARKS} | {c["id"] for c in CONTEXTUAL_PAPER_DATA}
    in_repo_dois = {c.get("doi") for c in QUANTITATIVE_BENCHMARKS + CONTEXTUAL_PAPER_DATA if c.get("doi")}
    for ds_id, card in ds_by_id.items():
        assert ds_id not in in_repo_ids
        for part_doi in (p.strip() for p in card["doi"].split(";")):
            assert part_doi not in in_repo_dois


def test_blind_validation_api_and_fast_smoke():
    client = TestClient(app)

    cat_resp = client.get("/api/validation/blind-catalog")
    assert cat_resp.status_code == 200
    cat_json = cat_resp.json()
    assert cat_json["split"] == "blind"
    assert cat_json["scorecard"] is None
    assert len(cat_json["datasets"]) == len(BLIND_DATASETS) == 8

    # Reject unknown dataset / preset cleanly with HTTP 400
    bad_ds = client.post("/api/validation/blind", json={"datasetIds": ["nonexistent"], "grid": "fast"})
    assert bad_ds.status_code == 400
    bad_preset = client.post("/api/validation/blind", json={"datasetIds": ["jeong2019-kicet"], "modelPresets": ["bad"], "grid": "fast"})
    assert bad_preset.status_code == 400

    # Fast smoke run on Jeong 2019 (legacy vs m3-lh-pathway) via POST /api/validation/blind
    resp = client.post(
        "/api/validation/blind",
        json={
            "datasetIds": ["jeong2019-kicet"],
            "modelPresets": ["legacy", "m3-lh-pathway"],
            "grid": "fast",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["split"] == "blind"
    assert data["scored"] is False
    assert data["scorecard"] is None
    assert data["frozenParameters"] is True
    assert data["zeroFitting"] is True
    assert len(data["datasets"]) == 1

    jeong = data["datasets"][0]
    assert jeong["sourceId"] == "jeong2019-kicet"
    by_preset = {row["modelPreset"]: row for row in jeong["results"]}
    assert set(by_preset.keys()) == {"legacy", "m3-lh-pathway"}
    for row in by_preset.values():
        assert row["P5"]["failedSteps"] == 0
        assert row["P100"]["failedSteps"] == 0
        assert math.isfinite(row["P100"]["meanGrowthNmH"])
    # Frozen m3-lh-pathway predicts substantially higher P100 growth (closer to 179.7 nm/h) than legacy
    assert by_preset["m3-lh-pathway"]["P100"]["meanGrowthNmH"] > by_preset["legacy"]["P100"]["meanGrowthNmH"]

    # Direct function call parity
    direct = run_blind_validation(
        dataset_ids=["jeong2019-kicet"],
        model_presets=["m3-lh-pathway"],
        grid="fast",
    )
    assert direct["scorecard"] is None
    assert direct["datasets"][0]["results"][0]["P100"]["meanGrowthNmH"] == pytest.approx(
        by_preset["m3-lh-pathway"]["P100"]["meanGrowthNmH"], rel=1e-6
    )
