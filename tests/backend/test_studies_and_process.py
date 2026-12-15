from math import isclose
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from pydantic import ValidationError

from backend.cvi_sim.config import Config, SweepRequest, generate_arrangement
from backend.cvi_sim.geometry import GAS, OUTSIDE, POROUS, build_3d_grid
from backend.cvi_sim.mechanism import GasMechanism
from backend.cvi_sim.mesh_import import validate_surface_mesh, voxelize_surface
from backend.cvi_sim.process import process_steps
from backend.cvi_sim.radiation import build_surface_radiation
from backend.cvi_sim.solver_coupled import _distance_to_cell_surface, run_simulation
from backend.cvi_sim.studies import INPUT_BOUNDS, UncertaintyRequest, grid_estimate, run_uncertainty


def test_cantera_mechanism_rates_and_config():
    fixture = Path(__file__).resolve().parents[2] / "examples/methane_mechanism_demo.yaml"
    source = fixture.read_text()
    mechanism = GasMechanism(source, "methane", "nitrogen")
    concentrations = [np.ones((1, 2)), *[np.zeros((1, 2)) for _ in range(4)]]
    temperature = np.array([[320.0, 1300.0]])
    production, sink = mechanism.linearize(temperature, 20000.0, 5.0, concentrations, np.ones((1, 2)))
    np.testing.assert_allclose(mechanism.state("CH4").X[:, 0], 0.2)
    assert production[1, 0, 0] > production[1, 0, 1]
    np.testing.assert_allclose(production[3], 2.0 * production[1])
    np.testing.assert_allclose(sink[0] * concentrations[0], 2.0 * production[1])
    with pytest.raises(ValueError):
        GasMechanism(source, "propane", "nitrogen")


def test_two_scale_preserves_baseline_carbon_residual_during_fine_integration():
    result = run_simulation(Config(layout="single", solverMode="axisymmetric", gridResolution="fast",
                                   hours=2, macroSteps=2, couplingMode="two-scale"))
    initial, *_, final = result["diagnostics"]["carbonBalance"]
    baseline_residual = initial["inletRateGps"] - initial["outletRateGps"] - initial["depositionRateGps"]
    assert final["imbalanceG"] == pytest.approx(baseline_residual * final["timeHours"] * 3600)
    profile, = result["diagnostics"]["preformProfiles"]
    assert len(profile["density"]) == 48
    assert profile["density"][0] > profile["density"][24]
    assert result["frames"][-1]["gain"] == pytest.approx(final["depositedG"])
    assert result["diagnostics"]["carbonEfficiencyPct"] == pytest.approx(
        100 * final["depositionRateGps"] / final["inletRateGps"], abs=0.0051,
    )
    for previous, current in zip(result["frames"], result["frames"][1:]):
        integrated_efficiency = 100 * (current["consumedCarbon"] - previous["consumedCarbon"]) / (
            current["suppliedCarbon"] - previous["suppliedCarbon"]
        )
        assert current["diagnostics"]["carbonEfficiency"] == pytest.approx(integrated_efficiency)


def test_gci_infers_order_with_unequal_refinement_ratios():
    spacings = [0.5, 0.3, 0.15]
    values = [5.0 + 2 * h ** 2 for h in spacings]
    result = grid_estimate(spacings, values)
    assert result["status"] == "estimated"
    assert isclose(result["order"], 2.0)
    assert isclose(result["extrapolated"], 5.0)
    assert isclose(result["halfWidth"], 1.25 * (values[-1] - 5.0))
    assert grid_estimate(spacings, [1.0, 0.8, 0.9])["status"] == "oscillatory"
    assert grid_estimate(spacings, [1.0, 1.0, 1.0])["status"] == "undetermined"


def test_two_pore_diffusion_and_time_refinement():
    from backend.cvi_sim.config import SimulationRequest
    from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
    from backend.cvi_sim.studies import run_time_study

    temperature = np.array([1300., 1300.])
    gas = mixture_gas_properties(temperature, 20000, "methane", "nitrogen", 50)
    args = (np.array([0.88, 0.12]), 0.88, temperature, gas, "methane")
    mono = felt_microstructure(*args)
    split = felt_microstructure(*args, pore_log_std=0.7)
    for a, b, molecular in zip(mono.d_eff, split.d_eff, gas.d_mol):
        assert np.all((a < b) & (b < molecular))
        assert b[1] < b[0]
    np.testing.assert_array_equal(mono.kappa, split.kappa)
    with pytest.raises(ValidationError):
        Config(poreDiameterLogStd=0.7, couplingMode="two-scale")

    class Runtime:
        def run_cached_simulation(self, cfg, arrangement, cancel_event):
            assert cfg.gridResolution == "fast"
            density = 1 + (cfg.hours / cfg.macroSteps)**2
            return {"frames": [{"mean": density, "gain": 0}],
                    "diagnostics": {"numericalAudit": {"maxFlowImbalancePct": 0}, "crustingRatio": 1}}, False

    req = SimulationRequest(config=Config(hours=2, gridResolution="fast"))
    study = run_time_study(req, Runtime(), Event())
    assert study["metrics"]["meanDensity"]["order"] == pytest.approx(2)
    assert study["metrics"]["massGainG"]["lastChangePct"] is None


def test_process_ramp_and_boundary_changes_land_on_exact_times():
    cfg = Config(
        macroSteps=4,
        temperature=900.0,
        schedule=[
            {"hours": 2, "temperature": 1100, "pressure": 10, "flow": 1, "ramp": True},
            {"hours": 6, "temperature": 1050, "pressure": 20, "flow": 3},
        ],
    )
    steps = process_steps(cfg)
    assert cfg.hours == 8
    assert [step.start for step in steps] == [0, 1, 2, 2, 4, 6, 8]
    assert [step.config.temperature for step in steps] == [900, 1000, 1100, 1050, 1050, 1050, 1050]
    assert [step.config.pressure for step in steps] == [10, 10, 10, 20, 20, 20, 20]
    assert [step.config.flow for step in steps] == [1, 1, 1, 3, 3, 3, 3]
    assert steps[2].ramp_endpoint and steps[2].end == steps[2].start


def test_schedule_rejects_overridden_sweep_parameters():
    segment = {"hours": 1, "temperature": 1100, "pressure": 20, "flow": 4}
    with pytest.raises(ValidationError, match="工艺时间表控制"):
        SweepRequest(config=Config(schedule=[segment]), parameter="temperature", minValue=900, maxValue=1000)
    SweepRequest(config=Config(schedule=[{**segment, "ramp": True}]),
                 parameter="temperature", minValue=900, maxValue=1000)


def test_ramp_endpoint_feeds_frame_diagnostics_on_the_correct_side_of_switch():
    cfg = Config(layout="single", solverMode="axisymmetric", gridResolution="fast",
                 temperature=900, macroSteps=2, schedule=[
        {"hours": 0.98, "temperature": 1200, "pressure": 10, "flow": 1, "ramp": True},
        {"hours": 1.02, "temperature": 950, "pressure": 20, "flow": 2},
    ])
    result = run_simulation(cfg)
    assert result["voxel"]["stageTimes"] == [0, 0.49, 0.98, 0.98, 2]
    before, ramp_end, switched = (result["frames"][index] for index in (28, 29, 30))
    assert ramp_end["layerStats"][0]["tempMean"] > before["layerStats"][0]["tempMean"]
    assert ramp_end["diagnostics"]["feltMeanTempC"] > switched["diagnostics"]["feltMeanTempC"]


def test_stripping_resolves_axial_and_radial_surface_distances():
    distance = _distance_to_cell_surface(np.ones((3, 7), dtype=bool), (6.0, 2.0))
    assert distance[0, 3] == 3.0
    assert distance[1, 0] == 1.0
    assert distance[1, 3] == 7.0


def test_closed_stl_surface_has_correct_occupied_volume():
    vertices = [(-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1),
                (-1,-1,1), (1,-1,1), (1,1,1), (-1,1,1)]
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    triangles = [coord for a, b, c, d in faces for i in (a, b, c, a, c, d) for coord in vertices[i]]
    validate_surface_mesh(triangles, 10, 10)
    centers = np.arange(-1.5, 2)
    fill = voxelize_surface(triangles, centers, np.arange(-2.0, 3), centers, 1, 1)
    expected = np.zeros((4, 4, 4))
    expected[1:3, 1:3, 1:3] = 1
    np.testing.assert_array_equal(fill, expected)
    with pytest.raises(ValueError, match="未封闭"):
        validate_surface_mesh(triangles[:-9], 10, 10)
    cfg = Config(layout="stack", feltMesh=[30 * coord for coord in triangles], gridResolution="fast")
    grid = build_3d_grid(cfg, generate_arrangement(cfg))
    assert grid.layer_centers_m == [0.0]
    np.testing.assert_array_equal(np.unique(grid.owner_layer[grid.region == POROUS]), [0])


def test_cycle_simulation_keeps_carbon_book_and_field_diagnostics_consistent():
    cfg = Config(gridResolution="fast", solverMode="axisymmetric", layout="single", macroSteps=2, schedule=[
        {"hours": 1, "temperature": 1100, "pressure": 20, "flow": 4},
        {"hours": 1, "temperature": 1070, "pressure": 25, "flow": 5, "flip": True, "stripDepthMm": 15},
    ])
    sim = run_simulation(cfg)
    diag = sim["diagnostics"]
    assert len(diag["residualHistory"]) == 3
    assert sim["voxel"]["stageTimes"] == [0, 1, 1, 2]
    _, before, after, _ = sim["voxel"]["densityStagesB64"]
    assert before != after
    assert {"thermal", "flow", "species"} <= diag["residualHistory"][1].keys()
    assert diag["stageOperations"][0]["removedG"] > 0
    carbon = diag["carbonBalance"][-1]
    assert carbon["timeHours"] == 2.0
    assert carbon["depositedG"] - carbon["removedG"] == pytest.approx(sim["frames"][-1]["gain"], abs=0.01)
    assert carbon["depositedG"] == pytest.approx(sim["frames"][-1]["consumedCarbon"])
    assert carbon["inletG"] == pytest.approx(carbon["outletG"] + carbon["depositedG"] + carbon["imbalanceG"])
    assert len(sim["voxel"]["depositionStagesB64"]) == 4


def test_uncertainty_bounds_and_reproducible_ranked_samples(monkeypatch):
    def simulate(config, *_args, **_kwargs):
        return {"diagnostics": {"converged": True},
                "frames": [{"time": 0, "mean": 0.2}, {"time": 1, "mean": config.kineticScale}]}

    monkeypatch.setattr("backend.cvi_sim.studies.run_simulation", simulate)
    bounds = {key: {"low": lo, "high": hi} for key, (lo, hi) in INPUT_BOUNDS.items()}
    req = UncertaintyRequest(config=Config(), bounds=bounds, sampleCount=12)
    output = run_uncertainty(req, Event())
    assert output == run_uncertainty(req, Event())
    assert output["sensitivity"][0] == {"parameter": "kineticScale", "spearman": 1.0}
    assert output["band"][-1]["p5"] < output["band"][-1]["p95"]
    with pytest.raises(ValidationError):
        UncertaintyRequest(config=Config(), bounds={**bounds, "fiberRadiusUm": {"low": 0, "high": 4}})


def test_uncertainty_single_input_layer_quantiles_and_flow_gate(monkeypatch):
    def simulate(config, *_args, **_kwargs):
        density = config.temperature / 1000
        return {"diagnostics": {"converged": True, "numericalAudit": {
                    "carbonImbalancePct": 6, "maxFlowImbalancePct": 10 if config.flow == 1 else 0}},
                "frames": [{"time": 1, "mean": density, "gain": 2 * density,
                            "layerStats": [{"volume": 1, "mean": density}]}]}

    monkeypatch.setattr("backend.cvi_sim.studies.run_simulation", simulate)
    req = UncertaintyRequest(config=Config(), bounds={"temperature": {"low": 950, "high": 1050}})
    result = run_uncertainty(req, Event())
    assert result["finalLayerDensities"] == [result["finalDensity"]]
    assert result["finalMassGainG"]["p50"] == 2 * result["finalDensity"]["p50"]
    assert result["maxCarbonImbalancePct"] == 6
    req.config.flow = 1
    assert run_uncertainty(req, Event())["band"] == []
    with pytest.raises(ValidationError):
        UncertaintyRequest(config=Config(zoneTemperatures=[980]*3), bounds=req.bounds)


def test_surface_radiation_view_factors_are_closed_reciprocal_and_isothermal():
    cfg = Config(gridResolution="fast", radiationMode="surface")
    grid = build_3d_grid(cfg, generate_arrangement(cfg))
    model = build_surface_radiation(grid)
    assert np.count_nonzero(model.solid >= 0) > 10
    np.testing.assert_allclose(np.asarray(model.view.sum(axis=1)).ravel(), 1.0)
    transfer = model.view.multiply(model.area[:, None])
    assert np.max(np.abs((transfer - transfer.T).data), initial=0) < 1e-12
    temperatures = np.full(grid.region.shape, 300.0)
    slope, source, residual = model.linearize(temperatures, 300.0)
    np.testing.assert_allclose(source - 300.0 * slope, 0, atol=1e-8)
    _, warm_source, _ = model.linearize(temperatures, 1000.0)
    assert (warm_source - source).max() > 1.0
    assert residual < 1e-9


def test_lateral_radiation_ports_only_include_x_normal_faces():
    cfg = Config(route="side", gridResolution="fast", radiationMode="surface")
    grid = build_3d_grid(cfg, generate_arrangement(cfg))
    model = build_surface_radiation(grid, ray_count=4, route=cfg.route)
    exterior = np.pad(grid.region == OUTSIDE, ((0, 0), (0, 0), (1, 1)), constant_values=True)
    gas_inlets = np.count_nonzero(grid.inlet_mask & (grid.region == GAS) & exterior[:, :, :-2])
    gas_outlets = np.count_nonzero(grid.outlet_mask & (grid.region == GAS) & exterior[:, :, 2:])
    assert gas_inlets > 0 and gas_outlets > 0
    assert np.count_nonzero(model.ports) == gas_inlets + gas_outlets
