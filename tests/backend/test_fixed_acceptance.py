"""Real forward solves: distinguish regression ceilings from engineering goals."""

import base64

import numpy as np
import pytest

from backend.cvi_sim.acceptance import TIME_CHANGE_LIMIT_PCT, fixed_scorecard
from backend.cvi_sim.benchmarks import BenchmarkRunRequest, run_quantitative_benchmarks
from backend.cvi_sim.config import Config
from backend.cvi_sim.process import process_steps
from backend.cvi_sim.solver_coupled import run_simulation
from backend.cvi_sim.solver_species import _byproduct_carbon, _ethylene_factor, _saturating_site_fraction


def test_missing_metrics_are_not_zero():
    row = {"target": {"radialDensityGcm3": [{}]}, "prediction": {},
           "error": {"densityGainRelativePct": -11, "radialRmsDensityErrorGcm3": None}}
    metrics = fixed_scorecard([row], 10)["metrics"]
    assert metrics["meanGainPct"]["passed"] is True
    assert metrics["worstEndpointPct"]["passed"] is False
    assert metrics["worstCarbonPct"]["passed"] is None
    assert metrics["worstRadialRMSE"]["passed"] is None


def test_tracer_uses_local_yield_and_actual_outflow():
    kinetics = {"k_g2": 4, "y_c2h2": np.array([1.0, 0.75])}

    def solve(index, source, sink, inlet, initial):
        assert index == 5 and not sink.any() and not inlet and not initial.any()
        np.testing.assert_allclose(source, [0, 3])
        return np.array([7., 2.])

    args = (kinetics, 0.5, np.array([2., 3.]), solve, 0.5, np.array([0., 0.25]))
    assert _byproduct_carbon(Config(), None, *args) == (1.5, 0.5)
    assert _byproduct_carbon(Config(gas="propane"), None, *args) == (0, 0)
    assert _byproduct_carbon(Config(), object(), *args) == (0, 0)


def test_fixed_time_refinement_and_inventory():
    finals = []
    for steps in (8, 16):
        sim = run_simulation(Config(hours=10, gridResolution="fast", solverMode="axisymmetric",
                                    layout="single", poreDiameterLogStd=0.5, macroSteps=steps))
        audit = sim["diagnostics"]["numericalAudit"]
        assert audit["carbonImbalancePct"] < 0.1
        assert audit["byproductOutletG"] == pytest.approx(audit["byproductFormedG"], rel=1e-6)
        assert abs(audit["solidInventoryDefectG"]) < 1e-6
        finals.append(sim["frames"][-1])
        # Interpolation across thin felt / gas interfaces must not create
        # artificial densities below even the least dense native felt cell.
        for frame, encoded in zip((sim["frames"][0], finals[-1]), sim["voxel"]["densityStagesB64"][::steps]):
            field = np.frombuffer(base64.b64decode(encoded), dtype=np.float32)
            felt = field[field > 0]
            layer = frame["layerStats"][0]
            assert felt.size and felt.min() >= layer["min"] - 1e-6 and felt.max() <= layer["max"] + 1e-6
    for key in ("mean", "gain"):
        assert 100 * abs(finals[0][key] / finals[1][key] - 1) <= TIME_CHANGE_LIMIT_PCT


def test_saturating_sites_require_added_hydrogen_and_follow_feed_switch():
    config = Config(hydrogenSiteSaturation=True, schedule=[
        dict(hours=1, temperature=1095, pressure=20, flow=1),
        dict(hours=1, temperature=1095, pressure=30, flow=1, carrier="hydrogen", gasFraction=60),
    ])
    steps = process_steps(config)
    assert _saturating_site_fraction(steps[0].config) == 0
    assert _saturating_site_fraction(Config(carrier="hydrogen")) == 0
    final = _saturating_site_fraction(steps[-1].config)
    assert final == _saturating_site_fraction(steps[-2].config)
    assert final == _saturating_site_fraction(Config(hydrogenSiteSaturation=True, carrier="hydrogen", fraction=10))
    assert 0 < _saturating_site_fraction(Config(hydrogenSiteSaturation=True, carrier="hydrogen", fraction=80)) < final < 1
    for invalid in [dict(gas="propane"), dict(textureDensityCoupling=True),
                    dict(layout="single", couplingMode="two-scale")]:
        with pytest.raises(ValueError):
            Config(hydrogenSiteSaturation=True, **invalid)


def test_local_saturation_uses_generated_hydrogen_and_temperature():
    cfg = Config(fraction=100, hydrogenSiteSaturation="local")
    ethylene = np.full(3, 0.2)
    hydrogen = np.array([0., 1., 1.])
    scale = np.array([1., 1., 2.])
    factor = _ethylene_factor(cfg, ethylene, hydrogen, scale)
    assert 1 > factor[0] > factor[1] > factor[2] > 0
    # The feed model still reverts to the original ratio law on pure CH4.
    baseline = _ethylene_factor(Config(fraction=100), ethylene, hydrogen, scale)
    feed = _ethylene_factor(Config(fraction=100, hydrogenSiteSaturation=True), ethylene, hydrogen, scale)
    np.testing.assert_array_equal(baseline, feed)
    assert baseline[0] == 1
    with pytest.raises(ValueError):
        BenchmarkRunRequest(hydrogenSiteSaturation="unknown")


def test_deposit_volume_survives_texture_change_and_flip(monkeypatch):
    densities = iter([1.7, 2.1])
    monkeypatch.setattr("backend.cvi_sim.solver_coupled.texture_coupled_pyrocarbon_density",
                        lambda *args: np.full_like(args[0], next(densities)))
    segment = dict(hours=2, temperature=1070, pressure=20, flow=4)
    config = Config(layout="single", solverMode="axisymmetric", gridResolution="fast",
                    textureDensityCoupling=True, macroSteps=2, schedule=[segment, dict(segment, flip=True)])
    result = run_simulation(config)
    start, middle, end = result["frames"][::30]
    assert start["mean"] < middle["mean"] < end["mean"]
    filled = (middle["mean"] - start["mean"]) / 1.7 + (end["mean"] - middle["mean"]) / 2.1
    assert end["porosity"] == pytest.approx(start["porosity"] - 100 * filled, abs=1e-8)


@pytest.mark.parametrize("experimental", [False, True, "local"])
def test_seven_case_regression(monkeypatch, experimental):
    monkeypatch.setenv("CVI_BENCHMARK_SERIAL", "1")
    run = run_quantitative_benchmarks(BenchmarkRunRequest(
        includeFlowSensitivity=False, hydrogenSiteSaturation=experimental,
    ))
    assert run["hydrogenSiteSaturation"] == experimental
    if experimental:
        assert run["scorecard"] is None
        metrics = run["developmentMetrics"]
        assert metrics["worstRadialRMSE"]["value"] <= 0.10
        if experimental == "local":
            assert metrics["worstRadialRMSE"]["value"] <= 0.05
    else:
        assert run["scorecard"]["protocol"] == "CVI-7/1"
        assert run["developmentMetrics"] is None
        metrics = run["scorecard"]["metrics"]
    assert metrics["meanGainPct"]["value"] <= 9.25
    assert metrics["worstEndpointPct"]["value"] <= 20.5
    assert metrics["worstRadialRMSE"]["value"] <= 0.29
    assert metrics["worstCarbonPct"]["passed"] is True
    # Don't let a better average hide a regression on a single specimen.
    limits = {
        "benzinger1999-felt-i": 11.7, "benzinger1999-felt-ii": 19.0, "benzinger1999-felt-iii": 20.5,
        "tang2018-felt-transient": 5.5, "li2006-felt-h2-0kpa": 0.5,
        "li2006-felt-h2-4kpa": 4.2, "li2006-felt-h2-10kpa": 3.9,
    }
    assert {row["id"] for row in run["quantitativeCases"]} == set(limits)
    for row in run["quantitativeCases"]:
        error = row["error"]
        transient = error["transientMeanAbsDensityGainRelativePct"]
        value = transient if transient is not None else abs(error["densityGainRelativePct"])
        assert value <= limits[row["id"]], row["id"]
        if experimental and row["target"].get("radialDensityGcm3"):
            inner, outer = row["prediction"]["radialDensityProfile"]
            assert [inner["radiusMm"], outer["radiusMm"]] == [5, 15]
            # Pointwise ceilings supplement (not replace) the 0.10 RMSE target.
            assert max(abs(point["densityErrorGcm3"]) for point in (inner, outer)) < 0.11
            assert abs(inner["densityErrorGcm3"] - outer["densityErrorGcm3"]) < 0.10
            if experimental == "local":
                assert abs(inner["densityErrorGcm3"] - outer["densityErrorGcm3"]) < 0.05
            assert abs(error["porosityPointPct"]) < 2
        audit = row["prediction"]["audit"]
        assert abs(audit["solidInventoryDefectG"]) < 1e-6
        assert audit["byproductFormedG"] > 0
        assert audit["byproductOutletG"] == pytest.approx(audit["byproductFormedG"], rel=1e-3)
