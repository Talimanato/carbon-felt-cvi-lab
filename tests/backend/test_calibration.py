import pytest

import backend.cvi_sim.calibration as calibration_module
from backend.cvi_sim.calibration import (
    CalibrationPoint,
    CalibrationRequest,
    fit_kinetic_scale,
    simulation_validation_metadata,
)
from backend.cvi_sim.config import Config, KINETIC_MODEL_VERSION


def fake_sim_runner(cfg, arrangement, cancel_event):
    # Exact linear surrogate for inverse-estimator verification: at 40 h the mass gain
    # is 20 g per unit kineticScale; density follows the fixed felt volume.
    volume = 1000.0
    initial_density = cfg.initialDensity
    frames = []
    for idx in range(61):
        t = cfg.hours * idx / 60.0
        gain = cfg.kineticScale * 0.5 * t
        frames.append({
            "time": t,
            "gain": gain,
            "mean": initial_density + gain / volume,
            "uniformity": 100.0,
            "porosity": 80.0,
        })
    return {
        "frames": frames,
        "volume": volume,
        "initialMass": initial_density * volume,
        "config": cfg.model_dump(),
    }


def test_calibration_recovers_known_linear_kinetic_scale():
    req = CalibrationRequest(
        config=Config(hours=40.0, gridResolution="fast", macroSteps=2),
        points=[
            CalibrationPoint(timeHours=20.0, massGainG=20.0),
            CalibrationPoint(timeHours=40.0, massGainG=40.0),
        ],
        maxEvaluations=3,
    )
    out = fit_kinetic_scale(req, sim_runner=fake_sim_runner)
    assert out["kineticScale"] == pytest.approx(2.0, abs=1e-3)
    assert out["meanRelativeErrorPct"] < 1.0
    assert out["quality"] == "narrow-window-calibrated"
    assert len(out["evaluations"]) <= 3
    assert out["calibratedConfig"]["kineticScale"] == pytest.approx(2.0, abs=1e-3)
    assert out["calibratedConfig"]["kineticScaleSource"] == "calibrated"


def test_density_and_relative_gain_points_are_converted_to_mass_gain():
    req = CalibrationRequest(
        config=Config(hours=40.0, initialDensity=0.2, gridResolution="fast", macroSteps=2),
        points=[
            CalibrationPoint(timeHours=40.0, meanDensity=0.24),
            CalibrationPoint(timeHours=20.0, relativeMassGainPct=10.0),
        ],
        maxEvaluations=3,
    )
    out = fit_kinetic_scale(req, sim_runner=fake_sim_runner)
    assert out["points"][0]["observedMassGainG"] == pytest.approx(40.0)
    assert out["points"][1]["observedMassGainG"] == pytest.approx(20.0)
    assert out["kineticScale"] == pytest.approx(2.0, abs=1e-3)


def test_validation_metadata_distinguishes_nominal_manual_and_calibrated():
    nominal = simulation_validation_metadata(Config())
    manual = simulation_validation_metadata(Config(kineticScale=1.4))
    calibrated = simulation_validation_metadata(Config(kineticScale=1.0, kineticScaleSource="calibrated", kineticScaleModelVersion=KINETIC_MODEL_VERSION))
    assert nominal["quantitativeStatus"] == "uncalibrated-nominal-model"
    assert manual["quantitativeStatus"] == "manual-adjusted-unvalidated"
    assert calibrated["quantitativeStatus"] == "single-factor-calibrated"
    assert "趋势" in nominal["accuracyStatement"]


def zero_gain_runner(cfg, arrangement, cancel_event):
    return {
        "frames": [{"time": 0.0, "gain": 0.0, "mean": cfg.initialDensity, "uniformity": 100.0, "porosity": 90.0},
                   {"time": cfg.hours, "gain": 0.0, "mean": cfg.initialDensity, "uniformity": 100.0, "porosity": 90.0}],
        "volume": 1000.0,
        "initialMass": cfg.initialDensity * 1000.0,
        "config": cfg.model_dump(),
    }


def test_tiny_positive_target_missed_by_model_is_not_rated_calibrated():
    req = CalibrationRequest(
        config=Config(hours=10.0, gridResolution="fast", macroSteps=2),
        points=[CalibrationPoint(timeHours=10.0, massGainG=1.0)],
        maxEvaluations=3,
    )
    out = fit_kinetic_scale(req, sim_runner=zero_gain_runner)
    assert abs(out["points"][0]["relativeErrorPct"]) == pytest.approx(100.0)
    assert out["quality"] == "poor-fit-do-not-use-quantitatively"


def test_unresolved_felt_volume_fails_instead_of_zero_error_fit():
    def empty_runner(cfg, arrangement, cancel_event):
        sim = zero_gain_runner(cfg, arrangement, cancel_event)
        sim["volume"] = 0.0
        sim["initialMass"] = 0.0
        return sim

    req = CalibrationRequest(
        config=Config(hours=10.0, gridResolution="fast", macroSteps=2),
        points=[CalibrationPoint(timeHours=10.0, meanDensity=0.3)],
        maxEvaluations=3,
    )
    with pytest.raises(ValueError, match="未解析到有效碳毡体积"):
        fit_kinetic_scale(req, sim_runner=empty_runner)


def nonlinear_saturating_runner(cfg, arrangement, cancel_event):
    frames = []
    for idx in range(41):
        t = cfg.hours * idx / 40.0
        gain = cfg.kineticScale / (cfg.kineticScale + 0.5) * 0.5 * t
        frames.append({"time": t, "gain": gain, "mean": cfg.initialDensity + gain / 1000.0, "uniformity": 100.0, "porosity": 80.0})
    return {"frames": frames, "volume": 1000.0, "initialMass": cfg.initialDensity * 1000.0, "config": cfg.model_dump()}


def test_multipoint_inverse_minimizes_squared_error_without_signed_cancellation():
    # Both target points are generated exactly at kineticScale=2 by the saturating surrogate.
    # A signed-error root finder can cancel opposite residuals; the optimizer must instead reduce
    # the positive squared-error objective enough to remain inside the calibrated quality band.
    req = CalibrationRequest(
        config=Config(hours=40.0, gridResolution="fast", macroSteps=2),
        points=[CalibrationPoint(timeHours=20.0, massGainG=8.0), CalibrationPoint(timeHours=40.0, massGainG=16.0)],
        maxEvaluations=6,
    )
    out = fit_kinetic_scale(req, sim_runner=nonlinear_saturating_runner)
    first_cost = out["evaluations"][0]["cost"]
    assert out["objective"] < first_cost
    assert out["quality"] == "narrow-window-calibrated"
    assert 1.5 < out["kineticScale"] < 3.0


def test_low_scale_nonlinear_curve_is_bracketed_and_calibrated():
    true_scale = 0.3
    target_factor = true_scale / (true_scale + 0.5)
    req = CalibrationRequest(
        config=Config(hours=40.0, gridResolution="fast", macroSteps=2),
        points=[
            CalibrationPoint(timeHours=20.0, massGainG=target_factor * 10.0),
            CalibrationPoint(timeHours=40.0, massGainG=target_factor * 20.0),
        ],
        maxEvaluations=6,
    )
    out = fit_kinetic_scale(req, sim_runner=nonlinear_saturating_runner)
    assert out["quality"] == "narrow-window-calibrated"
    assert 0.2 < out["kineticScale"] < 0.6
    assert any(ev["scale"] < 0.5 for ev in out["evaluations"])


def test_fast_surrogate_falls_back_when_coarse_grid_misses_felt(monkeypatch):
    monkeypatch.setattr(
        calibration_module,
        "_resolved_porous_volume_m3",
        lambda cfg, arrangement: 0.0 if cfg.gridResolution == "fast" else 1.0e-5,
    )
    req = CalibrationRequest(
        config=Config(hours=40.0, gridResolution="fast", macroSteps=8),
        points=[CalibrationPoint(timeHours=40.0, massGainG=40.0)],
        maxEvaluations=3,
    )
    out = fit_kinetic_scale(req, sim_runner=fake_sim_runner)
    assert out["inverseGridResolution"] == "standard"
    assert out["calibratedConfig"]["gridResolution"] == "standard"
    assert out["calibratedConfig"]["macroSteps"] == 8
    assert any("自动改用 standard" in warning for warning in out["warnings"])


def test_literature_benchmark_endpoint_and_kinetic_validation():
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    resp = client.get("/api/validation/benchmarks")
    assert resp.status_code == 200
    payload = resp.json()
    assert any(b["id"] == "benzinger1999-methane-felt-envelope" for b in payload["benchmarks"])
    assert "不是完整原始数据复现" in payload["note"]

    bad = client.post("/api/calibrate", json={
        "config": {},
        "points": [{"timeHours": 10.0, "massGainG": 1.0, "meanDensity": 0.3}],
    })
    assert bad.status_code == 422


def test_calibration_accepts_high_density_allowed_by_pyrocarbon_density():
    from backend.cvi_sim.calibration import CalibrationPoint, CalibrationRequest
    from backend.cvi_sim.config import Config

    cfg = Config(initialDensity=0.1, fiberDensity=2.3, pyrocarbonDensity=2.25)
    req = CalibrationRequest(config=cfg, points=[CalibrationPoint(timeHours=10.0, meanDensity=2.11)])
    assert req.points[0].meanDensity == 2.11


def test_calibration_rejects_density_above_texture_cap():
    from backend.cvi_sim.calibration import CalibrationPoint, CalibrationRequest
    from backend.cvi_sim.config import Config

    cfg = Config(initialDensity=0.2, fiberDensity=1.8, pyrocarbonDensity=2.1)
    with pytest.raises(ValueError, match="致密化上限"):
        CalibrationRequest(config=cfg, points=[CalibrationPoint(timeHours=10.0, meanDensity=2.15)])


def test_calibration_rejects_density_above_closed_porosity_cap():
    from backend.cvi_sim.calibration import CalibrationPoint, CalibrationRequest
    from backend.cvi_sim.config import Config
    from backend.cvi_sim.materials import EPS_CLOSED

    cfg = Config(initialDensity=0.1, fiberDensity=2.3, pyrocarbonDensity=2.25)
    eps0 = 1.0 - cfg.initialDensity / cfg.fiberDensity
    cap = cfg.initialDensity + cfg.pyrocarbonDensity * (eps0 - EPS_CLOSED)
    CalibrationRequest(config=cfg, points=[CalibrationPoint(timeHours=10.0, meanDensity=cap)])
    with pytest.raises(ValueError, match="残余孔隙率"):
        CalibrationRequest(config=cfg, points=[CalibrationPoint(timeHours=10.0, meanDensity=cap + 0.01)])
