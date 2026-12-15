import pytest
from pydantic import ValidationError

from backend.cvi_sim.calibration import MultiCalibrationRequest, fit_multi_parameters


def furnace(name, gain):
    return dict(runId=name, config={"hours": 1, "initialDensity": 0.2, "gridResolution": "standard"},
                points=[{"timeHours": 1, "massGainG": gain}])


def simulate(cfg, arrangement, cancel):
    gain = cfg.kineticScale
    density = cfg.initialDensity + gain / 10
    return {"config": cfg.model_dump(), "initialMass": 2, "volume": 10,
            "frames": [{"time": 1, "gain": gain, "mean": density,
                        "layerStats": [{"volume": 10, "mean": density}]}]}


def test_blind_run_is_not_used_for_fitting():
    training = furnace("second", 2)
    training["points"][0]["weight"] = 4
    req = MultiCalibrationRequest(**furnace("first", 1), trainingRuns=[training],
                                  fitActivationScale=False, fitPyrocarbonDensity=False, regWeight=0)
    result = fit_multi_parameters(req, simulate)
    assert result["parameters"]["kineticScale"] == pytest.approx(1.5, abs=1e-5)
    assert result["identifiable"]
    blind = dict(furnace("blind", 7), finalLayerDensities=[0.45])
    req2 = MultiCalibrationRequest(**{**req.model_dump(), "holdoutRuns": [blind]})
    scored = fit_multi_parameters(req2, simulate)
    assert scored["parameters"] == result["parameters"]
    assert scored["holdout"][0]["layerDensityRMSE"] == pytest.approx(0.1, abs=1e-5)
    assert scored["holdout"][0]["gridResolution"] == "standard"
    assert scored["holdout"][0]["meanAbsGainErrorPct"] > 75


def test_reject_duplicate_ids_and_suppress_unidentifiable_ci():
    with pytest.raises(ValidationError):
        MultiCalibrationRequest(**furnace("same", 1), holdoutRuns=[furnace("same", 1)])
    result = fit_multi_parameters(MultiCalibrationRequest(**furnace("one", 1)), simulate)
    assert result["jacobianRank"] == 1
    assert result["ci95"] is None
    assert result["calibratedConfig"]["kineticScaleSource"] == "manual"
