import base64

import numpy as np
import pytest

from backend.cvi_sim import li2008
from backend.cvi_sim.benchmarks import (
    BenchmarkRunRequest, _li_reactor_config, _li2008_reactor, run_quantitative_benchmarks,
)
from backend.cvi_sim.geometry import GAS, POROUS, SOLID_GRAPHITE


def test_experimental_markers_only_and_signed_depth_sampling():
    # Six rows over 50 mm: the 10 mm bands must split several cells.
    field = np.arange(6, dtype=np.float32)[:, None] + np.ones((6, 10), dtype=np.float32)
    stage = {"density": base64.b64encode(field.tobytes())}
    section = {"nx": 10, "ny": 6, "widthMm": 50, "heightMm": 50,
               "stageTimes": [30, 90], "stages": [stage, stage]}
    early = li2008._profile(section, 30)
    assert len(early["points"]) == 12
    assert {p["layer"] for p in early["points"]} == {1, 3, 4}
    assert [p["depthMm"] for p in early["points"][:4]] == [-15, -5, 5, 15]
    assert early["points"][0]["predictedDensityGcm3"] == pytest.approx(5 / 3)
    assert early["points"][-1]["predictedDensityGcm3"] == pytest.approx(16 / 3)
    assert early["topMinusBottom"]["targetGcm3"] == pytest.approx(0.0835)
    assert early["topMinusBottom"]["predictedGcm3"] == pytest.approx(11 / 3)
    late = li2008._profile(section, 90)
    assert late["topMinusBottom"]["targetGcm3"] == pytest.approx(-0.012)
    assert len(late["points"]) == 16
    assert late["points"][4]["targetDensityGcm3"] == 1.774
    with pytest.raises(ValueError):
        li2008._profile({**section, "stageTimes": [0, 120]}, 30)


@pytest.mark.parametrize("overrides", [{"fitSharedScale": True}, {"kineticScale": 1.1},
                                      {"surfaceActivationScale": 0.99}, {"hydrogenInhibitionScale": 1.2}])
def test_transfer_refuses_fitted_or_altered_scales(overrides):
    with pytest.raises(ValueError, match="Li 2008"):
        run_quantitative_benchmarks(BenchmarkRunRequest(includeLi2008=True, **overrides))


def test_transfer_stays_separate_even_for_an_incomplete_fixed_run():
    run = run_quantitative_benchmarks(BenchmarkRunRequest(
        caseIds=["benzinger1999-felt-i"], includeFlowSensitivity=False,
        includeLi2008=True, hydrogenSiteSaturation="local",
    ))
    assert len(run["quantitativeCases"]) == 1
    assert run["scorecard"] is run["developmentMetrics"] is None
    transfer = run["li2008Transfer"]
    assert transfer["boundary"] == "proxy"
    assert transfer["macroSteps"] == 8
    assert transfer["source"]["doi"] == "10.1016/j.compscitech.2007.07.007"
    low, high = transfer["cases"]
    assert low["flowSLM"] == pytest.approx(0.846)
    assert low["hotEquivalentVelocityMS"] > 1.2
    assert transfer["minIterations"] == 3
    assert low["speciesIterations"] == 8  # Local model already enforces this floor.
    assert high["initialDensityGcm3"] == pytest.approx(2 * low["initialDensityGcm3"])
    assert [len(row["curve"]["points"]) for row in (low, high)] == [6, 5]
    assert not high["profiles"]
    for group in (low["curve"], high["curve"], *low["profiles"]):
        err = np.array([p["predictedDensityGcm3"] - p["targetDensityGcm3"] for p in group["points"]])
        assert group["rmseGcm3"] == pytest.approx(np.sqrt(np.mean(err**2)))
        assert group["maxAbsErrorGcm3"] == pytest.approx(max(abs(err)))


@pytest.mark.parametrize("resolution", ["fast", "standard", "fine"])
@pytest.mark.parametrize("boundary,gap", [("sealed-2mm", 2), ("sealed-5mm", 5), ("sealed-2mm-fixed-flow", 2)])
def test_reference_ports_align_with_seals_and_preserve_felt(resolution, boundary, gap):
    base = _li_reactor_config(22.5, 0, 0.071).model_copy(update={
        "gridResolution": resolution, "temperature": 1368 - 273.15,
    })
    config, _, grid = _li2008_reactor(base, boundary)
    ring = grid.r_centers > 0.020
    assert np.array_equal(grid.inlet_mask[0], ring)
    assert np.array_equal(grid.outlet_mask[-1], ring)
    assert np.all(grid.region[:, ring] == GAS)
    assert np.all(grid.region[[0, -1]][:, ~ring] == SOLID_GRAPHITE)
    assert np.all(grid.region[grid.ny // 2, ~ring] == POROUS)
    assert np.sum(grid.vol * grid.porous_frac) == pytest.approx(np.pi * 0.020**2 * 0.040)
    assert grid.inlet_area == pytest.approx(np.pi * ((20 + gap)**2 - 20**2) * 1e-6)
    if boundary == "sealed-2mm-fixed-flow":
        assert config.flow == base.flow
    else:
        assert config.flow / 60000 * 101.325 / 22.5 * 1368 / 273.15 / grid.inlet_area == pytest.approx(0.45)


def test_isothermal_transfer_api_keeps_unscored_signed_contrast():
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    request = dict(caseIds=["benzinger1999-felt-i"], includeFlowSensitivity=False, gridResolution="fast",
                   includeLi2008=True, li2008Boundary="sealed-2mm", li2008MinIterations=16,
                   hydrogenSiteSaturation="local")
    assert client.post("/api/validation/run", json={**request, "li2008Boundary": "unknown"}).status_code == 422
    assert client.post("/api/validation/run", json={**request, "li2008MinIterations": 1000}).status_code == 422
    response = client.post("/api/validation/run", json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["scorecard"] is None and len(result["quantitativeCases"]) == 1
    transfer = result["li2008Transfer"]
    assert transfer["boundary"] == "sealed-2mm"
    assert transfer["minIterations"] == 16
    low, high = transfer["cases"]
    for row in (low, high):
        assert row["speciesIterations"] == 16
        assert row["flowSLM"] == pytest.approx(0.315918, abs=1e-6)
        assert row["hotEquivalentVelocityMS"] == pytest.approx(0.45)
        assert row["audit"]["maxAbsEnergyEquationDefectW"] is None
        assert row["audit"]["carbonImbalancePct"] < 1
    early, late = low["profiles"]
    assert early["topMinusBottom"]["predictedGcm3"] > 0
    assert late["topMinusBottom"]["predictedGcm3"] < 0
    assert early["topMinusBottom"]["errorGcm3"] == pytest.approx(
        early["topMinusBottom"]["predictedGcm3"] - 0.0835
    )
