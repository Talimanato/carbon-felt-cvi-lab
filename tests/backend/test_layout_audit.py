import math
from typing import get_args

import pytest

from backend.cvi_sim.benchmarks import BenchmarkRunRequest, run_quantitative_benchmarks
from backend.cvi_sim.config import Config, Layout
from examples.layout_audit import audit_layout, design_volume_cm3


def test_external_observations_are_not_scored():
    from fastapi.testclient import TestClient
    from backend.app import app

    catalog = TestClient(app).get("/api/validation/benchmarks").json()
    cases = catalog["quantitativeCases"]
    assert len(cases) == 7
    assert len({case["paper"] for case in cases}) == 3
    assert sum(len(case["target"].get("radialDensityGcm3", [])) for case in cases) == 6
    sources = {s["id"]: s["observations"] for s in catalog["contextualPapers"] if "observations" in s}
    blocks = sources["wang2021-needled-blocks"]
    assert len({(r["thicknessMm"], r["pressureKPa"], r["residenceTimeS"]) for r in blocks}) == 6
    assert all("openPorosityPct" in r and "finalTotalPorosityPct" not in r for r in blocks)
    assert [r["densityGcm3"] for r in sources["li2015-thermal-gradient"]] == [0.64, 0.98]
    stack = sources["goujard2004-channel-stack"]
    assert [r["meanRelativeDensity"] for r in stack] == [1.44, 1.19, 1.47, 1.47, 1.48]
    for source in sources:
        with pytest.raises(ValueError, match="未知文献基准"):
            run_quantitative_benchmarks(BenchmarkRunRequest(caseIds=[source]))


@pytest.mark.parametrize("layout", get_args(Layout))
def test_design_volume_uses_unmeshed_dimensions(layout):
    config = Config(layout=layout, diameter=500, loadingDiameter=80, thickness=20, layers=3,
                    tubeHeight=400, bore=50, channels=20, rings=2, columns=2, stagger=50)
    # cm: outer radius 20, ring pitch 10, radial gap 2; racks fit in an inscribed square.
    expected = {
        "single": math.pi * 20**2 * 2,
        "stack": math.pi * 20**2 * 6,
        "channel": math.pi * (20**2 - 10**2) * 6,
        "tube": math.pi * (20**2 - 18**2) * 40,
        "annular": math.pi * (9**2 - 1 + 20**2 - 11**2) * 6,
        "rack": 800 * 0.8**2 * 6,
        "staggered": 800 * 0.8**2 * 6 * 2 / 2.5,
    }
    assert design_volume_cm3(config) == pytest.approx(expected[layout])


def test_layout_audit_checks_layer_inventory_not_experimental_accuracy():
    row = audit_layout(Config(layout="staggered", gridResolution="fast", macroSteps=2,
                              hours=1, hydrogenSiteSaturation="local"))
    assert row["solver"] == "3d"
    assert len(row["layerDensitiesGcm3"]) == 5
    assert all(row["checks"].values())
    assert row["volumeBiasPct"] == pytest.approx(100 * (row["resolvedVolumeCm3"] / row["designVolumeCm3"] - 1))
