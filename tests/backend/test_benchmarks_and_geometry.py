import math

import pytest

from backend.cvi_sim import benchmarks
from backend.cvi_sim.benchmarks import BenchmarkRunRequest, benzinger_arrangement, run_quantitative_benchmarks
from backend.cvi_sim.config import Config, generate_arrangement
from backend.cvi_sim.geometry import SOLID_GRAPHITE, build_3d_grid, is_axisymmetric_case


def test_auto_mode_does_not_erase_nonaxisymmetric_support_hardware():
    cfg = Config(layout="stack", layers=1, hours=1, macroSteps=2, gridResolution="fast")
    arrangement = generate_arrangement(cfg)
    assert any(obj.kind == "post" for obj in arrangement)
    assert not is_axisymmetric_case(cfg, arrangement)


def test_3d_backend_voxelizes_grate_trays_as_solid_flow_obstacles():
    cfg = Config(layout="stack", layers=1, hours=1, macroSteps=2, gridResolution="fast", solverMode="3d")
    grid = build_3d_grid(cfg)
    assert int((grid.region == SOLID_GRAPHITE).sum()) > 40
    assert float(grid.solid_frac.sum()) > 100.0


def test_benzinger_specimen_geometry_is_explicitly_small_scale():
    arrangement = benzinger_arrangement()
    assert arrangement[0].diameter == pytest.approx(36.0)
    assert arrangement[0].thickness == pytest.approx(20.0)
    expected_cm3 = math.pi * 1.8**2 * 2.0
    assert expected_cm3 == pytest.approx(20.36, abs=0.01)


def test_shared_literature_scale_uses_all_endpoint_cases(monkeypatch):
    def fake_runner(config, arrangement):
        # Synthetic truth: porosity falls linearly with kinetic scale; the best shared
        # coefficient is near 0.5 for all three cases, with different target offsets.
        target_eps = 0.1902 if config.pressure == 30.0 else (0.1453 if config.carrier == "hydrogen" else 0.1987)
        eps = max(0.08, target_eps + (config.kineticScale - 0.5) * 0.2)
        density = 2.1 * (1.0 - eps)
        return {
            "solverModeUsed": "axisymmetric",
            "frames": [{"porosity": eps * 100.0, "mean": density, "gain": 100.0 * config.kineticScale}],
        }

    monkeypatch.setattr(benchmarks, "run_simulation", fake_runner)
    result = run_quantitative_benchmarks(
        BenchmarkRunRequest(gridResolution="fast", macroSteps=2, fitSharedScale=True)
    )
    assert result["sharedScaleFitted"] is True
    assert result["kineticScale"] == pytest.approx(0.5)
    assert len(result["quantitativeCases"]) == 3
    assert len(result["scaleTrials"]) == 5
    assert result["timeScaleStatus"] in {
        "endpoint-time-scale-close-under-proxy",
        "endpoint-time-scale-moderate-proxy",
        "endpoint-time-scale-not-validated",
    }


def test_vertical_tube_layout_volume_and_solver_mode_are_three_dimensional():
    cfg = Config(
        layout="tube", diameter=1300.0, height=900.0, loadingDiameter=91.0,
        thickness=30.0, tubeHeight=560.0, gridResolution="fast", solverMode="3d",
        hours=1.0, macroSteps=2,
    )
    arrangement = generate_arrangement(cfg)
    felt = next(obj for obj in arrangement if obj.role == "porous")
    assert felt.height == pytest.approx(560.0)
    assert felt.diameter == pytest.approx(1183.0)
    assert felt.innerDiameter == pytest.approx(1123.0)
    assert not is_axisymmetric_case(cfg, arrangement)
    tray = next(obj for obj in arrangement if obj.kind == "tray")
    assert tray.diameter > felt.diameter

    grid = build_3d_grid(cfg, arrangement)
    volume_mm3 = float((grid.porous_frac * grid.cell_vol).sum()) * 1e9
    theoretical = math.pi * ((felt.diameter / 2) ** 2 - (felt.innerDiameter / 2) ** 2) * felt.height
    assert volume_mm3 == pytest.approx(theoretical, rel=0.08)
