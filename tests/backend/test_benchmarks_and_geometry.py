import math

import pytest
import numpy as np

from backend.cvi_sim import benchmarks
from backend.cvi_sim.benchmarks import BenchmarkRunRequest, benzinger_arrangement, run_quantitative_benchmarks
from backend.cvi_sim.config import ArrangementObject, Config, generate_arrangement
from backend.cvi_sim.geometry import GAS, GRATE, HEATER, POROUS, SOLID_GRAPHITE, SUSCEPTOR, build_3d_grid, build_axisymmetric_grid, is_axisymmetric_case


def test_auto_mode_does_not_erase_nonaxisymmetric_support_hardware():
    cfg = Config(layout="stack", layers=1, hours=1, macroSteps=2, gridResolution="fast")
    arrangement = generate_arrangement(cfg)
    assert any(obj.kind == "post" for obj in arrangement)
    assert not is_axisymmetric_case(cfg, arrangement)


def test_3d_backend_homogenizes_grate_trays_without_erasing_posts():
    cfg = Config(layout="stack", layers=1, hours=1, macroSteps=2, gridResolution="fast", solverMode="3d")
    grid = build_3d_grid(cfg)
    assert int((grid.region == GRATE).sum()) >= 40
    assert int((grid.region == SOLID_GRAPHITE).sum()) > 0
    assert float(grid.solid_frac.sum()) > 100.0


def test_three_spoke_tray_without_a_bore_has_no_extra_diametral_spoke():
    from backend.cvi_sim.geometry import _horizontal_mask_3d

    tray = ArrangementObject(
        id="three-spokes", kind="tray", shape="grate-disc", role="solid", material="graphite",
        x=0, y=0, z=0, diameter=100, thickness=5, spokes=3, barWidth=9,
    )
    coverage = _horizontal_mask_3d(tray, np.array([[25.0, -25.0]]), np.zeros((1, 2)), Config(), 5)
    assert coverage[0, 0] > 0
    assert coverage[0, 1] == 0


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
        # Same porosity-to-density basis as the benchmark target: only the closed
        # pore volume is filled with 2.10 g/cm3 pyrocarbon on top of the fiber mass.
        density = config.initialDensity + benchmarks.RHO_PYC * (0.88 - eps)
        return {
            "solverModeUsed": "axisymmetric",
            "frames": [{"porosity": eps * 100.0, "mean": density, "gain": 100.0 * config.kineticScale}],
        }

    monkeypatch.setattr(benchmarks, "run_simulation", fake_runner)
    result = run_quantitative_benchmarks(
        BenchmarkRunRequest(caseIds=["benzinger1999-felt-i", "benzinger1999-felt-ii", "benzinger1999-felt-iii"], gridResolution="fast", macroSteps=2, fitSharedScale=True)
    )
    assert result["sharedScaleFitted"] is True
    assert result["kineticScale"] == pytest.approx(0.5)
    assert len(result["quantitativeCases"]) == 3
    assert len(result["scaleTrials"]) >= 7
    assert any(t["kineticScale"] == pytest.approx(0.5) for t in result["scaleTrials"])
    assert result["timeScaleStatus"] in {
        "endpoint-time-scale-close-under-proxy",
        "endpoint-time-scale-moderate-proxy",
        "endpoint-time-scale-not-validated",
    }


def test_annular_heater_wall_preserves_open_bore():
    cfg = Config(diameter=45.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=1.0, macroSteps=2, gridResolution="fast", solverMode="3d")
    wall = ArrangementObject(
        id="wall", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=44.5, innerDiameter=42.5, height=80.0,
    )
    grid = build_3d_grid(cfg, [wall])
    assert int((grid.region == HEATER).sum()) > 0
    center_ix = int(np.argmin(np.abs(grid.x_centers)))
    center_iz = int(np.argmin(np.abs(grid.z_centers)))
    mid_y = grid.region.shape[1] // 2
    assert grid.region[center_iz, mid_y, center_ix] == GAS


def test_annular_heater_wall_is_closed_in_horizontal_plane():
    from collections import deque

    cfg = Config(diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="standard", solverMode="3d")
    wall = ArrangementObject(
        id="closed-wall", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=60.0, innerDiameter=58.0, height=60.0,
    )
    grid = build_3d_grid(cfg, [wall])
    iy = grid.region.shape[1] // 2
    passable = grid.region[:, iy, :] == GAS
    nz, nx = passable.shape
    center = (nz // 2, nx // 2)
    seen = np.zeros_like(passable)
    queue = deque([center])
    seen[center] = True
    while queue:
        iz, ix = queue.popleft()
        for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jz, jx = iz + dz, ix + dx
            if 0 <= jz < nz and 0 <= jx < nx and passable[jz, jx] and not seen[jz, jx]:
                seen[jz, jx] = True
                queue.append((jz, jx))
    xs = (np.arange(nx) + 0.5) * cfg.diameter / nx - cfg.diameter / 2.0
    zs = (np.arange(nz) + 0.5) * cfg.diameter / nz - cfg.diameter / 2.0
    pz, px = np.meshgrid(zs, xs, indexing="ij")
    assert not np.any(seen & (np.hypot(px, pz) > 30.0))


def test_small_induction_furnace_keeps_susceptor_inside_wall():
    cfg = Config(
        diameter=30.0, height=100.0, layout="single", layers=1, thickness=20.0,
        heatingMode="induction", gridResolution="fast", solverMode="3d", hours=0.0, macroSteps=2,
    )
    grid = build_3d_grid(cfg)
    assert int((grid.region == SUSCEPTOR).sum()) > 0


def test_tang_holder_bottom_is_not_deleted_by_felt_on_fast_grid():
    cfg = Config(diameter=50.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="fast", solverMode="3d")
    from backend.cvi_sim.benchmarks import tang_arrangement
    grid = build_3d_grid(cfg, tang_arrangement(cfg))
    assert int((grid.region == SOLID_GRAPHITE).sum()) > 80


def test_blocked_inlet_fails_instead_of_reporting_zero_feed_convergence():
    from backend.cvi_sim.solver_coupled import run_simulation
    cfg = Config(diameter=80.0, height=80.0, layout="single", layers=1, thickness=20.0, gridResolution="fast", solverMode="3d", hours=0.01, macroSteps=2)
    blocker = ArrangementObject(
        id="bottom-block", kind="baffle", shape="box", role="solid", material="graphite",
        x=0.0, y=-40.0, z=0.0, width=78.0, depth=78.0, height=5.0,
    )
    with pytest.raises(ValueError, match="进气口完全"):
        run_simulation(cfg, [blocker])


def test_porous_media_at_inlet_is_permeable_not_treated_as_blocked():
    cfg = Config(diameter=80.0, height=80.0, layout="single", layers=1, thickness=65.0, gridResolution="fast", solverMode="3d", hours=0.0, macroSteps=2)
    grid = build_3d_grid(cfg)
    assert int(grid.inlet_mask.sum()) > 0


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


def test_fiber_radius_controls_surface_area_per_volume():
    import numpy as np
    from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties, felt_surface_area

    eps = np.array([[0.929]])
    T = np.array([[1373.15]])
    gas = mixture_gas_properties(T, 20000.0, "methane", "nitrogen", 100.0)
    coarse = felt_microstructure(eps, 0.929, T, gas, "methane", 4.5e-6)
    fine = felt_microstructure(eps, 0.929, T, gas, "methane", 2.25e-6)
    assert fine.s_v[0, 0] == pytest.approx(2.0 * coarse.s_v[0, 0], rel=0.02)
    assert fine.kappa[0, 0] < coarse.kappa[0, 0]
    assert Config(fiberRadiusUm=2.25).fiberRadiusUm == pytest.approx(2.25)


def test_axisymmetric_vertical_tube_preserves_full_height_and_samples_radial_wall():
    cfg = Config(
        layout="tube", diameter=1300.0, height=900.0, loadingDiameter=91.0,
        thickness=30.0, tubeHeight=560.0, solverMode="axisymmetric",
        gridResolution="fast", hours=1.0, macroSteps=2, flow=12.0,
    )
    arrangement = generate_arrangement(cfg)
    grid = build_axisymmetric_grid(cfg, arrangement)
    felt = next(obj for obj in arrangement if obj.role == "porous")
    volume_mm3 = float((grid.porous_frac * grid.vol).sum()) * 1e9
    theoretical = math.pi * ((felt.diameter / 2) ** 2 - (felt.innerDiameter / 2) ** 2) * felt.height
    assert volume_mm3 == pytest.approx(theoretical, rel=1e-6)

    from backend.cvi_sim.solver_coupled import run_simulation
    from backend.cvi_sim.solver_coupled import run_simulation
    ideal_axisymmetric = [obj for obj in arrangement if obj.role == "porous"]
    result = run_simulation(cfg, ideal_axisymmetric)
    profile = result["thicknessProfiles"][-1]
    assert len(profile["positions"]) >= 2
    assert len(profile["positions"]) == len(profile["densities"]) == len(profile["thiele"])


def test_shifted_vertical_tube_profile_samples_object_height_not_furnace_midplane():
    from backend.cvi_sim.solver_coupled import run_simulation
    for solver in ("axisymmetric", "3d"):
        cfg = Config(
            layout="tube", diameter=1300.0, height=900.0, loadingDiameter=91.0,
            thickness=30.0, tubeHeight=560.0, solverMode=solver,
            gridResolution="fast", hours=0.0, macroSteps=2, flow=12.0,
        )
        arrangement = [obj for obj in generate_arrangement(cfg) if obj.role == "porous"]
        for obj in arrangement:
            obj.y = 100.0
        result = run_simulation(cfg, arrangement)
        assert result["thicknessProfiles"][-1]["positions"]
        assert result["thicknessProfiles"][-1]["densities"]


def test_flow_sensitivity_range_includes_nominal_prediction(monkeypatch):
    def fake_runner(config, arrangement):
        eps = 0.20 - 0.01 * (config.flow / 10.0)
        return {
            "solverModeUsed": "axisymmetric",
            "frames": [{"porosity": eps * 100.0, "mean": 2.1 * (1.0 - eps), "gain": 100.0}],
        }

    monkeypatch.setattr(benchmarks, "run_simulation", fake_runner)
    result = run_quantitative_benchmarks(
        BenchmarkRunRequest(caseIds=["benzinger1999-felt-i"], gridResolution="fast", macroSteps=2, fitSharedScale=False)
    )
    case = result["flowSensitivity"]["cases"][0]
    factors = [row["flowMultiplier"] for row in case["factorResults"]]
    assert 1.0 in factors
    nominal = next(row["finalPorosityPct"] for row in case["factorResults"] if row["flowMultiplier"] == 1.0)
    assert min(case["finalPorosityRangePct"]) <= nominal <= max(case["finalPorosityRangePct"])


def test_tang_flow_sensitivity_uses_actual_half_flow(monkeypatch):
    seen_flows = []

    def fake_runner(config, arrangement):
        seen_flows.append(config.flow)
        return {
            "solverModeUsed": "3d",
            "frames": [{"time": 0.0, "porosity": 93.0, "mean": 0.12, "gain": 0.0}, {"time": 120.0, "porosity": 24.0, "mean": 1.66, "gain": 1.0}],
        }

    monkeypatch.setattr(benchmarks, "run_simulation", fake_runner)
    run_quantitative_benchmarks(
        BenchmarkRunRequest(caseIds=["tang2018-felt-transient"], gridResolution="fast", macroSteps=2, fitSharedScale=False)
    )
    assert min(seen_flows) == pytest.approx(0.25)
    assert max(seen_flows) == pytest.approx(0.75)


def test_eccentric_ports_are_three_dimensional_and_custom_sensors_are_used():
    cfg = Config(route="bottom", inletX=100.0, outletZ=-80.0, gridResolution="fast", solverMode="auto", sensorLayout="custom")
    arrangement = generate_arrangement(cfg)
    assert not is_axisymmetric_case(cfg, arrangement)
    grid = build_3d_grid(cfg, arrangement)
    assert int(grid.inlet_mask.sum()) > 0
    assert int(grid.outlet_mask.sum()) > 0

    from backend.cvi_sim.solver_coupled import _evaluate_sensors
    readings = _evaluate_sensors(cfg, lambda x, y, z: (1000.0, 10.0, 0.1, 1.0))
    labels = {row["label"] for row in readings}
    assert {"自定义1", "自定义2", "自定义3"}.issubset(labels)
    assert any(row["x"] == pytest.approx(cfg.sensor1X) for row in readings)


def test_editable_axial_openings_map_to_independent_clamped_end_face_masks():
    cfg = Config(route="top", gridResolution="fast", inletX=290, inletOpeningMm=100,
                 outletZ=-75, outletOpeningMm=40)
    grid = build_3d_grid(cfg, [])
    zz, xx = np.meshgrid(grid.z_centers * 1000, grid.x_centers * 1000, indexing="ij")
    expected_inlet = np.hypot(xx - 200, zz) <= 100
    expected_outlet = np.hypot(xx, zz + 75) <= 40
    np.testing.assert_array_equal(grid.inlet_mask[:, -1, :], expected_inlet)
    np.testing.assert_array_equal(grid.outlet_mask[:, 0, :], expected_outlet)
    assert grid.inlet_mask.sum() == expected_inlet.sum() > grid.outlet_mask.sum() == expected_outlet.sum() > 0


def test_side_port_uses_wall_faces_and_does_not_bypass_an_occluding_fixture():
    cfg = Config(route="side", gridResolution="fast", inletOpeningMm=60, inletY=120)
    open_grid = build_3d_grid(cfg, [])
    zs, ys, xs = np.where(open_grid.inlet_mask)
    assert len(xs) > 0
    assert np.all(np.abs(open_grid.y_centers[ys] * 1000 - 120) <= 60)
    assert np.all(np.abs(open_grid.z_centers[zs] * 1000) <= 60)
    blocker = ArrangementObject(
        id="side-baffle", kind="baffle", shape="box", role="solid", material="graphite",
        x=-280, y=120, z=0, width=40, height=160, depth=150,
    )
    blocked_grid = build_3d_grid(cfg, [blocker])
    assert np.all(blocked_grid.region[zs, ys, xs] == SOLID_GRAPHITE)
    assert not np.any(blocked_grid.inlet_mask)
    np.testing.assert_array_equal(open_grid.outlet_mask, blocked_grid.outlet_mask)


def test_named_measurements_round_trip_and_keep_their_sampling_coordinates():
    from backend.cvi_sim.solver_coupled import _evaluate_sensors

    point = {"label": " 芯部 ", "x": -70, "y": 40, "z": 25}
    cfg = Config(sensorLayout="points", sensorPoints=[point])
    restored = Config.model_validate_json(cfg.model_dump_json())
    temperature, *_ = _evaluate_sensors(restored, lambda x, y, z: (1000 + x + y + z, 10, 0.1, 1))
    assert temperature["label"] == "芯部"
    assert (temperature["x"], temperature["y"], temperature["z"]) == (-70, 40, 25)
    assert temperature["truth"] == 995
    with pytest.raises(ValueError, match="名称须唯一"):
        Config(sensorLayout="points", sensorPoints=[point, {**point, "label": "芯部"}])
    with pytest.raises(ValueError, match="超出炉膛"):
        Config(sensorLayout="points", sensorPoints=[{**point, "x": 300}])


def test_tube_subgrid_profile_and_effectiveness_are_reported():
    from backend.cvi_sim.solver_coupled import run_simulation
    cfg = Config(layout="tube", solverMode="3d", gridResolution="fast", macroSteps=2, hours=1.0)
    result = run_simulation(cfg)
    profile = result["thicknessProfiles"][-1]
    assert len(profile["positions"]) >= 5
    assert profile.get("model") == "thin-shell-subgrid-first-order"
    assert max(profile["densities"]) >= min(profile["densities"])
    effectiveness = result["frames"][-1]["diagnostics"]["meanSubgridEffectiveness"]
    assert 0.0 < effectiveness <= 1.0
    assert len(result["voxel"]["c5StagesB64"]) >= 2
    assert "c5" in result["slice2d"]["stages"][-1]


def test_tang_microstructure_surface_area_and_diffusivity_are_literature_consistent():
    import numpy as np
    from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties, felt_surface_area

    temp = np.array([1343.0])
    gas = mixture_gas_properties(temp, 30000.0, "methane", "nitrogen", 100.0)
    initial = felt_microstructure(np.array([0.93]), 0.93, temp, gas, "methane", 6.5e-6)
    mid = felt_microstructure(np.array([0.48]), 0.93, temp, gas, "methane", 6.5e-6)
    dense = felt_microstructure(np.array([0.10]), 0.93, temp, gas, "methane", 6.5e-6)

    # Tang 2018 Fig. 3: random felt S/V is O(2e4 m^-1) initially, rises only
    # modestly during densification, then collapses as fibers coalesce.
    assert 1.5e4 < initial.s_v[0] < 3.0e4
    assert initial.s_v[0] < mid.s_v[0] < 5.0e4
    assert dense.s_v[0] < mid.s_v[0]
    geom_initial = float(felt_surface_area(np.array([0.93]), 0.93, 6.5e-6)[0][0])
    geom_mid = float(felt_surface_area(np.array([0.48]), 0.93, 6.5e-6)[0][0])
    geom_dense = float(felt_surface_area(np.array([0.10]), 0.93, 6.5e-6)[0][0])
    assert geom_mid / geom_initial == pytest.approx(1.71, abs=0.12)
    assert geom_dense / geom_initial == pytest.approx(0.77, abs=0.10)

    # Tang 2018 Fig. 6: effective methane diffusivity is roughly 8e-4 m²/s at
    # 93% porosity and 1-2.5e-4 m²/s near 48% porosity at 1343 K/30 kPa.
    assert 6.0e-4 < initial.d_eff[0][0] < 1.1e-3
    assert 1.0e-4 < mid.d_eff[0][0] < 2.8e-4


def test_grate_tray_at_inlet_remains_a_permeable_port():
    cfg = Config(diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="fast", solverMode="3d")
    tray = ArrangementObject(
        id="bottom-grate", kind="tray", shape="grate-disc", role="solid", material="graphite",
        x=0.0, y=-50.0, z=0.0, diameter=70.0, thickness=3.0,
    )
    grid = build_3d_grid(cfg, [tray])
    assert int((grid.region[:, 0, :] == GRATE).sum()) > 0
    assert int(grid.inlet_mask.sum()) > 0


def test_baffle_felt_overlap_is_independent_of_arrangement_order():
    cfg = Config(diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="fast", solverMode="3d")
    felt = ArrangementObject(
        id="felt", kind="felt", shape="box", role="porous", material="carbon-felt",
        x=0.0, y=0.0, z=0.0, width=30.0, depth=20.0, height=30.0,
    )
    baffle = ArrangementObject(
        id="side-baffle", kind="baffle", shape="box", role="solid", material="graphite",
        x=12.0, y=0.0, z=0.0, width=4.0, depth=20.0, height=30.0,
    )
    first = build_3d_grid(cfg, [felt, baffle])
    reversed_grid = build_3d_grid(cfg, [baffle, felt])
    np.testing.assert_array_equal(first.region, reversed_grid.region)
    np.testing.assert_allclose(first.porous_frac, reversed_grid.porous_frac)
    assert int((first.region == SOLID_GRAPHITE).sum()) > 0


def test_narrow_annular_heater_keeps_centerline_bore_open():
    cfg = Config(diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="fast", solverMode="3d")
    wall = ArrangementObject(
        id="narrow-heater", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=10.0, innerDiameter=6.0, height=60.0,
    )
    grid = build_3d_grid(cfg, [wall])
    center_ix = int(np.argmin(np.abs(grid.x_centers)))
    center_iz = int(np.argmin(np.abs(grid.z_centers)))
    mid_y = grid.region.shape[1] // 2
    bore_pos = (center_iz, center_ix)
    assert grid.region[bore_pos[0], mid_y, bore_pos[1]] == GAS
    from collections import deque
    passable = grid.region[:, mid_y, :] == GAS
    seen = np.zeros_like(passable)
    queue = deque([bore_pos])
    seen[bore_pos] = True
    while queue:
        iz, ix = queue.popleft()
        for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jz, jx = iz + dz, ix + dx
            if 0 <= jz < passable.shape[0] and 0 <= jx < passable.shape[1] and passable[jz, jx] and not seen[jz, jx]:
                seen[jz, jx] = True
                queue.append((jz, jx))
    assert not (seen[0].any() or seen[-1].any() or seen[:, 0].any() or seen[:, -1].any())


def test_zero_inner_diameter_annular_heater_is_filled_not_hollow():
    cfg = Config(diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="fast", solverMode="3d")
    wall = ArrangementObject(
        id="filled-heater", kind="heater-tube", shape="annulus", role="heater", material="graphite",
        x=0.0, y=0.0, z=0.0, diameter=20.0, innerDiameter=0.0, height=60.0,
    )
    grid = build_3d_grid(cfg, [wall])
    center_ix = int(np.argmin(np.abs(grid.x_centers)))
    center_iz = int(np.argmin(np.abs(grid.z_centers)))
    mid_y = grid.region.shape[1] // 2
    assert grid.region[center_iz, mid_y, center_ix] == HEATER


def test_adjacent_annular_heaters_keep_both_centerline_bores_open():
    cfg = Config(diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="fast", solverMode="3d")
    tubes = [
        ArrangementObject(
            id=f"tube-{sign}", kind="heater-tube", shape="annulus", role="heater", material="graphite",
            x=6.0 * sign, y=0.0, z=0.0, diameter=10.0, innerDiameter=6.0, height=60.0,
        )
        for sign in (-1.0, 1.0)
    ]
    grid = build_3d_grid(cfg, tubes)
    mid_y = grid.region.shape[1] // 2
    for tube in tubes:
        ix = int(np.argmin(np.abs(grid.x_centers * 1000.0 - tube.x)))
        iz = int(np.argmin(np.abs(grid.z_centers * 1000.0 - tube.z)))
        assert grid.region[iz, mid_y, ix] == GAS


def test_vertically_offset_annular_heaters_do_not_reserve_bores_outside_their_height():
    cfg = Config(diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="fast", solverMode="3d", route="side")
    tubes = [
        ArrangementObject(
            id=f"offset-tube-{sign}", kind="heater-tube", shape="annulus", role="heater", material="graphite",
            x=6.0 * sign, y=25.0 * sign, z=0.0, diameter=10.0, innerDiameter=6.0, height=20.0,
        )
        for sign in (-1.0, 1.0)
    ]
    grid = build_3d_grid(cfg, tubes)
    for tube in tubes:
        ix = int(np.argmin(np.abs(grid.x_centers * 1000.0 - tube.x)))
        iz = int(np.argmin(np.abs(grid.z_centers * 1000.0 - tube.z)))
        iy = int(np.argmin(np.abs(grid.y_centers * 1000.0 - tube.y)))
        assert grid.region[iz, iy, ix] == GAS


def test_li2006_annular_inlet_geometry_blocks_central_bottom_port():
    cfg = benchmarks._benchmark_config("li2006-felt-h2-0kpa")
    cfg.gridResolution = "fast"
    arrangement = benchmarks._benchmark_arrangement("li2006-felt-h2-0kpa", cfg)
    grid = build_axisymmetric_grid(cfg, arrangement)
    r_mm = grid.r_centers * 1000.0
    inlet_r = r_mm[np.where(grid.inlet_mask[0])[0]]
    assert len(inlet_r) > 0
    assert np.all(inlet_r > 19.0)
    assert np.all(grid.region[0, r_mm < 19.0] == SOLID_GRAPHITE)
    assert np.any(grid.region[0, r_mm > 20.0] == GAS)


def test_explicit_axisymmetric_rejects_nonaxisymmetric_hardware_instead_of_recentered_approximation():
    from backend.cvi_sim.solver_coupled import run_simulation
    cfg = Config(layout="rack", solverMode="axisymmetric", hours=0.0, macroSteps=2, gridResolution="fast")
    with pytest.raises(ValueError, match="轴对称求解"):
        run_simulation(cfg)


def test_axisymmetric_cylindrical_plate_does_not_recenter_offaxis_posts():
    cfg = Config(diameter=80.0, height=100.0, layout="single", layers=1, thickness=20.0, hours=0.0, macroSteps=2, gridResolution="fast", solverMode="axisymmetric")
    porous = ArrangementObject(id="felt", kind="felt", shape="cylinder", role="porous", material="carbon-felt", x=0.0, y=0.0, z=0.0, diameter=40.0, thickness=20.0)
    offaxis_post = ArrangementObject(id="post", kind="post", shape="cylinder", role="solid", material="graphite", x=20.0, y=0.0, z=0.0, diameter=8.0, height=60.0)
    grid = build_axisymmetric_grid(cfg, [porous, offaxis_post])
    assert int((grid.region == SOLID_GRAPHITE).sum()) == 0


def test_duplicate_benchmark_cases_do_not_double_weight_shared_fit(monkeypatch):
    def fake_runner(config, arrangement):
        eps = 0.2
        return {"solverModeUsed": "axisymmetric", "frames": [{"porosity": eps * 100.0, "mean": 2.1 * (1 - eps), "gain": 1.0}]}
    monkeypatch.setattr(benchmarks, "run_simulation", fake_runner)
    result = run_quantitative_benchmarks(
        BenchmarkRunRequest(caseIds=["benzinger1999-felt-i", "benzinger1999-felt-i"], gridResolution="fast", macroSteps=2, fitSharedScale=False)
    )
    assert len(result["quantitativeCases"]) == 1


def test_li_bottom_support_preserves_felt_volume_at_contact_plane():
    cfg = benchmarks._benchmark_config("li2006-felt-h2-0kpa")
    cfg.gridResolution = "fast"
    grid = build_axisymmetric_grid(cfg, benchmarks._benchmark_arrangement("li2006-felt-h2-0kpa", cfg))
    volume_mm3 = float((grid.porous_frac * grid.vol).sum()) * 1e9
    theoretical = math.pi * 20.0**2 * 40.0
    assert volume_mm3 == pytest.approx(theoretical, rel=0.01)


def test_explicit_axisymmetric_centered_felt_runs_with_generated_hardware_as_disclosed_idealization():
    from backend.cvi_sim.solver_coupled import run_simulation
    cfg = Config(layout="single", solverMode="axisymmetric", hours=0.0, macroSteps=2, gridResolution="fast")
    result = run_simulation(cfg)
    assert result["solverModeUsed"] == "axisymmetric"
    assert result["solverWarnings"]
    assert "非轴对称离散工装" in result["solverWarnings"][0]


def test_auto_mode_still_refuses_axisymmetric_reduction_with_generated_hardware():
    cfg = Config(layout="single", solverMode="auto", hours=0.0, macroSteps=2, gridResolution="fast")
    assert not is_axisymmetric_case(cfg, generate_arrangement(cfg))


def test_li_bottom_support_mixed_cells_do_not_invent_free_gas_volume():
    cfg = benchmarks._benchmark_config("li2006-felt-h2-0kpa")
    cfg.gridResolution = "fast"
    grid = build_axisymmetric_grid(cfg, benchmarks._benchmark_arrangement("li2006-felt-h2-0kpa", cfg))
    mixed = (grid.region == POROUS) & (grid.solid_frac > 0.0)
    assert np.any(mixed)
    assert np.all(grid.porous_frac[mixed] + grid.solid_frac[mixed] <= 1.0 + 1.0e-12)
    assert np.max(grid.porous_frac[mixed] + grid.solid_frac[mixed]) == pytest.approx(1.0)


def test_li_surface_constants_and_surface_assisted_methane_activation_are_distinct():
    from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
    from backend.cvi_sim.solver_species import _reaction_rates
    cfg = Config(gas="methane", pressure=20.0, temperature=1095.0, kineticScale=1.0)
    T = np.array([[1368.0]])
    gas = mixture_gas_properties(T, 20000.0, "methane", "nitrogen", 100.0)
    micro = felt_microstructure(np.array([[0.929]]), 0.929, T, gas, "methane", 6.5e-6)
    rates = _reaction_rates(cfg, T, micro, np.zeros_like(T), np.array([[True]]))
    assert float(rates["k_s1"][0, 0]) == 0.0
    assert float(rates["k_s2"][0, 0]) == pytest.approx(8.74e-5, rel=0.01)
    assert float(rates["k_s5"][0, 0]) == pytest.approx(2.09e-4, rel=0.01)
    assert float(rates["k_s3"][0, 0]) == pytest.approx(2.44e-3, rel=0.01)
    surface_rate = float(rates["k_g1_surface"][0, 0])
    rates_free = _reaction_rates(cfg, T, micro, np.zeros_like(T), np.array([[False]]))
    assert surface_rate > 10.0 * float(rates["k_g1"][0, 0])
    assert float(rates_free["k_g1_surface"][0, 0]) == 0.0


def test_legacy_methane_calibration_is_downgraded_to_manual_provenance():
    from backend.cvi_sim.config import KINETIC_MODEL_VERSION
    legacy = Config(gas="methane", kineticScale=0.4, kineticScaleSource="calibrated")
    assert legacy.kineticScaleSource == "manual"
    current = Config(
        gas="methane",
        kineticScale=0.4,
        kineticScaleSource="calibrated",
        kineticScaleModelVersion=KINETIC_MODEL_VERSION,
    )
    assert current.kineticScaleSource == "calibrated"


def test_li_fiber_radius_matches_reported_surface_area_volume_ratio():
    cfg = benchmarks._benchmark_config("li2006-felt-h2-0kpa")
    assert cfg.fiberRadiusUm == pytest.approx(4.3, abs=0.05)
    phi = cfg.initialDensity / cfg.fiberDensity
    av_mm = 2.0 * phi / (cfg.fiberRadiusUm * 1.0e-3)
    assert av_mm == pytest.approx(33.0, rel=0.03)


def test_creck_surface_activation_h2_competition():
    from backend.cvi_sim.solver_species import _creck_methane_activation_h2_inhibition

    T = np.array([1343.0])
    zero = _creck_methane_activation_h2_inhibition(T, np.array([0.0]), np.array([1.0]))[0]
    low = _creck_methane_activation_h2_inhibition(T, np.array([0.2]), np.array([1.0]))[0]
    high = _creck_methane_activation_h2_inhibition(T, np.array([0.5]), np.array([1.0]))[0]
    assert zero == pytest.approx(1.0)
    assert low == pytest.approx(0.861, abs=0.005)
    assert high == pytest.approx(0.713, abs=0.005)


def test_li_flow_matches_reported_inlet_velocity():
    cfg = benchmarks._benchmark_config("li2006-felt-h2-0kpa")
    area_m2 = math.pi * (0.025**2 - 0.020**2)
    q_hot_m3s = 0.45 * area_m2
    q_slm = q_hot_m3s * (20.0 / 101.325) * (273.15 / 1368.0) * 60000.0
    assert q_slm == pytest.approx(0.752, rel=0.01)
    assert cfg.flow == pytest.approx(q_slm, rel=0.01)


def test_li_hydrogen_cases_scale_flow_to_preserve_inlet_velocity():
    pure = benchmarks._benchmark_config("li2006-felt-h2-0kpa")
    mid = benchmarks._benchmark_config("li2006-felt-h2-4kpa")
    high = benchmarks._benchmark_config("li2006-felt-h2-10kpa")
    assert mid.flow == pytest.approx(pure.flow * 24.0 / 20.0)
    assert high.flow == pytest.approx(pure.flow * 30.0 / 20.0)


def test_gri_feed_hydrogen_inhibits_homogeneous_methane_initiation():
    from backend.cvi_sim.solver_species import _gri_methane_feed_h2_inhibition

    T = np.array([1368.0])
    assert _gri_methane_feed_h2_inhibition(T, 20.0, 0.0)[0] == pytest.approx(1.0)
    assert _gri_methane_feed_h2_inhibition(T, 24.0, 0.2)[0] == pytest.approx(0.830987, abs=1e-5)
    assert _gri_methane_feed_h2_inhibition(T, 30.0, 0.5)[0] == pytest.approx(0.669024, abs=1e-5)


def test_li_reference_simulation_density_targets():
    row = benchmarks._evaluate_case_row("li2006-felt-h2-10kpa", "fast", 2, 1.0, 1.0)
    profile = row["prediction"]["radialDensityProfile"]
    assert all("referenceSimulationErrorGcm3" in item for item in profile)
    assert row["error"]["radialReferenceSimulationRmsDensityErrorGcm3"] > 0.0


def test_benzinger_uses_carbon_fiber_not_pyrocarbon_density():
    cfg = benchmarks._benchmark_config("benzinger1999-felt-i")
    assert cfg.fiberDensity == pytest.approx(1.80)
    assert cfg.initialDensity == pytest.approx(1.80 * 0.12)
    assert 1.0 - cfg.initialDensity / cfg.fiberDensity == pytest.approx(0.88)


def test_benchmark_target_density_counts_only_deposited_carbon():
    row = benchmarks._evaluate_case_row("benzinger1999-felt-i", "fast", 2, 1.0, 1.0)
    assert row["targetDerived"]["finalDensityGcm3"] == pytest.approx(0.216 + 2.10 * (88.0 - 14.53) / 100.0)


def test_li_density_targets_do_not_roundtrip_through_porosity():
    row = benchmarks._evaluate_case_row("li2006-felt-h2-0kpa", "fast", 2, 1.0, 1.0)
    assert row["targetDerived"]["finalDensityGcm3"] == pytest.approx(1.87005)
