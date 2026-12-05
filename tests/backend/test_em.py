import numpy as np
from backend.cvi_sim.config import Config
from backend.cvi_sim.geometry import POROUS, build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.solver_em import solve_em_2d, solve_em_3d


def test_resistance_mode_has_no_em_heating():
    cfg = Config(heatingMode="resistance", gridResolution="fast")
    grid = build_axisymmetric_grid(cfg)
    sigma = np.full((grid.ny, grid.nr), 650.0)
    res = solve_em_2d(cfg, grid, sigma)
    assert not res.applicable
    assert res.power_w == 0.0
    assert float(np.max(res.q_em)) == 0.0


def test_induction_em_scales_quadratically_with_current_and_shows_skin_effect():
    cfg_lo = Config(heatingMode="induction", coilCurrent=200.0, coilFrequency=20.0, gridResolution="fast")
    cfg_hi = Config(heatingMode="induction", coilCurrent=400.0, coilFrequency=20.0, gridResolution="fast")
    cfg_hf = Config(heatingMode="induction", coilCurrent=400.0, coilFrequency=80.0, gridResolution="fast")

    grid = build_axisymmetric_grid(cfg_lo)
    sigma = np.full((grid.ny, grid.nr), 800.0)

    res_lo = solve_em_2d(cfg_lo, grid, sigma)
    res_hi = solve_em_2d(cfg_hi, grid, sigma)
    res_hf = solve_em_2d(cfg_hf, grid, sigma)

    assert res_lo.applicable
    assert res_lo.power_w > 1000.0
    # P ~ I^2 exactly
    assert np.isclose(res_hi.power_w / res_lo.power_w, 4.0, rtol=1e-3)
    # Higher frequency concentrates magnetic flux more toward outer susceptor than core
    core_ratio_20k = float(np.mean(res_hi.b_mag[:, :3])) / max(float(np.max(res_hi.b_mag)), 1e-9)
    core_ratio_80k = float(np.mean(res_hf.b_mag[:, :3])) / max(float(np.max(res_hf.b_mag)), 1e-9)
    assert core_ratio_80k < core_ratio_20k


def test_ecvi_heats_porous_felt_and_scales_with_current_2d_and_3d():
    cfg1 = Config(heatingMode="ecvi", electrodeCurrent=60.0, gridResolution="fast")
    cfg2 = Config(heatingMode="ecvi", electrodeCurrent=120.0, gridResolution="fast")

    grid_2d = build_axisymmetric_grid(cfg1)
    sigma_2d = np.full((grid_2d.ny, grid_2d.nr), 20.0)
    r1 = solve_em_2d(cfg1, grid_2d, sigma_2d)
    r2 = solve_em_2d(cfg2, grid_2d, sigma_2d)

    assert r1.applicable
    assert r1.power_w > 100.0
    assert r1.voltage_v > 0.1 and r1.resistance_ohm > 0.0
    assert np.isclose(r2.power_w / r1.power_w, 4.0, rtol=1e-3)
    # Significant fraction of Joule heat must deposit directly inside the porous felt
    felt_power = float(np.sum(r1.q_em[grid_2d.region == POROUS] * grid_2d.vol[grid_2d.region == POROUS]))
    assert felt_power / r1.power_w > 0.45

    # 3D E-CVI on rack layout
    cfg_3d = Config(heatingMode="ecvi", layout="rack", electrodeCurrent=80.0, gridResolution="fast", solverMode="3d")
    grid_3d = build_3d_grid(cfg_3d)
    sigma_3d = np.full((grid_3d.nz, grid_3d.ny, grid_3d.nx), 20.0)
    r3d = solve_em_3d(cfg_3d, grid_3d, sigma_3d)
    assert r3d.applicable
    assert r3d.power_w > 50.0
    assert float(np.mean(r3d.q_em[grid_3d.region == POROUS])) > 1000.0
