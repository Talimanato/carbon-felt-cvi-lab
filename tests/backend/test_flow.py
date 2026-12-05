import numpy as np
from backend.cvi_sim.config import Config
from backend.cvi_sim.geometry import OUTSIDE, POROUS, SOLID_GRAPHITE, build_3d_grid, build_axisymmetric_grid
from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
from backend.cvi_sim.solver_flow import solve_flow_2d, solve_flow_3d


def test_2d_flow_conserves_mass_and_responds_to_permeability_and_gravity():
    cfg = Config(gridResolution="fast", gravity=0.0)
    grid = build_axisymmetric_grid(cfg)
    T = np.full((grid.ny, grid.nr), cfg.temperature + 273.15)
    T[grid.inlet_mask] = 300.0
    gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)

    micro_open = felt_microstructure(np.full((grid.ny, grid.nr), 0.90), 0.90, T, gas, cfg.gas)
    micro_dense = felt_microstructure(np.full((grid.ny, grid.nr), 0.25), 0.90, T, gas, cfg.gas)

    flow_open = solve_flow_2d(cfg, grid, gas, micro_open.kappa, T)
    flow_dense = solve_flow_2d(cfg, grid, gas, micro_dense.kappa, T)

    assert flow_open.mass_imbalance < 0.02
    assert flow_dense.mass_imbalance < 0.02
    assert float(np.mean(flow_open.uy)) > 0.0

    # Lower porosity/permeability reduces flow speed inside felt and raises reactor pressure drop
    u_felt_open = float(np.mean(flow_open.speed[grid.region == POROUS]))
    u_felt_dense = float(np.mean(flow_dense.speed[grid.region == POROUS]))
    assert u_felt_dense < u_felt_open * 0.5
    assert flow_dense.pressure_drop_pa > flow_open.pressure_drop_pa

    # Non-zero gravity with temperature gradient induces thermal buoyancy
    T_grad = T.copy()
    T_grad[:, : grid.nr // 2] += 120.0
    T_grad[:, grid.nr // 2 :] -= 120.0
    f_0g = solve_flow_2d(Config(gridResolution="fast", gravity=0.0), grid, gas, micro_open.kappa, T_grad)
    f_9g = solve_flow_2d(Config(gridResolution="fast", gravity=9.81), grid, gas, micro_open.kappa, T_grad)
    assert float(np.max(np.abs(f_9g.uy - f_0g.uy))) > 1e-4


def test_3d_side_flow_conserves_mass_and_zeroes_solids():
    cfg = Config(route="side", layout="rack", gridResolution="fast", solverMode="3d")
    grid = build_3d_grid(cfg)
    T = np.full((grid.nz, grid.ny, grid.nx), cfg.temperature + 273.15)
    T[grid.inlet_mask] = 300.0
    gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
    micro = felt_microstructure(np.full((grid.nz, grid.ny, grid.nx), 0.90), 0.90, T, gas, cfg.gas)

    flow = solve_flow_3d(cfg, grid, gas, micro.kappa, T)
    assert flow.mass_imbalance < 0.03
    assert float(np.mean(flow.ux[grid.region != OUTSIDE])) > 0.0
    if np.any(grid.region == SOLID_GRAPHITE):
        assert float(np.max(flow.speed[grid.region == SOLID_GRAPHITE])) < 1e-5
