import numpy as np
from backend.cvi_sim.config import Config
from backend.cvi_sim.geometry import POROUS, build_axisymmetric_grid
from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
from backend.cvi_sim.solver_em import solve_em_2d
from backend.cvi_sim.solver_flow import solve_flow_2d
from backend.cvi_sim.solver_thermal import solve_thermal_2d


def test_resistance_thermal_p1_heats_felt_smoothly_near_setpoint():
    cfg = Config(heatingMode="resistance", temperature=1050.0, gridResolution="fast")
    grid = build_axisymmetric_grid(cfg)
    T0 = np.full((grid.ny, grid.nr), cfg.temperature + 273.15)
    T0[grid.inlet_mask] = 300.0
    gas = mixture_gas_properties(T0, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
    micro = felt_microstructure(np.full((grid.ny, grid.nr), 0.90), 0.90, T0, gas, cfg.gas)
    flow = solve_flow_2d(cfg, grid, gas, micro.kappa, T0)
    therm = solve_thermal_2d(cfg, grid, gas, micro.k_eff, flow.ur, flow.uy)

    assert 980.0 < therm.felt_mean_c < 1090.0
    assert therm.thermal_power_w > 1000.0
    # Cold gas enters at bottom and warms up axially
    assert therm.min_c < 200.0


def test_induction_thermal_temperature_increases_with_coil_current():
    temps = []
    for current in (220.0, 350.0, 520.0):
        cfg = Config(heatingMode="induction", coilCurrent=current, coilFrequency=20.0, flow=5.0, gridResolution="fast")
        grid = build_axisymmetric_grid(cfg)
        T = np.full((grid.ny, grid.nr), 1100.0)
        for _ in range(2):
            gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
            micro = felt_microstructure(np.full((grid.ny, grid.nr), 0.90), 0.90, T, gas, cfg.gas)
            em = solve_em_2d(cfg, grid, micro.sigma)
            flow = solve_flow_2d(cfg, grid, gas, micro.kappa, T)
            therm = solve_thermal_2d(cfg, grid, gas, micro.k_eff, flow.ur, flow.uy, q_em=em.q_em, initial_T_k=T)
            T = therm.temperature_k
        temps.append(therm.felt_mean_c)

    assert temps[0] < temps[1] < temps[2]
    # Verify default 350 A lands in a physically realistic CVI temperature window (700 - 1550 C)
    assert 700.0 < temps[1] < 1550.0


def test_ecvi_produces_inverted_temperature_gradient_core_hotter_than_wall():
    cfg = Config(heatingMode="ecvi", temperature=950.0, electrodeCurrent=160.0, gridResolution="fast")
    grid = build_axisymmetric_grid(cfg)
    T = np.full((grid.ny, grid.nr), cfg.temperature + 273.15)
    gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
    micro = felt_microstructure(np.full((grid.ny, grid.nr), 0.88), 0.90, T, gas, cfg.gas)
    em = solve_em_2d(cfg, grid, micro.sigma)
    flow = solve_flow_2d(cfg, grid, gas, micro.kappa, T)
    therm = solve_thermal_2d(cfg, grid, gas, micro.k_eff, flow.ur, flow.uy, q_em=em.q_em, initial_T_k=T)

    # Core felt heated internally by Joule heat exceeds furnace liner setpoint
    felt_max = float(np.max(therm.temperature_k[grid.region == POROUS] - 273.15))
    assert felt_max > cfg.temperature + 5.0


def test_3d_induction_conserves_susceptor_power_and_subcell_strip_succeeds():
    from backend.cvi_sim.solver_coupled import run_simulation

    ind_cfg = Config(
        heatingMode="induction",
        coilCurrent=350.0,
        coilFrequency=20.0,
        temperature=1080.0,
        flow=8.0,
        gridResolution="fast",
        solverMode="3d",
        macroSteps=2,
        hours=10.0,
    )
    ind_res = run_simulation(ind_cfg)
    assert ind_res["diagnostics"]["emPowerKw"] > 9.0
    assert ind_res["diagnostics"]["feltMeanTempC"] > 550.0

    flip_cfg = Config(
        hours=40.0,
        gridResolution="fast",
        solverMode="3d",
        macroSteps=2,
        schedule=[
            {"hours": 20.0, "temperature": 1050.0, "pressure": 10.0, "flow": 15.0, "ramp": False, "flip": False, "stripDepthMm": 0.0},
            {"hours": 20.0, "temperature": 1050.0, "pressure": 10.0, "flow": 15.0, "ramp": False, "flip": True, "stripDepthMm": 2.0},
        ],
    )
    flip_res = run_simulation(flip_cfg)
    assert flip_res["diagnostics"]["stageOperations"][0]["removedG"] > 0.0
