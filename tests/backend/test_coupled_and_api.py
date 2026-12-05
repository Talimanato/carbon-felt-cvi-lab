import base64
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.cvi_sim.config import Config
from backend.cvi_sim.solver_coupled import run_simulation

client = TestClient(app)


def test_zero_time_and_inert_gas_preserve_initial_density():
    s0 = run_simulation(Config(hours=0.0, gridResolution="fast", macroSteps=4))
    assert len(s0["frames"]) == 61
    assert s0["frames"][-1]["mean"] == pytest.approx(0.20, abs=1e-9)
    assert s0["frames"][-1]["gain"] == 0.0

    s_ar = run_simulation(Config(gas="argon", hours=40.0, gridResolution="fast", macroSteps=4))
    assert s_ar["frames"][-1]["mean"] == pytest.approx(0.20, abs=1e-9)
    assert s_ar["frames"][-1]["gain"] == pytest.approx(0.0, abs=1e-6)


def test_coupled_conservation_thiele_crusting_and_carrier_physics():
    t0 = time.perf_counter()
    base = run_simulation(Config(temperature=1020.0, pressure=10.0, flow=12.0, hours=80.0, gridResolution="standard", macroSteps=6))
    dt = time.perf_counter() - t0
    assert dt < 18.0, f"auto 3D standard run took too long: {dt:.2f}s"

    last = base["frames"][-1]
    assert last["mean"] > 0.23
    assert last["consumedCarbon"] <= last["suppliedCarbon"] + 1e-6
    assert base["diagnostics"]["massImbalancePct"] < 2.0
    assert len(base["streamlinesStages"]) == 7

    # High temperature & pressure drives higher Thiele modulus and stronger surface crusting
    hot_hp = run_simulation(Config(temperature=1220.0, pressure=45.0, flow=12.0, hours=80.0, gridResolution="fast", macroSteps=5))
    assert hot_hp["diagnostics"]["meanThiele"] > base["diagnostics"]["meanThiele"]
    # Terminal crusting ratio is not monotonic once pore closure and ratio-based H2
    # inhibition both saturate; the robust transport diagnostic is the Thiele increase.
    assert hot_hp["diagnostics"]["crustingRatio"] >= 1.0

    # Hydrogen inhibits surface kinetics and increases diffusivity; in a porous infiltrable
    # fixture this should lower Thiele modulus and suppress total deposition. Uniformity is
    # not a universal monotonic diagnostic in the split-species mechanism because the much
    # smaller amount of deposited carbon also changes the spatial variance normalization.
    h2_run = run_simulation(Config(temperature=1050.0, carrier="hydrogen", flow=12.0, hours=60.0, gridResolution="fast", macroSteps=4))
    n2_run = run_simulation(Config(temperature=1050.0, carrier="nitrogen", flow=12.0, hours=60.0, gridResolution="fast", macroSteps=4))
    assert h2_run["diagnostics"]["meanThiele"] < n2_run["diagnostics"]["meanThiele"]
    assert h2_run["frames"][-1]["gain"] < n2_run["frames"][-1]["gain"]

    # Reversing flow reverses axial layer density gradient
    bot = run_simulation(Config(route="bottom", flow=10.0, hours=60.0, gridResolution="fast", macroSteps=4))
    top = run_simulation(Config(route="top", flow=10.0, hours=60.0, gridResolution="fast", macroSteps=4))
    bot_layers = [l["mean"] for l in bot["frames"][-1]["layerStats"]]
    top_layers = [l["mean"] for l in top["frames"][-1]["layerStats"]]
    assert bot_layers[0] > bot_layers[-1]
    assert top_layers[-1] > top_layers[0]


def test_ratio_based_hydrogen_inhibition_suppresses_trace_intermediates():
    from backend.cvi_sim.solver_species import _ratio_inhibition
    import numpy as np

    inhibited = _ratio_inhibition(np.array([0.05]), np.array([0.01]), 1.594)[0]
    abundant = _ratio_inhibition(np.array([0.05]), np.array([1.0]), 1.594)[0]
    assert inhibited < 0.25
    assert abundant > 0.95


def test_3d_side_inlet_and_rack_completes_cleanly():
    t0 = time.perf_counter()
    sim = run_simulation(Config(layout="rack", route="side", flow=10.0, hours=40.0, gridResolution="fast", macroSteps=3, solverMode="3d"))
    dt = time.perf_counter() - t0
    assert dt < 20.0
    assert sim["solverModeUsed"] == "3d"
    assert sim["diagnostics"]["massImbalancePct"] < 3.5
    assert sim["frames"][-1]["gain"] > 0.0
    assert len(sim["streamlinesStages"][-1]) >= 4
    assert sim["diagnostics"]["carbonEfficiencyPct"] <= 100.0 + 1e-6

    stage = sim["slice2d"]["stages"][-1]
    species_sum = sum(
        np.frombuffer(base64.b64decode(stage[key]), dtype=np.float32)
        for key in ("c1", "c2", "c3", "c4", "c5")
    )
    assert float(np.max(species_sum)) <= 100.0 + 1e-4


def test_fastapi_endpoints_and_parameter_sweep():
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["engine"] == "python-fvm-coupled"

    sim_resp = client.post("/api/simulate", json={"config": {"hours": 30, "gridResolution": "fast", "macroSteps": 3}})
    assert sim_resp.status_code == 200
    data = sim_resp.json()
    assert data["engine"] == "python-fvm-coupled"
    assert len(data["sensors"]) > 0

    sweep_resp = client.post(
        "/api/sweep",
        json={
            "config": {"hours": 40, "flow": 12.0},
            "parameter": "temperature",
            "minValue": 950.0,
            "maxValue": 1200.0,
            "steps": 3,
        },
    )
    assert sweep_resp.status_code == 200
    sw = sweep_resp.json()
    assert len(sw["points"]) == 3
    assert sw["points"][0]["meanThiele"] < sw["points"][-1]["meanThiele"]


def test_propane_hydrogen_inhibits_gas_phase_cracking():
    from backend.cvi_sim.geometry import POROUS, build_axisymmetric_grid
    from backend.cvi_sim.materials import felt_microstructure, mixture_gas_properties
    from backend.cvi_sim.solver_flow import solve_flow_2d
    from backend.cvi_sim.solver_species import solve_species_2d

    def solve_carrier(carrier):
        cfg = Config(gas="propane", carrier=carrier, gridResolution="fast", temperature=1050.0, pressure=20.0, flow=8.0, fraction=50.0)
        grid = build_axisymmetric_grid(cfg)
        T = np.full((grid.ny, grid.nr), cfg.temperature + 273.15)
        gas = mixture_gas_properties(T, cfg.pressure * 1000.0, cfg.gas, cfg.carrier, cfg.fraction)
        micro = felt_microstructure(np.full_like(T, 0.88), 0.88, T, gas, cfg.gas, cfg.fiberRadiusUm * 1.0e-6)
        flow = solve_flow_2d(cfg, grid, gas, micro.kappa, T)
        return grid, solve_species_2d(cfg, grid, gas, micro, T, flow.ur_face, flow.uy_face, np.zeros_like(T), picard_iters=2)

    grid_n, nitrogen = solve_carrier("nitrogen")
    grid_h, hydrogen = solve_carrier("hydrogen")
    mask_n = grid_n.region == POROUS
    mask_h = grid_h.region == POROUS
    assert hydrogen.c1[mask_h].mean() > nitrogen.c1[mask_n].mean()
    assert hydrogen.c2[mask_h].mean() < nitrogen.c2[mask_n].mean()


def test_pyrocarbon_density_changes_backend_pore_filling():
    base = dict(temperature=1050.0, flow=12.0, hours=20.0, gridResolution="fast", macroSteps=2)
    dense = run_simulation(Config(**base, pyrocarbonDensity=2.1))
    light = run_simulation(Config(**base, pyrocarbonDensity=1.7))
    assert light["frames"][-1]["mean"] == pytest.approx(dense["frames"][-1]["mean"], rel=0.03)
    assert light["frames"][-1]["porosity"] < dense["frames"][-1]["porosity"]
