import tempfile
import unittest
from pathlib import Path
import numpy as np

from backend.cvi_sim.config import Config
from backend.cvi_sim.digital_twin import TwinReplayRequest, parse_plc_csv, parse_qc_csv, replay_furnace_run
from backend.cvi_sim.mechanics import analyze_thermo_mechanics
from backend.cvi_sim.optimizer import OptimizationRequest, OptimizationVariable, pareto_front_indices, run_multi_objective_optimization
from backend.cvi_sim.p2_physics import apply_geometric_strip, compute_soot_risk, pulse_cvi_effective_factors
from backend.cvi_sim.twin_store import TwinStore


def _mock_sim_runner(cfg: Config, _arr, _cancel):
    # Deterministic synthetic physics surrogate for fast unit tests
    temp_gain = (cfg.temperature - 900.0) / 300.0
    press_gain = cfg.pressure / 20.0
    flow_gain = min(1.5, cfg.flow / 15.0)
    mean_d = min(1.85, cfg.initialDensity + cfg.kineticScale * 0.005 * cfg.hours * (0.4 + temp_gain) * (0.5 + 0.5 * press_gain) * flow_gain)
    unif = max(55.0, min(99.0, 98.0 - 12.0 * max(0.0, temp_gain - 0.4) - 6.0 * press_gain + 3.0 * flow_gain))
    crust = max(1.0, 1.0 + 0.35 * max(0.0, temp_gain - 0.3) + 0.15 * press_gain)
    layers = [
        {"volume": 1.0, "mass": (mean_d - cfg.initialDensity) * 100.0, "mean": round(mean_d * (1.03 - 0.015 * i), 4), "min": round(mean_d * 0.95, 4), "max": round(mean_d * 1.05, 4)}
        for i in range(cfg.layers)
    ]
    return {
        "engine": "python-fvm-coupled",
        "config": cfg.model_dump(),
        "frames": [
            {"time": 0.0, "mean": cfg.initialDensity, "uniformity": 100.0, "gain": 0.0, "porosity": 88.0, "layerStats": layers},
            {"time": cfg.hours, "mean": round(mean_d, 4), "uniformity": round(unif, 2), "gain": 500.0, "porosity": 60.0, "layerStats": layers},
        ],
        "diagnostics": {
            "crustingRatio": round(crust, 3),
            "carbonEfficiencyPct": round(min(90.0, 35.0 + 20.0 * temp_gain), 2),
        },
        "sootRisk": {"riskIndex": round(max(0.0, min(1.0, 0.4 * temp_gain + 0.2 * press_gain)), 3), "level": "low"},
    }


class TestP2ProductionLoop(unittest.TestCase):
    def test_pulse_cvi_reduces_effective_thiele_monotonically(self) -> None:
        thiele = np.full((6, 6), 1.2)
        cont = pulse_cvi_effective_factors(
            mode="continuous", pulse_cycles=0, high_pressure_kpa=15.0, low_pressure_kpa=0.5, hold_seconds=20.0, thiele_field=thiele
        )
        p_low_ratio = pulse_cvi_effective_factors(
            mode="pulse", pulse_cycles=40, high_pressure_kpa=15.0, low_pressure_kpa=5.0, hold_seconds=20.0, thiele_field=thiele
        )
        p_high_ratio = pulse_cvi_effective_factors(
            mode="pulse", pulse_cycles=60, high_pressure_kpa=15.0, low_pressure_kpa=0.5, hold_seconds=20.0, thiele_field=thiele
        )
        self.assertEqual(cont["thieleMultiplier"], 1.0)
        self.assertLess(p_low_ratio["thieleMultiplier"], 1.0)
        self.assertLess(p_high_ratio["thieleMultiplier"], p_low_ratio["thieleMultiplier"])
        self.assertLess(float(np.mean(p_high_ratio["effectiveThiele"])), float(np.mean(thiele)))

    def test_true_geometric_strip_removes_outer_shell_cells(self) -> None:
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:8, 2:8] = True
        pfrac = mask.astype(np.float64)
        rho = np.where(mask, 1200.0, 0.0)
        owner = np.where(mask, 0, -1).astype(np.int32)
        vol = np.full((10, 10), 1e-6)
        spacing = (0.002, 0.002)  # 2 mm cells

        regeom = apply_geometric_strip(mask, pfrac, rho, owner, vol, spacing, 2.1, 200.0, regeometry=True)
        in_place = apply_geometric_strip(mask, pfrac, rho, owner, vol, spacing, 2.1, 200.0, regeometry=False)

        self.assertGreater(regeom["strippedCellCount"], 0)
        self.assertLess(int(np.sum(regeom["porousMask"])), int(np.sum(mask)))
        self.assertEqual(int(np.sum(in_place["porousMask"])), int(np.sum(mask)))
        self.assertGreater(regeom["removedTotalMassG"], in_place["removedTotalMassG"])

    def test_soot_risk_increases_at_high_temp_pressure_and_pah(self) -> None:
        gas = np.ones((8, 8), dtype=bool)
        low = compute_soot_risk(np.full((8, 8), 1273.15), 5000.0, np.full((8, 8), 0.002), np.full((8, 8), 0.5), 0.9, 0.6, gas)
        high = compute_soot_risk(np.full((8, 8), 1473.15), 35000.0, np.full((8, 8), 0.04), np.full((8, 8), 0.02), 0.9, 0.6, gas)
        self.assertLess(low["riskIndex"], high["riskIndex"])
        self.assertEqual(high["level"], "high")

    def test_thermo_mechanics_uniform_vs_crusted_gradient(self) -> None:
        cfg = Config(layers=1, temperature=1050.0)
        owner = np.zeros((10, 10), dtype=np.int32)
        temp = np.full((10, 10), 1050.0)

        uniform = analyze_thermo_mechanics(cfg, np.full((10, 10), 1.5), temp, owner)
        self.assertAlmostEqual(uniform["maxVonMisesMPa"], 0.0, places=3)
        self.assertAlmostEqual(uniform["maxWarpageMm"], 0.0, places=3)

        # Asymmetric top-crusted density gradient produces residual stress & warpage
        grad = np.broadcast_to(np.linspace(0.6, 1.8, 10)[:, None], (10, 10))
        crusted = analyze_thermo_mechanics(cfg, grad, temp, owner)
        self.assertGreater(crusted["maxVonMisesMPa"], 1.0)
        self.assertGreater(crusted["maxWarpageMm"], 0.01)
        self.assertEqual(len(crusted["layers"]), 1)

    def test_multi_objective_pareto_optimizer(self) -> None:
        pts_obj = np.array([[1.0, 2.0], [2.0, 1.0], [1.0, 1.0]])
        self.assertEqual(sorted(pareto_front_indices(pts_obj)), [0, 1])

        req = OptimizationRequest(
            config=Config(),
            variables=[
                OptimizationVariable(name="temperature", minValue=980, maxValue=1150),
                OptimizationVariable(name="pressure", minValue=5, maxValue=25),
            ],
            budget=10,
            targetDensity=0.95,
            seed=7,
        )
        res = run_multi_objective_optimization(req, _mock_sim_runner)
        self.assertEqual(res["evaluatedCount"], 10)
        self.assertGreaterEqual(len(res["paretoIndices"]), 1)
        self.assertIn(res["recommendedIndex"], res["paretoIndices"])
        self.assertTrue(res["points"][res["recommendedIndex"]]["isPareto"])

    def test_digital_twin_plc_replay_calibration_and_sqlite_archive(self) -> None:
        plc_csv = """time_h,temp_zone1_C,temp_zone2_C,temp_zone3_C,pressure_kPa,flow_SLM,ch4_pct
0,900,910,905,10,12,40
10,1045,1055,1050,10,15,45
50,1048,1054,1050,10,15,45
100,1050,1052,1049,10,15,45
"""
        qc_csv = """layer,density_gcm3
1,0.78
2,0.76
3,0.74
4,0.72
5,0.70
"""
        parsed = parse_plc_csv(plc_csv)
        self.assertEqual(parsed["summary"]["rowCount"], 4)
        self.assertGreaterEqual(parsed["summary"]["zoneDeltaMaxC"], 5.0)
        self.assertEqual(len(parse_qc_csv(qc_csv)), 5)

        with tempfile.TemporaryDirectory() as tmp:
            store = TwinStore(db_path=Path(tmp) / "twin.db")
            req = TwinReplayRequest(
                name="测试炉次-01",
                furnaceId="CVI-A2",
                config=Config(),
                plcCsv=plc_csv,
                qcCsv=qc_csv,
                calibrate=True,
                saveToArchive=True,
            )
            res = replay_furnace_run(req, _mock_sim_runner, store=store)
            self.assertIsNotNone(res["runId"])
            self.assertEqual(len(res["rows"]), 5)
            self.assertIsNotNone(res["suggestedCalibration"])

            runs = store.list_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["furnaceId"], "CVI-A2")
            self.assertTrue(store.delete_run(res["runId"]))
            self.assertEqual(len(store.list_runs()), 0)


if __name__ == "__main__":
    unittest.main()
