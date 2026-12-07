"""Unit tests for P0 wide-window physics closures and multi-parameter regularized calibration."""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.cvi_sim.p0_physics import (
    adaptive_macro_step_hours,
    multi_param_regularized_calibration,
    norinaga_c2h2_aromatization_rate,
    texture_coupled_pyrocarbon_density,
)


class TestP0PhysicsAndCalibration(unittest.TestCase):
    def test_norinaga_aromatization_table_trends_and_dilute_anchor(self) -> None:
        # Dilute C2H2 at 1343 K, 30 kPa should be ~0.11–0.18 s^-1 (not 0.55 s^-1)
        k_dilute = float(norinaga_c2h2_aromatization_rate(1343.0, 30.0, 2.0e-5))
        k_rich = float(norinaga_c2h2_aromatization_rate(1343.0, 30.0, 1.0e-2))
        self.assertGreater(k_dilute, 0.10)
        self.assertLess(k_dilute, 0.20)
        self.assertGreater(k_rich, 0.50)
        self.assertLess(k_rich, 0.62)
        self.assertGreater(k_rich, k_dilute)

        # Monotonic increase with T and P
        k_low_t = float(norinaga_c2h2_aromatization_rate(1173.0, 30.0, 1.0e-3))
        k_high_t = float(norinaga_c2h2_aromatization_rate(1423.0, 30.0, 1.0e-3))
        self.assertGreater(k_high_t, k_low_t)

        k_low_p = float(norinaga_c2h2_aromatization_rate(1343.0, 10.0, 1.0e-3))
        k_high_p = float(norinaga_c2h2_aromatization_rate(1343.0, 50.0, 1.0e-3))
        self.assertGreater(k_high_p, k_low_p)

    def test_texture_coupled_pyrocarbon_density(self) -> None:
        c2 = np.array([1.0, 1.0], dtype=np.float64)
        pah = np.array([0.1, 0.1], dtype=np.float64)
        h2 = np.array([0.1, 6.0], dtype=np.float64)

        rho_enabled = texture_coupled_pyrocarbon_density(c2, pah, h2, base_density_gcm3=2.10, enabled=True)
        # Low H2 -> high RL density (~2.1), High H2 -> suppressed SL/ISO density (~1.7)
        self.assertGreater(rho_enabled[0], 2.0)
        self.assertLess(rho_enabled[1], 1.85)
        self.assertGreater(rho_enabled[0], rho_enabled[1])

        rho_disabled = texture_coupled_pyrocarbon_density(c2, pah, h2, base_density_gcm3=2.10, enabled=False)
        np.testing.assert_allclose(rho_disabled, np.array([2.10, 2.10]))

    def test_adaptive_macro_step_hours(self) -> None:
        porosity = np.array([0.85, 0.50, 0.04], dtype=np.float64)
        # Active cells have peak rate 1.0e-5 s^-1 -> max_delta_eps=0.045 -> dt = 4500 s = 1.25 h
        rates = np.array([1.0e-5, 2.0e-6, 9.0e-4], dtype=np.float64)
        dt = adaptive_macro_step_hours(porosity, rates, remaining_hours=10.0, min_hours=0.25, max_delta_eps=0.045)
        self.assertAlmostEqual(dt, 1.25, places=3)

        # Capped by remaining_hours
        dt_rem = adaptive_macro_step_hours(porosity, rates, remaining_hours=0.5, min_hours=0.25, max_delta_eps=0.045)
        self.assertAlmostEqual(dt_rem, 0.5, places=3)

        # Zero rates returns remaining_hours
        dt_zero = adaptive_macro_step_hours(porosity, np.zeros_like(rates), remaining_hours=8.0)
        self.assertAlmostEqual(dt_zero, 8.0, places=3)

    def test_multi_param_regularized_calibration_recovers_truth(self) -> None:
        # Synthetic nonlinear model: y(t) = a * (1 - exp(-b * t))
        t = np.linspace(0.5, 4.0, 12)
        true_a, true_b = 1.75, 0.65
        y_obs = true_a * (1.0 - np.exp(-true_b * t))

        def residuals(x: np.ndarray) -> np.ndarray:
            return x[0] * (1.0 - np.exp(-x[1] * t)) - y_obs

        res = multi_param_regularized_calibration(
            eval_residuals=residuals,
            initial=np.array([1.2, 0.3], dtype=np.float64),
            bounds=[(0.5, 3.0), (0.05, 2.0)],
            reg_weight=1.0e-4,
            max_iters=30,
        )
        self.assertAlmostEqual(res["params"][0], true_a, places=2)
        self.assertAlmostEqual(res["params"][1], true_b, places=2)
        self.assertLess(res["rmse"], 1.0e-3)
        self.assertEqual(len(res["ci95"]), 2)
        for lo, hi in res["ci95"]:
            self.assertLessEqual(lo, hi)


if __name__ == "__main__":
    unittest.main()
