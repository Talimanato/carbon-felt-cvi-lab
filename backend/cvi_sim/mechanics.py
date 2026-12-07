"""One-way thermo-mechanical cooling residual stress and warpage risk solver for C/C preforms."""

from __future__ import annotations

import math
from typing import Any
import numpy as np

from .config import Config


def _effective_modulus_gpa(rho_gcm3: np.ndarray, fiber_density: float, pyc_density: float, initial_density: float) -> np.ndarray:
    """Rule-of-mixtures orthotropic in-plane modulus E(rho) [GPa] for needle-punched C/C."""
    vf_fiber = np.clip(initial_density / max(fiber_density, 1.0), 0.04, 0.45)
    vf_pyc = np.clip((rho_gcm3 - initial_density) / max(pyc_density, 1.0), 0.0, 0.85)
    # Effective carbon fiber felt skeleton (~45 GPa effective in-plane) + pyrocarbon matrix (~28 GPa)
    return 45.0 * vf_fiber + 28.0 * vf_pyc


def _effective_cte_per_k(rho_gcm3: np.ndarray, initial_density: float, pyc_density: float) -> np.ndarray:
    """Density-dependent effective CTE [1/K]: higher pyrocarbon fraction raises matrix CTE."""
    vf_pyc = np.clip((rho_gcm3 - initial_density) / max(pyc_density, 1.0), 0.0, 0.85)
    # Fiber-dominated porous felt ~ 1.4e-6 /K; dense pyrocarbon-rich crust ~ 3.8e-6 /K
    return 1.4e-6 + 2.4e-6 * vf_pyc


def analyze_thermo_mechanics(
    config: Config,
    density_gcm3: np.ndarray,
    temperature_c: np.ndarray,
    owner_layer: np.ndarray,
    ambient_c: float = 25.0,
) -> dict[str, Any]:
    """Compute post-CVI cooling residual stress, delamination risk, and plate warpage per layer.

    Uses self-equilibrating thermo-elastic plate theory on each porous preform layer:
      - thermal strain mismatch from inhomogeneous density (crust vs core) and temperature gradient,
      - self-equilibrating in-plane residual stress sigma = E/(1-nu) * (eps_bar - eps_th),
      - thermal bending curvature kappa = int(E * eps_th * y_rel) / int(E * y_rel^2),
      - out-of-plane bow/warpage delta_max = 0.5 * |kappa| * R_load^2.
    """
    rho = np.asarray(density_gcm3, dtype=np.float64)
    temp = np.asarray(temperature_c, dtype=np.float64)
    owner = np.asarray(owner_layer, dtype=np.int32)

    nu = 0.18  # Poisson's ratio for C/C composite
    ilts_mpa = 15.0  # Typical interlaminar tensile strength of C/C composite [MPa]
    r_load_m = (config.diameter * config.loadingDiameter / 200.0) / 1000.0
    h_m = config.height / 1000.0
    ny = rho.shape[0] if rho.ndim == 2 else rho.shape[1]
    y_coords = np.linspace(-h_m / 2.0, h_m / 2.0, ny)

    unique_layers = [int(l) for l in np.unique(owner) if l >= 0]
    layer_reports: list[dict[str, Any]] = []
    global_max_vm = 0.0
    global_max_tensile = 0.0
    global_max_warpage = 0.0
    delta_t_vals: list[float] = []

    for layer_idx in unique_layers:
        mask = owner == layer_idx
        if not np.any(mask):
            continue

        rho_l = rho[mask]
        temp_l = temp[mask]
        dt_cool = np.maximum(0.0, temp_l - ambient_c)
        delta_t_vals.append(float(np.mean(dt_cool)))

        e_mpa = _effective_modulus_gpa(rho_l, config.fiberDensity, config.pyrocarbonDensity, config.initialDensity) * 1000.0
        alpha = _effective_cte_per_k(rho_l, config.initialDensity, config.pyrocarbonDensity)
        eps_th = alpha * dt_cool

        # Self-equilibrating uniform membrane strain
        e_sum = max(float(np.sum(e_mpa)), 1e-6)
        eps_bar = float(np.sum(e_mpa * eps_th)) / e_sum
        sigma_inplane = (e_mpa / (1.0 - nu)) * (eps_bar - eps_th)

        # Through-thickness coordinates relative to layer midplane for bending curvature
        if rho.ndim == 2:
            y_grid = np.broadcast_to(y_coords[:, None], rho.shape)
        else:
            y_grid = np.broadcast_to(y_coords[None, :, None], rho.shape)
        y_l = y_grid[mask]
        y_mid = float(np.mean(y_l))
        y_rel = y_l - y_mid
        ei_bend = float(np.sum(e_mpa * (y_rel ** 2)))
        if ei_bend > 1e-9:
            kappa = float(np.sum(e_mpa * (eps_th - eps_bar) * y_rel)) / ei_bend
        else:
            kappa = 0.0
        # Bending stress contribution and maximum circular plate warpage [mm]
        sigma_total = sigma_inplane - (e_mpa / (1.0 - nu)) * (kappa * y_rel)
        warpage_mm = abs(0.5 * kappa * (r_load_m ** 2)) * 1000.0

        # Interlaminar peel stress scales with crust-to-core density jump
        crust_delta = float(np.percentile(rho_l, 95) - np.percentile(rho_l, 10))
        peel_mpa = max(0.0, 0.28 * float(np.max(np.abs(sigma_total))))
        max_tensile = max(0.0, float(np.max(sigma_total)), peel_mpa)
        max_vm = float(np.max(np.sqrt(sigma_total ** 2 + 3.0 * (0.25 * peel_mpa) ** 2)))

        global_max_vm = max(global_max_vm, max_vm)
        global_max_tensile = max(global_max_tensile, max_tensile)
        global_max_warpage = max(global_max_warpage, warpage_mm)

        risk_ratio = max_tensile / ilts_mpa
        risk_level = "high" if risk_ratio >= 0.85 else "moderate" if risk_ratio >= 0.45 else "low"
        layer_reports.append({
            "layer": layer_idx + 1,
            "meanDensity": round(float(np.mean(rho_l)), 4),
            "crustDeltaDensity": round(crust_delta, 4),
            "maxStressMPa": round(max_vm, 2),
            "warpageMm": round(warpage_mm, 3),
            "riskLevel": risk_level,
        })

    delam_index = round(global_max_tensile / ilts_mpa, 3)
    delam_level = "high" if delam_index >= 0.85 else "moderate" if delam_index >= 0.45 else "low"
    return {
        "maxVonMisesMPa": round(global_max_vm, 2),
        "maxTensileMPa": round(global_max_tensile, 2),
        "delaminationRiskIndex": delam_index,
        "delaminationLevel": delam_level,
        "maxWarpageMm": round(global_max_warpage, 3),
        "coolingDeltaTC": round(float(np.mean(delta_t_vals)) if delta_t_vals else max(0.0, config.temperature - ambient_c), 1),
        "layers": layer_reports,
    }
