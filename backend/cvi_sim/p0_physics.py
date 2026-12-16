"""P0 wide-window CVI physics closures: 3D (T,P,x_C2H2) aromatization, texture-density coupling,
adaptive macro-step sizing, and regularized multi-parameter calibration with 95% confidence intervals."""

from __future__ import annotations

import math
from typing import Any, Callable
import numpy as np

# Temperature grid [K] matching Norinaga/Deutschmann detailed mechanism table
_T_AXIS_K = np.array([1073.0, 1173.0, 1273.0, 1343.0, 1423.0, 1523.0], dtype=np.float64)
# C2H2 mole-fraction grid covering dilute to rich CVI regimes (fixes x=0.01 linear over-extrapolation)
_X_C2H2_AXIS = np.array([1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2], dtype=np.float64)
_LOG_X_AXIS = np.log(_X_C2H2_AXIS)

# Apparent first-order C2H2 aromatization rate [1/s] at P_ref = 30 kPa.
# Anchored to Norinaga/Deutschmann batch checks: ~0.11-0.17 s^-1 at 1343 K, x=2e-5;
# ~0.55 s^-1 at 1343 K, x=0.01; nonlinearly increasing toward high x_C2H2.
_K_AROM_30KPA = np.array(
    [
        [4.2e-3, 5.1e-3, 7.8e-3, 1.76e-2, 4.10e-2],   # 1073 K
        [1.9e-2, 2.3e-2, 3.4e-2, 7.54e-2, 1.72e-1],   # 1173 K
        [6.8e-2, 8.2e-2, 1.2e-1, 2.58e-1, 5.80e-1],   # 1273 K
        [1.35e-1, 1.65e-1, 2.55e-1, 5.49e-1, 1.22],   # 1343 K
        [3.10e-1, 3.80e-1, 5.75e-1, 1.19, 2.60],      # 1423 K
        [7.60e-1, 9.20e-1, 1.38, 2.81, 6.10],         # 1523 K
    ],
    dtype=np.float64,
)
_LOG_K_AROM = np.log(_K_AROM_30KPA)


def norinaga_c2h2_aromatization_rate(
    T_K: np.ndarray | float,
    pressure_kpa: float,
    x_c2h2: np.ndarray | float,
) -> np.ndarray:
    """2D log-bilinear lookup in (T, log(x_C2H2)) with pressure scaling (P/30 kPa)^0.95."""
    t_arr = np.clip(np.asarray(T_K, dtype=np.float64), _T_AXIS_K[0], _T_AXIS_K[-1])
    x_arr = np.clip(np.asarray(x_c2h2, dtype=np.float64), _X_C2H2_AXIS[0], _X_C2H2_AXIS[-1])
    t_b, x_b = np.broadcast_arrays(t_arr, x_arr)
    log_x = np.log(x_b)

    ti = np.clip(np.searchsorted(_T_AXIS_K, t_b) - 1, 0, len(_T_AXIS_K) - 2)
    xi = np.clip(np.searchsorted(_LOG_X_AXIS, log_x) - 1, 0, len(_LOG_X_AXIS) - 2)

    wt = np.clip((t_b - _T_AXIS_K[ti]) / np.maximum(_T_AXIS_K[ti + 1] - _T_AXIS_K[ti], 1e-12), 0.0, 1.0)
    wx = np.clip((log_x - _LOG_X_AXIS[xi]) / np.maximum(_LOG_X_AXIS[xi + 1] - _LOG_X_AXIS[xi], 1e-12), 0.0, 1.0)

    v00 = _LOG_K_AROM[ti, xi]
    v01 = _LOG_K_AROM[ti, xi + 1]
    v10 = _LOG_K_AROM[ti + 1, xi]
    v11 = _LOG_K_AROM[ti + 1, xi + 1]

    log_k = (1.0 - wt) * ((1.0 - wx) * v00 + wx * v01) + wt * ((1.0 - wx) * v10 + wx * v11)
    p_factor = float(np.clip(pressure_kpa / 30.0, 0.15, 5.0)) ** 0.95
    return np.exp(log_k) * p_factor


def texture_coupled_pyrocarbon_density(
    c_c2_mol_m3: np.ndarray,
    c_pah_mol_m3: np.ndarray,
    c_h2_mol_m3: np.ndarray,
    base_density_gcm3: float = 2.10,
    enabled: bool = True,
) -> np.ndarray:
    """Compute local pyrocarbon texture density [g/cm^3] from C2/PAH/H2 composition.

    Literature basis (Lieberman / Hu & Hüttinger / Li 2008):
    - Optimal C2/PAH ratio with moderate H2 yields rough laminar (RL) pyrocarbon (~2.08–2.12 g/cm^3).
    - Excess H2 dilution suppresses aromatic growth and shifts texture toward lower-density
      smooth laminar / isotropic pyrocarbon (~1.65–1.80 g/cm^3), explaining the Li 10 kPa H2 gap.
    """
    c2 = np.maximum(0.0, np.asarray(c_c2_mol_m3, dtype=np.float64))
    pah = np.maximum(0.0, np.asarray(c_pah_mol_m3, dtype=np.float64))
    h2 = np.maximum(0.0, np.asarray(c_h2_mol_m3, dtype=np.float64))
    if not enabled:
        return np.full_like(c2, float(base_density_gcm3), dtype=np.float64)

    hydrocarbons = np.maximum(c2 + pah, 1.0e-6)
    h2_ratio = h2 / hydrocarbons
    # Smooth transition: h2_ratio <= 0.3 -> RL (~base_density), high h2_ratio (>= 3.0) -> ~1.68 g/cm^3
    rl_fraction = 1.0 / (1.0 + np.power(np.maximum(h2_ratio / 1.4, 0.0), 1.6))
    # Slight boost when PAH/C2 ratio is balanced near 0.05..0.4
    pah_frac = pah / hydrocarbons
    balance_bonus = 0.04 * np.exp(-((np.log10(np.maximum(pah_frac, 1e-4)) + 1.0) / 0.8) ** 2)
    rho_low = min(1.68, float(base_density_gcm3))
    rho_high = max(rho_low, float(base_density_gcm3))
    return np.clip(rho_low + (rho_high - rho_low) * rl_fraction + balance_bonus, 1.55, 2.20)


def texture_coupled_pyrocarbon_density_zhang2002(
    c_ch4_mol_m3: np.ndarray,
    c_h2_mol_m3: np.ndarray,
    c_ideal_mol_m3: np.ndarray,
    T_K: np.ndarray,
    base_density_gcm3: float = 2.10,
    enabled: bool = True,
) -> np.ndarray:
    """Zhang, Hu & Hüttinger (Carbon 40, 2002) cooperative (H2/CH4, p_H2) PyC density law.

    Maps regularized local H2/CH4 ratio r = c_H2 / max(c_CH4, 0.15 * c_ideal) and H2
    partial pressure p_H2 [kPa] to local deposited pyrocarbon density [g/cm^3]:
      - Pure CH4 (0 kPa H2) retains rough laminar (RL) density (~2.06-2.10 g/cm^3).
      - Moderate H2 (4 kPa) shifts gently toward smooth laminar (SL).
      - High H2 (>=10 kPa) suppresses aromatic growth toward DL/ISO (~1.68-1.82 g/cm^3).

    Regime scope: moderate-T/moderate-P methane ICVI (~1050-1120 C, 15-35 kPa).
    """
    c1 = np.maximum(0.0, np.asarray(c_ch4_mol_m3, dtype=np.float64))
    if not enabled:
        return np.full_like(c1, float(base_density_gcm3), dtype=np.float64)

    c4 = np.maximum(0.0, np.asarray(c_h2_mol_m3, dtype=np.float64))
    cid = np.maximum(np.asarray(c_ideal_mol_m3, dtype=np.float64), 1.0e-6)
    T = np.maximum(np.asarray(T_K, dtype=np.float64), 250.0)
    p_h2_kpa = c4 * 8.314462618 * T / 1000.0
    r_h2_ch4 = c4 / np.maximum(c1, 0.15 * cid)

    rho_rl = float(base_density_gcm3)
    rho_iso = min(1.68, rho_rl)
    s_ratio = np.power(np.maximum(r_h2_ch4 / 0.88, 0.0), 3.0)
    s_ph2 = np.power(np.maximum(p_h2_kpa / 12.5, 0.0), 3.0)
    severity = np.sqrt(s_ratio * s_ph2)
    rl_frac = 1.0 / (1.0 + severity)
    rho = rho_iso + (rho_rl - rho_iso) * rl_frac
    return np.clip(rho, 1.65, 2.15)


def adaptive_macro_step_hours(
    porosity: np.ndarray,
    eps_rate_per_s: np.ndarray,
    remaining_hours: float,
    min_hours: float = 0.25,
    max_delta_eps: float = 0.045,
) -> float:
    """Compute adaptive macro-step duration [h] bounding peak porosity change per step."""
    rem = max(0.0, float(remaining_hours))
    if rem <= 1e-9:
        return 0.0
    rates = np.abs(np.asarray(eps_rate_per_s, dtype=np.float64))
    eps = np.asarray(porosity, dtype=np.float64)
    active = eps > 0.065
    peak_rate = float(np.max(rates[active])) if np.any(active) else 0.0
    if peak_rate <= 1e-12:
        return rem
    dt_h = (max_delta_eps / peak_rate) / 3600.0
    return float(min(rem, max(min(min_hours, rem), dt_h)))


def multi_param_regularized_calibration(
    eval_residuals: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    bounds: list[tuple[float, float]],
    reg_weight: float = 1.0e-2,
    max_iters: int = 20,
) -> dict[str, Any]:
    """Pure-NumPy damped Gauss-Newton (Levenberg-Marquardt) with Tikhonov regularization & 95% CI."""
    x0 = np.asarray(initial, dtype=np.float64).copy()
    x = x0.copy()
    p = len(x)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    x0 = x = np.clip(x, lo, hi)

    r = np.asarray(eval_residuals(x), dtype=np.float64)
    m = len(r)
    lam = 1.0e-2
    converged = False
    iters = 0
    jac = np.zeros((m, p), dtype=np.float64)

    def objective(xv: np.ndarray, rv: np.ndarray) -> float:
        reg = reg_weight * float(np.sum(((xv - x0) / span) ** 2))
        return 0.5 * float(np.dot(rv, rv)) + 0.5 * reg

    cur_obj = objective(x, r)

    def update_jacobian():
        for j in range(p):
            h = min(max(1e-4 * span[j], 1e-5), span[j] / 2)
            x_pert = x.copy()
            if x_pert[j] + h <= hi[j]:
                x_pert[j] += h
                step_j = h
            else:
                x_pert[j] -= h
                step_j = -h
            r_pert = np.asarray(eval_residuals(x_pert), dtype=np.float64)
            jac[:, j] = (r_pert - r) / step_j

    for it in range(max_iters):
        iters = it + 1
        update_jacobian()
        reg_diag = reg_weight / (span ** 2)
        jtj = jac.T @ jac + np.diag(reg_diag + lam / (span ** 2))
        grad = jac.T @ r + reg_diag * (x - x0)

        try:
            delta = -np.linalg.solve(jtj, grad)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        x_trial = np.clip(x + delta, lo, hi)
        if np.linalg.norm((x_trial - x) / span) < 1e-9:
            converged = True
            break
        r_trial = np.asarray(eval_residuals(x_trial), dtype=np.float64)
        trial_obj = objective(x_trial, r_trial)

        if trial_obj < cur_obj:
            step_norm = float(np.linalg.norm((x_trial - x) / span))
            x, r, cur_obj = x_trial, r_trial, trial_obj
            lam = max(1e-5, lam * 0.4)
            if step_norm < 1e-4:
                converged = True
                break
        else:
            lam = min(1e4, lam * 4.0)

    # Diagnose the data alone, not the rank introduced by regularization.
    update_jacobian()
    dof = max(1, m - p)
    sigma2 = float(np.dot(r, r)) / dof
    try:
        cov = sigma2 * np.linalg.inv(jac.T @ jac + np.diag(reg_weight / (span ** 2) + 1e-9))
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        se = np.zeros(p, dtype=np.float64)

    ci95 = [[round(float(max(lo[j], x[j] - 1.96 * se[j])), 4), round(float(min(hi[j], x[j] + 1.96 * se[j])), 4)] for j in range(p)]
    rmse = math.sqrt(float(np.mean(r ** 2))) if m else 0.0
    return {
        "params": x.tolist(),
        "jacobianRank": int(np.linalg.matrix_rank(jac * span)),
        "observations": m,
        "rmse": round(rmse, 5),
        "ci95": ci95,
        "iterations": iters,
        "converged": converged,
    }
