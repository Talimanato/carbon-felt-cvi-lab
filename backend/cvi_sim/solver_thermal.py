from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .boundary_audit import resolve_inlet_flow_slm, slm_to_mass_flow
from .config import ArrangementObject, Config, generate_arrangement
from .geometry import (
    CONDUCTIVE_SPACER,
    DISTRIBUTOR,
    GRATE,
    ELECTRODE_BOT,
    ELECTRODE_TOP,
    HEATER,
    GAS,
    OUTSIDE,
    POROUS,
    SOLID_GRAPHITE,
    SUSCEPTOR,
    CartesianGrid3D,
    CylindricalGrid,
)
from .materials import SIGMA_SB, GasMixtureFields
from .diagnostics import relative_residual
from .radiation import SurfaceRadiation


@dataclass
class ThermalResult:
    temperature_k: np.ndarray     # K
    radiation_g: np.ndarray       # W/m^2 (P1 incident radiation)
    mean_c: float
    min_c: float
    max_c: float
    felt_mean_c: float
    felt_delta_c: float
    thermal_power_w: float
    iterations: int
    residuals: list[dict[str, float]] = field(default_factory=list)
    energy_defect_w: float = 0.0


def _build_k_eff(region: np.ndarray, porous_frac: np.ndarray, k_gas: np.ndarray, k_felt: np.ndarray) -> np.ndarray:
    k = k_gas.copy()
    p_mask = region == POROUS
    k[p_mask] = porous_frac[p_mask] * k_felt[p_mask] + (1.0 - porous_frac[p_mask]) * k_gas[p_mask]
    k[(region == SOLID_GRAPHITE) | (region == DISTRIBUTOR) | (region == CONDUCTIVE_SPACER)] = 42.0
    k[region == GRATE] = 16.0
    k[(region == HEATER) | (region == SUSCEPTOR) | (region == ELECTRODE_TOP) | (region == ELECTRODE_BOT)] = 55.0
    k[region == OUTSIDE] = 1.0e-6
    return np.maximum(k, 1.0e-4)


def _radiative_opaque_mask(region: np.ndarray) -> np.ndarray:
    return (
        (region == SOLID_GRAPHITE)
        | (region == HEATER)
        | (region == SUSCEPTOR)
        | (region == ELECTRODE_TOP)
        | (region == ELECTRODE_BOT)
        | (region == DISTRIBUTOR)
        | (region == OUTSIDE)
    )


def _zone_heater_temperature_k(config: Config, ny: int) -> np.ndarray:
    """Return axial heater setpoint profile [K] of shape (ny,) supporting 3-zone control."""
    if len(config.zoneTemperatures) == 3:
        z_k = np.array(config.zoneTemperatures, dtype=np.float64) + 273.15 + 18.0
        return np.interp(np.linspace(0.0, 2.0, ny), np.array([0.0, 1.0, 2.0]), z_k)
    return np.full(ny, config.temperature + 273.15 + 18.0, dtype=np.float64)


def _uses_m10_thermal_profile(config: Config) -> bool:
    return config.axialWallProfileMode != "off" or abs(config.inletGasTempC - 26.85) > 1.0e-6


def uses_m10_3d_bare_wall_heating(config: Config) -> bool:
    """Return True when M10-A 3D bare-wall cylindrical heating applies if no HEATER cells exist."""
    return config.heatingMode == "resistance" and (
        _uses_m10_thermal_profile(config) or config.buoyancyMode != "legacy"
    )


def build_axial_wall_temperature_k(
    config: Config,
    y_centers_m: np.ndarray,
    height_m: float,
) -> np.ndarray:
    """Evaluate explicit axial wall temperature profile T_wall(y) [K] of shape (ny,).

    Coordinates:
      y_from_bottom_mm = (y_centers_m + height_m / 2) * 1000 in [0, H_mm].
      Flow-aligned distance s_mm = y_from_bottom_mm for route in ('bottom', 'side'),
      H_mm - y_from_bottom_mm for route == 'top'.
    """
    ny = y_centers_m.size
    t_set_c = float(config.temperature)
    h_mm = height_m * 1000.0
    y_bot_mm = (y_centers_m + 0.5 * height_m) * 1000.0

    mode = config.axialWallProfileMode
    if mode == "off":
        return _zone_heater_temperature_k(config, ny) - 18.0

    if mode == "tabulated":
        if len(config.axialWallProfilePts) < 2:
            raise ValueError("axialWallProfileMode='tabulated' requires >= 2 [y_mm, T_C] points")
        pts = sorted(config.axialWallProfilePts, key=lambda p: p[0])
        xp = np.array([p[0] for p in pts], dtype=np.float64)
        tp = np.array([p[1] for p in pts], dtype=np.float64)
        t_c = np.interp(y_bot_mm, xp, tp)
        return np.clip(t_c + 273.15, 285.0, 2400.0)

    s_mm = (h_mm - y_bot_mm) if config.route == "top" else y_bot_mm
    t_in_wall_c = float(config.wallInletTempC) if config.wallInletTempC is not None else float(config.inletGasTempC)
    t_out_wall_c = float(config.wallOutletTempC) if config.wallOutletTempC is not None else t_in_wall_c
    l_pre = max(0.0, float(config.inletPreheatLengthMm))
    l_out = max(0.0, float(config.outletCooldownLengthMm)) if mode == "trapezoid" else 0.0

    t_c = np.full(ny, t_set_c, dtype=np.float64)
    if l_pre > 1.0e-6:
        xi = np.clip(s_mm / l_pre, 0.0, 1.0)
        w = 0.5 * (1.0 - np.cos(math.pi * xi))
        t_c = np.where(s_mm < l_pre, t_in_wall_c + (t_set_c - t_in_wall_c) * w, t_c)
    if l_out > 1.0e-6:
        dist_out = np.maximum(h_mm - s_mm, 0.0)
        xi_o = np.clip(dist_out / l_out, 0.0, 1.0)
        w_o = 0.5 * (1.0 - np.cos(math.pi * xi_o))
        t_c = np.where(dist_out < l_out, t_out_wall_c + (t_c - t_out_wall_c) * w_o, t_c)
    return np.clip(t_c + 273.15, 285.0, 2400.0)


def solve_thermal_2d(
    config: Config,
    grid: CylindricalGrid,
    gas: GasMixtureFields,
    k_felt: np.ndarray,
    ur: np.ndarray,
    uy: np.ndarray,
    q_em: Optional[np.ndarray] = None,
    initial_T_k: Optional[np.ndarray] = None,
    newton_iters: int = 8,
    q_rxn: Optional[np.ndarray] = None,
    effective_flow_slm: Optional[float] = None,
) -> ThermalResult:
    """Simultaneous coupled 2D-RZ FVM Newton solver for Energy (T) and P1 Radiation (G)."""
    ny, nr = grid.ny, grid.nr
    n_tot = ny * nr
    idx_t = np.arange(n_tot, dtype=np.int32).reshape(ny, nr)
    idx_g = (n_tot + np.arange(n_tot, dtype=np.int32)).reshape(ny, nr)

    use_danckwerts = config.thermalBoundaryMode != "legacy"
    use_m10_thermal = _uses_m10_thermal_profile(config)
    t_set_k = config.temperature + 273.15
    t_in_k = (float(config.inletGasTempC) + 273.15) if use_m10_thermal else 300.0
    t_amb_k = 300.0
    t_wall_prof = build_axial_wall_temperature_k(config, grid.y_centers, grid.height) if use_m10_thermal else None
    t_heater_2d = np.broadcast_to((t_wall_prof + 18.0)[:, None], (ny, nr)) if t_wall_prof is not None else None

    if initial_T_k is not None and initial_T_k.shape == (ny, nr):
        T = np.clip(initial_T_k.copy(), 285.0, 2400.0)
    else:
        if t_wall_prof is not None:
            T = np.broadcast_to(t_wall_prof[:, None], (ny, nr)).copy()
        else:
            T = np.full((ny, nr), t_set_k - 15.0, dtype=np.float64)
        if not use_danckwerts:
            T[grid.inlet_mask] = t_in_k

    q_src = q_em.copy() if q_em is not None else np.zeros((ny, nr), dtype=np.float64)
    if q_rxn is not None and config.includeReactionEnthalpy:
        q_src = q_src + q_rxn

    k_eff = _build_k_eff(grid.region, grid.porous_frac, gas.k_g, k_felt)
    k_e = 2.0 * k_eff[:, :-1] * k_eff[:, 1:] / np.maximum(k_eff[:, :-1] + k_eff[:, 1:], 1.0e-12)
    k_n = 2.0 * k_eff[:-1, :] * k_eff[1:, :] / np.maximum(k_eff[:-1, :] + k_eff[1:, :], 1.0e-12)

    diff_e = k_e * grid.area_r[:, 1:-1] / grid.dr
    diff_n = k_n * grid.area_y[1:-1, :] / grid.dy

    rho_cp = gas.rho * gas.cp
    rho_cp_e = 0.5 * (rho_cp[:, :-1] + rho_cp[:, 1:])
    rho_cp_n = 0.5 * (rho_cp[:-1, :] + rho_cp[1:, :])
    u_e = 0.5 * (ur[:, :-1] + ur[:, 1:])
    u_n = 0.5 * (uy[:-1, :] + uy[1:, :])
    flux_e = rho_cp_e * u_e * grid.area_r[:, 1:-1]
    flux_n = rho_cp_n * u_n * grid.area_y[1:-1, :]

    ae_base = diff_e + np.maximum(-flux_e, 0.0)
    aw_base = diff_e + np.maximum(flux_e, 0.0)
    an_base = diff_n + np.maximum(-flux_n, 0.0)
    as_base = diff_n + np.maximum(flux_n, 0.0)

    # Conservative divergence compensation for expanding gas
    div_h = np.zeros((ny, nr), dtype=np.float64)
    div_h[:, :-1] += flux_e
    div_h[:, 1:] -= flux_e
    div_h[:-1, :] += flux_n
    div_h[1:, :] -= flux_n

    rad_opaque = _radiative_opaque_mask(grid.region)
    rad_active = ~rad_opaque
    kappa_a = np.where(grid.region == POROUS, 85.0 * grid.porous_frac + 0.8 * (1.0 - grid.porous_frac), 0.8)
    beta_r = np.where(grid.region == POROUS, 100.0 * grid.porous_frac + 1.5 * (1.0 - grid.porous_frac), 1.5)
    gamma_rad = np.where(rad_opaque, 1.0e-6, 1.0 / (3.0 * beta_r))

    gamma_e = 2.0 * gamma_rad[:, :-1] * gamma_rad[:, 1:] / np.maximum(gamma_rad[:, :-1] + gamma_rad[:, 1:], 1.0e-12)
    gamma_n = 2.0 * gamma_rad[:-1, :] * gamma_rad[1:, :] / np.maximum(gamma_rad[:-1, :] + gamma_rad[1:, :], 1.0e-12)
    rad_face_opaque_r = rad_opaque[:, :-1] | rad_opaque[:, 1:]
    rad_face_opaque_y = rad_opaque[:-1, :] | rad_opaque[1:, :]

    re_rad = np.where(rad_face_opaque_r, 0.0, gamma_e * grid.area_r[:, 1:-1] / grid.dr)
    rn_rad = np.where(rad_face_opaque_y, 0.0, gamma_n * grid.area_y[1:-1, :] / grid.dy)

    eps_w = 0.85
    h_marshak = eps_w / (2.0 * (2.0 - eps_w))
    c_lr = h_marshak * grid.area_r[:, 1:-1]
    c_bt = h_marshak * grid.area_y[1:-1, :]
    m_lr = (~rad_opaque[:, :-1]) & rad_opaque[:, 1:]
    m_rl = rad_opaque[:, :-1] & (~rad_opaque[:, 1:])
    m_bt = (~rad_opaque[:-1, :]) & rad_opaque[1:, :]
    m_tb = rad_opaque[:-1, :] & (~rad_opaque[1:, :])

    if config.heatingMode == "ecvi":
        u_wall = 55.0
        t_wall_ext = t_set_k
    else:
        u_wall = float(config.wallInsulationU)
        t_wall_ext = t_amb_k

    heater_fixed = (grid.region == HEATER) if config.heatingMode == "resistance" else np.zeros((ny, nr), dtype=bool)
    bare_wall_heated = config.heatingMode == "resistance" and not np.any(heater_fixed)
    if t_wall_prof is not None:
        t_heater = float(np.mean(t_wall_prof)) + 18.0
        t_bare_wall_profile = t_wall_prof
    else:
        t_heater_profile = _zone_heater_temperature_k(config, ny)
        t_heater = float(np.mean(t_heater_profile))
        t_bare_wall_profile = t_heater_profile - 18.0
    fixed_t = heater_fixed if use_danckwerts else (heater_fixed | grid.inlet_mask)

    h_in_conv = np.zeros((ny, nr), dtype=np.float64)
    if use_danckwerts and np.any(grid.inlet_mask):
        flow_slm = (
            float(effective_flow_slm)
            if effective_flow_slm is not None
            else resolve_inlet_flow_slm(config, grid, t_in_k)[0]
        )
        m_dot_total = slm_to_mass_flow(flow_slm, gas.molar_mass)
        inlet_row = 0 if config.route == "bottom" else ny - 1
        inlet_r_mask = grid.inlet_mask[inlet_row, :]
        area_row = grid.area_y[0 if config.route == "bottom" else -1, inlet_r_mask]
        area_sum = float(np.sum(area_row))
        if area_sum > 0.0:
            h_in_conv[inlet_row, inlet_r_mask] = (
                m_dot_total * (area_row / area_sum) * gas.cp[inlet_row, inlet_r_mask]
            )

    if bare_wall_heated:
        ua_r = (k_eff[:, -1] / (0.5 * grid.dr)) * grid.area_r[:, -1]
        c_outer_rad = np.where(rad_active[:, -1], h_marshak * grid.area_r[:, -1], 0.0)
    else:
        ua_r = u_wall * grid.area_r[:, -1]
        c_outer_rad = np.zeros(ny, dtype=np.float64)
    cap_bot = (~grid.inlet_mask[0, :]) & (~grid.outlet_mask[0, :])
    cap_top = (~grid.inlet_mask[-1, :]) & (~grid.outlet_mask[-1, :])
    ua_bot = np.where(cap_bot, u_wall * grid.area_y[0, :], 0.0)
    ua_top = np.where(cap_top, u_wall * grid.area_y[-1, :], 0.0)

    # Static T-T conduction/convection part
    ap_t_cond = np.zeros((ny, nr), dtype=np.float64)
    ap_t_cond[:, :-1] += ae_base
    ap_t_cond[:, 1:] += aw_base
    ap_t_cond[:-1, :] += an_base
    ap_t_cond[1:, :] += as_base
    ap_t_cond += np.maximum(-div_h, 0.0) * 0.0  # pure upwind flux balance already conservative
    ap_t_cond[:, -1] += ua_r
    ap_t_cond[0, :] += ua_bot
    ap_t_cond[-1, :] += ua_top
    if use_danckwerts:
        ap_t_cond += h_in_conv

    ae_t = np.where(fixed_t[:, :-1], 0.0, ae_base)
    aw_t = np.where(fixed_t[:, 1:], 0.0, aw_base)
    an_t = np.where(fixed_t[:-1, :], 0.0, an_base)
    as_t = np.where(fixed_t[1:, :], 0.0, as_base)

    # Static G-G part
    ap_g_base = np.zeros((ny, nr), dtype=np.float64)
    ap_g_base[:, :-1] += re_rad
    ap_g_base[:, 1:] += re_rad
    ap_g_base[:-1, :] += rn_rad
    ap_g_base[1:, :] += rn_rad
    ap_g_base += np.where(rad_active, kappa_a * grid.vol, 0.0)
    ap_g_base[:, :-1] += np.where(m_lr, c_lr, 0.0)
    ap_g_base[:, 1:] += np.where(m_rl, c_lr, 0.0)
    ap_g_base[:-1, :] += np.where(m_bt, c_bt, 0.0)
    ap_g_base[1:, :] += np.where(m_tb, c_bt, 0.0)
    if bare_wall_heated:
        ap_g_base[:, -1] += c_outer_rad
    ap_g_m = np.where(rad_opaque, 1.0, ap_g_base)

    re_m = np.where(rad_opaque[:, :-1] | rad_opaque[:, 1:], 0.0, re_rad)
    rw_m = np.where(rad_opaque[:, 1:] | rad_opaque[:, :-1], 0.0, re_rad)
    rn_m = np.where(rad_opaque[:-1, :] | rad_opaque[1:, :], 0.0, rn_rad)
    rs_m = np.where(rad_opaque[1:, :] | rad_opaque[:-1, :], 0.0, rn_rad)

    G = 4.0 * SIGMA_SB * (T ** 4)
    iters_done = 0

    residuals = []
    for it in range(newton_iters):
        iters_done = it + 1
        t3 = T ** 3
        t4 = T ** 4
        lin_16 = 16.0 * SIGMA_SB * t3
        lin_12 = 12.0 * SIGMA_SB * t4

        ap_t = ap_t_cond.copy()
        rhs_t = q_src * grid.vol
        if use_danckwerts:
            rhs_t = rhs_t + h_in_conv * t_in_k
        rhs_t[:, -1] += ua_r * (t_bare_wall_profile if bare_wall_heated else t_wall_ext)
        rhs_t[0, :] += ua_bot * t_wall_ext
        rhs_t[-1, :] += ua_top * t_wall_ext

        # Radiation coupling on rad_active cells
        ap_t += np.where(rad_active, kappa_a * lin_16 * grid.vol, 0.0)
        rhs_t += np.where(rad_active, kappa_a * lin_12 * grid.vol, 0.0)

        # Marshak surface terms on opaque solid cells adjacent to rad_active
        ap_t[:, 1:] += np.where(m_lr, c_lr * lin_16[:, 1:], 0.0)
        rhs_t[:, 1:] += np.where(m_lr, c_lr * lin_12[:, 1:], 0.0)
        ap_t[:, :-1] += np.where(m_rl, c_lr * lin_16[:, :-1], 0.0)
        rhs_t[:, :-1] += np.where(m_rl, c_lr * lin_12[:, :-1], 0.0)
        ap_t[1:, :] += np.where(m_bt, c_bt * lin_16[1:, :], 0.0)
        rhs_t[1:, :] += np.where(m_bt, c_bt * lin_12[1:, :], 0.0)
        ap_t[:-1, :] += np.where(m_tb, c_bt * lin_16[:-1, :], 0.0)
        rhs_t[:-1, :] += np.where(m_tb, c_bt * lin_12[:-1, :], 0.0)

        ap_t_m = np.where(fixed_t, 1.0, ap_t)
        rhs_t = np.where(fixed_t, T, rhs_t)
        if t_heater_2d is not None:
            rhs_t[heater_fixed] = t_heater_2d[heater_fixed]
        else:
            rhs_t[heater_fixed] = t_heater
        if not use_danckwerts:
            rhs_t[grid.inlet_mask] = t_in_k

        # Assemble coupled 2N x 2N matrix [T, G]
        rows = [
            idx_t.ravel(), idx_t[:, :-1].ravel(), idx_t[:, 1:].ravel(), idx_t[:-1, :].ravel(), idx_t[1:, :].ravel(),
            idx_g.ravel(), idx_g[:, :-1].ravel(), idx_g[:, 1:].ravel(), idx_g[:-1, :].ravel(), idx_g[1:, :].ravel(),
        ]
        cols = [
            idx_t.ravel(), idx_t[:, 1:].ravel(), idx_t[:, :-1].ravel(), idx_t[1:, :].ravel(), idx_t[:-1, :].ravel(),
            idx_g.ravel(), idx_g[:, 1:].ravel(), idx_g[:, :-1].ravel(), idx_g[1:, :].ravel(), idx_g[:-1, :].ravel(),
        ]
        vals = [
            ap_t_m.ravel(), -ae_t.ravel(), -aw_t.ravel(), -an_t.ravel(), -as_t.ravel(),
            ap_g_m.ravel(), -re_m.ravel(), -rw_m.ravel(), -rn_m.ravel(), -rs_m.ravel(),
        ]

        # T -> G off-diagonal: -kappa_a*V * G_P on non-fixed rad_active cells
        tg_diag_mask = rad_active & (~fixed_t)
        rows.append(idx_t[tg_diag_mask])
        cols.append(idx_g[tg_diag_mask])
        vals.append(-(kappa_a * grid.vol)[tg_diag_mask])

        # T -> G Marshak off-diagonal on non-fixed opaque solid cells touching gas/porous
        m_lr_nf = m_lr & (~fixed_t[:, 1:])
        m_rl_nf = m_rl & (~fixed_t[:, :-1])
        m_bt_nf = m_bt & (~fixed_t[1:, :])
        m_tb_nf = m_tb & (~fixed_t[:-1, :])
        rows.extend([idx_t[:, 1:][m_lr_nf], idx_t[:, :-1][m_rl_nf], idx_t[1:, :][m_bt_nf], idx_t[:-1, :][m_tb_nf]])
        cols.extend([idx_g[:, :-1][m_lr_nf], idx_g[:, 1:][m_rl_nf], idx_g[:-1, :][m_bt_nf], idx_g[1:, :][m_tb_nf]])
        vals.extend([-c_lr[m_lr_nf], -c_lr[m_rl_nf], -c_bt[m_bt_nf], -c_bt[m_tb_nf]])

        # G -> T off-diagonal: -kappa_a * lin_16 * V * T_P on rad_active cells
        rows.append(idx_g[rad_active])
        cols.append(idx_t[rad_active])
        vals.append(-(kappa_a * lin_16 * grid.vol)[rad_active])

        # G -> T Marshak off-diagonal on rad_active cells touching opaque solids
        rows.extend([idx_g[:, :-1][m_lr], idx_g[:, 1:][m_rl], idx_g[:-1, :][m_bt], idx_g[1:, :][m_tb]])
        cols.extend([idx_t[:, 1:][m_lr], idx_t[:, :-1][m_rl], idx_t[1:, :][m_bt], idx_t[:-1, :][m_tb]])
        vals.extend([
            -(c_lr * lin_16[:, 1:])[m_lr],
            -(c_lr * lin_16[:, :-1])[m_rl],
            -(c_bt * lin_16[1:, :])[m_bt],
            -(c_bt * lin_16[:-1, :])[m_tb],
        ])

        # RHS for G equation
        rhs_g = np.where(rad_active, -kappa_a * lin_12 * grid.vol, 4.0 * SIGMA_SB * t4)
        rhs_g[:, :-1] -= np.where(m_lr, c_lr * lin_12[:, 1:], 0.0)
        rhs_g[:, 1:] -= np.where(m_rl, c_lr * lin_12[:, :-1], 0.0)
        rhs_g[:-1, :] -= np.where(m_bt, c_bt * lin_12[1:, :], 0.0)
        rhs_g[1:, :] -= np.where(m_tb, c_bt * lin_12[:-1, :], 0.0)
        if bare_wall_heated:
            rhs_g[:, -1] += c_outer_rad * (4.0 * SIGMA_SB * (t_bare_wall_profile ** 4))

        rhs_both = np.concatenate([rhs_t.ravel(), rhs_g.ravel()])
        mat = sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(2 * n_tot, 2 * n_tot),
        ).tocsc()
        sol = spla.spsolve(mat, rhs_both)

        T_new = np.clip(sol[:n_tot].reshape(ny, nr), 285.0, 2500.0)
        G_new = np.maximum(sol[n_tot:].reshape(ny, nr), 0.0)

        d_t = float(np.max(np.abs(T_new - T)))
        T = 0.85 * T_new + 0.15 * T
        G = G_new
        lhs = mat @ np.concatenate([T.ravel(), G.ravel()])
        residuals.append({
            "energy": relative_residual(lhs[:n_tot], rhs_both[:n_tot]),
            "radiation": relative_residual(lhs[n_tot:], rhs_both[n_tot:]),
        })
        if d_t < 0.15:
            break

    if config.heatingMode == "resistance":
        p_wall = 0.0 if bare_wall_heated else float(np.sum(ua_r * (T[:, -1] - t_wall_ext)))
        p_wall += float(np.sum(ua_bot * (T[0, :] - t_wall_ext)))
        p_wall += float(np.sum(ua_top * (T[-1, :] - t_wall_ext)))
        if config.route == "bottom":
            p_adv = float(np.sum(rho_cp[-1, grid.outlet_mask[-1, :]] * np.abs(uy[-1, grid.outlet_mask[-1, :]]) * grid.area_y[-1, grid.outlet_mask[-1, :]] * (T[-1, grid.outlet_mask[-1, :]] - t_in_k)))
        else:
            p_adv = float(np.sum(rho_cp[0, grid.outlet_mask[0, :]] * np.abs(uy[0, grid.outlet_mask[0, :]]) * grid.area_y[0, grid.outlet_mask[0, :]] * (T[0, grid.outlet_mask[0, :]] - t_in_k)))
        thermal_power_w = max(0.0, p_wall + p_adv)
    else:
        thermal_power_w = float(np.sum(q_src * grid.vol))

    T_c = T - 273.15
    felt_mask = grid.region == POROUS
    felt_vals = T_c[felt_mask] if np.any(felt_mask) else T_c
    return ThermalResult(
        temperature_k=T,
        radiation_g=G,
        energy_defect_w=float(np.sum((lhs[:n_tot] - rhs_t.ravel())[~fixed_t.ravel()])),
        mean_c=float(np.mean(T_c)),
        min_c=float(np.min(T_c)),
        max_c=float(np.max(T_c)),
        felt_mean_c=float(np.mean(felt_vals)),
        felt_delta_c=float(np.max(felt_vals) - np.min(felt_vals)),
        thermal_power_w=thermal_power_w,
        iterations=iters_done,
        residuals=residuals,
    )


def _solve_thermal_3d_danckwerts_pid(
    config: Config,
    grid: CartesianGrid3D,
    gas: GasMixtureFields,
    k_felt: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    q_em: Optional[np.ndarray] = None,
    initial_T_k: Optional[np.ndarray] = None,
    picard_iters: int = 6,
    surface_radiation: SurfaceRadiation | None = None,
    q_rxn: Optional[np.ndarray] = None,
    effective_flow_slm: Optional[float] = None,
    arrangement: Optional[list[ArrangementObject]] = None,
) -> ThermalResult:
    """M4-A consistent 3D thermal solver: T1 Danckwerts inlet + T2 k_base interface & heater PID."""
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    n_tot = nz * ny * nx
    idx = np.arange(n_tot, dtype=np.int32).reshape(nz, ny, nx)

    use_m10_thermal = _uses_m10_thermal_profile(config)
    use_m10_bare_wall = uses_m10_3d_bare_wall_heating(config)
    use_danckwerts = config.thermalBoundaryMode != "legacy"

    t_set_k = config.temperature + 273.15
    t_in_k = (float(config.inletGasTempC) + 273.15) if use_m10_thermal else 300.0
    t_amb_k = 300.0
    out_mask = grid.region == OUTSIDE
    t_wall_prof = build_axial_wall_temperature_k(config, grid.y_centers, grid.height) if use_m10_bare_wall else None
    t_wall_3d = np.broadcast_to(t_wall_prof[None, :, None], (nz, ny, nx)) if t_wall_prof is not None else None

    q_src = q_em.copy() if q_em is not None else np.zeros((nz, ny, nx), dtype=np.float64)
    if q_rxn is not None and config.includeReactionEnthalpy:
        q_src = q_src + q_rxn
    rad_opaque = _radiative_opaque_mask(grid.region)
    k_base = _build_k_eff(grid.region, grid.porous_frac, gas.k_g, k_felt)
    beta_r = np.where(grid.region == POROUS, 100.0 * grid.porous_frac + 1.8 * (1.0 - grid.porous_frac), 1.8)

    out_x = (grid.region[:, :, :-1] == OUTSIDE) | (grid.region[:, :, 1:] == OUTSIDE)
    out_y = (grid.region[:, :-1, :] == OUTSIDE) | (grid.region[:, 1:, :] == OUTSIDE)
    out_z = (grid.region[:-1, :, :] == OUTSIDE) | (grid.region[1:, :, :] == OUTSIDE)

    ax, ay, az = grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy
    rho_cp = gas.rho * gas.cp
    flux_x = np.where(out_x, 0.0, 0.5 * (rho_cp[:, :, :-1] + rho_cp[:, :, 1:]) * 0.5 * (ux[:, :, :-1] + ux[:, :, 1:]) * ax)
    flux_y = np.where(out_y, 0.0, 0.5 * (rho_cp[:, :-1, :] + rho_cp[:, 1:, :]) * 0.5 * (uy[:, :-1, :] + uy[:, 1:, :]) * ay)
    flux_z = np.where(out_z, 0.0, 0.5 * (rho_cp[:-1, :, :] + rho_cp[1:, :, :]) * 0.5 * (uz[:-1, :, :] + uz[1:, :, :]) * az)

    if config.heatingMode == "ecvi":
        u_wall = 55.0
        t_wall_ext = t_set_k
    else:
        u_wall = float(config.wallInsulationU)
        t_wall_ext = t_amb_k

    heater_fixed = (grid.region == HEATER) if config.heatingMode == "resistance" else np.zeros((nz, ny, nx), dtype=bool)
    bare_wall_heated = use_m10_bare_wall and config.heatingMode == "resistance" and not np.any(heater_fixed)

    lat_corr = float(np.pi / 4.0)
    if bare_wall_heated:
        lat_wall_area = np.zeros((nz, ny, nx), dtype=np.float64)
        lat_wall_area[:, :, :-1] += np.where((~out_mask[:, :, :-1]) & out_mask[:, :, 1:], ax * lat_corr, 0.0)
        lat_wall_area[:, :, 1:] += np.where((~out_mask[:, :, 1:]) & out_mask[:, :, :-1], ax * lat_corr, 0.0)
        lat_wall_area[:-1, :, :] += np.where((~out_mask[:-1, :, :]) & out_mask[1:, :, :], az * lat_corr, 0.0)
        lat_wall_area[1:, :, :] += np.where((~out_mask[1:, :, :]) & out_mask[:-1, :, :], az * lat_corr, 0.0)
        lat_wall_area[:, :, 0] += np.where((~out_mask[:, :, 0]) & (~grid.inlet_mask[:, :, 0]) & (~grid.outlet_mask[:, :, 0]), ax * lat_corr, 0.0)
        lat_wall_area[:, :, -1] += np.where((~out_mask[:, :, -1]) & (~grid.inlet_mask[:, :, -1]) & (~grid.outlet_mask[:, :, -1]), ax * lat_corr, 0.0)
        lat_wall_area[0, :, :] += np.where(~out_mask[0, :, :], az * lat_corr, 0.0)
        lat_wall_area[-1, :, :] += np.where(~out_mask[-1, :, :], az * lat_corr, 0.0)
        cap_wall_ua = np.zeros((nz, ny, nx), dtype=np.float64)
        cap_wall_ua[:, 0, :] += np.where((~out_mask[:, 0, :]) & (~grid.inlet_mask[:, 0, :]) & (~grid.outlet_mask[:, 0, :]), u_wall * ay, 0.0)
        cap_wall_ua[:, -1, :] += np.where((~out_mask[:, -1, :]) & (~grid.inlet_mask[:, -1, :]) & (~grid.outlet_mask[:, -1, :]), u_wall * ay, 0.0)
        ua_lat_base = (k_base / (0.5 * min(grid.dx, grid.dz))) * lat_wall_area
        ua_wall = cap_wall_ua
    else:
        lat_wall_area = None
        cap_wall_ua = None
        ua_lat_base = None
        ua_wall = np.zeros((nz, ny, nx), dtype=np.float64)
        ua_wall[:, :, :-1] += np.where((~out_mask[:, :, :-1]) & out_mask[:, :, 1:], u_wall * ax * lat_corr, 0.0)
        ua_wall[:, :, 1:] += np.where((~out_mask[:, :, 1:]) & out_mask[:, :, :-1], u_wall * ax * lat_corr, 0.0)
        ua_wall[:-1, :, :] += np.where((~out_mask[:-1, :, :]) & out_mask[1:, :, :], u_wall * az * lat_corr, 0.0)
        ua_wall[1:, :, :] += np.where((~out_mask[1:, :, :]) & out_mask[:-1, :, :], u_wall * az * lat_corr, 0.0)
        ua_wall[:, :, 0] += np.where((~out_mask[:, :, 0]) & (~grid.inlet_mask[:, :, 0]) & (~grid.outlet_mask[:, :, 0]), u_wall * ax * lat_corr, 0.0)
        ua_wall[:, :, -1] += np.where((~out_mask[:, :, -1]) & (~grid.inlet_mask[:, :, -1]) & (~grid.outlet_mask[:, :, -1]), u_wall * ax * lat_corr, 0.0)
        ua_wall[0, :, :] += np.where(~out_mask[0, :, :], u_wall * az * lat_corr, 0.0)
        ua_wall[-1, :, :] += np.where(~out_mask[-1, :, :], u_wall * az * lat_corr, 0.0)
        ua_wall[:, 0, :] += np.where((~out_mask[:, 0, :]) & (~grid.outlet_mask[:, 0, :]), u_wall * ay, 0.0)
        ua_wall[:, -1, :] += np.where((~out_mask[:, -1, :]) & (~grid.outlet_mask[:, -1, :]), u_wall * ay, 0.0)

    flow_slm = (
        float(effective_flow_slm)
        if effective_flow_slm is not None
        else resolve_inlet_flow_slm(config, grid, t_in_k)[0]
    )
    m_dot_total = slm_to_mass_flow(flow_slm, gas.molar_mass)
    n_in = max(int(np.sum(grid.inlet_mask)), 1)
    h_in_conv = np.where(grid.inlet_mask, (m_dot_total / n_in) * gas.cp, 0.0)

    fixed_t = (heater_fixed | out_mask) if use_danckwerts else (heater_fixed | grid.inlet_mask | out_mask)

    heater_scale = 1.0
    if surface_radiation is None and np.any(heater_fixed):
        a_grid = float(
            np.sum((heater_fixed[:, :, :-1] & (~rad_opaque[:, :, 1:])) | (heater_fixed[:, :, 1:] & (~rad_opaque[:, :, :-1]))) * ax
            + np.sum((heater_fixed[:, :-1, :] & (~rad_opaque[:, 1:, :])) | (heater_fixed[:, 1:, :] & (~rad_opaque[:, :-1, :]))) * ay
            + np.sum((heater_fixed[:-1, :, :] & (~rad_opaque[1:, :, :])) | (heater_fixed[1:, :, :] & (~rad_opaque[:-1, :, :]))) * az
        )
        objs = arrangement if arrangement is not None else generate_arrangement(config)
        h_objs = [o for o in objs if o.role == "heater"]
        a_phys = 0.0
        for o in h_objs:
            d_mm = (o.innerDiameter or o.diameter or 18.0) if o.shape == "annulus" else (o.diameter or 18.0)
            h_mm = o.height or o.thickness or (config.height * 0.78)
            a_phys += math.pi * (d_mm / 1000.0) * (h_mm / 1000.0)
        if a_phys > 0.0 and a_grid > 0.0:
            heater_scale = a_phys / a_grid

    h_face_x = heater_fixed[:, :, :-1] | heater_fixed[:, :, 1:]
    h_face_y = heater_fixed[:, :-1, :] | heater_fixed[:, 1:, :]
    h_face_z = heater_fixed[:-1, :, :] | heater_fixed[1:, :, :]

    int_rad_x = (~out_x) & (rad_opaque[:, :, :-1] != rad_opaque[:, :, 1:])
    int_rad_y = (~out_y) & (rad_opaque[:, :-1, :] != rad_opaque[:, 1:, :])
    int_rad_z = (~out_z) & (rad_opaque[:-1, :, :] != rad_opaque[1:, :, :])

    kx_base = 2.0 * k_base[:, :, :-1] * k_base[:, :, 1:] / np.maximum(k_base[:, :, :-1] + k_base[:, :, 1:], 1.0e-12)
    ky_base = 2.0 * k_base[:, :-1, :] * k_base[:, 1:, :] / np.maximum(k_base[:, :-1, :] + k_base[:, 1:, :], 1.0e-12)
    kz_base = 2.0 * k_base[:-1, :, :] * k_base[1:, :, :] / np.maximum(k_base[:-1, :, :] + k_base[1:, :, :], 1.0e-12)

    row_cat = np.concatenate([
        idx.ravel(),
        idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel(),
        idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel(),
        idx[:-1, :, :].ravel(), idx[1:, :, :].ravel(),
    ])
    col_cat = np.concatenate([
        idx.ravel(),
        idx[:, :, 1:].ravel(), idx[:, :, :-1].ravel(),
        idx[:, 1:, :].ravel(), idx[:, :-1, :].ravel(),
        idx[1:, :, :].ravel(), idx[:-1, :, :].ravel(),
    ])
    n_iters = picard_iters if surface_radiation is None else max(12, picard_iters)

    def _solve_once(t_heater_field: np.ndarray, init_t: Optional[np.ndarray]) -> ThermalResult:
        if init_t is not None and init_t.shape == (nz, ny, nx):
            T = np.clip(init_t.copy(), 285.0, 2400.0)
        elif t_wall_3d is not None and use_m10_thermal:
            T = t_wall_3d.copy()
        else:
            T = np.full((nz, ny, nx), t_set_k, dtype=np.float64)
        T[out_mask] = t_amb_k

        iters_done = 0
        residuals: list[dict[str, float]] = []
        lhs = np.zeros(n_tot, dtype=np.float64)
        rhs_t = np.zeros((nz, ny, nx), dtype=np.float64)
        for it in range(n_iters):
            iters_done = it + 1
            k_rad_cav = np.where(rad_opaque, 0.0, 16.0 * SIGMA_SB * (T ** 3) / (3.0 * beta_r))
            if surface_radiation is not None:
                k_rad_cav = np.where(grid.region == POROUS, k_rad_cav, 0.0)
            k_eff = k_base + k_rad_cav

            kx = np.where(int_rad_x, kx_base, 2.0 * k_eff[:, :, :-1] * k_eff[:, :, 1:] / np.maximum(k_eff[:, :, :-1] + k_eff[:, :, 1:], 1.0e-12))
            ky = np.where(int_rad_y, ky_base, 2.0 * k_eff[:, :-1, :] * k_eff[:, 1:, :] / np.maximum(k_eff[:, :-1, :] + k_eff[:, 1:, :], 1.0e-12))
            kz = np.where(int_rad_z, kz_base, 2.0 * k_eff[:-1, :, :] * k_eff[1:, :, :] / np.maximum(k_eff[:-1, :, :] + k_eff[1:, :, :], 1.0e-12))

            diff_x = np.where(out_x, 0.0, kx * ax / grid.dx)
            diff_y = np.where(out_y, 0.0, ky * ay / grid.dy)
            diff_z = np.where(out_z, 0.0, kz * az / grid.dz)

            if surface_radiation is None:
                t_face_x = 0.5 * (T[:, :, :-1] + T[:, :, 1:])
                t_face_y = 0.5 * (T[:, :-1, :] + T[:, 1:, :])
                t_face_z = 0.5 * (T[:-1, :, :] + T[1:, :, :])
                h_rad_x = 4.0 * 0.85 * SIGMA_SB * (t_face_x ** 3) * ax
                h_rad_y = 4.0 * 0.85 * SIGMA_SB * (t_face_y ** 3) * ay
                h_rad_z = 4.0 * 0.85 * SIGMA_SB * (t_face_z ** 3) * az
                diff_x = np.where(int_rad_x, (diff_x + h_rad_x) * np.where(h_face_x, heater_scale, 1.0), diff_x)
                diff_y = np.where(int_rad_y, (diff_y + h_rad_y) * np.where(h_face_y, heater_scale, 1.0), diff_y)
                diff_z = np.where(int_rad_z, (diff_z + h_rad_z) * np.where(h_face_z, heater_scale, 1.0), diff_z)

            ae = diff_x + np.maximum(-flux_x, 0.0)
            aw = diff_x + np.maximum(flux_x, 0.0)
            an = diff_y + np.maximum(-flux_y, 0.0)
            as_ = diff_y + np.maximum(flux_y, 0.0)
            af = diff_z + np.maximum(-flux_z, 0.0)
            ab = diff_z + np.maximum(flux_z, 0.0)

            ap = np.zeros((nz, ny, nx), dtype=np.float64)
            ap[:, :, :-1] += ae
            ap[:, :, 1:] += aw
            ap[:, :-1, :] += an
            ap[:, 1:, :] += as_
            ap[:-1, :, :] += af
            ap[1:, :, :] += ab
            if bare_wall_heated and lat_wall_area is not None and ua_lat_base is not None and t_wall_3d is not None:
                h_lat_rad = 4.0 * 0.85 * SIGMA_SB * ((0.5 * (T + t_wall_3d)) ** 3) * lat_wall_area
                ua_lat_it = ua_lat_base + h_lat_rad
                ap += ua_lat_it + ua_wall
                rhs_t = q_src * grid.cell_vol + ua_lat_it * t_wall_3d + ua_wall * t_wall_ext
            else:
                ap += ua_wall
                rhs_t = q_src * grid.cell_vol + ua_wall * t_wall_ext
            if use_danckwerts:
                ap += h_in_conv
                rhs_t = rhs_t + h_in_conv * t_in_k
            if surface_radiation is not None:
                coefficient, source, radiation_residual = surface_radiation.linearize(T, t_set_k)
                ap += coefficient
                rhs_t += source
            ae_m = np.where(fixed_t[:, :, :-1], 0.0, ae)
            aw_m = np.where(fixed_t[:, :, 1:], 0.0, aw)
            an_m = np.where(fixed_t[:, :-1, :], 0.0, an)
            as_m = np.where(fixed_t[:, 1:, :], 0.0, as_)
            af_m = np.where(fixed_t[:-1, :, :], 0.0, af)
            ab_m = np.where(fixed_t[1:, :, :], 0.0, ab)
            ap_m = np.where(fixed_t, 1.0, ap)

            rhs_t = np.where(fixed_t, T, rhs_t)
            rhs_t[heater_fixed] = t_heater_field[heater_fixed]
            if not use_danckwerts:
                rhs_t[grid.inlet_mask] = t_in_k
            rhs_t[out_mask] = t_amb_k

            vals = np.concatenate([ap_m.ravel(), -ae_m.ravel(), -aw_m.ravel(), -an_m.ravel(), -as_m.ravel(), -af_m.ravel(), -ab_m.ravel()])
            mat = sp.coo_matrix((vals, (row_cat, col_cat)), shape=(n_tot, n_tot)).tocsr()
            inv_d = 1.0 / np.maximum(ap_m.ravel(), 1.0e-18)
            m_pre = spla.LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v)
            sol, _ = spla.bicgstab(mat, rhs_t.ravel(), x0=T.ravel(), M=m_pre, rtol=1e-5, maxiter=220)
            T_new = np.clip(sol.reshape(nz, ny, nx), 285.0, 2500.0)
            d_t = float(np.max(np.abs(T_new - T)))
            T = 0.75 * T_new + 0.25 * T
            lhs = mat @ T.ravel()
            residuals.append({"energy": relative_residual(lhs, rhs_t.ravel())})
            if surface_radiation is not None:
                residuals[-1]["radiation"] = radiation_residual
            if d_t < 0.3:
                break

        in_mask = ~out_mask
        if config.heatingMode == "resistance":
            p_wall = float(np.sum(ua_wall[in_mask] * (T[in_mask] - t_wall_ext)))
            p_conv = float(np.sum(h_in_conv[in_mask] * np.maximum(T[in_mask] - t_in_k, 0.0)))
            thermal_power_w = max(0.0, p_wall + p_conv)
        else:
            thermal_power_w = float(np.sum(q_src[in_mask]) * grid.cell_vol)

        T_c = T - 273.15
        felt_mask = grid.region == POROUS
        in_vals = T_c[in_mask]
        felt_vals = T_c[felt_mask] if np.any(felt_mask) else in_vals
        return ThermalResult(
            temperature_k=T,
            radiation_g=4.0 * SIGMA_SB * (T ** 4),
            energy_defect_w=float(np.sum((lhs - rhs_t.ravel())[~fixed_t.ravel()])),
            mean_c=float(np.mean(in_vals)),
            min_c=float(np.min(in_vals)),
            max_c=float(np.max(in_vals)),
            felt_mean_c=float(np.mean(felt_vals)),
            felt_delta_c=float(np.max(felt_vals) - np.min(felt_vals)),
            thermal_power_w=thermal_power_w,
            iterations=iters_done,
            residuals=residuals,
        )

    if config.heatingMode != "resistance" or not np.any(heater_fixed):
        if t_wall_3d is not None and use_m10_thermal:
            return _solve_once(t_wall_3d + 18.0, initial_T_k)
        t_h_field = np.full((nz, ny, nx), t_set_k + 18.0, dtype=np.float64)
        return _solve_once(t_h_field, initial_T_k)

    rad_2d = np.hypot(grid.x_centers[None, :], grid.z_centers[:, None])
    hot_zone_mask = (
        (np.abs(grid.y_centers)[None, :, None] <= 0.25 * grid.height)
        & (rad_2d[:, None, :] <= 0.80 * grid.r_furnace)
        & ((grid.region == GAS) | (grid.region == POROUS))
    )
    if not np.any(hot_zone_mask):
        hot_zone_mask = (grid.region == POROUS) | (grid.region == GAS)

    if use_m10_thermal and t_wall_3d is not None:
        t_target_k = float(np.mean(t_wall_3d[hot_zone_mask]))

        def _heater_field(off: float) -> np.ndarray:
            return t_wall_3d + off
    else:
        if len(config.zoneTemperatures) == 3:
            z_prof = _zone_heater_temperature_k(config, ny)
            t_target_k = float(np.mean(z_prof)) - 18.0
            z_delta = (z_prof - 18.0) - t_target_k
        else:
            t_target_k = t_set_k
            z_delta = None

        def _heater_field(off: float) -> np.ndarray:
            if z_delta is not None:
                return np.broadcast_to((t_target_k + z_delta + off)[None, :, None], (nz, ny, nx)).copy()
            return np.full((nz, ny, nx), t_target_k + off, dtype=np.float64)

    offset = 105.0 if surface_radiation is None else 18.0
    res = _solve_once(_heater_field(offset), initial_T_k)
    for _ in range(2):
        t_meas = float(np.mean(res.temperature_k[hot_zone_mask]))
        err = t_target_k - t_meas
        if abs(err) < 0.15:
            break
        offset = float(np.clip(offset + err * 1.10, -200.0, 600.0))
        res = _solve_once(_heater_field(offset), res.temperature_k)
    return res


def solve_thermal_3d(
    config: Config,
    grid: CartesianGrid3D,
    gas: GasMixtureFields,
    k_felt: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    q_em: Optional[np.ndarray] = None,
    initial_T_k: Optional[np.ndarray] = None,
    picard_iters: int = 6,
    surface_radiation: SurfaceRadiation | None = None,
    q_rxn: Optional[np.ndarray] = None,
    effective_flow_slm: Optional[float] = None,
    arrangement: Optional[list[ArrangementObject]] = None,
) -> ThermalResult:
    """3D implicit FVM energy solver with Rosseland or surface exchange in the cavity."""
    if (
        config.thermalBoundaryMode != "legacy"
        or _uses_m10_thermal_profile(config)
        or (uses_m10_3d_bare_wall_heating(config) and not np.any(grid.region == HEATER))
    ):
        return _solve_thermal_3d_danckwerts_pid(
            config,
            grid,
            gas,
            k_felt,
            ux,
            uy,
            uz,
            q_em=q_em,
            initial_T_k=initial_T_k,
            picard_iters=picard_iters,
            surface_radiation=surface_radiation,
            q_rxn=q_rxn,
            effective_flow_slm=effective_flow_slm,
            arrangement=arrangement,
        )
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    n_tot = nz * ny * nx
    idx = np.arange(n_tot, dtype=np.int32).reshape(nz, ny, nx)

    t_set_k = config.temperature + 273.15
    t_in_k = 300.0
    t_amb_k = 300.0

    out_mask = grid.region == OUTSIDE
    if initial_T_k is not None and initial_T_k.shape == (nz, ny, nx):
        T = np.clip(initial_T_k.copy(), 285.0, 2400.0)
    else:
        T = np.full((nz, ny, nx), t_set_k - 15.0, dtype=np.float64)
        T[grid.inlet_mask] = t_in_k
        T[out_mask] = t_amb_k

    q_src = q_em.copy() if q_em is not None else np.zeros((nz, ny, nx), dtype=np.float64)
    if q_rxn is not None and config.includeReactionEnthalpy:
        q_src = q_src + q_rxn
    rad_opaque = _radiative_opaque_mask(grid.region)

    k_base = _build_k_eff(grid.region, grid.porous_frac, gas.k_g, k_felt)
    beta_r = np.where(grid.region == POROUS, 100.0 * grid.porous_frac + 1.8 * (1.0 - grid.porous_frac), 1.8)

    out_x = (grid.region[:, :, :-1] == OUTSIDE) | (grid.region[:, :, 1:] == OUTSIDE)
    out_y = (grid.region[:, :-1, :] == OUTSIDE) | (grid.region[:, 1:, :] == OUTSIDE)
    out_z = (grid.region[:-1, :, :] == OUTSIDE) | (grid.region[1:, :, :] == OUTSIDE)

    ax, ay, az = grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy
    rho_cp = gas.rho * gas.cp
    flux_x = np.where(out_x, 0.0, 0.5 * (rho_cp[:, :, :-1] + rho_cp[:, :, 1:]) * 0.5 * (ux[:, :, :-1] + ux[:, :, 1:]) * ax)
    flux_y = np.where(out_y, 0.0, 0.5 * (rho_cp[:, :-1, :] + rho_cp[:, 1:, :]) * 0.5 * (uy[:, :-1, :] + uy[:, 1:, :]) * ay)
    flux_z = np.where(out_z, 0.0, 0.5 * (rho_cp[:-1, :, :] + rho_cp[1:, :, :]) * 0.5 * (uz[:-1, :, :] + uz[1:, :, :]) * az)

    if config.heatingMode == "ecvi":
        u_wall = 55.0
        t_wall_ext = t_set_k
    else:
        u_wall = float(config.wallInsulationU)
        t_wall_ext = t_amb_k

    # Correct Cartesian staircased cylinder perimeter (4D -> pi*D) on lateral x/z wall faces
    lat_corr = float(np.pi / 4.0)
    ua_wall = np.zeros((nz, ny, nx), dtype=np.float64)
    ua_wall[:, :, :-1] += np.where((~out_mask[:, :, :-1]) & out_mask[:, :, 1:], u_wall * ax * lat_corr, 0.0)
    ua_wall[:, :, 1:] += np.where((~out_mask[:, :, 1:]) & out_mask[:, :, :-1], u_wall * ax * lat_corr, 0.0)
    ua_wall[:-1, :, :] += np.where((~out_mask[:-1, :, :]) & out_mask[1:, :, :], u_wall * az * lat_corr, 0.0)
    ua_wall[1:, :, :] += np.where((~out_mask[1:, :, :]) & out_mask[:-1, :, :], u_wall * az * lat_corr, 0.0)
    ua_wall[:, :, 0] += np.where((~out_mask[:, :, 0]) & (~grid.inlet_mask[:, :, 0]) & (~grid.outlet_mask[:, :, 0]), u_wall * ax * lat_corr, 0.0)
    ua_wall[:, :, -1] += np.where((~out_mask[:, :, -1]) & (~grid.inlet_mask[:, :, -1]) & (~grid.outlet_mask[:, :, -1]), u_wall * ax * lat_corr, 0.0)
    ua_wall[0, :, :] += np.where(~out_mask[0, :, :], u_wall * az * lat_corr, 0.0)
    ua_wall[-1, :, :] += np.where(~out_mask[-1, :, :], u_wall * az * lat_corr, 0.0)
    ua_wall[:, 0, :] += np.where((~out_mask[:, 0, :]) & (~grid.inlet_mask[:, 0, :]) & (~grid.outlet_mask[:, 0, :]), u_wall * ay, 0.0)
    ua_wall[:, -1, :] += np.where((~out_mask[:, -1, :]) & (~grid.inlet_mask[:, -1, :]) & (~grid.outlet_mask[:, -1, :]), u_wall * ay, 0.0)

    heater_fixed = (grid.region == HEATER) if config.heatingMode == "resistance" else np.zeros((nz, ny, nx), dtype=bool)
    t_heater = t_set_k + 18.0
    fixed_t = heater_fixed | grid.inlet_mask | out_mask

    row_cat = np.concatenate([
        idx.ravel(),
        idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel(),
        idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel(),
        idx[:-1, :, :].ravel(), idx[1:, :, :].ravel(),
    ])
    col_cat = np.concatenate([
        idx.ravel(),
        idx[:, :, 1:].ravel(), idx[:, :, :-1].ravel(),
        idx[:, 1:, :].ravel(), idx[:, :-1, :].ravel(),
        idx[1:, :, :].ravel(), idx[:-1, :, :].ravel(),
    ])

    iters_done = 0
    residuals = []
    for it in range(picard_iters if surface_radiation is None else max(12, picard_iters)):
        iters_done = it + 1
        # Rosseland radiation thermal conductivity across open gas cavity & felt
        k_rad_cav = np.where(rad_opaque, 0.0, 16.0 * SIGMA_SB * (T ** 3) / (3.0 * beta_r))
        if surface_radiation is not None:
            k_rad_cav = np.where(grid.region == POROUS, k_rad_cav, 0.0)
        k_eff = k_base + k_rad_cav

        kx = 2.0 * k_eff[:, :, :-1] * k_eff[:, :, 1:] / np.maximum(k_eff[:, :, :-1] + k_eff[:, :, 1:], 1.0e-12)
        ky = 2.0 * k_eff[:, :-1, :] * k_eff[:, 1:, :] / np.maximum(k_eff[:, :-1, :] + k_eff[:, 1:, :], 1.0e-12)
        kz = 2.0 * k_eff[:-1, :, :] * k_eff[1:, :, :] / np.maximum(k_eff[:-1, :, :] + k_eff[1:, :, :], 1.0e-12)

        diff_x = np.where(out_x, 0.0, kx * ax / grid.dx)
        diff_y = np.where(out_y, 0.0, ky * ay / grid.dy)
        diff_z = np.where(out_z, 0.0, kz * az / grid.dz)

        # Add radiative surface coupling across opaque-to-gas interfaces
        t_face_x = 0.5 * (T[:, :, :-1] + T[:, :, 1:])
        t_face_y = 0.5 * (T[:, :-1, :] + T[:, 1:, :])
        t_face_z = 0.5 * (T[:-1, :, :] + T[1:, :, :])
        h_rad_x = 4.0 * 0.85 * SIGMA_SB * (t_face_x ** 3) * ax
        h_rad_y = 4.0 * 0.85 * SIGMA_SB * (t_face_y ** 3) * ay
        h_rad_z = 4.0 * 0.85 * SIGMA_SB * (t_face_z ** 3) * az

        int_rad_x = (~out_x) & (rad_opaque[:, :, :-1] != rad_opaque[:, :, 1:])
        int_rad_y = (~out_y) & (rad_opaque[:, :-1, :] != rad_opaque[:, 1:, :])
        int_rad_z = (~out_z) & (rad_opaque[:-1, :, :] != rad_opaque[1:, :, :])

        if surface_radiation is None:
            diff_x = np.where(int_rad_x, diff_x + h_rad_x, diff_x)
            diff_y = np.where(int_rad_y, diff_y + h_rad_y, diff_y)
            diff_z = np.where(int_rad_z, diff_z + h_rad_z, diff_z)

        ae = diff_x + np.maximum(-flux_x, 0.0)
        aw = diff_x + np.maximum(flux_x, 0.0)
        an = diff_y + np.maximum(-flux_y, 0.0)
        as_ = diff_y + np.maximum(flux_y, 0.0)
        af = diff_z + np.maximum(-flux_z, 0.0)
        ab = diff_z + np.maximum(flux_z, 0.0)

        ap = np.zeros((nz, ny, nx), dtype=np.float64)
        ap[:, :, :-1] += ae
        ap[:, :, 1:] += aw
        ap[:, :-1, :] += an
        ap[:, 1:, :] += as_
        ap[:-1, :, :] += af
        ap[1:, :, :] += ab
        ap += ua_wall

        rhs_t = q_src * grid.cell_vol + ua_wall * t_wall_ext
        if surface_radiation is not None:
            coefficient, source, radiation_residual = surface_radiation.linearize(T, t_set_k)
            ap += coefficient
            rhs_t += source
        ae_m = np.where(fixed_t[:, :, :-1], 0.0, ae)
        aw_m = np.where(fixed_t[:, :, 1:], 0.0, aw)
        an_m = np.where(fixed_t[:, :-1, :], 0.0, an)
        as_m = np.where(fixed_t[:, 1:, :], 0.0, as_)
        af_m = np.where(fixed_t[:-1, :, :], 0.0, af)
        ab_m = np.where(fixed_t[1:, :, :], 0.0, ab)
        ap_m = np.where(fixed_t, 1.0, ap)

        rhs_t = np.where(fixed_t, T, rhs_t)
        rhs_t[heater_fixed] = t_heater
        rhs_t[grid.inlet_mask] = t_in_k
        rhs_t[out_mask] = t_amb_k

        vals = np.concatenate([ap_m.ravel(), -ae_m.ravel(), -aw_m.ravel(), -an_m.ravel(), -as_m.ravel(), -af_m.ravel(), -ab_m.ravel()])
        mat = sp.coo_matrix((vals, (row_cat, col_cat)), shape=(n_tot, n_tot)).tocsr()
        inv_d = 1.0 / np.maximum(ap_m.ravel(), 1.0e-18)
        m_pre = spla.LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v)
        sol, _ = spla.bicgstab(mat, rhs_t.ravel(), x0=T.ravel(), M=m_pre, rtol=1e-5, maxiter=220)
        T_new = np.clip(sol.reshape(nz, ny, nx), 285.0, 2500.0)
        d_t = float(np.max(np.abs(T_new - T)))
        T = 0.75 * T_new + 0.25 * T
        lhs = mat @ T.ravel()
        residuals.append({"energy": relative_residual(lhs, rhs_t.ravel())})
        if surface_radiation is not None:
            residuals[-1]["radiation"] = radiation_residual
        if d_t < 0.3:
            break

    if config.heatingMode == "resistance":
        p_wall = float(np.sum(ua_wall[~out_mask] * (T[~out_mask] - t_wall_ext)))
        thermal_power_w = max(0.0, p_wall)
    else:
        thermal_power_w = float(np.sum(q_src[~out_mask]) * grid.cell_vol)

    T_c = T - 273.15
    in_mask = ~out_mask
    felt_mask = grid.region == POROUS
    in_vals = T_c[in_mask]
    felt_vals = T_c[felt_mask] if np.any(felt_mask) else in_vals
    return ThermalResult(
        temperature_k=T,
        radiation_g=4.0 * SIGMA_SB * (T ** 4),
        energy_defect_w=float(np.sum((lhs - rhs_t.ravel())[~fixed_t.ravel()])),
        mean_c=float(np.mean(in_vals)),
        min_c=float(np.min(in_vals)),
        max_c=float(np.max(in_vals)),
        felt_mean_c=float(np.mean(felt_vals)),
        felt_delta_c=float(np.max(felt_vals) - np.min(felt_vals)),
        thermal_power_w=thermal_power_w,
        iterations=iters_done,
        residuals=residuals,
    )
