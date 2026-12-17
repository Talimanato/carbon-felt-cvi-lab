from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .boundary_audit import resolve_inlet_flow_slm, slm_to_mass_flow
from .config import BuoyancyMode, Config
from .geometry import (
    CONDUCTIVE_SPACER,
    DISTRIBUTOR,
    GAS,
    GRATE,
    ELECTRODE_BOT,
    ELECTRODE_TOP,
    HEATER,
    OUTSIDE,
    POROUS,
    SOLID_GRAPHITE,
    SUSCEPTOR,
    CartesianGrid3D,
    CylindricalGrid,
)
from .materials import R_GAS, GasMixtureFields
from .diagnostics import relative_residual


@dataclass
class FlowResult2D:
    ur: np.ndarray            # (ny, nr) radial velocity [m/s]
    uy: np.ndarray            # (ny, nr) axial velocity [m/s]
    ur_face: np.ndarray       # (ny, nr-1) radial face velocity [m/s]
    uy_face: np.ndarray       # (ny-1, nr) axial face velocity [m/s]
    speed: np.ndarray         # (ny, nr) |u| [m/s]
    p: np.ndarray             # (ny, nr) gauge pressure [Pa]
    pressure_drop_pa: float
    mass_imbalance: float
    reynolds_number: float
    iterations: int
    residuals: list[dict[str, float]] = field(default_factory=list)
    inlet_velocity_ms: float = 0.0
    inlet_mass_flow_kg_s: float = 0.0
    inlet_vol_flow_m3_s: float = 0.0
    effective_flow_slm: float = 0.0
    expansion_ratio: float = 1.0


@dataclass
class FlowResult3D:
    ux: np.ndarray            # (nz, ny, nx) [m/s]
    uy: np.ndarray            # (nz, ny, nx) [m/s]
    uz: np.ndarray            # (nz, ny, nx) [m/s]
    ux_face: np.ndarray       # (nz, ny, nx-1) x-face velocity [m/s]
    uy_face: np.ndarray       # (nz, ny-1, nx) y-face velocity [m/s]
    uz_face: np.ndarray       # (nz-1, ny, nx) z-face velocity [m/s]
    speed: np.ndarray         # (nz, ny, nx) [m/s]
    p: np.ndarray             # (nz, ny, nx) gauge pressure [Pa]
    pressure_drop_pa: float
    mass_imbalance: float
    reynolds_number: float
    iterations: int
    residuals: list[dict[str, float]] = field(default_factory=list)
    inlet_velocity_ms: float = 0.0
    inlet_mass_flow_kg_s: float = 0.0
    inlet_vol_flow_m3_s: float = 0.0
    effective_flow_slm: float = 0.0
    expansion_ratio: float = 1.0


def _opaque_mask(region: np.ndarray) -> np.ndarray:
    return (
        (region == SOLID_GRAPHITE)
        | (region == HEATER)
        | (region == SUSCEPTOR)
        | (region == ELECTRODE_TOP)
        | (region == ELECTRODE_BOT)
        | (region == OUTSIDE)
    )


def _darcy_drag(region: np.ndarray, porous_frac: np.ndarray, solid_frac: np.ndarray, mu: np.ndarray, kappa_felt: np.ndarray) -> np.ndarray:
    """Compute mu / kappa volumetric Darcy drag coefficient [kg/(m^3*s)]."""
    drag = np.zeros(region.shape, dtype=np.float64)
    p_mask = region == POROUS
    drag[p_mask] = porous_frac[p_mask] * mu[p_mask] / np.maximum(kappa_felt[p_mask], 1.0e-15)
    d_mask = (region == DISTRIBUTOR) | (region == CONDUCTIVE_SPACER)
    drag[d_mask] = mu[d_mask] / 2.0e-9
    g_mask = region == GRATE
    drag[g_mask] = np.clip(solid_frac[g_mask], 0.0, 1.0) * mu[g_mask] / 1.0e-8
    drag[_opaque_mask(region)] = 1.0e10
    return drag


def _cylindrical_projection_weights_3d(grid: CartesianGrid3D) -> tuple[np.ndarray, np.ndarray]:
    """Return (cos^2(theta), sin^2(theta)) of shape (nz, 1, nx) for 3D cylindrical-radial projection."""
    x2 = (grid.x_centers ** 2)[None, None, :]
    z2 = (grid.z_centers ** 2)[:, None, None]
    r2 = x2 + z2
    positive = r2 > 1.0e-24
    r2_safe = np.where(positive, r2, 1.0)
    cos2 = np.where(positive, x2 / r2_safe, 0.5)
    sin2 = np.where(positive, z2 / r2_safe, 0.5)
    return cos2, sin2


def _compute_buoyancy_force_y(
    rho: np.ndarray,
    T_K: np.ndarray,
    vol: np.ndarray | float,
    opaque: np.ndarray,
    gravity: float,
    buoyancy_mode: BuoyancyMode,
) -> tuple[np.ndarray, float, float]:
    """Compute vertical buoyancy force density f_buoy_y [N/m^3] (+y upward) and volume-weighted (rho_ref, T_ref)."""
    fluid = ~opaque
    if not np.any(fluid):
        return np.zeros_like(rho), 0.03, 1300.0

    if np.ndim(vol) == 0:
        rho_ref = float(np.mean(rho[fluid]))
        t_ref = float(np.mean(T_K[fluid]))
    else:
        v_fl = np.asarray(vol, dtype=np.float64)[fluid]
        v_sum = max(float(np.sum(v_fl)), 1.0e-30)
        rho_ref = float(np.sum(rho[fluid] * v_fl) / v_sum)
        t_ref = float(np.sum(T_K[fluid] * v_fl) / v_sum)

    if buoyancy_mode == "off" or gravity <= 0.0:
        return np.zeros_like(rho), rho_ref, t_ref

    if (
        float(np.max(T_K[fluid]) - np.min(T_K[fluid])) <= 1.0e-12
        and float(np.max(rho[fluid]) - np.min(rho[fluid])) <= 1.0e-15
    ):
        return np.zeros_like(rho), rho_ref, t_ref

    if buoyancy_mode == "boussinesq":
        beta_ref = 1.0 / max(t_ref, 250.0)
        f_buoy_y = rho_ref * gravity * beta_ref * (T_K - t_ref)
    else:
        # Exact hydrostatic-subtracted variable-density buoyancy: f_y = -(rho - rho_ref) * g
        f_buoy_y = (rho_ref - rho) * gravity
    f_buoy_y = np.where(opaque, 0.0, f_buoy_y)
    return f_buoy_y, rho_ref, t_ref


def compute_buoyancy_diagnostics(
    config: Config,
    grid: CylindricalGrid | CartesianGrid3D,
    gas: GasMixtureFields,
    T_K: np.ndarray,
    flow: FlowResult2D | FlowResult3D,
    *,
    buoyancy_mode: BuoyancyMode,
    outer_iters: int,
    outer_converged: bool,
) -> dict[str, Any]:
    """Compute additive diagnostics.buoyancy telemetry block for M10-A."""
    use_rz = isinstance(grid, CylindricalGrid)
    opaque = _opaque_mask(grid.region)
    fluid = ~opaque
    gas_mask = grid.region == GAS
    active = gas_mask if np.any(gas_mask) else fluid
    vol = grid.vol if use_rz else np.full(grid.region.shape, grid.cell_vol, dtype=np.float64)

    v_act = vol[active]
    v_sum = max(float(np.sum(v_act)), 1.0e-30)
    rho_ref = float(np.sum(gas.rho[active] * v_act) / v_sum)
    mu_ref = float(np.sum(gas.mu[active] * v_act) / v_sum)
    k_ref = float(np.sum(gas.k_g[active] * v_act) / v_sum)
    cp_ref = float(np.sum(gas.cp[active] * v_act) / v_sum)
    nu_ref = mu_ref / max(rho_ref, 1.0e-12)
    alpha_ref = k_ref / max(rho_ref * cp_ref, 1.0e-12)
    pr_ref = nu_ref / max(alpha_ref, 1.0e-12)

    t_act = T_K[active]
    rho_act = gas.rho[active]
    t_min_k = float(np.min(t_act))
    t_max_k = float(np.max(t_act))
    dT_strat = t_max_k - t_min_k
    rho_min = float(np.min(rho_act))
    rho_max = float(np.max(rho_act))
    drho_over_rho = (rho_max - rho_min) / max(rho_ref, 1.0e-12)

    L_char = 2.0 * grid.r_furnace
    u_char = flow.inlet_mass_flow_kg_s / max(rho_ref * math.pi * (grid.r_furnace ** 2), 1.0e-12)
    re_num = rho_ref * u_char * L_char / max(mu_ref, 1.0e-12)
    pe_num = re_num * pr_ref

    g_eff = 0.0 if buoyancy_mode == "off" else float(config.gravity)
    if buoyancy_mode == "boussinesq":
        t_ref = float(np.sum(t_act * v_act) / v_sum)
        beta_dt = dT_strat / max(t_ref, 250.0)
        gr_num = g_eff * beta_dt * (L_char ** 3) / max(nu_ref ** 2, 1.0e-20)
    else:
        gr_num = g_eff * drho_over_rho * (L_char ** 3) / max(nu_ref ** 2, 1.0e-20)
    ra_num = gr_num * pr_ref
    ri_num = gr_num / max(re_num ** 2, 1.0e-20)
    stokes_buoy = gr_num / max(re_num, 1.0e-20)

    uy = flow.uy
    if config.route == "bottom":
        counter = active & (uy < -max(1.0e-5, 0.02 * u_char))
    elif config.route == "top":
        counter = active & (uy > max(1.0e-5, 0.02 * u_char))
    else:
        ux_arr = flow.ux if not use_rz else np.zeros_like(uy)
        counter = active & (ux_arr < -max(1.0e-5, 0.02 * u_char))
    recirc_pct = float(np.sum(vol[counter]) / v_sum * 100.0)
    max_uy_mag = float(np.max(np.abs(uy[active]))) if np.any(active) else 0.0

    return {
        "mode": buoyancy_mode,
        "grashofNumber": round(gr_num, 4),
        "reynoldsNumber": round(re_num, 4),
        "richardsonNumber": round(ri_num, 4),
        "rayleighNumber": round(ra_num, 4),
        "pecletNumber": round(pe_num, 4),
        "stokesBuoyancyNumber": round(stokes_buoy, 4),
        "maxBuoyancyVelocityMs": round(max_uy_mag, 5),
        "recirculationFractionPct": round(recirc_pct, 2),
        "thermalStratificationC": round(dT_strat, 2),
        "densityContrastRatio": round(rho_max / max(rho_min, 1.0e-12), 4),
        "outerCouplingIterations": int(outer_iters),
        "converged": bool(outer_converged),
    }


def solve_flow_2d(
    config: Config,
    grid: CylindricalGrid,
    gas: GasMixtureFields,
    kappa_felt: np.ndarray,
    T_K: np.ndarray,
    initial_guess: Optional[FlowResult2D] = None,
    max_iters: int = 6,
    effective_flow_slm: Optional[float] = None,
    kappa_radial: Optional[np.ndarray] = None,
    kappa_axial: Optional[np.ndarray] = None,
    molar_source_mol_m3_s: Optional[np.ndarray] = None,
    buoyancy_mode: Optional[BuoyancyMode] = None,
) -> FlowResult2D:
    """Solve axisymmetric Navier-Stokes + Darcy-Brinkman + Boussinesq on a staggered MAC grid via Oseen-Picard."""
    if not np.any(grid.inlet_mask) or grid.inlet_area <= 0.0:
        raise ValueError("进气口完全无可通流网格单元，请增大开口、加密网格或移动遮挡构件")
    if not np.any(grid.outlet_mask):
        raise ValueError("出气口没有可通流网格单元，请增大开口、加密网格或移动遮挡构件")
    ny, nr = grid.ny, grid.nr
    rho = gas.rho
    mu = gas.mu
    opaque = _opaque_mask(grid.region)
    k_rad = kappa_felt if kappa_radial is None else kappa_radial
    k_ax = kappa_felt if kappa_axial is None else kappa_axial
    drag_horizontal = _darcy_drag(grid.region, grid.porous_frac, grid.solid_frac, mu, k_rad * config.permeabilityRadial)
    drag_axial = _darcy_drag(grid.region, grid.porous_frac, grid.solid_frac, mu, k_ax * config.permeabilityAxial)

    inlet_row = 0 if config.route == "bottom" else ny - 1
    inlet_r_mask = grid.inlet_mask[inlet_row, :]
    inlet_area_row = grid.area_y[0 if config.route == "bottom" else -1, inlet_r_mask]
    inlet_area_sum = float(np.sum(inlet_area_row))

    rho_in_vals = rho[inlet_row, inlet_r_mask]
    if float(np.max(rho_in_vals) - np.min(rho_in_vals)) == 0.0:
        rho_in_mean = float(np.mean(rho_in_vals))
    else:
        rho_in_mean = float(np.sum(rho_in_vals * inlet_area_row) / max(inlet_area_sum, 1.0e-30))

    if effective_flow_slm is None:
        t_in_vals = T_K[inlet_row, inlet_r_mask]
        if float(np.max(t_in_vals) - np.min(t_in_vals)) == 0.0:
            t_in_k = float(np.mean(t_in_vals))
        else:
            t_in_k = float(inlet_area_sum / np.sum(inlet_area_row / np.maximum(t_in_vals, 1.0)))
        flow_slm, _ = resolve_inlet_flow_slm(config, grid, t_in_k)
    else:
        flow_slm = float(effective_flow_slm)
    m_dot_in = slm_to_mass_flow(flow_slm, gas.molar_mass)

    in_sign = 1.0 if config.route == "bottom" else -1.0
    u_in_mag = m_dot_in / max(rho_in_mean * grid.inlet_area, 1.0e-30)
    uy_in = in_sign * u_in_mag

    m_dot_in_actual = float(np.sum(rho[inlet_row, inlet_r_mask] * u_in_mag * inlet_area_row))
    q_in_vol_actual = float(u_in_mag * inlet_area_sum)

    # Staggered face sizes
    n_ur = ny * (nr - 1)
    n_uy = (ny - 1) * nr
    n_p = ny * nr
    n_tot = n_ur + n_uy + n_p

    idx_ur = np.arange(n_ur, dtype=np.int32).reshape(ny, nr - 1)
    idx_uy = (n_ur + np.arange(n_uy, dtype=np.int32)).reshape(ny - 1, nr)
    idx_p = (n_ur + n_uy + np.arange(n_p, dtype=np.int32)).reshape(ny, nr)

    # Face densities and properties
    rho_r = 0.5 * (rho[:, :-1] + rho[:, 1:])
    rho_y = 0.5 * (rho[:-1, :] + rho[1:, :])
    mu_r = 2.0 * mu[:, :-1] * mu[:, 1:] / np.maximum(mu[:, :-1] + mu[:, 1:], 1.0e-18)
    mu_y = 2.0 * mu[:-1, :] * mu[1:, :] / np.maximum(mu[:-1, :] + mu[1:, :], 1.0e-18)

    drag_r = 0.5 * (drag_horizontal[:, :-1] + drag_horizontal[:, 1:])
    drag_y = 0.5 * (drag_axial[:-1, :] + drag_axial[1:, :])

    vol_r = 0.5 * (grid.vol[:, :-1] + grid.vol[:, 1:])
    vol_y = 0.5 * (grid.vol[:-1, :] + grid.vol[1:, :])

    face_op_r = opaque[:, :-1] | opaque[:, 1:]
    face_op_y = opaque[:-1, :] | opaque[1:, :]

    b_mode: BuoyancyMode = config.buoyancyMode if buoyancy_mode is None else buoyancy_mode
    use_m10a = b_mode != "legacy"

    if use_m10a:
        f_buoy_y, rho_ref, _ = _compute_buoyancy_force_y(
            rho, T_K, grid.vol, opaque, config.gravity, b_mode
        )
    else:
        # Pre-M10 bit-exact legacy path (MAX_ABS_DIFF == 0.0 on CVI-7/1 and test_flow.py)
        rho_ref = float(np.mean(rho[~opaque])) if np.any(~opaque) else 0.03
        f_buoy_y = (rho_ref - rho) * config.gravity
        f_buoy_y[opaque] = 0.0
    buoy_face_y = 0.5 * (f_buoy_y[:-1, :] + f_buoy_y[1:, :]) * vol_y
    if config.forchheimerBeta > 0.0 and initial_guess is not None and initial_guess.speed.shape == (ny, nr):
        forch = np.where(grid.region == POROUS, grid.porous_frac * rho * config.forchheimerBeta * initial_guess.speed, 0.0)
        drag_r = drag_r + 0.5 * (forch[:, :-1] + forch[:, 1:])
        drag_y = drag_y + 0.5 * (forch[:-1, :] + forch[1:, :])

    # Diffusion coefficients on staggered ur control volume
    # Radial neighbors at cell centers r_centers[0..nr-1]
    area_rc_e = (2.0 * np.pi * grid.r_centers[1:] * grid.dy)[None, :]    # (1, nr-1)
    area_rc_w = (2.0 * np.pi * grid.r_centers[:-1] * grid.dy)[None, :]   # (1, nr-1)
    diff_ur_e = mu[:, 1:] * area_rc_e / grid.dr
    diff_ur_w = mu[:, :-1] * area_rc_w / grid.dr
    area_yn_ur = 0.5 * (grid.area_y[1:-1, :-1] + grid.area_y[1:-1, 1:])
    mu_yn_ur = 0.25 * (mu[:-1, :-1] + mu[:-1, 1:] + mu[1:, :-1] + mu[1:, 1:])
    diff_ur_n = mu_yn_ur * area_yn_ur / grid.dy

    # Diffusion coefficients on staggered uy control volume
    area_xe_uy = 0.5 * (grid.area_r[:-1, 1:-1] + grid.area_r[1:, 1:-1])
    mu_xe_uy = 0.25 * (mu[:-1, :-1] + mu[1:, :-1] + mu[:-1, 1:] + mu[1:, 1:])
    diff_uy_e = mu_xe_uy * area_xe_uy / grid.dr
    area_yc_n = grid.area_y[1:-1, :]   # (ny-1, nr)
    diff_uy_n = mu[1:, :] * area_yc_n / grid.dy
    diff_uy_s = mu[:-1, :] * area_yc_n / grid.dy

    # Initialize Oseen advection field
    has_warm_guess = False
    if use_m10a:
        if (
            initial_guess is not None
            and initial_guess.ur_face.shape == (ny, nr - 1)
            and initial_guess.uy_face.shape == (ny - 1, nr)
        ):
            ur_f = initial_guess.ur_face.copy()
            uy_f = initial_guess.uy_face.copy()
            has_warm_guess = (
                float(np.max(np.abs(uy_f))) > 1.0e-9 or float(np.max(np.abs(ur_f))) > 1.0e-9
            )
        else:
            ur_f = np.zeros((ny, nr - 1), dtype=np.float64)
            uy_f = np.zeros((ny - 1, nr), dtype=np.float64)
    elif initial_guess is not None and initial_guess.ur.shape == (ny, nr):
        ur_f = 0.5 * (initial_guess.ur[:, :-1] + initial_guess.ur[:, 1:])
        uy_f = 0.5 * (initial_guess.uy[:-1, :] + initial_guess.uy[1:, :])
    else:
        ur_f = np.zeros((ny, nr - 1), dtype=np.float64)
        uy_f = np.zeros((ny - 1, nr), dtype=np.float64)
    ur_f[face_op_r] = 0.0
    uy_f[face_op_y] = 0.0

    p_fixed = opaque | grid.outlet_mask

    # Static continuity + pressure-gradient blocks
    c_rows: list[np.ndarray] = []
    c_cols: list[np.ndarray] = []
    c_vals: list[np.ndarray] = []

    # Pressure gradient in ur momentum: +(p[y, f+1] - p[y, f]) * area_r[y, f+1]
    m_r_act = ~face_op_r
    ar_act = grid.area_r[:, 1:-1]
    c_rows.extend([idx_ur[m_r_act], idx_ur[m_r_act]])
    c_cols.extend([idx_p[:, 1:][m_r_act], idx_p[:, :-1][m_r_act]])
    c_vals.extend([ar_act[m_r_act], -ar_act[m_r_act]])

    # Pressure gradient in uy momentum: +(p[f+1, r] - p[f, r]) * area_y[f+1, r]
    m_y_act = ~face_op_y
    ay_act = grid.area_y[1:-1, :]
    c_rows.extend([idx_uy[m_y_act], idx_uy[m_y_act]])
    c_cols.extend([idx_p[1:, :][m_y_act], idx_p[:-1, :][m_y_act]])
    c_vals.extend([ay_act[m_y_act], -ay_act[m_y_act]])

    # Continuity on non-fixed p cells: outflow - inflow = source_inlet
    p_act = ~p_fixed
    # East face ur[y, r] leaves cell (y, r) and enters (y, r+1)
    fr_coeff = rho_r * ar_act
    m_ce = p_act[:, :-1]
    m_cw = p_act[:, 1:]
    c_rows.extend([idx_p[:, :-1][m_ce], idx_p[:, 1:][m_cw]])
    c_cols.extend([idx_ur[m_ce], idx_ur[m_cw]])
    c_vals.extend([fr_coeff[m_ce], -fr_coeff[m_cw]])

    fy_coeff = rho_y * ay_act
    m_cn = p_act[:-1, :]
    m_cs = p_act[1:, :]
    c_rows.extend([idx_p[:-1, :][m_cn], idx_p[1:, :][m_cs]])
    c_cols.extend([idx_uy[m_cn], idx_uy[m_cs]])
    c_vals.extend([fy_coeff[m_cn], -fy_coeff[m_cs]])

    # Pinned pressure cells (outlet_mask | opaque) and tiny stabilization on continuity diagonal
    c_rows.append(idx_p[p_fixed])
    c_cols.append(idx_p[p_fixed])
    c_vals.append(np.ones(int(np.sum(p_fixed)), dtype=np.float64))

    c_rows.append(idx_p[p_act])
    c_cols.append(idx_p[p_act])
    c_vals.append(np.full(int(np.sum(p_act)), -1.0e-15, dtype=np.float64))

    # Static RHS
    rhs_full = np.zeros(n_tot, dtype=np.float64)
    rhs_uy_view = rhs_full[n_ur : n_ur + n_uy].reshape(ny - 1, nr)
    rhs_p_view = rhs_full[n_ur + n_uy :].reshape(ny, nr)
    rhs_uy_view[:, :] = np.where(face_op_y, 0.0, buoy_face_y)
    if config.route == "bottom":
        rhs_p_view[0, inlet_r_mask] = rho[0, inlet_r_mask] * u_in_mag * grid.area_y[0, inlet_r_mask]
    else:
        rhs_p_view[-1, inlet_r_mask] = rho[-1, inlet_r_mask] * u_in_mag * grid.area_y[-1, inlet_r_mask]
    sum_s_exp = 0.0
    if molar_source_mol_m3_s is not None:
        s_eq = np.where(p_act, gas.molar_mass * molar_source_mol_m3_s * grid.vol, 0.0)
        rhs_p_view += s_eq
        sum_s_exp = float(np.sum(s_eq))

    mu_ref_est = float(np.mean(mu[~opaque])) if np.any(~opaque) else 4.0e-5
    f_buoy_max = float(np.max(np.abs(f_buoy_y))) if (use_m10a and f_buoy_y.size) else 0.0
    gr_est = (
        rho_ref * f_buoy_max * ((2.0 * grid.r_furnace) ** 3) / max(mu_ref_est ** 2, 1.0e-20)
        if use_m10a
        else 0.0
    )
    omega_u = 0.55 if gr_est > 1.0e5 else 0.70
    prev_diff = float("inf")

    p = np.zeros((ny, nr), dtype=np.float64)
    iters_done = 0

    residuals = []
    for it in range(max_iters):
        iters_done = it + 1

        # Build advective mass fluxes on staggered ur faces
        if it == 0 and (not use_m10a or not has_warm_guess):
            ur_adv = np.zeros_like(ur_f)
            uy_adv = np.zeros_like(uy_f)
        else:
            ur_adv = ur_f
            uy_adv = uy_f

        # --- ur momentum fluxes ---
        ur_ext = np.zeros((ny, nr), dtype=np.float64)  # cell-center r-velocities for East/West faces of ur
        ur_ext[:, 1:-1] = 0.5 * (ur_adv[:, :-1] + ur_adv[:, 1:])
        ur_ext[:, 0] = 0.5 * ur_adv[:, 0]
        ur_ext[:, -1] = 0.5 * ur_adv[:, -1]

        fe_ur = rho[:, 1:] * ur_ext[:, 1:] * area_rc_e
        fw_ur = rho[:, :-1] * ur_ext[:, :-1] * area_rc_w
        fn_ur = 0.5 * (rho_y[:, :-1] * uy_adv[:, :-1] * grid.area_y[1:-1, :-1] + rho_y[:, 1:] * uy_adv[:, 1:] * grid.area_y[1:-1, 1:])

        ae_ur = diff_ur_e[:, :-1] + np.maximum(-fe_ur[:, :-1], 0.0)
        aw_ur = diff_ur_w[:, 1:] + np.maximum(fw_ur[:, 1:], 0.0)
        an_ur = diff_ur_n + np.maximum(-fn_ur, 0.0)
        as_ur = diff_ur_n + np.maximum(fn_ur, 0.0)

        ap_ur = np.zeros((ny, nr - 1), dtype=np.float64)
        ap_ur[:, :-1] += ae_ur
        ap_ur[:, 1:] += aw_ur
        ap_ur[:, -1] += diff_ur_e[:, -1]   # outer wall ur=0
        ap_ur[:, 0] += diff_ur_w[:, 0]     # r=0 axis ur=0
        ap_ur[:-1, :] += an_ur
        ap_ur[1:, :] += as_ur
        # Top/bottom cap wall shear (ur=0 at cap)
        ap_ur[0, :] += mu_r[0, :] * 0.5 * (grid.area_y[0, :-1] + grid.area_y[0, 1:]) / (0.5 * grid.dy)
        ap_ur[-1, :] += mu_r[-1, :] * 0.5 * (grid.area_y[-1, :-1] + grid.area_y[-1, 1:]) / (0.5 * grid.dy)
        ap_ur += drag_r * vol_r + mu_r * vol_r / (grid.r_faces[None, 1:-1] ** 2)

        # --- uy momentum fluxes ---
        uy_ext = np.zeros((ny, nr), dtype=np.float64)
        uy_ext[1:-1, :] = 0.5 * (uy_adv[:-1, :] + uy_adv[1:, :])
        uy_ext[0, :] = 0.5 * uy_adv[0, :]
        uy_ext[-1, :] = 0.5 * uy_adv[-1, :]
        if config.route == "bottom":
            uy_ext[0, inlet_r_mask] = 0.5 * (uy_in + uy_adv[0, inlet_r_mask])
        else:
            uy_ext[-1, inlet_r_mask] = 0.5 * (uy_in + uy_adv[-1, inlet_r_mask])

        fn_uy = rho[1:, :] * uy_ext[1:, :] * area_yc_n
        fs_uy = rho[:-1, :] * uy_ext[:-1, :] * area_yc_n
        fe_uy = 0.5 * (rho_r[:-1, :] * ur_adv[:-1, :] * grid.area_r[:-1, 1:-1] + rho_r[1:, :] * ur_adv[1:, :] * grid.area_r[1:, 1:-1])

        ae_uy = diff_uy_e + np.maximum(-fe_uy, 0.0)
        aw_uy = diff_uy_e + np.maximum(fe_uy, 0.0)
        an_uy = diff_uy_n[:-1, :] + np.maximum(-fn_uy[:-1, :], 0.0)
        as_uy = diff_uy_s[1:, :] + np.maximum(fs_uy[1:, :], 0.0)

        ap_uy = np.zeros((ny - 1, nr), dtype=np.float64)
        ap_uy[:, :-1] += ae_uy
        ap_uy[:, 1:] += aw_uy
        ap_uy[:-1, :] += an_uy
        ap_uy[1:, :] += as_uy
        # Outer cylindrical wall uy=0
        ap_uy[:, -1] += mu_y[:, -1] * 0.5 * (grid.area_r[:-1, -1] + grid.area_r[1:, -1]) / (0.5 * grid.dr)
        # Bottom and top end caps (Dirichlet uy=uy_in on inlet, uy=0 on solid cap, zero gradient on outlet)
        if config.route == "bottom":
            bot_wall_or_inlet = ~grid.outlet_mask[0, :]
            ap_uy[0, bot_wall_or_inlet] += mu[0, bot_wall_or_inlet] * grid.area_y[0, bot_wall_or_inlet] / (0.5 * grid.dy)
            # Inlet advection inflow
            ap_uy[0, inlet_r_mask] += rho[0, inlet_r_mask] * u_in_mag * grid.area_y[0, inlet_r_mask]
            top_wall = ~grid.outlet_mask[-1, :]
            ap_uy[-1, top_wall] += mu[-1, top_wall] * grid.area_y[-1, top_wall] / (0.5 * grid.dy)
        else:
            top_wall_or_inlet = ~grid.outlet_mask[-1, :]
            ap_uy[-1, top_wall_or_inlet] += mu[-1, top_wall_or_inlet] * grid.area_y[-1, top_wall_or_inlet] / (0.5 * grid.dy)
            ap_uy[-1, inlet_r_mask] += rho[-1, inlet_r_mask] * u_in_mag * grid.area_y[-1, inlet_r_mask]
            bot_wall = ~grid.outlet_mask[0, :]
            ap_uy[0, bot_wall] += mu[0, bot_wall] * grid.area_y[0, bot_wall] / (0.5 * grid.dy)
        ap_uy += drag_y * vol_y

        # Assemble momentum rows (replace opaque faces with u = 0)
        m_rows = list(c_rows)
        m_cols = list(c_cols)
        m_vals = list(c_vals)

        ap_ur_m = np.where(face_op_r, 1.0, ap_ur)
        m_rows.append(idx_ur.ravel())
        m_cols.append(idx_ur.ravel())
        m_vals.append(ap_ur_m.ravel())

        m_e_r = (~face_op_r[:, :-1]) & (~face_op_r[:, 1:])
        m_rows.extend([idx_ur[:, :-1][m_e_r], idx_ur[:, 1:][m_e_r]])
        m_cols.extend([idx_ur[:, 1:][m_e_r], idx_ur[:, :-1][m_e_r]])
        m_vals.extend([-ae_ur[m_e_r], -aw_ur[m_e_r]])

        m_n_r = (~face_op_r[:-1, :]) & (~face_op_r[1:, :])
        m_rows.extend([idx_ur[:-1, :][m_n_r], idx_ur[1:, :][m_n_r]])
        m_cols.extend([idx_ur[1:, :][m_n_r], idx_ur[:-1, :][m_n_r]])
        m_vals.extend([-an_ur[m_n_r], -as_ur[m_n_r]])

        ap_uy_m = np.where(face_op_y, 1.0, ap_uy)
        m_rows.append(idx_uy.ravel())
        m_cols.append(idx_uy.ravel())
        m_vals.append(ap_uy_m.ravel())

        m_e_y = (~face_op_y[:, :-1]) & (~face_op_y[:, 1:])
        m_rows.extend([idx_uy[:, :-1][m_e_y], idx_uy[:, 1:][m_e_y]])
        m_cols.extend([idx_uy[:, 1:][m_e_y], idx_uy[:, :-1][m_e_y]])
        m_vals.extend([-ae_uy[m_e_y], -aw_uy[m_e_y]])

        m_n_y = (~face_op_y[:-1, :]) & (~face_op_y[1:, :])
        m_rows.extend([idx_uy[:-1, :][m_n_y], idx_uy[1:, :][m_n_y]])
        m_cols.extend([idx_uy[1:, :][m_n_y], idx_uy[:-1, :][m_n_y]])
        m_vals.extend([-an_uy[m_n_y], -as_uy[m_n_y]])

        rhs_iter = rhs_full.copy()
        rhs_uy_it = rhs_iter[n_ur : n_ur + n_uy].reshape(ny - 1, nr)
        if use_m10a and it == 0 and not has_warm_guess and gr_est > 1.0e5:
            rhs_uy_it[:, :] *= 0.25
        if config.route == "bottom":
            inlet_src = (
                mu[0, inlet_r_mask] * grid.area_y[0, inlet_r_mask] / (0.5 * grid.dy)
                + rho[0, inlet_r_mask] * u_in_mag * grid.area_y[0, inlet_r_mask]
            ) * uy_in
            rhs_uy_it[0, inlet_r_mask] += np.where(face_op_y[0, inlet_r_mask], 0.0, inlet_src)
        else:
            inlet_src = (
                mu[-1, inlet_r_mask] * grid.area_y[-1, inlet_r_mask] / (0.5 * grid.dy)
                + rho[-1, inlet_r_mask] * u_in_mag * grid.area_y[-1, inlet_r_mask]
            ) * uy_in
            rhs_uy_it[-1, inlet_r_mask] += np.where(face_op_y[-1, inlet_r_mask], 0.0, inlet_src)

        mat = sp.coo_matrix(
            (np.concatenate(m_vals), (np.concatenate(m_rows), np.concatenate(m_cols))),
            shape=(n_tot, n_tot),
        ).tocsc()
        sol = spla.spsolve(mat, rhs_iter)
        lhs = mat @ sol
        axes = {"momentumR": slice(0, n_ur), "momentumY": slice(n_ur, n_ur + n_uy), "continuity": slice(n_ur + n_uy, None)}
        residuals.append({key: relative_residual(lhs[rows], rhs_iter[rows]) for key, rows in axes.items()})

        ur_new = sol[:n_ur].reshape(ny, nr - 1)
        uy_new = sol[n_ur : n_ur + n_uy].reshape(ny - 1, nr)
        p = sol[n_ur + n_uy :].reshape(ny, nr)

        if use_m10a:
            if it == 0 and not has_warm_guess:
                ur_f = ur_new
                uy_f = uy_new
            else:
                u_scale = max(
                    u_in_mag,
                    float(np.max(np.abs(uy_new))),
                    float(np.max(np.abs(ur_new))),
                    1.0e-4,
                )
                diff_u = max(
                    float(np.max(np.abs(ur_new - ur_f))),
                    float(np.max(np.abs(uy_new - uy_f))),
                ) / u_scale
                if diff_u > prev_diff * 1.05 and omega_u > 0.35:
                    omega_u = max(0.35, omega_u * 0.85)
                prev_diff = diff_u
                ur_f = omega_u * ur_new + (1.0 - omega_u) * ur_f
                uy_f = omega_u * uy_new + (1.0 - omega_u) * uy_f
                if it >= 1 and diff_u < 2.0e-3:
                    break
        elif it > 0:
            diff_u = max(
                float(np.max(np.abs(ur_new - ur_f))),
                float(np.max(np.abs(uy_new - uy_f))),
            ) / max(u_in_mag, 1.0e-4)
            ur_f = 0.75 * ur_new + 0.25 * ur_f
            uy_f = 0.75 * uy_new + 0.25 * uy_f
            if diff_u < 2.0e-3:
                break
        else:
            ur_f = ur_new
            uy_f = uy_new

    # Exact mass balance at outlet
    if config.route == "bottom":
        m_out_final = float(np.sum(rho_y[-1, grid.outlet_mask[-1, :]] * uy_f[-1, grid.outlet_mask[-1, :]] * grid.area_y[-2, grid.outlet_mask[-1, :]]))
        # Also include radial inflow to outlet_mask[-1, :] if nozzle has multiple radial cells
        # Actually total flux entering outlet_mask row from interior = net divergence into outlet_mask cells
        m_out_cells = np.zeros(nr, dtype=np.float64)
        m_out_cells += rho_y[-1, :] * uy_f[-1, :] * grid.area_y[-2, :]
        m_out_cells[:-1] -= rho_r[-1, :] * ur_f[-1, :] * grid.area_r[-1, 1:-1]
        m_out_cells[1:] += rho_r[-1, :] * ur_f[-1, :] * grid.area_r[-1, 1:-1]
        m_out_final = float(np.sum(m_out_cells[grid.outlet_mask[-1, :]]))
    else:
        m_out_cells = np.zeros(nr, dtype=np.float64)
        m_out_cells += -rho_y[0, :] * uy_f[0, :] * grid.area_y[1, :]
        m_out_cells[:-1] -= rho_r[0, :] * ur_f[0, :] * grid.area_r[0, 1:-1]
        m_out_cells[1:] += rho_r[0, :] * ur_f[0, :] * grid.area_r[0, 1:-1]
        m_out_final = float(np.sum(m_out_cells[grid.outlet_mask[0, :]]))

    if molar_source_mol_m3_s is not None:
        mass_imbalance = abs((m_dot_in_actual + sum_s_exp) - m_out_final) / max(m_dot_in_actual, 1.0e-15)
        expansion_ratio = m_out_final / max(m_dot_in_actual, 1.0e-15)
    else:
        mass_imbalance = abs(m_dot_in_actual - abs(m_out_final)) / max(m_dot_in_actual, 1.0e-15)
        expansion_ratio = 1.0

    # Interpolate staggered face velocities to cell centers
    ur_c = np.zeros((ny, nr), dtype=np.float64)
    ur_c[:, :-1] += 0.5 * ur_f
    ur_c[:, 1:] += 0.5 * ur_f
    uy_c = np.zeros((ny, nr), dtype=np.float64)
    uy_c[:-1, :] += 0.5 * uy_f
    uy_c[1:, :] += 0.5 * uy_f
    if config.route == "bottom":
        uy_c[0, inlet_r_mask] = 0.5 * (uy_in + uy_f[0, inlet_r_mask])
        uy_c[-1, grid.outlet_mask[-1, :]] = uy_f[-1, grid.outlet_mask[-1, :]]
    else:
        uy_c[-1, inlet_r_mask] = 0.5 * (uy_in + uy_f[-1, inlet_r_mask])
        uy_c[0, grid.outlet_mask[0, :]] = uy_f[0, grid.outlet_mask[0, :]]

    ur_c[opaque] = 0.0
    uy_c[opaque] = 0.0
    p[opaque] = 0.0

    p_in = float(np.mean(p[grid.inlet_mask])) if np.any(grid.inlet_mask) else 0.0
    p_out = float(np.mean(p[grid.outlet_mask])) if np.any(grid.outlet_mask) else 0.0

    speed = np.hypot(ur_c, uy_c)
    u_char = m_dot_in_actual / max(rho_ref * np.pi * (grid.r_furnace ** 2), 1.0e-12)
    mu_ref = float(np.mean(mu[~opaque])) if np.any(~opaque) else 4.0e-5
    reynolds = rho_ref * u_char * (2.0 * grid.r_furnace) / max(mu_ref, 1.0e-12)

    return FlowResult2D(
        ur=ur_c,
        uy=uy_c,
        ur_face=ur_f.copy(),
        uy_face=uy_f.copy(),
        speed=speed,
        p=p,
        pressure_drop_pa=p_in - p_out,
        mass_imbalance=min(mass_imbalance, 1.0),
        reynolds_number=reynolds,
        iterations=iters_done,
        residuals=residuals,
        inlet_velocity_ms=float(u_in_mag),
        inlet_mass_flow_kg_s=m_dot_in_actual,
        inlet_vol_flow_m3_s=q_in_vol_actual,
        effective_flow_slm=flow_slm,
        expansion_ratio=float(expansion_ratio),
    )


def solve_flow_3d(
    config: Config,
    grid: CartesianGrid3D,
    gas: GasMixtureFields,
    kappa_felt: np.ndarray,
    T_K: np.ndarray,
    initial_guess: Optional[FlowResult3D] = None,
    max_iters: int = 24,
    effective_flow_slm: Optional[float] = None,
    kappa_radial: Optional[np.ndarray] = None,
    kappa_axial: Optional[np.ndarray] = None,
    kappa_theta: Optional[np.ndarray] = None,
    molar_source_mol_m3_s: Optional[np.ndarray] = None,
    buoyancy_mode: Optional[BuoyancyMode] = None,
) -> FlowResult3D:
    """Solve 3D Navier-Stokes + Darcy-Brinkman + Boussinesq on a staggered MAC grid via SIMPLE."""
    if not np.any(grid.inlet_mask) or grid.inlet_area <= 0.0:
        raise ValueError("进气口完全无可通流网格单元，请增大开口、加密网格或移动遮挡构件")
    if not np.any(grid.outlet_mask):
        raise ValueError("出气口没有可通流网格单元，请增大开口、加密网格或移动遮挡构件")
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    n_p = nz * ny * nx
    rho = gas.rho
    mu = gas.mu
    opaque = _opaque_mask(grid.region)
    k_rad = kappa_felt if kappa_radial is None else kappa_radial
    k_ax = kappa_felt if kappa_axial is None else kappa_axial
    drag_axial = _darcy_drag(grid.region, grid.porous_frac, grid.solid_frac, mu, k_ax * config.permeabilityAxial)
    if kappa_theta is not None and kappa_theta is not k_rad:
        cos2, sin2 = _cylindrical_projection_weights_3d(grid)
        k_x = (k_rad * cos2 + kappa_theta * sin2) * config.permeabilityRadial
        k_z = (k_rad * sin2 + kappa_theta * cos2) * config.permeabilityRadial
        drag_x_cell = _darcy_drag(grid.region, grid.porous_frac, grid.solid_frac, mu, k_x)
        drag_z_cell = _darcy_drag(grid.region, grid.porous_frac, grid.solid_frac, mu, k_z)
    else:
        drag_x_cell = _darcy_drag(grid.region, grid.porous_frac, grid.solid_frac, mu, k_rad * config.permeabilityRadial)
        drag_z_cell = drag_x_cell

    rho_in_vals = rho[grid.inlet_mask]
    rho_in_mean = float(np.mean(rho_in_vals))
    if effective_flow_slm is None:
        t_in_vals = T_K[grid.inlet_mask]
        if float(np.max(t_in_vals) - np.min(t_in_vals)) == 0.0:
            t_in_k = float(np.mean(t_in_vals))
        else:
            t_in_k = float(t_in_vals.size / np.sum(1.0 / np.maximum(t_in_vals, 1.0)))
        flow_slm, _ = resolve_inlet_flow_slm(config, grid, t_in_k)
    else:
        flow_slm = float(effective_flow_slm)
    m_dot_in = slm_to_mass_flow(flow_slm, gas.molar_mass)

    u_in_mag = m_dot_in / max(rho_in_mean * grid.inlet_area, 1.0e-30)

    inlet_face_area = (grid.dx * grid.dz) if config.route in ("bottom", "top") else (grid.dy * grid.dz)
    m_dot_in_actual = float(np.sum(rho[grid.inlet_mask] * u_in_mag * inlet_face_area))
    q_in_vol_actual = float(u_in_mag * grid.inlet_area)

    ax, ay, az = grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy
    vol = grid.cell_vol

    # Staggered faces
    face_op_x = opaque[:, :, :-1] | opaque[:, :, 1:]
    face_op_y = opaque[:, :-1, :] | opaque[:, 1:, :]
    face_op_z = opaque[:-1, :, :] | opaque[1:, :, :]

    rho_x = 0.5 * (rho[:, :, :-1] + rho[:, :, 1:])
    rho_y = 0.5 * (rho[:, :-1, :] + rho[:, 1:, :])
    rho_z = 0.5 * (rho[:-1, :, :] + rho[1:, :, :])

    mu_x = 2.0 * mu[:, :, :-1] * mu[:, :, 1:] / np.maximum(mu[:, :, :-1] + mu[:, :, 1:], 1.0e-18)
    mu_y = 2.0 * mu[:, :-1, :] * mu[:, 1:, :] / np.maximum(mu[:, :-1, :] + mu[:, 1:, :], 1.0e-18)
    mu_z = 2.0 * mu[:-1, :, :] * mu[1:, :, :] / np.maximum(mu[:-1, :, :] + mu[1:, :, :], 1.0e-18)

    drag_x = 0.5 * (drag_x_cell[:, :, :-1] + drag_x_cell[:, :, 1:])
    drag_y = 0.5 * (drag_axial[:, :-1, :] + drag_axial[:, 1:, :])
    drag_z = 0.5 * (drag_z_cell[:-1, :, :] + drag_z_cell[1:, :, :])

    b_mode: BuoyancyMode = config.buoyancyMode if buoyancy_mode is None else buoyancy_mode
    use_m10a = b_mode != "legacy"

    if use_m10a:
        f_buoy_y, rho_ref, _ = _compute_buoyancy_force_y(
            rho, T_K, vol, opaque, config.gravity, b_mode
        )
    else:
        rho_ref = float(np.mean(rho[~opaque])) if np.any(~opaque) else 0.03
        f_buoy_y = (rho_ref - rho) * config.gravity
        f_buoy_y[opaque] = 0.0
    buoy_y = 0.5 * (f_buoy_y[:, :-1, :] + f_buoy_y[:, 1:, :]) * vol
    if config.forchheimerBeta > 0.0 and initial_guess is not None and initial_guess.speed.shape == (nz, ny, nx):
        forch = np.where(grid.region == POROUS, grid.porous_frac * rho * config.forchheimerBeta * initial_guess.speed, 0.0)
        drag_x = drag_x + 0.5 * (forch[:, :, :-1] + forch[:, :, 1:])
        drag_y = drag_y + 0.5 * (forch[:, :-1, :] + forch[:, 1:, :])
        drag_z = drag_z + 0.5 * (forch[:-1, :, :] + forch[1:, :, :])

    if use_m10a and initial_guess is not None and initial_guess.ux_face.shape == (nz, ny, nx - 1):
        ux_f = initial_guess.ux_face.copy()
        uy_f = initial_guess.uy_face.copy()
        uz_f = initial_guess.uz_face.copy()
        p = initial_guess.p.copy()
    elif initial_guess is not None and initial_guess.ux.shape == (nz, ny, nx):
        ux_f = 0.5 * (initial_guess.ux[:, :, :-1] + initial_guess.ux[:, :, 1:])
        uy_f = 0.5 * (initial_guess.uy[:, :-1, :] + initial_guess.uy[:, 1:, :])
        uz_f = 0.5 * (initial_guess.uz[:-1, :, :] + initial_guess.uz[1:, :, :])
        p = initial_guess.p.copy()
    else:
        ux_f = np.zeros((nz, ny, nx - 1), dtype=np.float64)
        uy_f = np.zeros((nz, ny - 1, nx), dtype=np.float64)
        uz_f = np.zeros((nz - 1, ny, nx), dtype=np.float64)
        p = np.zeros((nz, ny, nx), dtype=np.float64)
    ux_f[face_op_x] = 0.0
    uy_f[face_op_y] = 0.0
    uz_f[face_op_z] = 0.0

    # Precompute 3D index stencils for pressure Poisson (nz, ny, nx) and each face grid
    idx_p = np.arange(n_p, dtype=np.int32).reshape(nz, ny, nx)
    row_p = np.concatenate([
        idx_p.ravel(),
        idx_p[:, :, :-1].ravel(), idx_p[:, :, 1:].ravel(),
        idx_p[:, :-1, :].ravel(), idx_p[:, 1:, :].ravel(),
        idx_p[:-1, :, :].ravel(), idx_p[1:, :, :].ravel(),
    ])
    col_p = np.concatenate([
        idx_p.ravel(),
        idx_p[:, :, 1:].ravel(), idx_p[:, :, :-1].ravel(),
        idx_p[:, 1:, :].ravel(), idx_p[:, :-1, :].ravel(),
        idx_p[1:, :, :].ravel(), idx_p[:-1, :, :].ravel(),
    ])

    def make_3d_indices(shape: tuple[int, int, int]):
        sz, sy, sx = shape
        n_s = sz * sy * sx
        arr = np.arange(n_s, dtype=np.int32).reshape(sz, sy, sx)
        r = np.concatenate([
            arr.ravel(),
            arr[:, :, :-1].ravel(), arr[:, :, 1:].ravel(),
            arr[:, :-1, :].ravel(), arr[:, 1:, :].ravel(),
            arr[:-1, :, :].ravel(), arr[1:, :, :].ravel(),
        ])
        c = np.concatenate([
            arr.ravel(),
            arr[:, :, 1:].ravel(), arr[:, :, :-1].ravel(),
            arr[:, 1:, :].ravel(), arr[:, :-1, :].ravel(),
            arr[1:, :, :].ravel(), arr[:-1, :, :].ravel(),
        ])
        return n_s, r, c

    nx_f, rx_i, cx_i = make_3d_indices((nz, ny, nx - 1))
    ny_f, ry_i, cy_i = make_3d_indices((nz, ny - 1, nx))
    nz_f, rz_i, cz_i = make_3d_indices((nz - 1, ny, nx))

    residuals: list[dict[str, float]] = []

    cg_maxiter = 280 if use_m10a else 250
    bicg_maxiter = 160 if use_m10a else 140

    def solve_sparse_jacobi(n_s, r_i, c_i, ap, ae, aw, an, as_, af, ab, rhs, x0, equation, symmetric=False) -> np.ndarray:
        vals = np.concatenate([ap.ravel(), -ae.ravel(), -aw.ravel(), -an.ravel(), -as_.ravel(), -af.ravel(), -ab.ravel()])
        mat = sp.coo_matrix((vals, (r_i, c_i)), shape=(n_s, n_s)).tocsr()
        inv_d = 1.0 / np.maximum(ap.ravel(), 1.0e-18)
        m_pre = spla.LinearOperator((n_s, n_s), matvec=lambda v: inv_d * v)
        if symmetric:
            sol, _ = spla.cg(mat, rhs.ravel(), x0=x0.ravel(), M=m_pre, rtol=1e-4, maxiter=cg_maxiter)
        else:
            sol, _ = spla.bicgstab(mat, rhs.ravel(), x0=x0.ravel(), M=m_pre, rtol=1e-4, maxiter=bicg_maxiter)
        residuals[-1][equation] = relative_residual(mat @ sol, rhs.ravel())
        return sol.reshape(ap.shape)

    if use_m10a:
        mu_ref_3d = float(np.mean(mu[~opaque])) if np.any(~opaque) else 4.0e-5
        f_buoy_max_3d = float(np.max(np.abs(f_buoy_y))) if f_buoy_y.size else 0.0
        gr_est_3d = rho_ref * f_buoy_max_3d * ((2.0 * grid.r_furnace) ** 3) / max(mu_ref_3d ** 2, 1.0e-20)
        if gr_est_3d > 1.0e6:
            alpha_u, alpha_p = 0.45, 0.25
        elif gr_est_3d > 1.0e4:
            alpha_u, alpha_p = 0.52, 0.32
        else:
            alpha_u, alpha_p = 0.60, 0.45
    else:
        alpha_u = 0.60
        alpha_p = 0.45
    p_fixed = opaque | grid.outlet_mask
    s_exp_3d = (
        np.where(~p_fixed, gas.molar_mass * molar_source_mol_m3_s * grid.cell_vol, 0.0)
        if molar_source_mol_m3_s is not None
        else None
    )
    p_prime_guess = np.zeros((nz, ny, nx), dtype=np.float64)

    # Constant diffusive conductances for staggered faces
    dx_diff_e = mu[:, :, 1:-1] * ax / grid.dx
    dx_diff_y = 0.25 * (mu[:, :-1, :-1] + mu[:, :-1, 1:] + mu[:, 1:, :-1] + mu[:, 1:, 1:]) * ay / grid.dy
    dx_diff_z = 0.25 * (mu[:-1, :, :-1] + mu[:-1, :, 1:] + mu[1:, :, :-1] + mu[1:, :, 1:]) * az / grid.dz

    dy_diff_x = 0.25 * (mu[:, :-1, :-1] + mu[:, 1:, :-1] + mu[:, :-1, 1:] + mu[:, 1:, 1:]) * ax / grid.dx
    dy_diff_n = mu[:, 1:-1, :] * ay / grid.dy
    dy_diff_z = 0.25 * (mu[:-1, :-1, :] + mu[:-1, 1:, :] + mu[1:, :-1, :] + mu[1:, 1:, :]) * az / grid.dz

    dz_diff_x = 0.25 * (mu[:-1, :, :-1] + mu[1:, :, :-1] + mu[:-1, :, 1:] + mu[1:, :, 1:]) * ax / grid.dx
    dz_diff_y = 0.25 * (mu[:-1, :-1, :] + mu[1:, :-1, :] + mu[:-1, 1:, :] + mu[1:, 1:, :]) * ay / grid.dy
    dz_diff_f = mu[1:-1, :, :] * az / grid.dz

    iters_done = 0
    for it in range(max_iters):
        iters_done = it + 1
        residuals.append({})
        if use_m10a:
            ux_old = ux_f.copy()
            uy_old = uy_f.copy()
            uz_old = uz_f.copy()

        # ---- 1) ux_f momentum (nz, ny, nx - 1) ----
        ux_c = np.zeros((nz, ny, nx), dtype=np.float64)
        ux_c[:, :, 1:-1] = 0.5 * (ux_f[:, :, :-1] + ux_f[:, :, 1:])
        ux_c[:, :, 0] = 0.5 * ux_f[:, :, 0]
        ux_c[:, :, -1] = 0.5 * ux_f[:, :, -1]
        if config.route == "side":
            ux_c[grid.inlet_mask] = u_in_mag

        fx_x = rho[:, :, 1:-1] * ux_c[:, :, 1:-1] * ax
        fx_y = 0.5 * (rho_y[:, :, :-1] * uy_f[:, :, :-1] + rho_y[:, :, 1:] * uy_f[:, :, 1:]) * ay
        fx_z = 0.5 * (rho_z[:, :, :-1] * uz_f[:, :, :-1] + rho_z[:, :, 1:] * uz_f[:, :, 1:]) * az

        ae_x = dx_diff_e + np.maximum(-fx_x, 0.0)
        aw_x = dx_diff_e + np.maximum(fx_x, 0.0)
        an_x = dx_diff_y + np.maximum(-fx_y, 0.0)
        as_x = dx_diff_y + np.maximum(fx_y, 0.0)
        af_x = dx_diff_z + np.maximum(-fx_z, 0.0)
        ab_x = dx_diff_z + np.maximum(fx_z, 0.0)

        ap_x = np.zeros((nz, ny, nx - 1), dtype=np.float64)
        ap_x[:, :, :-1] += ae_x
        ap_x[:, :, 1:] += aw_x
        ap_x[:, :-1, :] += an_x
        ap_x[:, 1:, :] += as_x
        ap_x[:-1, :, :] += af_x
        ap_x[1:, :, :] += ab_x
        ap_x += drag_x * vol + mu_x * ax / grid.dx * 0.02
        ap_x = np.maximum(ap_x, 1.0e-12)
        ap_x_rel = ap_x / alpha_u

        rhs_x = -(p[:, :, 1:] - p[:, :, :-1]) * ax + ((1.0 - alpha_u) * ap_x_rel) * ux_f
        if config.route == "side":
            in_x_adj = grid.inlet_mask[:, :, :-1]
            c_in_x = mu[:, :, :-1] * ax / (0.5 * grid.dx) + rho[:, :, :-1] * u_in_mag * ax
            ap_x_rel[:, :, :] = np.where(in_x_adj, ap_x_rel + c_in_x / alpha_u, ap_x_rel)
            rhs_x = np.where(in_x_adj, rhs_x + c_in_x * u_in_mag, rhs_x)

        ae_xm = np.where(face_op_x[:, :, :-1] | face_op_x[:, :, 1:], 0.0, ae_x)
        aw_xm = np.where(face_op_x[:, :, 1:] | face_op_x[:, :, :-1], 0.0, aw_x)
        an_xm = np.where(face_op_x[:, :-1, :] | face_op_x[:, 1:, :], 0.0, an_x)
        as_xm = np.where(face_op_x[:, 1:, :] | face_op_x[:, :-1, :], 0.0, as_x)
        af_xm = np.where(face_op_x[:-1, :, :] | face_op_x[1:, :, :], 0.0, af_x)
        ab_xm = np.where(face_op_x[1:, :, :] | face_op_x[:-1, :, :], 0.0, ab_x)
        ap_xm = np.where(face_op_x, 1.0, ap_x_rel)
        rhs_x = np.where(face_op_x, 0.0, rhs_x)

        ux_f = solve_sparse_jacobi(nx_f, rx_i, cx_i, ap_xm, ae_xm, aw_xm, an_xm, as_xm, af_xm, ab_xm, rhs_x, ux_f, "momentumX")

        # ---- 2) uy_f momentum (nz, ny - 1, nx) ----
        uy_c = np.zeros((nz, ny, nx), dtype=np.float64)
        uy_c[:, 1:-1, :] = 0.5 * (uy_f[:, :-1, :] + uy_f[:, 1:, :])
        uy_c[:, 0, :] = 0.5 * uy_f[:, 0, :]
        uy_c[:, -1, :] = 0.5 * uy_f[:, -1, :]

        fy_x = 0.5 * (rho_x[:, :-1, :] * ux_f[:, :-1, :] + rho_x[:, 1:, :] * ux_f[:, 1:, :]) * ax
        fy_y = rho[:, 1:-1, :] * uy_c[:, 1:-1, :] * ay
        fy_z = 0.5 * (rho_z[:, :-1, :] * uz_f[:, :-1, :] + rho_z[:, 1:, :] * uz_f[:, 1:, :]) * az

        ae_y = dy_diff_x + np.maximum(-fy_x, 0.0)
        aw_y = dy_diff_x + np.maximum(fy_x, 0.0)
        an_y = dy_diff_n + np.maximum(-fy_y, 0.0)
        as_y = dy_diff_n + np.maximum(fy_y, 0.0)
        af_y = dy_diff_z + np.maximum(-fy_z, 0.0)
        ab_y = dy_diff_z + np.maximum(fy_z, 0.0)

        ap_y = np.zeros((nz, ny - 1, nx), dtype=np.float64)
        ap_y[:, :, :-1] += ae_y
        ap_y[:, :, 1:] += aw_y
        ap_y[:, :-1, :] += an_y
        ap_y[:, 1:, :] += as_y
        ap_y[:-1, :, :] += af_y
        ap_y[1:, :, :] += ab_y
        ap_y += drag_y * vol + mu_y * ay / grid.dy * 0.02
        ap_y = np.maximum(ap_y, 1.0e-12)
        ap_y_rel = ap_y / alpha_u

        rhs_y = -(p[:, 1:, :] - p[:, :-1, :]) * ay + buoy_y + ((1.0 - alpha_u) * ap_y_rel) * uy_f
        if config.route == "bottom":
            m_in = grid.inlet_mask[:, 0, :]
            c_in = mu[:, 0, :] * ay / (0.5 * grid.dy) + rho[:, 0, :] * u_in_mag * ay
            ap_y_rel[:, 0, :] = np.where(m_in, ap_y_rel[:, 0, :] + c_in / alpha_u, ap_y_rel[:, 0, :])
            rhs_y[:, 0, :] = np.where(m_in, rhs_y[:, 0, :] + c_in * u_in_mag, rhs_y[:, 0, :])
        elif config.route == "top":
            m_in = grid.inlet_mask[:, -1, :]
            c_in = mu[:, -1, :] * ay / (0.5 * grid.dy) + rho[:, -1, :] * u_in_mag * ay
            ap_y_rel[:, -1, :] = np.where(m_in, ap_y_rel[:, -1, :] + c_in / alpha_u, ap_y_rel[:, -1, :])
            rhs_y[:, -1, :] = np.where(m_in, rhs_y[:, -1, :] - c_in * u_in_mag, rhs_y[:, -1, :])

        ae_ym = np.where(face_op_y[:, :, :-1] | face_op_y[:, :, 1:], 0.0, ae_y)
        aw_ym = np.where(face_op_y[:, :, 1:] | face_op_y[:, :, :-1], 0.0, aw_y)
        an_ym = np.where(face_op_y[:, :-1, :] | face_op_y[:, 1:, :], 0.0, an_y)
        as_ym = np.where(face_op_y[:, 1:, :] | face_op_y[:, :-1, :], 0.0, as_y)
        af_ym = np.where(face_op_y[:-1, :, :] | face_op_y[1:, :, :], 0.0, af_y)
        ab_ym = np.where(face_op_y[1:, :, :] | face_op_y[:-1, :, :], 0.0, ab_y)
        ap_ym = np.where(face_op_y, 1.0, ap_y_rel)
        rhs_y = np.where(face_op_y, 0.0, rhs_y)

        uy_f = solve_sparse_jacobi(ny_f, ry_i, cy_i, ap_ym, ae_ym, aw_ym, an_ym, as_ym, af_ym, ab_ym, rhs_y, uy_f, "momentumY")

        # ---- 3) uz_f momentum (nz - 1, ny, nx) ----
        uz_c = np.zeros((nz, ny, nx), dtype=np.float64)
        uz_c[1:-1, :, :] = 0.5 * (uz_f[:-1, :, :] + uz_f[1:, :, :])
        uz_c[0, :, :] = 0.5 * uz_f[0, :, :]
        uz_c[-1, :, :] = 0.5 * uz_f[-1, :, :]

        fz_x = 0.5 * (rho_x[:-1, :, :] * ux_f[:-1, :, :] + rho_x[1:, :, :] * ux_f[1:, :, :]) * ax
        fz_y = 0.5 * (rho_y[:-1, :, :] * uy_f[:-1, :, :] + rho_y[1:, :, :] * uy_f[1:, :, :]) * ay
        fz_z = rho[1:-1, :, :] * uz_c[1:-1, :, :] * az

        ae_z = dz_diff_x + np.maximum(-fz_x, 0.0)
        aw_z = dz_diff_x + np.maximum(fz_x, 0.0)
        an_z = dz_diff_y + np.maximum(-fz_y, 0.0)
        as_z = dz_diff_y + np.maximum(fz_y, 0.0)
        af_z = dz_diff_f + np.maximum(-fz_z, 0.0)
        ab_z = dz_diff_f + np.maximum(fz_z, 0.0)

        ap_z = np.zeros((nz - 1, ny, nx), dtype=np.float64)
        ap_z[:, :, :-1] += ae_z
        ap_z[:, :, 1:] += aw_z
        ap_z[:, :-1, :] += an_z
        ap_z[:, 1:, :] += as_z
        ap_z[:-1, :, :] += af_z
        ap_z[1:, :, :] += ab_z
        ap_z += drag_z * vol + mu_z * az / grid.dz * 0.02
        ap_z = np.maximum(ap_z, 1.0e-12)
        ap_z_rel = ap_z / alpha_u

        rhs_z = -(p[1:, :, :] - p[:-1, :, :]) * az + ((1.0 - alpha_u) * ap_z_rel) * uz_f
        ae_zm = np.where(face_op_z[:, :, :-1] | face_op_z[:, :, 1:], 0.0, ae_z)
        aw_zm = np.where(face_op_z[:, :, 1:] | face_op_z[:, :, :-1], 0.0, aw_z)
        an_zm = np.where(face_op_z[:, :-1, :] | face_op_z[:, 1:, :], 0.0, an_z)
        as_zm = np.where(face_op_z[:, 1:, :] | face_op_z[:, :-1, :], 0.0, as_z)
        af_zm = np.where(face_op_z[:-1, :, :] | face_op_z[1:, :, :], 0.0, af_z)
        ab_zm = np.where(face_op_z[1:, :, :] | face_op_z[:-1, :, :], 0.0, ab_z)
        ap_zm = np.where(face_op_z, 1.0, ap_z_rel)
        rhs_z = np.where(face_op_z, 0.0, rhs_z)

        uz_f = solve_sparse_jacobi(nz_f, rz_i, cz_i, ap_zm, ae_zm, aw_zm, an_zm, as_zm, af_zm, ab_zm, rhs_z, uz_f, "momentumZ")

        # ---- 4) Pressure Correction Poisson on staggered face fluxes ----
        dx_f = np.where(face_op_x, 0.0, ax / ap_x_rel)
        dy_f = np.where(face_op_y, 0.0, ay / ap_y_rel)
        dz_f = np.where(face_op_z, 0.0, az / ap_z_rel)

        mass_res = np.zeros((nz, ny, nx), dtype=np.float64)
        mx_f = rho_x * ux_f * ax
        my_f = rho_y * uy_f * ay
        mz_f = rho_z * uz_f * az
        mass_res[:, :, :-1] += mx_f
        mass_res[:, :, 1:] -= mx_f
        mass_res[:, :-1, :] += my_f
        mass_res[:, 1:, :] -= my_f
        mass_res[:-1, :, :] += mz_f
        mass_res[1:, :, :] -= mz_f
        mass_res[grid.inlet_mask] -= rho[grid.inlet_mask] * u_in_mag * inlet_face_area
        if s_exp_3d is not None:
            mass_res -= s_exp_3d

        px_c = rho_x * dx_f * ax
        py_c = rho_y * dy_f * ay
        pz_c = rho_z * dz_f * az

        ap_p = np.zeros((nz, ny, nx), dtype=np.float64)
        ap_p[:, :, :-1] += px_c
        ap_p[:, :, 1:] += px_c
        ap_p[:, :-1, :] += py_c
        ap_p[:, 1:, :] += py_c
        ap_p[:-1, :, :] += pz_c
        ap_p[1:, :, :] += pz_c

        p_fix_it = p_fixed | (ap_p < 1.0e-22)
        px_sym = np.where(p_fix_it[:, :, :-1] | p_fix_it[:, :, 1:], 0.0, px_c)
        py_sym = np.where(p_fix_it[:, :-1, :] | p_fix_it[:, 1:, :], 0.0, py_c)
        pz_sym = np.where(p_fix_it[:-1, :, :] | p_fix_it[1:, :, :], 0.0, pz_c)
        ap_p_sym = np.where(p_fix_it, 1.0, ap_p)
        rhs_p = np.where(p_fix_it, 0.0, -mass_res)

        p_prime = solve_sparse_jacobi(
            n_p, row_p, col_p, ap_p_sym, px_sym, px_sym, py_sym, py_sym, pz_sym, pz_sym, rhs_p, p_prime_guess, "pressureCorrection", symmetric=True
        )
        p_prime[p_fix_it] = 0.0
        p_prime_guess = p_prime

        ux_f -= dx_f * (p_prime[:, :, 1:] - p_prime[:, :, :-1])
        uy_f -= dy_f * (p_prime[:, 1:, :] - p_prime[:, :-1, :])
        uz_f -= dz_f * (p_prime[1:, :, :] - p_prime[:-1, :, :])
        ux_f[face_op_x] = 0.0
        uy_f[face_op_y] = 0.0
        uz_f[face_op_z] = 0.0

        p += alpha_p * p_prime
        p[p_fix_it] = 0.0

        rel_res = float(np.max(np.abs(mass_res[~p_fix_it]))) / max(m_dot_in_actual, 1.0e-15) if np.any(~p_fix_it) else 0.0
        if use_m10a:
            u_scale = max(
                u_in_mag,
                float(np.max(np.abs(uy_f))),
                float(np.max(np.abs(ux_f))),
                float(np.max(np.abs(uz_f))),
                1.0e-4,
            )
            du_rel = max(
                float(np.max(np.abs(ux_f - ux_old))),
                float(np.max(np.abs(uy_f - uy_old))),
                float(np.max(np.abs(uz_f - uz_old))),
            ) / u_scale
            if it >= 10 and rel_res < 2.0e-3 and du_rel < 5.0e-3:
                break
        elif it >= 10 and rel_res < 2.0e-3:
            break

    # Final outlet mass conservation check: net mass flux entering outlet_mask from interior faces
    div_int = np.zeros((nz, ny, nx), dtype=np.float64)
    mx_fin = rho_x * ux_f * ax
    my_fin = rho_y * uy_f * ay
    mz_fin = rho_z * uz_f * az
    div_int[:, :, :-1] += mx_fin
    div_int[:, :, 1:] -= mx_fin
    div_int[:, :-1, :] += my_fin
    div_int[:, 1:, :] -= my_fin
    div_int[:-1, :, :] += mz_fin
    div_int[1:, :, :] -= mz_fin
    m_out = float(np.sum(-div_int[grid.outlet_mask]))

    if s_exp_3d is not None:
        sum_s_exp = float(np.sum(np.where(~p_fix_it, s_exp_3d, 0.0)))
        mass_imbalance = abs((m_dot_in_actual + sum_s_exp) - m_out) / max(m_dot_in_actual, 1.0e-15)
        expansion_ratio = m_out / max(m_dot_in_actual, 1.0e-15)
    else:
        mass_imbalance = abs(m_dot_in_actual - abs(m_out)) / max(m_dot_in_actual, 1.0e-15)
        expansion_ratio = 1.0

    ux_c = np.zeros((nz, ny, nx), dtype=np.float64)
    ux_c[:, :, :-1] += 0.5 * ux_f
    ux_c[:, :, 1:] += 0.5 * ux_f
    uy_c = np.zeros((nz, ny, nx), dtype=np.float64)
    uy_c[:, :-1, :] += 0.5 * uy_f
    uy_c[:, 1:, :] += 0.5 * uy_f
    uz_c = np.zeros((nz, ny, nx), dtype=np.float64)
    uz_c[:-1, :, :] += 0.5 * uz_f
    uz_c[1:, :, :] += 0.5 * uz_f

    if config.route == "bottom":
        uy_c[grid.inlet_mask] = 0.5 * (u_in_mag + uy_c[grid.inlet_mask])
    elif config.route == "top":
        uy_c[grid.inlet_mask] = 0.5 * (-u_in_mag + uy_c[grid.inlet_mask])
    else:
        ux_c[grid.inlet_mask] = 0.5 * (u_in_mag + ux_c[grid.inlet_mask])

    ux_c[opaque] = 0.0
    uy_c[opaque] = 0.0
    uz_c[opaque] = 0.0

    speed = np.sqrt(ux_c ** 2 + uy_c ** 2 + uz_c ** 2)
    p_in = float(np.mean(p[grid.inlet_mask])) if np.any(grid.inlet_mask) else 0.0
    p_out = float(np.mean(p[grid.outlet_mask])) if np.any(grid.outlet_mask) else 0.0

    u_char = m_dot_in_actual / max(rho_ref * np.pi * (grid.r_furnace ** 2), 1.0e-12)
    mu_ref = float(np.mean(mu[~opaque])) if np.any(~opaque) else 4.0e-5
    reynolds = rho_ref * u_char * (2.0 * grid.r_furnace) / max(mu_ref, 1.0e-12)

    return FlowResult3D(
        ux=ux_c,
        uy=uy_c,
        uz=uz_c,
        ux_face=ux_f.copy(),
        uy_face=uy_f.copy(),
        uz_face=uz_f.copy(),
        speed=speed,
        p=p,
        pressure_drop_pa=p_in - p_out,
        mass_imbalance=min(mass_imbalance, 1.0),
        reynolds_number=reynolds,
        iterations=iters_done,
        residuals=residuals,
        inlet_velocity_ms=float(u_in_mag),
        inlet_mass_flow_kg_s=m_dot_in_actual,
        inlet_vol_flow_m3_s=q_in_vol_actual,
        effective_flow_slm=flow_slm,
        expansion_ratio=float(expansion_ratio),
    )
