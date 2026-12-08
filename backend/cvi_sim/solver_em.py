from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .config import Config
from .geometry import (
    CONDUCTIVE_SPACER,
    DISTRIBUTOR,
    GRATE,
    ELECTRODE_BOT,
    ELECTRODE_TOP,
    GAS,
    HEATER,
    OUTSIDE,
    POROUS,
    SOLID_GRAPHITE,
    SUSCEPTOR,
    CartesianGrid3D,
    CylindricalGrid,
)

MU0 = 4.0e-7 * math.pi


@dataclass
class EMResult:
    applicable: bool
    q_em: np.ndarray        # W/m^3 volumetric Joule heat
    b_mag: np.ndarray       # Tesla (or mT? stored in Tesla; UI/diagnostics converts to mT)
    j_mag: np.ndarray       # A/m^2 current density magnitude
    power_w: float          # W total EM heat input
    voltage_v: float        # V (E-CVI terminal voltage)
    resistance_ohm: float   # Ohm (E-CVI effective stack resistance)


def _build_sigma_field(region: np.ndarray, porous_frac: np.ndarray, sigma_felt: np.ndarray) -> np.ndarray:
    sigma = np.full(region.shape, 1.0e-5, dtype=np.float64)
    sigma[region == POROUS] = (
        sigma_felt[region == POROUS] * porous_frac[region == POROUS]
        + 1.0e-5 * (1.0 - porous_frac[region == POROUS])
    )
    sigma[region == SUSCEPTOR] = 6.5e4
    sigma[region == SOLID_GRAPHITE] = 7.0e4
    sigma[region == DISTRIBUTOR] = 2.0e4
    sigma[region == CONDUCTIVE_SPACER] = 1.5e3
    sigma[region == GRATE] = 8.0e3
    sigma[region == HEATER] = 6.5e4
    sigma[region == ELECTRODE_TOP] = 8.0e4
    sigma[region == ELECTRODE_BOT] = 8.0e4
    return sigma


def _solve_induction_2d_rz(
    r_furnace: float,
    height: float,
    nr_inner: int,
    ny_inner: int,
    sigma_inner: np.ndarray,
    coil_current: float,
    coil_freq_khz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve complex Helmholtz equation for azimuthal vector potential A_theta(y, r) on extended 2D-RZ grid."""
    if coil_current <= 0.0:
        zeros = np.zeros((ny_inner, nr_inner), dtype=np.float64)
        return zeros, zeros, zeros, zeros

    dr = r_furnace / nr_inner
    dy = height / ny_inner
    nr_air = max(12, int(round(0.65 * nr_inner)))
    ny_pad = 4
    nr = nr_inner + nr_air
    ny = ny_inner + 2 * ny_pad

    r_centers = (np.arange(nr, dtype=np.float64) + 0.5) * dr
    r_faces = np.arange(nr + 1, dtype=np.float64) * dr
    y_centers = -height / 2.0 - ny_pad * dy + (np.arange(ny, dtype=np.float64) + 0.5) * dy

    sigma_ext = np.full((ny, nr), 1.0e-5, dtype=np.float64)
    sigma_ext[ny_pad : ny_pad + ny_inner, :nr_inner] = sigma_inner

    # Coil: 8.8 effective turns located outside the furnace wall
    n_turns = 8.8
    r_coil = r_furnace + min(0.045, max(2.5 * dr, 0.035))
    ir_coil = int(np.clip(np.argmin(np.abs(r_centers - r_coil)), nr_inner + 1, nr - 3))
    coil_y_mask = np.abs(y_centers) <= height * 0.42
    j_coil = np.zeros((ny, nr), dtype=np.float64)
    n_coil_cells = max(1, int(np.sum(coil_y_mask)))
    # Total amp-turns distributed over coil cross-section area (n_coil_cells * dr * dy)
    j_coil[coil_y_mask, ir_coil] = (n_turns * coil_current) / (n_coil_cells * dr * dy)

    omega = 2.0 * math.pi * max(coil_freq_khz, 0.1) * 1000.0

    # FVM assembly with volume weight 2*pi*r*dr*dy
    area_y_row = math.pi * (r_faces[1:] ** 2 - r_faces[:-1] ** 2)
    vol = np.broadcast_to(area_y_row[None, :] * dy, (ny, nr))
    area_r = np.broadcast_to((2.0 * math.pi * r_faces * dy)[None, :], (ny, nr + 1))

    n_tot = ny * nr
    inv_mu = 1.0 / MU0

    # Coefficients for interior + boundary cells
    ae = np.zeros((ny, nr), dtype=np.float64)
    aw = np.zeros((ny, nr), dtype=np.float64)
    an = np.zeros((ny, nr), dtype=np.float64)
    as_ = np.zeros((ny, nr), dtype=np.float64)

    ae[:, :-1] = inv_mu * area_r[:, 1:-1] / dr
    aw[:, 1:] = inv_mu * area_r[:, 1:-1] / dr
    an[:-1, :] = inv_mu * area_y_row[None, :] / dy
    as_[1:, :] = inv_mu * area_y_row[None, :] / dy

    # Outer box Dirichlet A_theta = 0 (at r = R_ext and y = +-H_ext/2)
    outer_bc = np.zeros((ny, nr), dtype=bool)
    outer_bc[0, :] = True
    outer_bc[-1, :] = True
    outer_bc[:, -1] = True

    diag = ae + aw + an + as_ + inv_mu * vol / (r_centers[None, :] ** 2) + 1j * omega * sigma_ext * vol
    rhs = (j_coil * vol).astype(np.complex128)

    # Enforce outer Dirichlet A_theta = 0
    ae[outer_bc] = 0.0
    aw[outer_bc] = 0.0
    an[outer_bc] = 0.0
    as_[outer_bc] = 0.0
    diag[outer_bc] = 1.0 + 0j
    rhs[outer_bc] = 0.0 + 0j

    rows_idx = []
    cols_idx = []
    vals = []
    idx_grid = np.arange(n_tot, dtype=np.int32).reshape(ny, nr)

    rows_idx.append(idx_grid.ravel())
    cols_idx.append(idx_grid.ravel())
    vals.append(diag.ravel())

    # East
    m = ~outer_bc[:, :-1]
    rows_idx.append(idx_grid[:, :-1][m])
    cols_idx.append(idx_grid[:, 1:][m])
    vals.append(-ae[:, :-1][m])
    # West
    m = ~outer_bc[:, 1:]
    rows_idx.append(idx_grid[:, 1:][m])
    cols_idx.append(idx_grid[:, :-1][m])
    vals.append(-aw[:, 1:][m])
    # North
    m = ~outer_bc[:-1, :]
    rows_idx.append(idx_grid[:-1, :][m])
    cols_idx.append(idx_grid[1:, :][m])
    vals.append(-an[:-1, :][m])
    # South
    m = ~outer_bc[1:, :]
    rows_idx.append(idx_grid[1:, :][m])
    cols_idx.append(idx_grid[:-1, :][m])
    vals.append(-as_[1:, :][m])

    mat = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows_idx), np.concatenate(cols_idx))),
        shape=(n_tot, n_tot),
    ).tocsc()
    a_theta = spla.spsolve(mat, rhs.ravel()).reshape(ny, nr)

    # Magnetic flux density B = curl(A_theta e_theta)
    d_a_dy = np.zeros_like(a_theta)
    d_a_dy[1:-1, :] = (a_theta[2:, :] - a_theta[:-2, :]) / (2.0 * dy)
    d_a_dy[0, :] = (a_theta[1, :] - a_theta[0, :]) / dy
    d_a_dy[-1, :] = (a_theta[-1, :] - a_theta[-2, :]) / dy

    ra = r_centers[None, :] * a_theta
    d_ra_dr = np.zeros_like(a_theta)
    d_ra_dr[:, 1:-1] = (ra[:, 2:] - ra[:, :-2]) / (2.0 * dr)
    # Near r=0, A_theta ~ c*r => (1/r) d(r A)/dr = 2*A/r
    d_ra_dr[:, 0] = 2.0 * a_theta[:, 0] / r_centers[0]
    d_ra_dr[:, -1] = (ra[:, -1] - ra[:, -2]) / dr / r_centers[-1]
    d_ra_dr[:, 1:-1] /= r_centers[None, 1:-1]

    b_r = -d_a_dy
    b_y = d_ra_dr
    b_mag_ext = np.sqrt(np.abs(b_r) ** 2 + np.abs(b_y) ** 2)

    a_mag_ext = np.abs(a_theta)
    j_mag_ext = omega * sigma_ext * a_mag_ext
    q_em_ext = 0.5 * sigma_ext * (omega ** 2) * (a_mag_ext ** 2)

    s_y = slice(ny_pad, ny_pad + ny_inner)
    return (
        q_em_ext[s_y, :nr_inner],
        b_mag_ext[s_y, :nr_inner],
        j_mag_ext[s_y, :nr_inner],
        a_mag_ext[s_y, :nr_inner],
    )


def solve_em_2d(config: Config, grid: CylindricalGrid, sigma_felt: np.ndarray) -> EMResult:
    ny, nr = grid.ny, grid.nr
    if config.heatingMode == "resistance":
        zeros = np.zeros((ny, nr), dtype=np.float64)
        return EMResult(False, zeros, zeros, zeros, 0.0, 0.0, 0.0)

    sigma = _build_sigma_field(grid.region, grid.porous_frac, sigma_felt)

    if config.heatingMode == "induction":
        q_em, b_mag, j_mag, _ = _solve_induction_2d_rz(
            grid.r_furnace,
            grid.height,
            nr,
            ny,
            sigma,
            config.coilCurrent,
            config.coilFrequency,
        )
        power_w = float(np.sum(q_em * grid.vol))
        return EMResult(True, q_em, b_mag, j_mag, power_w, 0.0, 0.0)

    # E-CVI direct DC potential solve: -div(sigma * grad(phi)) = 0
    if config.electrodeCurrent <= 0.0 or not np.any(grid.region == ELECTRODE_TOP) or not np.any(grid.region == ELECTRODE_BOT):
        zeros = np.zeros((ny, nr), dtype=np.float64)
        return EMResult(True, zeros, zeros, zeros, 0.0, 0.0, 0.0)

    n_tot = ny * nr
    idx = np.arange(n_tot, dtype=np.int32).reshape(ny, nr)

    # Harmonic mean face conductivities
    sig_e = 2.0 * sigma[:, :-1] * sigma[:, 1:] / np.maximum(sigma[:, :-1] + sigma[:, 1:], 1e-18)
    sig_n = 2.0 * sigma[:-1, :] * sigma[1:, :] / np.maximum(sigma[:-1, :] + sigma[1:, :], 1e-18)

    ce = np.zeros((ny, nr), dtype=np.float64)
    cw = np.zeros((ny, nr), dtype=np.float64)
    cn = np.zeros((ny, nr), dtype=np.float64)
    cs = np.zeros((ny, nr), dtype=np.float64)

    ce[:, :-1] = sig_e * grid.area_r[:, 1:-1] / grid.dr
    cw[:, 1:] = sig_e * grid.area_r[:, 1:-1] / grid.dr
    cn[:-1, :] = sig_n * grid.area_y[1:-1, :] / grid.dy
    cs[1:, :] = sig_n * grid.area_y[1:-1, :] / grid.dy

    top_mask = grid.region == ELECTRODE_TOP
    bot_mask = grid.region == ELECTRODE_BOT
    fixed = top_mask | bot_mask

    diag = ce + cw + cn + cs
    rhs = np.zeros((ny, nr), dtype=np.float64)

    ce[fixed] = 0.0
    cw[fixed] = 0.0
    cn[fixed] = 0.0
    cs[fixed] = 0.0
    diag[fixed] = 1.0
    rhs[top_mask] = 1.0
    rhs[bot_mask] = 0.0

    rows = [idx.ravel(), idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel()]
    cols = [idx.ravel(), idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel()]
    vals = [diag.ravel(), -ce[:, :-1].ravel(), -cw[:, 1:].ravel(), -cn[:-1, :].ravel(), -cs[1:, :].ravel()]

    mat = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_tot, n_tot),
    ).tocsc()
    phi_unit = spla.spsolve(mat, rhs.ravel()).reshape(ny, nr)

    # Current leaving ELECTRODE_TOP
    i_top = 0.0
    # South neighbors of top electrode
    m_s = top_mask[1:, :] & (~top_mask[:-1, :])
    i_top += float(np.sum(sig_n[m_s] * grid.area_y[1:-1, :][m_s] / grid.dy * (phi_unit[1:, :][m_s] - phi_unit[:-1, :][m_s])))
    # North neighbors of top electrode
    m_n = top_mask[:-1, :] & (~top_mask[1:, :])
    i_top += float(np.sum(sig_n[m_n] * grid.area_y[1:-1, :][m_n] / grid.dy * (phi_unit[:-1, :][m_n] - phi_unit[1:, :][m_n])))
    # East/west neighbors
    m_e = top_mask[:, :-1] & (~top_mask[:, 1:])
    i_top += float(np.sum(sig_e[m_e] * grid.area_r[:, 1:-1][m_e] / grid.dr * (phi_unit[:, :-1][m_e] - phi_unit[:, 1:][m_e])))
    m_w = top_mask[:, 1:] & (~top_mask[:, :-1])
    i_top += float(np.sum(sig_e[m_w] * grid.area_r[:, 1:-1][m_w] / grid.dr * (phi_unit[:, 1:][m_w] - phi_unit[:, :-1][m_w])))

    i_unit = max(abs(i_top), 1e-12)
    voltage_v = config.electrodeCurrent / i_unit
    resistance_ohm = 1.0 / i_unit
    phi = phi_unit * voltage_v

    # Face currents and exact cell Joule dissipation
    flux_r = sig_e * grid.area_r[:, 1:-1] / grid.dr * (phi[:, :-1] - phi[:, 1:])  # (ny, nr-1)
    dphi_r = phi[:, :-1] - phi[:, 1:]
    p_face_r = 0.5 * flux_r * dphi_r

    flux_y = sig_n * grid.area_y[1:-1, :] / grid.dy * (phi[:-1, :] - phi[1:, :])  # (ny-1, nr)
    dphi_y = phi[:-1, :] - phi[1:, :]
    p_face_y = 0.5 * flux_y * dphi_y

    power_cell = np.zeros((ny, nr), dtype=np.float64)
    power_cell[:, :-1] += p_face_r
    power_cell[:, 1:] += p_face_r
    power_cell[:-1, :] += p_face_y
    power_cell[1:, :] += p_face_y
    q_em = power_cell / np.maximum(grid.vol, 1e-15)
    # Zero Joule heat in ideal boundary contact plates (optional: keep tiny resistance)
    q_em[fixed] = 0.0

    # Current density magnitude
    jr_face = sig_e * (phi[:, :-1] - phi[:, 1:]) / grid.dr
    jy_face = sig_n * (phi[:-1, :] - phi[1:, :]) / grid.dy
    jr = np.zeros((ny, nr), dtype=np.float64)
    jr[:, :-1] += 0.5 * jr_face
    jr[:, 1:] += 0.5 * jr_face
    jy = np.zeros((ny, nr), dtype=np.float64)
    jy[:-1, :] += 0.5 * jy_face
    jy[1:, :] += 0.5 * jy_face
    j_mag = np.hypot(jr, jy)

    # Self-induced azimuthal magnetic field via Ampere's law
    i_enclosed = np.cumsum(-jy * grid.area_y[1:, :], axis=1)
    b_mag = MU0 * np.abs(i_enclosed) / (2.0 * math.pi * grid.r_centers[None, :])
    power_w = float(np.sum(q_em * grid.vol))

    return EMResult(True, q_em, b_mag, j_mag, power_w, voltage_v, resistance_ohm)


def solve_em_3d(config: Config, grid: CartesianGrid3D, sigma_felt: np.ndarray) -> EMResult:
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    if config.heatingMode == "resistance":
        zeros = np.zeros((nz, ny, nx), dtype=np.float64)
        return EMResult(False, zeros, zeros, zeros, 0.0, 0.0, 0.0)

    sigma = _build_sigma_field(grid.region, grid.porous_frac, sigma_felt)

    if config.heatingMode == "induction":
        # Solve the axisymmetric induction Helmholtz problem on a fine auxiliary 2D-RZ
        # radial grid that resolves the physical susceptor skin depth, then conserve
        # integrated susceptor Joule power when mapping onto the coarse 3D mesh.
        nr_aux = 40
        dr_aux = grid.r_furnace / nr_aux
        r_aux = (np.arange(nr_aux, dtype=np.float64) + 0.5) * dr_aux
        r_faces_aux = np.arange(nr_aux + 1, dtype=np.float64) * dr_aux
        pz_2d, px_2d = np.meshgrid(grid.z_centers, grid.x_centers, indexing="ij")
        rad_2d = np.hypot(px_2d, pz_2d)
        r_bin = np.clip((rad_2d / dr_aux).astype(np.int32), 0, nr_aux - 1)

        sigma_rz = np.full((ny, nr_aux), 1.0e-5, dtype=np.float64)
        sus_3d = grid.region == SUSCEPTOR
        has_sus_3d = bool(np.any(sus_3d))
        for iy in range(ny):
            for ir in range(nr_aux):
                m = (r_bin == ir) & (grid.region[:, iy, :] != OUTSIDE)
                if has_sus_3d:
                    m = m & (~sus_3d[:, iy, :])
                if np.any(m):
                    sigma_rz[iy, ir] = float(np.mean(sigma[:, iy, :][m]))

        sus_mask_rz = np.zeros((ny, nr_aux), dtype=bool)
        if has_sus_3d:
            r_sus_in_p = max(
                grid.r_load_m + max(dr_aux, min(0.008, 0.12 * grid.r_furnace)),
                grid.r_furnace - max(3.0 * dr_aux, min(0.026, 0.32 * grid.r_furnace)),
            )
            r_sus_out_p = min(
                grid.r_furnace - dr_aux * 0.4,
                r_sus_in_p + max(dr_aux * 1.5, min(0.014, 0.20 * grid.r_furnace)),
            )
            sus_r_aux = (r_aux >= r_sus_in_p) & (r_aux <= r_sus_out_p)
            if not np.any(sus_r_aux):
                sus_r_aux[max(1, nr_aux - 2)] = True
            sus_y_rows = np.any(sus_3d, axis=(0, 2))
            sus_mask_rz = sus_y_rows[:, None] & sus_r_aux[None, :]
            sigma_rz[sus_mask_rz] = 6.5e4

        omega = 2.0 * math.pi * max(config.coilFrequency, 0.1) * 1000.0
        q_rz, b_rz, _, a_rz = _solve_induction_2d_rz(
            grid.r_furnace,
            grid.height,
            nr_aux,
            ny,
            sigma_rz,
            config.coilCurrent,
            config.coilFrequency,
        )
        # Map A_theta and B back to 3D cells by radial linear interpolation
        r_idx_f = np.clip(rad_2d / dr_aux - 0.5, 0.0, nr_aux - 1.0001)
        r0 = np.floor(r_idx_f).astype(np.int32)
        w1 = r_idx_f - r0
        w0 = 1.0 - w1
        r1 = np.minimum(r0 + 1, nr_aux - 1)

        a_3d = w0[:, None, :] * a_rz[:, r0].transpose(1, 0, 2) + w1[:, None, :] * a_rz[:, r1].transpose(1, 0, 2)
        b_3d = w0[:, None, :] * b_rz[:, r0].transpose(1, 0, 2) + w1[:, None, :] * b_rz[:, r1].transpose(1, 0, 2)
        b_3d[grid.region == OUTSIDE] = 0.0
        a_3d[grid.region == OUTSIDE] = 0.0

        j_mag = omega * sigma * a_3d
        q_em = 0.5 * sigma * (omega ** 2) * (a_3d ** 2)
        q_em[grid.region == OUTSIDE] = 0.0
        j_mag[grid.region == OUTSIDE] = 0.0

        if has_sus_3d and np.any(sus_mask_rz):
            area_y_aux = math.pi * (r_faces_aux[1:] ** 2 - r_faces_aux[:-1] ** 2)
            vol_aux = np.broadcast_to(area_y_aux[None, :] * grid.dy, (ny, nr_aux))
            p_sus_rz = float(np.sum(q_rz[sus_mask_rz] * vol_aux[sus_mask_rz]))
            p_sus_3d = float(np.sum(q_em[sus_3d]) * grid.cell_vol)
            if p_sus_3d > 1.0e-12 and p_sus_rz > 0.0:
                scale_p = p_sus_rz / p_sus_3d
                q_em[sus_3d] *= scale_p
                j_mag[sus_3d] *= math.sqrt(scale_p)

        power_w = float(np.sum(q_em) * grid.cell_vol)
        return EMResult(True, q_em, b_3d, j_mag, power_w, 0.0, 0.0)

    # E-CVI 3D Poisson solve
    if config.electrodeCurrent <= 0.0 or not np.any(grid.region == ELECTRODE_TOP) or not np.any(grid.region == ELECTRODE_BOT):
        zeros = np.zeros((nz, ny, nx), dtype=np.float64)
        return EMResult(True, zeros, zeros, zeros, 0.0, 0.0, 0.0)

    sigma = np.where(grid.region == OUTSIDE, 1.0e-12, sigma)
    n_tot = nz * ny * nx
    idx = np.arange(n_tot, dtype=np.int32).reshape(nz, ny, nx)

    sig_x = 2.0 * sigma[:, :, :-1] * sigma[:, :, 1:] / np.maximum(sigma[:, :, :-1] + sigma[:, :, 1:], 1e-20)
    sig_y = 2.0 * sigma[:, :-1, :] * sigma[:, 1:, :] / np.maximum(sigma[:, :-1, :] + sigma[:, 1:, :], 1e-20)
    sig_z = 2.0 * sigma[:-1, :, :] * sigma[1:, :, :] / np.maximum(sigma[:-1, :, :] + sigma[1:, :, :], 1e-20)

    # Zero flux into OUTSIDE
    sig_x[(grid.region[:, :, :-1] == OUTSIDE) | (grid.region[:, :, 1:] == OUTSIDE)] = 0.0
    sig_y[(grid.region[:, :-1, :] == OUTSIDE) | (grid.region[:, 1:, :] == OUTSIDE)] = 0.0
    sig_z[(grid.region[:-1, :, :] == OUTSIDE) | (grid.region[1:, :, :] == OUTSIDE)] = 0.0

    ax_f = grid.dy * grid.dz / grid.dx
    ay_f = grid.dx * grid.dz / grid.dy
    az_f = grid.dx * grid.dy / grid.dz

    ce = np.zeros((nz, ny, nx), dtype=np.float64)
    cw = np.zeros((nz, ny, nx), dtype=np.float64)
    cn = np.zeros((nz, ny, nx), dtype=np.float64)
    cs = np.zeros((nz, ny, nx), dtype=np.float64)
    cf = np.zeros((nz, ny, nx), dtype=np.float64)
    cb = np.zeros((nz, ny, nx), dtype=np.float64)

    ce[:, :, :-1] = sig_x * ax_f
    cw[:, :, 1:] = sig_x * ax_f
    cn[:, :-1, :] = sig_y * ay_f
    cs[:, 1:, :] = sig_y * ay_f
    cf[:-1, :, :] = sig_z * az_f
    cb[1:, :, :] = sig_z * az_f

    top_mask = grid.region == ELECTRODE_TOP
    bot_mask = grid.region == ELECTRODE_BOT
    out_mask = grid.region == OUTSIDE
    fixed = top_mask | bot_mask | out_mask

    diag = ce + cw + cn + cs + cf + cb
    rhs = np.zeros((nz, ny, nx), dtype=np.float64)

    # Symmetric Dirichlet elimination. A face touching a fixed cell contributes to
    # the free-neighbour diagonal; for the unit-potential top electrode it also
    # contributes to the right-hand side. Removing that face from both incident rows
    # keeps the reduced matrix symmetric positive definite and suitable for CG.
    fx = ~(fixed[:, :, :-1] | fixed[:, :, 1:])
    fy = ~(fixed[:, :-1, :] | fixed[:, 1:, :])
    fz = ~(fixed[:-1, :, :] | fixed[1:, :, :])
    rhs[:, :, :-1] += np.where((~fixed[:, :, :-1]) & top_mask[:, :, 1:], ce[:, :, :-1], 0.0)
    rhs[:, :, 1:] += np.where((~fixed[:, :, 1:]) & top_mask[:, :, :-1], cw[:, :, 1:], 0.0)
    rhs[:, :-1, :] += np.where((~fixed[:, :-1, :]) & top_mask[:, 1:, :], cn[:, :-1, :], 0.0)
    rhs[:, 1:, :] += np.where((~fixed[:, 1:, :]) & top_mask[:, :-1, :], cs[:, 1:, :], 0.0)
    rhs[:-1, :, :] += np.where((~fixed[:-1, :, :]) & top_mask[1:, :, :], cf[:-1, :, :], 0.0)
    rhs[1:, :, :] += np.where((~fixed[1:, :, :]) & top_mask[:-1, :, :], cb[1:, :, :], 0.0)

    ce[:, :, :-1] *= fx
    cw[:, :, 1:] *= fx
    cn[:, :-1, :] *= fy
    cs[:, 1:, :] *= fy
    cf[:-1, :, :] *= fz
    cb[1:, :, :] *= fz

    diag[fixed] = 1.0
    rhs[top_mask] = 1.0
    rhs[bot_mask | out_mask] = 0.0

    rows = [
        idx.ravel(),
        idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel(),
        idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel(),
        idx[:-1, :, :].ravel(), idx[1:, :, :].ravel(),
    ]
    cols = [
        idx.ravel(),
        idx[:, :, 1:].ravel(), idx[:, :, :-1].ravel(),
        idx[:, 1:, :].ravel(), idx[:, :-1, :].ravel(),
        idx[1:, :, :].ravel(), idx[:-1, :, :].ravel(),
    ]
    vals = [
        diag.ravel(),
        -ce[:, :, :-1].ravel(), -cw[:, :, 1:].ravel(),
        -cn[:, :-1, :].ravel(), -cs[:, 1:, :].ravel(),
        -cf[:-1, :, :].ravel(), -cb[1:, :, :].ravel(),
    ]
    mat = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_tot, n_tot),
    ).tocsr()
    inv_diag = 1.0 / np.maximum(diag.ravel(), 1e-18)
    m_pre = spla.LinearOperator((n_tot, n_tot), matvec=lambda v: inv_diag * v)
    phi_unit_flat, em_info = spla.cg(mat, rhs.ravel(), M=m_pre, rtol=1e-7, maxiter=2000)
    if em_info != 0:
        raise RuntimeError(f"三维电势求解未收敛 (cg info={em_info})，不能继续计算 E-CVI 焦耳热")
    phi_unit = phi_unit_flat.reshape(nz, ny, nx)

    # Current leaving ELECTRODE_TOP
    m_s = top_mask[:, 1:, :] & (~top_mask[:, :-1, :])
    i_top = float(np.sum(sig_y[m_s] * ay_f * (phi_unit[:, 1:, :][m_s] - phi_unit[:, :-1, :][m_s])))
    m_n = top_mask[:, :-1, :] & (~top_mask[:, 1:, :])
    i_top += float(np.sum(sig_y[m_n] * ay_f * (phi_unit[:, :-1, :][m_n] - phi_unit[:, 1:, :][m_n])))
    m_e = top_mask[:, :, :-1] & (~top_mask[:, :, 1:])
    i_top += float(np.sum(sig_x[m_e] * ax_f * (phi_unit[:, :, :-1][m_e] - phi_unit[:, :, 1:][m_e])))
    m_w = top_mask[:, :, 1:] & (~top_mask[:, :, :-1])
    i_top += float(np.sum(sig_x[m_w] * ax_f * (phi_unit[:, :, 1:][m_w] - phi_unit[:, :, :-1][m_w])))
    m_f = top_mask[:-1, :, :] & (~top_mask[1:, :, :])
    i_top += float(np.sum(sig_z[m_f] * az_f * (phi_unit[:-1, :, :][m_f] - phi_unit[1:, :, :][m_f])))
    m_b = top_mask[1:, :, :] & (~top_mask[:-1, :, :])
    i_top += float(np.sum(sig_z[m_b] * az_f * (phi_unit[1:, :, :][m_b] - phi_unit[:-1, :, :][m_b])))

    i_unit = max(abs(i_top), 1e-12)
    voltage_v = config.electrodeCurrent / i_unit
    resistance_ohm = 1.0 / i_unit
    phi = phi_unit * voltage_v

    px_f = 0.5 * sig_x * ax_f * (phi[:, :, :-1] - phi[:, :, 1:]) ** 2
    py_f = 0.5 * sig_y * ay_f * (phi[:, :-1, :] - phi[:, 1:, :]) ** 2
    pz_f = 0.5 * sig_z * az_f * (phi[:-1, :, :] - phi[1:, :, :]) ** 2

    power_cell = np.zeros((nz, ny, nx), dtype=np.float64)
    power_cell[:, :, :-1] += px_f
    power_cell[:, :, 1:] += px_f
    power_cell[:, :-1, :] += py_f
    power_cell[:, 1:, :] += py_f
    power_cell[:-1, :, :] += pz_f
    power_cell[1:, :, :] += pz_f

    q_em = power_cell / grid.cell_vol
    q_em[fixed] = 0.0

    jx_f = sig_x * (phi[:, :, :-1] - phi[:, :, 1:]) / grid.dx
    jy_f = sig_y * (phi[:, :-1, :] - phi[:, 1:, :]) / grid.dy
    jz_f = sig_z * (phi[:-1, :, :] - phi[1:, :, :]) / grid.dz

    jx = np.zeros((nz, ny, nx), dtype=np.float64)
    jy = np.zeros((nz, ny, nx), dtype=np.float64)
    jz = np.zeros((nz, ny, nx), dtype=np.float64)
    jx[:, :, :-1] += 0.5 * jx_f
    jx[:, :, 1:] += 0.5 * jx_f
    jy[:, :-1, :] += 0.5 * jy_f
    jy[:, 1:, :] += 0.5 * jy_f
    jz[:-1, :, :] += 0.5 * jz_f
    jz[1:, :, :] += 0.5 * jz_f
    j_mag = np.sqrt(jx ** 2 + jy ** 2 + jz ** 2)
    j_mag[fixed] = 0.0

    pz_2d, px_2d = np.meshgrid(grid.z_centers, grid.x_centers, indexing="ij")
    rad = np.maximum(np.hypot(px_2d, pz_2d), 0.5 * grid.dx)
    b_mag = MU0 * config.electrodeCurrent * np.minimum(rad / max(grid.r_load_m, grid.dx), 1.0) / (2.0 * math.pi * rad)
    b_3d = np.broadcast_to(b_mag[:, None, :], (nz, ny, nx)).copy()
    b_3d[out_mask] = 0.0

    power_w = float(np.sum(q_em) * grid.cell_vol)
    return EMResult(True, q_em, b_3d, j_mag, power_w, voltage_v, resistance_ohm)
