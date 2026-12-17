from __future__ import annotations

import base64
import math
import threading
import time
from dataclasses import replace
from typing import Any, Callable, Optional

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from .acceptance import CARBON_LIMIT_PCT
from .boundary_audit import (
    B6A_VOL_DIFF_WARN_PCT,
    build_boundary_audit,
    format_b6a_warning,
    inlet_temperature_stats,
    resolve_inlet_flow_slm,
)
from .config import ArrangementObject, Config, generate_arrangement, layer_count, loading_height
from .geometry import (
    GAS,
    OUTSIDE,
    POROUS,
    CartesianGrid3D,
    CylindricalGrid,
    build_3d_grid,
    build_axisymmetric_grid,
    is_axisymmetric_case,
)
from .calibration import simulation_validation_metadata
from .field_store import get_artifact_store
from .m6_methane_kinetics import M6_METHANE_KINETICS_PROVENANCE, is_m6_methane_kinetics
from .m6_propane_kinetics import M6_PROPANE_KINETICS_PROVENANCE, is_m6_propane_kinetics
from .m7_dual_scale import (
    M7_DUAL_SCALE_PROVENANCE,
    dual_scale_diagnostics_summary,
    dual_scale_geometry,
    dual_scale_initial_partition,
    felt_microstructure_dual_scale,
    is_m7_dual_scale,
)
from .m7_pah_kinetics import M7_PAH_KINETICS_PROVENANCE, is_m7_pah_kinetics
from .m8_laminate import M8_LAMINATE_PROVENANCE, is_m8_laminate_crack
from .m8_propane_pah_kinetics import M8_PROPANE_PAH_KINETICS_PROVENANCE, is_m8_propane_pah_kinetics
from .m9_methane_creck_kinetics import M9_METHANE_CRECK_PROVENANCE, is_m9_methane_kinetics
from .m9_propane_2tier_kinetics import M9_PROPANE_2TIER_PROVENANCE, is_m9_propane_2tier_kinetics
from .materials import (
    EPS_CLOSED,
    R_GAS,
    effective_closure_porosity,
    felt_microstructure,
    felt_surface_area,
    mixture_gas_properties,
)
from .mechanics import analyze_thermo_mechanics
from .mechanism import GasMechanism
from .p0_physics import (
    texture_coupled_pyrocarbon_density,
    texture_coupled_pyrocarbon_density_zhang2002,
)
from .p2_physics import apply_geometric_strip, compute_soot_risk, pulse_cvi_effective_factors
from .preform import Preform, build_preforms, preform_rates
from .process import flip_loading_state, process_steps
from .runtime import SimulationCancelledError
from .solver_em import EMResult, solve_em_2d, solve_em_3d
from .solver_flow import FlowResult2D, FlowResult3D, compute_buoyancy_diagnostics, solve_flow_2d, solve_flow_3d
from .solver_species import (
    M_CARBON,
    SpeciesResult,
    compute_c_sum_over_c_ideal,
    compute_net_molar_source,
    solve_species_2d,
    solve_species_3d,
)
from .solver_thermal import (
    ThermalResult,
    build_axial_wall_temperature_k,
    solve_thermal_2d,
    solve_thermal_3d,
    uses_m10_3d_bare_wall_heating,
)
from .m10_overcoat import (
    OvercoatInterface,
    build_gas_porous_choke_scales,
    build_overcoat_interface_2d,
    build_overcoat_interface_3d,
    compute_open_pore_gate,
    compute_sv_ext,
    flip_overcoat_state,
    is_cylindrical_3d_load,
    overcoat_exposure_weight,
    overcoat_frame_snapshot,
    strip_overcoat_first,
    summarize_overcoat_state,
)
from .species_convergence import (
    finite_or_none,
    make_no_reaction_record,
    make_skipped_record,
    summarize_species_convergence,
)
from .radiation import build_surface_radiation


def _encode_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")


def _deterministic_noise(seed: float) -> float:
    return math.sin(seed * 12.9898) * 0.72 + math.sin(seed * 78.233) * 0.28


def _bilinear_rz_to_3d(
    field_rz: np.ndarray,
    grid_rz: CylindricalGrid,
    nx_exp: int = 24,
    ny_exp: int = 36,
    nz_exp: int = 24,
    outside_val: float = 0.0,
) -> np.ndarray:
    """Revolve and bilinearly interpolate a 2D-RZ (ny, nr) field onto a 3D (nz, ny, nx) export grid."""
    r_f = grid_rz.r_furnace
    h = grid_rz.height
    x_c = -r_f + (np.arange(nx_exp, dtype=np.float64) + 0.5) * (2.0 * r_f / nx_exp)
    y_c = -h / 2.0 + (np.arange(ny_exp, dtype=np.float64) + 0.5) * (h / ny_exp)
    z_c = -r_f + (np.arange(nz_exp, dtype=np.float64) + 0.5) * (2.0 * r_f / nz_exp)

    pz, px = np.meshgrid(z_c, x_c, indexing="ij")
    rad = np.hypot(px, pz)
    inside = rad <= r_f

    ir_f = np.clip(rad / grid_rz.dr - 0.5, 0.0, grid_rz.nr - 1.00001)
    ir0 = np.floor(ir_f).astype(np.int32)
    ir1 = np.minimum(ir0 + 1, grid_rz.nr - 1)
    wr1 = ir_f - ir0
    wr0 = 1.0 - wr1

    iy_f = np.clip((y_c + h / 2.0) / grid_rz.dy - 0.5, 0.0, grid_rz.ny - 1.00001)
    iy0 = np.floor(iy_f).astype(np.int32)
    iy1 = np.minimum(iy0 + 1, grid_rz.ny - 1)
    wy1 = iy_f - iy0
    wy0 = 1.0 - wy1

    # Interpolate along r first: shape (ny_rz, nz_exp, nx_exp)
    f_r = wr0[None, :, :] * field_rz[:, ir0] + wr1[None, :, :] * field_rz[:, ir1]
    # Interpolate along y: shape (nz_exp, ny_exp, nx_exp)
    f_3d = (
        wy0[None, :, None] * f_r[iy0, :, :].transpose(1, 0, 2)
        + wy1[None, :, None] * f_r[iy1, :, :].transpose(1, 0, 2)
    )
    return np.where(inside[:, None, :], f_3d, outside_val)


def _resample_3d_to_export(
    field_3d: np.ndarray,
    grid_3d: CartesianGrid3D,
    nx_exp: int = 24,
    ny_exp: int = 36,
    nz_exp: int = 24,
) -> np.ndarray:
    if (grid_3d.nx, grid_3d.ny, grid_3d.nz) == (nx_exp, ny_exp, nz_exp):
        return field_3d
    iz_f = np.clip((np.arange(nz_exp) + 0.5) * (grid_3d.nz / nz_exp) - 0.5, 0.0, grid_3d.nz - 1.00001)
    iy_f = np.clip((np.arange(ny_exp) + 0.5) * (grid_3d.ny / ny_exp) - 0.5, 0.0, grid_3d.ny - 1.00001)
    ix_f = np.clip((np.arange(nx_exp) + 0.5) * (grid_3d.nx / nx_exp) - 0.5, 0.0, grid_3d.nx - 1.00001)

    iz0 = np.floor(iz_f).astype(np.int32)
    iy0 = np.floor(iy_f).astype(np.int32)
    ix0 = np.floor(ix_f).astype(np.int32)
    iz1 = np.minimum(iz0 + 1, grid_3d.nz - 1)
    iy1 = np.minimum(iy0 + 1, grid_3d.ny - 1)
    ix1 = np.minimum(ix0 + 1, grid_3d.nx - 1)
    wz = (iz_f - iz0)[:, None, None]
    wy = (iy_f - iy0)[None, :, None]
    wx = (ix_f - ix0)[None, None, :]

    c000 = field_3d[np.ix_(iz0, iy0, ix0)]
    c100 = field_3d[np.ix_(iz0, iy0, ix1)]
    c010 = field_3d[np.ix_(iz0, iy1, ix0)]
    c110 = field_3d[np.ix_(iz0, iy1, ix1)]
    c001 = field_3d[np.ix_(iz1, iy0, ix0)]
    c101 = field_3d[np.ix_(iz1, iy0, ix1)]
    c011 = field_3d[np.ix_(iz1, iy1, ix0)]
    c111 = field_3d[np.ix_(iz1, iy1, ix1)]

    c00 = c000 * (1.0 - wx) + c100 * wx
    c10 = c010 * (1.0 - wx) + c110 * wx
    c01 = c001 * (1.0 - wx) + c101 * wx
    c11 = c011 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c10 * wy
    c1 = c01 * (1.0 - wy) + c11 * wy
    return c0 * (1.0 - wz) + c1 * wz


def _mirror_rz_slice(field_rz: np.ndarray) -> np.ndarray:
    """Mirror (ny, nr) field across r=0 to create full-diameter (ny, 2*nr) vertical slice."""
    return np.concatenate([field_rz[:, ::-1], field_rz], axis=1)


def _compute_streamlines_2d(
    config: Config,
    grid: CylindricalGrid,
    ur: np.ndarray,
    uy: np.ndarray,
    n_lines: int = 28,
) -> list[list[list[float]]]:
    """Trace true 3D RK4 streamlines by revolving axisymmetric (ur, uy) velocity."""
    r_noz = max(2.0 * grid.dr, 0.24 * grid.r_furnace) * 0.92
    y_start = -grid.height / 2.0 + 0.5 * grid.dy if config.route == "bottom" else grid.height / 2.0 - 0.5 * grid.dy
    nr_m1 = grid.nr - 1
    ny_m1 = grid.ny - 1
    inv_dr = 1.0 / grid.dr
    inv_dy = 1.0 / grid.dy
    half_h = grid.height * 0.5
    r_furn = grid.r_furnace
    ur_l = ur.tolist()
    uy_l = uy.tolist()

    seeds: list[tuple[float, float, float]] = []
    for k in range(n_lines):
        frac = math.sqrt((k + 0.5) / n_lines)
        r_s = frac * r_noz
        theta = k * 2.399963229728653
        seeds.append((r_s * math.cos(theta), y_start, r_s * math.sin(theta)))

    def vel_at(x: float, y: float, z: float) -> tuple[float, float, float]:
        r = math.hypot(x, z)
        if r > r_furn or y < -half_h or y > half_h:
            return 0.0, 0.0, 0.0
        ir_f = r * inv_dr - 0.5
        if ir_f < 0.0:
            ir_f = 0.0
        elif ir_f > nr_m1 - 1e-4:
            ir_f = nr_m1 - 1e-4
        iy_f = (y + half_h) * inv_dy - 0.5
        if iy_f < 0.0:
            iy_f = 0.0
        elif iy_f > ny_m1 - 1e-4:
            iy_f = ny_m1 - 1e-4
        ir0 = int(ir_f)
        iy0 = int(iy_f)
        wr = ir_f - ir0
        wy = iy_f - iy0
        ir1 = ir0 + 1 if ir0 < nr_m1 else nr_m1
        iy1 = iy0 + 1 if iy0 < ny_m1 else ny_m1
        omr = 1.0 - wr
        omy = 1.0 - wy

        row0_r = ur_l[iy0]
        row1_r = ur_l[iy1]
        ur_v = omy * (omr * row0_r[ir0] + wr * row0_r[ir1]) + wy * (omr * row1_r[ir0] + wr * row1_r[ir1])
        row0_y = uy_l[iy0]
        row1_y = uy_l[iy1]
        uy_v = omy * (omr * row0_y[ir0] + wr * row0_y[ir1]) + wy * (omr * row1_y[ir0] + wr * row1_y[ir1])
        if r < 1.0e-7:
            return 0.0, uy_v, 0.0
        inv_r = 1.0 / r
        return ur_v * (x * inv_r), uy_v, ur_v * (z * inv_r)

    ds = min(grid.dr, grid.dy) * 1.2
    lines: list[list[list[float]]] = []
    r_lim = r_furn * 0.995
    y_lim = grid.height * 0.498
    for sx, sy, sz in seeds:
        px, py, pz = sx, sy, sz
        pts: list[list[float]] = []
        for _ in range(115):
            vx1, vy1, vz1 = vel_at(px, py, pz)
            spd1 = math.sqrt(vx1 * vx1 + vy1 * vy1 + vz1 * vz1)
            pts.append([round(px * 1000.0, 2), round(py * 1000.0, 2), round(pz * 1000.0, 2), spd1])
            if spd1 < 1.0e-6:
                break
            dt = ds / spd1
            vx2, vy2, vz2 = vel_at(px + 0.5 * dt * vx1, py + 0.5 * dt * vy1, pz + 0.5 * dt * vz1)
            vx3, vy3, vz3 = vel_at(px + 0.5 * dt * vx2, py + 0.5 * dt * vy2, pz + 0.5 * dt * vz2)
            vx4, vy4, vz4 = vel_at(px + dt * vx3, py + dt * vy3, pz + dt * vz3)
            nx_p = px + (dt / 6.0) * (vx1 + 2.0 * vx2 + 2.0 * vx3 + vx4)
            ny_p = py + (dt / 6.0) * (vy1 + 2.0 * vy2 + 2.0 * vy3 + vy4)
            nz_p = pz + (dt / 6.0) * (vz1 + 2.0 * vz2 + 2.0 * vz3 + vz4)
            if math.hypot(nx_p, nz_p) > r_lim or abs(ny_p) > y_lim:
                break
            px, py, pz = nx_p, ny_p, nz_p
        if len(pts) >= 2:
            lines.append(pts)
    return lines


def _compute_streamlines_3d(
    config: Config,
    grid: CartesianGrid3D,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    n_lines: int = 36,
) -> list[list[list[float]]]:
    in_indices = np.argwhere(grid.inlet_mask)
    if len(in_indices) == 0:
        return []
    step_pick = max(1, len(in_indices) // n_lines)
    chosen = in_indices[::step_pick][:n_lines]
    seeds = [
        (float(grid.x_centers[ix]), float(grid.y_centers[iy]), float(grid.z_centers[iz]))
        for iz, iy, ix in chosen
    ]

    def vel_at(x: float, y: float, z: float) -> tuple[float, float, float]:
        if math.hypot(x, z) > grid.r_furnace or abs(y) > grid.height / 2.0:
            return 0.0, 0.0, 0.0
        ix_f = max(0.0, min(grid.nx - 1.0001, (x + grid.r_furnace) / grid.dx - 0.5))
        iy_f = max(0.0, min(grid.ny - 1.0001, (y + grid.height / 2.0) / grid.dy - 0.5))
        iz_f = max(0.0, min(grid.nz - 1.0001, (z + grid.r_furnace) / grid.dz - 0.5))
        ix0, iy0, iz0 = int(ix_f), int(iy_f), int(iz_f)
        wx, wy, wz = ix_f - ix0, iy_f - iy0, iz_f - iz0
        ix1, iy1, iz1 = min(ix0 + 1, grid.nx - 1), min(iy0 + 1, grid.ny - 1), min(iz0 + 1, grid.nz - 1)

        def interp(arr: np.ndarray) -> float:
            c00 = arr[iz0, iy0, ix0] * (1 - wx) + arr[iz0, iy0, ix1] * wx
            c10 = arr[iz0, iy1, ix0] * (1 - wx) + arr[iz0, iy1, ix1] * wx
            c01 = arr[iz1, iy0, ix0] * (1 - wx) + arr[iz1, iy0, ix1] * wx
            c11 = arr[iz1, iy1, ix0] * (1 - wx) + arr[iz1, iy1, ix1] * wx
            c0 = c00 * (1 - wy) + c10 * wy
            c1 = c01 * (1 - wy) + c11 * wy
            return float(c0 * (1 - wz) + c1 * wz)

        return interp(ux), interp(uy), interp(uz)

    ds = min(grid.dx, grid.dy, grid.dz) * 0.75
    lines: list[list[list[float]]] = []
    for sx, sy, sz in seeds:
        px, py, pz = sx, sy, sz
        pts: list[list[float]] = []
        for _ in range(180):
            vx1, vy1, vz1 = vel_at(px, py, pz)
            spd1 = math.sqrt(vx1 * vx1 + vy1 * vy1 + vz1 * vz1)
            pts.append([round(px * 1000.0, 2), round(py * 1000.0, 2), round(pz * 1000.0, 2), float(spd1)])
            if spd1 < 1.0e-6:
                break
            dt = ds / spd1
            vx2, vy2, vz2 = vel_at(px + 0.5 * dt * vx1, py + 0.5 * dt * vy1, pz + 0.5 * dt * vz1)
            vx3, vy3, vz3 = vel_at(px + 0.5 * dt * vx2, py + 0.5 * dt * vy2, pz + 0.5 * dt * vz2)
            vx4, vy4, vz4 = vel_at(px + dt * vx3, py + dt * vy3, pz + dt * vz3)
            nx_p = px + (dt / 6.0) * (vx1 + 2.0 * vx2 + 2.0 * vx3 + vx4)
            ny_p = py + (dt / 6.0) * (vy1 + 2.0 * vy2 + 2.0 * vy3 + vy4)
            nz_p = pz + (dt / 6.0) * (vz1 + 2.0 * vz2 + 2.0 * vz3 + vz4)
            if math.hypot(nx_p, nz_p) > grid.r_furnace * 0.995 or abs(ny_p) > grid.height * 0.498:
                break
            px, py, pz = nx_p, ny_p, nz_p
        if len(pts) >= 2:
            lines.append(pts)
    return lines


def _thickness_profile_2d(
    config: Config,
    grid: CylindricalGrid,
    rho_g_cm3: np.ndarray,
    thiele: np.ndarray,
) -> dict[str, Any]:
    """Sample surface-to-core axial & radial profiles on the middle layer for crusting diagnostics."""
    if config.layout == "tube":
        # In RZ a vertical shell is already axisymmetric; its densification gradient is radial.
        layer_mid = len(grid.layer_centers_m) // 2
        y_layer = grid.layer_centers_m[layer_mid]
        iy_mid = int(np.argmin(np.abs(grid.y_centers - y_layer)))
        if not np.any(grid.region[iy_mid, :] == POROUS):
            counts = np.sum(grid.region == POROUS, axis=1)
            iy_mid = int(np.argmax(counts))
        porous_r = np.where(grid.region[iy_mid, :] == POROUS)[0].astype(int).tolist()
        if not porous_r:
            return {"positions": [], "densities": [], "thiele": [], "crustingRatio": 1.0}
        pos_norm = np.linspace(-1.0, 1.0, len(porous_r)).tolist() if len(porous_r) > 1 else [0.0]
        dens = rho_g_cm3[iy_mid, porous_r].tolist()
        thi = thiele[iy_mid, porous_r].tolist()
        all_porous_tube = rho_g_cm3[grid.region == POROUS]
        core_dens = float(np.percentile(all_porous_tube, 15))
        surface_dens = float(np.percentile(all_porous_tube, 92))
        crusting_ratio = surface_dens / max(core_dens, 1.0e-6)
        return {
            "positions": [round(v, 3) for v in pos_norm],
            "densities": [round(float(d), 4) for d in dens],
            "thiele": [round(float(t), 3) for t in thi],
            "crustingRatio": round(crusting_ratio, 4),
        }

    mid_layer = len(grid.layer_centers_m) // 2
    y_mid = grid.layer_centers_m[mid_layer]
    half_t = grid.layer_thickness_m * 0.5
    axial_mask = (grid.owner_layer == mid_layer) & (grid.region == POROUS)
    if not np.any(axial_mask):
        axial_mask = grid.region == POROUS
    if not np.any(axial_mask):
        return {"positions": [], "densities": [], "thiele": [], "crustingRatio": 1.0}

    # Pick radial midpoint of the porous layer
    r_vals = np.broadcast_to(grid.r_centers[None, :], (grid.ny, grid.nr))[axial_mask]
    r_mid = float(np.median(r_vals))
    ir_mid = int(np.argmin(np.abs(grid.r_centers - r_mid)))

    iy_indices = np.where((grid.y_centers >= y_mid - half_t - 0.5 * grid.dy) & (grid.y_centers <= y_mid + half_t + 0.5 * grid.dy) & (grid.region[:, ir_mid] == POROUS))[0]
    if len(iy_indices) < 2:
        iy_indices = np.where(grid.region[:, ir_mid] == POROUS)[0]
    if len(iy_indices) == 0:
        return {"positions": [], "densities": [], "thiele": [], "crustingRatio": 1.0}

    y_sub = grid.y_centers[iy_indices]
    y_norm = np.linspace(-1.0, 1.0, len(iy_indices)).tolist() if len(iy_indices) > 1 else [0.0]
    dens = rho_g_cm3[iy_indices, ir_mid].tolist()
    thi = thiele[iy_indices, ir_mid].tolist()

    # Crusting index: max outer edge density / core density across all porous layers
    all_porous = rho_g_cm3[grid.region == POROUS]
    core_dens = float(np.percentile(all_porous, 15))
    surface_dens = float(np.percentile(all_porous, 92))
    crusting_ratio = surface_dens / max(core_dens, 1.0e-6)

    return {
        "positions": [round(v, 3) for v in y_norm],
        "densities": [round(float(d), 4) for d in dens],
        "thiele": [round(float(t), 3) for t in thi],
        "crustingRatio": round(crusting_ratio, 4),
    }


def _thickness_profile_3d(
    config: Config,
    grid: CartesianGrid3D,
    rho_g_cm3: np.ndarray,
    thiele: np.ndarray,
    previous_profile: Optional[dict[str, Any]] = None,
    display_thiele: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    all_porous = rho_g_cm3[grid.region == POROUS]
    if all_porous.size == 0:
        return {"positions": [], "densities": [], "thiele": [], "crustingRatio": 1.0}

    if config.layout == "tube":
        # Vertical shells densify through their radial wall, not along the furnace axis.
        # Sample the right-hand wall at the axial mid-plane in inner-to-outer order.
        layer_mid = len(grid.layer_centers_m) // 2
        y_layer = grid.layer_centers_m[layer_mid]
        iy_mid = int(np.argmin(np.abs(grid.y_centers - y_layer)))
        plane_porous = grid.region[:, iy_mid, :] == POROUS
        if not np.any(plane_porous):
            counts = np.sum(grid.region == POROUS, axis=(0, 2))
            iy_mid = int(np.argmax(counts))
            plane_porous = grid.region[:, iy_mid, :] == POROUS
        if np.any(plane_porous):
            zz_p, xx_p = np.where(plane_porous)
            x_center = float(np.mean(grid.x_centers[xx_p]))
            z_center = float(np.mean(grid.z_centers[zz_p]))
        else:
            x_center = z_center = 0.0
        iz_mid = int(np.argmin(np.abs(grid.z_centers - z_center)))
        x_positive = np.where(grid.x_centers > x_center)[0]
        porous_x = [
            int(ix) for ix in x_positive
            if grid.region[iz_mid, iy_mid, int(ix)] == POROUS
        ]
        if not porous_x:
            porous_x = np.where(grid.region[iz_mid, iy_mid, :] == POROUS)[0].astype(int).tolist()
        if not porous_x:
            return {"positions": [], "densities": [], "thiele": [], "crustingRatio": 1.0}
        wall_m = max(config.thickness / 1000.0, 1.0e-6)
        unresolved_tube_cell = wall_m < 1.2 * min(float(grid.dx), float(grid.dz))
        if len(porous_x) == 1 and config.layout == "tube" and unresolved_tube_cell:
            # Incremental thin-shell reconstruction: distribute each macro-stage density
            # increment with the first-order slab solution c(x)/cs=cosh(phi*x)/cosh(phi).
            # Accumulating increments keeps deposited carbon immobile and monotone instead
            # of reallocating previously fixed carbon whenever phi changes.
            ix0 = porous_x[0]
            mean_d = float(rho_g_cm3[iz_mid, iy_mid, ix0])
            phi = max(float(thiele[iz_mid, iy_mid, ix0]), 0.0)
            xs = np.linspace(-1.0, 1.0, 7)
            if phi > 1.0e-8:
                shape = np.cosh(phi * xs) / math.cosh(phi)
                mean_shape = math.tanh(phi) / phi
            else:
                shape = np.ones_like(xs)
                mean_shape = 1.0
            weights = shape / max(float(np.mean(shape)), 1.0e-12)
            eps0_local = float(np.clip(1.0 - config.initialDensity / config.fiberDensity, 0.08, 0.96))
            max_local_density = config.initialDensity + config.pyrocarbonDensity * max(eps0_local - 0.06, 0.0)
            prev_dens = np.full_like(xs, config.initialDensity, dtype=np.float64)
            prev_mean = config.initialDensity
            if previous_profile and previous_profile.get("model") == "thin-shell-subgrid-first-order" and len(previous_profile.get("densities", [])) == len(xs):
                prev_dens = np.asarray(previous_profile["densities"], dtype=np.float64)
                prev_mean = float(np.mean(prev_dens))
            delta = max(mean_d - prev_mean, 0.0)
            dens_arr = prev_dens.copy()
            remaining = delta
            active = np.ones(len(xs), dtype=bool)
            # Waterfill capped nodes so total stage mass remains conserved while no
            # subcell exceeds the same pore-closure density cap used by the solver.
            for _ in range(8):
                if remaining <= 1.0e-12 or not np.any(active):
                    break
                wsum = float(np.sum(weights[active]))
                trial = dens_arr.copy()
                trial[active] += remaining * len(xs) * weights[active] / max(wsum, 1.0e-12)
                over = active & (trial > max_local_density)
                if not np.any(over):
                    dens_arr = trial
                    break
                excess = float(np.sum(trial[over] - max_local_density))
                dens_arr = np.minimum(trial, max_local_density)
                active[over] = False
                remaining = excess / max(len(xs), 1)
            core_dens = float(dens_arr[len(xs) // 2])
            surface_dens = float(max(dens_arr[0], dens_arr[-1]))
            crusting_ratio = surface_dens / max(core_dens, 1.0e-6)
            return {
                "positions": [round(float(v), 3) for v in xs],
                "densities": [round(float(d), 4) for d in dens_arr],
                "thiele": [round(float((display_thiele if display_thiele is not None else thiele)[iz_mid, iy_mid, ix0]), 3) for _ in xs],
                "crustingRatio": round(crusting_ratio, 4),
                "model": "thin-shell-subgrid-first-order",
            }
        pos_norm = np.linspace(-1.0, 1.0, len(porous_x)).tolist() if len(porous_x) > 1 else [0.0]
        dens = rho_g_cm3[iz_mid, iy_mid, porous_x].tolist()
        thi_source = display_thiele if display_thiele is not None else thiele
        thi = thi_source[iz_mid, iy_mid, porous_x].tolist()
        core_dens = float(np.percentile(all_porous, 15))
        surface_dens = float(np.percentile(all_porous, 92))
        crusting_ratio = surface_dens / max(core_dens, 1.0e-6)
        return {
            "positions": [round(v, 3) for v in pos_norm],
            "densities": [round(float(d), 4) for d in dens],
            "thiele": [round(float(t), 3) for t in thi],
            "crustingRatio": round(crusting_ratio, 4),
        }

    mid_layer = len(grid.layer_centers_m) // 2
    y_mid = grid.layer_centers_m[mid_layer]
    half_t = grid.layer_thickness_m * 0.5

    # Find (iz, ix) column with most porous points near mid_layer
    layer_mask = (grid.owner_layer == mid_layer) & (grid.region == POROUS)
    if not np.any(layer_mask):
        layer_mask = grid.region == POROUS
    col_counts = np.sum(layer_mask, axis=1)
    iz_best, ix_best = np.unravel_index(np.argmax(col_counts), col_counts.shape)
    iy_indices = np.where(
        (grid.y_centers >= y_mid - half_t - 0.5 * grid.dy)
        & (grid.y_centers <= y_mid + half_t + 0.5 * grid.dy)
        & (grid.region[iz_best, :, ix_best] == POROUS)
    )[0]
    if len(iy_indices) == 0:
        iy_indices = np.where(grid.region[iz_best, :, ix_best] == POROUS)[0]

    y_norm = np.linspace(-1.0, 1.0, len(iy_indices)).tolist() if len(iy_indices) > 1 else [0.0]
    dens = rho_g_cm3[iz_best, iy_indices, ix_best].tolist()
    thi = thiele[iz_best, iy_indices, ix_best].tolist()

    core_dens = float(np.percentile(all_porous, 15))
    surface_dens = float(np.percentile(all_porous, 92))
    crusting_ratio = surface_dens / max(core_dens, 1.0e-6)

    return {
        "positions": [round(v, 3) for v in y_norm],
        "densities": [round(float(d), 4) for d in dens],
        "thiele": [round(float(t), 3) for t in thi],
        "crustingRatio": round(crusting_ratio, 4),
    }


def _evaluate_sensors(
    config: Config,
    sample_fn: Callable[[float, float, float], tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Sample virtual sensors in SI units: temp (C), conc (vol%), speed (m/s), gauge pressure (Pa)."""
    if config.sensorLayout == "none":
        return []
    radius_mm = config.diameter / 2.0
    h_mm = config.height
    load_h_mm = loading_height(config)
    positions: list[tuple[str, float, float, float]] = []
    if config.sensorLayout in ("wall", "distributed"):
        for idx_p, frac in enumerate([-0.34, 0.0, 0.34]):
            positions.append((f"壁面{idx_p + 1}", radius_mm * 0.78, frac * h_mm, 0.0))
    if config.sensorLayout in ("load", "distributed"):
        for idx_p, frac in enumerate([-0.34, 0.0, 0.34]):
            positions.append((f"装填{idx_p + 1}", 0.0, frac * load_h_mm, 0.0))
    if config.sensorLayout == "custom":
        positions.extend([
            ("自定义1", config.sensor1X, config.sensor1Y, config.sensor1Z),
            ("自定义2", config.sensor2X, config.sensor2Y, config.sensor2Z),
            ("自定义3", config.sensor3X, config.sensor3Y, config.sensor3Z),
        ])
    if config.sensorLayout == "points":
        positions = [(point.label, point.x, point.y, point.z) for point in config.sensorPoints]

    readings: list[dict[str, Any]] = []
    for pos_idx, (label, px, py, pz) in enumerate(positions):
        temp_c, conc_pct, spd_ms, press_pa = sample_fn(px, py, pz)
        items = [
            ("temperature", temp_c, "°C", 0.5),
            ("concentration", conc_pct, "vol%", 0.05),
            ("speed", spd_ms, "m/s", 0.0005),
            ("pressure", press_pa, "Pa", 0.05),
        ]
        for q_idx, (qty, truth, unit, floor) in enumerate(items):
            unc = max(abs(truth) * config.sensorAccuracy / 100.0, floor)
            noise = _deterministic_noise((pos_idx + 1) * 31 + q_idx * 7 + round(px * 0.1) + round(py * 0.1))
            measured = truth + noise * unc
            if qty != "pressure":
                measured = max(0.0, measured)
            readings.append({
                "id": f"{label}-{qty}",
                "label": label,
                "quantity": qty,
                "x": round(px, 2),
                "y": round(py, 2),
                "z": round(pz, 2),
                "truth": float(truth),
                "measured": float(measured),
                "uncertainty": float(unc),
                "unit": unit,
            })
    return readings


def _distance_to_cell_surface(mask: np.ndarray, spacing: tuple[float, ...]) -> np.ndarray:
    padded = np.pad(mask, 1)
    # Mark outside centres and the faces, edges and corners of their voxels.
    half_grid = np.zeros(tuple(2 * n - 1 for n in padded.shape), dtype=bool)
    half_grid[(slice(None, None, 2),) * mask.ndim] = ~padded
    outside = maximum_filter(half_grid, size=3)
    distances = distance_transform_edt(~outside, sampling=tuple(d / 2 for d in spacing))
    return distances[(slice(2, -2, 2),) * mask.ndim]


def run_simulation(
    config: Config,
    arrangement: Optional[list[ArrangementObject]] = None,
    progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    *,
    isothermal_grid: CylindricalGrid | None = None,
    custom_grid: CylindricalGrid | None = None,
    species_iterations: int = 3,
) -> dict[str, Any]:
    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("仿真任务已中止")

    _check_cancel()
    t_start_wall = time.perf_counter()
    objects = arrangement if arrangement is not None else generate_arrangement(config)
    mechanism = GasMechanism(config.mechanismYaml, config.gas, config.carrier) if config.mechanismYaml else None
    two_scale = config.couplingMode == "two-scale"
    if two_scale:
        slabs = [item for item in objects if item.role == "porous"]
        if not slabs or len({round(item.y, 3) for item in slabs}) != len(slabs) or any(
            item.shape not in ("cylinder", "annulus", "box") or
            not math.isclose(item.height or item.thickness or config.thickness, config.thickness, abs_tol=0.01)
            for item in slabs
        ):
            raise ValueError("两尺度求解每个层位需要一块与工艺厚度一致的平板预制体")
    use_rz = config.radiationMode != "surface" and is_axisymmetric_case(config, objects)
    if isothermal_grid is not None and custom_grid is not None:
        raise ValueError("不能同时指定 isothermal_grid 与 custom_grid")
    if isothermal_grid is not None and (
        not use_rz or config.heatingMode != "resistance" or config.schedule
        or not math.isclose(isothermal_grid.r_furnace * 2000, config.diameter)
        or not math.isclose(isothermal_grid.height * 1000, config.height)
    ):
        raise ValueError("等温对照需要尺寸匹配的轴对称网格及恒定电阻炉工况")
    if custom_grid is not None and (
        not use_rz or config.heatingMode != "resistance" or config.schedule
        or not math.isclose(custom_grid.r_furnace * 2000, config.diameter)
        or not math.isclose(custom_grid.height * 1000, config.height)
    ):
        raise ValueError("自定义轴对称网格需要尺寸匹配的恒定电阻炉工况")
    if config.solverMode == "axisymmetric" and not use_rz:
        raise ValueError("轴对称求解只适用于居中圆柱/环形碳毡；分块料架或偏心碳毡请使用三维求解")

    solver_warnings: list[str] = []
    solver_warning_codes: list[str] = []
    solver_warning_entries: list[dict[str, Any]] = []

    def _add_solver_warning(code: str, msg: str, params: Optional[dict[str, Any]] = None) -> None:
        solver_warnings.append(msg)
        solver_warning_codes.append(code)
        solver_warning_entries.append({"code": code, "params": params or {}})

    if isothermal_grid is not None:
        _add_solver_warning(
            "SOLVER_ISOTHERMAL_CONTROL",
            "等温对照：全域含入口指定温度，未求解能量方程或加热功率",
        )
    if (
        (not use_rz)
        and config.heatingMode == "resistance"
        and arrangement is not None
        and not any(item.role == "heater" for item in objects)
        and not uses_m10_3d_bare_wall_heating(config)
    ):
        _add_solver_warning(
            "SOLVER_3D_RESISTANCE_NO_HEATER",
            '三维电阻加热自定义装配未包含 role="heater" 加热体，碳毡将维持低温且几乎无反应沉积；请添加加热管/发热体构件',
        )
    solver_reductions: list[dict[str, str]] = []
    if config.solverMode == "axisymmetric" and use_rz:
        reduced_objects = [
            item for item in objects
            if item.role == "porous" or (
                item.shape in ("cylinder", "annulus") and math.hypot(item.x, item.z) <= 1.0
            )
        ]
        reduced_ids = {id(item) for item in reduced_objects}
        dropped_items = [item for item in objects if id(item) not in reduced_ids]
        if dropped_items:
            solver_reductions = [
                {"id": item.id, "kind": item.kind, "role": item.role, "shape": item.shape}
                for item in dropped_items
            ]
            dropped_id_list = [item.id for item in dropped_items[:4]]
            dropped_names = ", ".join(dropped_id_list)
            if len(dropped_items) > 4:
                dropped_names += f" 等 {len(dropped_items)} 件"
            _add_solver_warning(
                "SOLVER_AXISYMMETRIC_REDUCTION",
                f"轴对称降阶模型省略非轴对称离散工装/加热管：{dropped_names}；自动模式不会进行这种近似",
                {"ids": dropped_id_list, "totalCount": len(dropped_items)},
            )
            objects = reduced_objects

    nx_exp, ny_exp, nz_exp = 24, 36, 24
    is_dual = is_m7_dual_scale(config.microstructureModel)
    is_laminate = is_m8_laminate_crack(config.microstructureModel)
    is_m7_pah = config.gas == "methane" and is_m7_pah_kinetics(config.kineticsModel) and mechanism is None
    is_m8_propane_pah = config.gas == "propane" and is_m8_propane_pah_kinetics(config.kineticsModel) and mechanism is None
    is_m9_methane = config.gas == "methane" and is_m9_methane_kinetics(config.kineticsModel) and mechanism is None
    is_m9_propane = config.gas == "propane" and is_m9_propane_2tier_kinetics(config.kineticsModel) and mechanism is None
    has_light_pah = is_m9_methane or is_m9_propane
    has_heavy_pah = is_m7_pah or is_m8_propane_pah or has_light_pah
    has_ch4_bypass = is_m8_propane_pah or is_m9_propane
    if is_dual:
        eps0 = float(np.clip(1.0 - config.initialDensity / config.fiberDensity, 0.08, 0.99))
        dual_part = dual_scale_initial_partition(
            eps0,
            fiber_orientation=config.fiberOrientation,
            r_fiber_0_m=float(np.clip(config.fiberRadiusUm * 1.0e-6, 1.0e-6, 50.0e-6)),
        )
    else:
        eps0 = float(np.clip(1.0 - config.initialDensity / config.fiberDensity, 0.08, 0.96))
        dual_part = None
    rho0_kg = config.initialDensity * 1000.0
    rho_pyc_kg = config.pyrocarbonDensity * 1000.0
    rho_max_kg = rho0_kg + rho_pyc_kg * max(eps0 - EPS_CLOSED, 0.0)

    stages = process_steps(config)
    n_macro = len(stages) - 1

    if use_rz:
        if isothermal_grid is not None:
            grid = isothermal_grid
        elif custom_grid is not None:
            grid = custom_grid
        else:
            grid = build_axisymmetric_grid(config, objects)
        shape = (grid.ny, grid.nr)
        vol = grid.vol
        porous_mask = grid.region == POROUS
        felt_vol = np.where(porous_mask, grid.porous_frac * vol, 0.0)
    else:
        grid = build_3d_grid(config, objects)
        shape = (grid.nz, grid.ny, grid.nx)
        vol = grid.cell_vol
        porous_mask = grid.region == POROUS
        felt_vol = np.where(porous_mask, grid.porous_frac * vol, 0.0)

    if not np.any(grid.inlet_mask) or grid.inlet_area <= 0.0:
        raise ValueError("进气口完全无可通流网格单元，请增大开口、加密网格或移动遮挡构件")
    if not np.any(grid.outlet_mask) or getattr(grid, "outlet_area", 1.0) <= 0.0:
        raise ValueError("出气口没有可通流网格单元，请增大开口、加密网格或移动遮挡构件")
    surface_radiation = (
        build_surface_radiation(grid, route=config.route)
        if not use_rz and config.radiationMode == "surface" else None
    )

    total_felt_vol_m3 = float(np.sum(felt_vol))
    initial_mass_g = total_felt_vol_m3 * 1e6 * config.initialDensity
    if any(stage.flip for stage in stages) and not np.allclose(felt_vol, flip_loading_state(felt_vol), rtol=1e-5, atol=1e-12):
        raise ValueError("当前碳毡装填在翻转前后的网格体积分布不同，请使用对称装填")
    strip_depth_mm = None
    if any(stage.strip_depth_mm for stage in stages):
        if use_rz:
            # Mirror the symmetry axis so it is not mistaken for a free surface.
            mirrored = np.concatenate([porous_mask[:, ::-1], porous_mask], axis=1)
            distance = _distance_to_cell_surface(mirrored, (grid.dy, grid.dr))[:, grid.nr:]
        else:
            distance = _distance_to_cell_surface(porous_mask, (grid.dz, grid.dy, grid.dx))
        strip_depth_mm = distance * 1000

    if is_dual and dual_part is not None:
        eps_micro: Optional[np.ndarray] = np.where(porous_mask, dual_part.eps_micro0, 0.0)
        eps_macro: Optional[np.ndarray] = np.where(porous_mask, dual_part.eps_macro0, 1.0)
        eps = eps_micro + eps_macro
    else:
        eps_micro = None
        eps_macro = None
        eps = np.where(porous_mask, eps0, 1.0)
    last_eta_tow_field: Optional[np.ndarray] = np.ones(shape, dtype=np.float64) if is_dual else None
    last_micro_final: Any = None
    rho_felt_kg = np.where(porous_mask, rho0_kg, 0.0)
    T_k = np.full(shape, config.temperature + 273.15, dtype=np.float64)

    def _build_micro(
        eps_curr: np.ndarray,
        eps_mic_curr: Optional[np.ndarray],
        eps_mac_curr: Optional[np.ndarray],
        t_curr: np.ndarray,
        gas_curr: Any,
    ) -> Any:
        if is_dual and dual_part is not None and eps_mic_curr is not None and eps_mac_curr is not None:
            return felt_microstructure_dual_scale(
                eps_mic_curr,
                eps_mac_curr,
                dual_part,
                t_curr,
                gas_curr,
                config.gas,
                config.fiberRadiusUm * 1.0e-6,
                config.poreDiameterLogStd,
                fiber_orientation=config.fiberOrientation,
            )
        return felt_microstructure(
            eps_curr, eps0, t_curr, gas_curr, config.gas,
            config.fiberRadiusUm * 1.0e-6, config.poreDiameterLogStd,
            model=config.microstructureModel,
            fiber_orientation=config.fiberOrientation,
        )

    # Layer volumes for per-layer statistics
    n_layers = max(1, len(grid.layer_centers_m))
    layer_masks = [(grid.owner_layer == li) & porous_mask for li in range(n_layers)]
    layer_vols_cm3 = [float(np.sum(felt_vol[m]) * 1e6) for m in layer_masks]

    # Store macro-step field snapshots for timeline scrubbing and 3D/2D rendering
    stage_density_3d: list[str] = []
    stage_porosity_3d: list[str] = []
    stage_temp_3d: list[str] = []
    stage_c1_3d: list[str] = []
    stage_c2_3d: list[str] = []
    stage_c3_3d: list[str] = []
    stage_c4_3d: list[str] = []
    stage_c5_3d: list[str] = []
    stage_thiele_3d: list[str] = []
    stage_speed_3d: list[str] = []
    stage_deposition_3d: list[str] = []
    stage_pore_closed_3d: list[str] = []
    stage_pressure_3d: list[str] = []
    stage_em_power_3d: list[str] = []
    stage_j_3d: list[str] = []
    stage_b_3d: list[str] = []
    stage_velocity_3d: list[str] = []

    slice_frames: list[dict[str, str]] = []
    streamlines_stages: list[list[list[list[float]]]] = []
    thickness_profiles: list[dict[str, Any]] = []
    stage_times: list[float] = []
    residual_history: list[dict[str, Any]] = []
    species_convergence_steps: list[dict[str, Any]] = []
    carbon_balance: list[dict[str, Any]] = []

    # High-resolution frame timeline (61 points across 0..hours)
    sub_times: list[float] = [0.0]
    sub_means: list[float] = [config.initialDensity]
    sub_uniformities: list[float] = [100.0]
    sub_gains: list[float] = [0.0]
    sub_porosities: list[float] = [100.0 * eps0]
    sub_supplied: list[float] = [0.0]
    sub_consumed: list[float] = [0.0]
    sub_layer_stats: list[list[dict[str, float]]] = []
    sub_diagnostics: list[dict[str, float]] = []

    use_overcoat = config.overcoatModel == "external-crust"
    is_cyl_3d = False if use_rz else is_cylindrical_3d_load(config, objects)
    overcoat_iface: Optional[OvercoatInterface] = (
        (build_overcoat_interface_2d(grid) if use_rz else build_overcoat_interface_3d(grid, is_cylindrical=is_cyl_3d))
        if use_overcoat
        else None
    )
    h_face_m: Optional[np.ndarray] = (
        np.zeros((overcoat_iface.n_dirs, *shape), dtype=np.float64) if (use_overcoat and overcoat_iface is not None) else None
    )
    m_face_kg: Optional[np.ndarray] = (
        np.zeros((overcoat_iface.n_dirs, *shape), dtype=np.float64) if (use_overcoat and overcoat_iface is not None) else None
    )
    sub_oc_mean: list[float] = [0.0] if use_overcoat else []
    sub_oc_max: list[float] = [0.0] if use_overcoat else []
    sub_oc_mass: list[float] = [0.0] if use_overcoat else []

    def compute_layer_stats(
        rho_g: np.ndarray,
        temp_c: np.ndarray,
        kappa_arr: np.ndarray,
        thiele_arr: np.ndarray,
    ) -> list[dict[str, float]]:
        stats = []
        for li in range(n_layers):
            m = layer_masks[li]
            v_cm3 = layer_vols_cm3[li]
            if not np.any(m) or v_cm3 <= 0.0:
                stats.append({
                    "volume": 0.0,
                    "mass": 0.0,
                    "mean": config.initialDensity,
                    "min": config.initialDensity,
                    "max": config.initialDensity,
                    "tempMean": config.temperature,
                    "kappaRetention": 100.0,
                    "thieleMean": 0.0,
                })
                continue
            w = felt_vol[m]
            w_sum = float(np.sum(w))
            d_vals = rho_g[m]
            mean_d = float(np.sum(d_vals * w) / w_sum)
            mass_g = (mean_d - config.initialDensity) * v_cm3
            t_mean = float(np.sum(temp_c[m] * w) / w_sum)
            k0_val = float(kappa0_val)
            k_ret = float(np.sum(kappa_arr[m] * w) / w_sum) / max(k0_val, 1e-20) * 100.0
            th_mean = float(np.sum(thiele_arr[m] * w) / w_sum)
            stats.append({
                "volume": v_cm3,
                "mass": mass_g,
                "mean": mean_d,
                "min": float(np.min(d_vals)),
                "max": float(np.max(d_vals)),
                "tempMean": t_mean,
                "kappaRetention": min(100.0, max(0.0, k_ret)),
                "thieleMean": th_mean,
            })
        return stats

    def compute_scalar_summary(rho_g: np.ndarray) -> tuple[float, float, float, float]:
        if total_felt_vol_m3 <= 0.0:
            return config.initialDensity, 100.0, 0.0, 100.0 * eps0
        d_p = rho_g[porous_mask]
        w_p = felt_vol[porous_mask]
        mean_d = float(np.sum(d_p * w_p) / total_felt_vol_m3)
        var = float(np.sum(((d_p - mean_d) ** 2) * w_p) / total_felt_vol_m3)
        unif = max(0.0, 100.0 * (1.0 - math.sqrt(var) / max(mean_d, 1.0e-9)))
        gain_g = (mean_d - config.initialDensity) * total_felt_vol_m3 * 1e6
        por = 100.0 * float(np.sum(eps[porous_mask] * w_p) / total_felt_vol_m3)
        return mean_d, unif, gain_g, por

    flow_prev: Any = None
    em_res: Optional[EMResult] = None
    therm_res: Optional[ThermalResult] = None
    spec_res: Optional[SpeciesResult] = None
    kappa0_val = 1.0
    cumulative_supplied_g = 0.0
    cumulative_deposited_g = 0.0
    last_sensors: list[dict[str, Any]] = []

    def record_frame_diagnostics(rho_g, temp_c, kappa, carbon_efficiency, *, replace_last=False):
        layer_stats = compute_layer_stats(rho_g, temp_c, kappa, spec_res.thiele)
        th_p = spec_res.thiele[porous_mask]
        effectiveness = spec_res.effectiveness
        diagnostics = {
            "pressureDropPa": flow_prev.pressure_drop_pa,
            "massImbalance": flow_prev.mass_imbalance,
            "reynolds": flow_prev.reynolds_number,
            "carbonEfficiency": carbon_efficiency * 100.0,
            "meanThiele": float(np.mean(th_p)) if th_p.size else 0.0,
            "maxThiele": float(np.max(th_p)) if th_p.size else 0.0,
            "feltMeanTempC": therm_res.felt_mean_c,
            "feltDeltaTempC": therm_res.felt_delta_c,
            "thermalPowerKw": therm_res.thermal_power_w / 1000.0,
            "emPowerKw": em_res.power_w / 1000.0,
            "meanSubgridEffectiveness": float(np.mean(effectiveness[porous_mask])) if effectiveness is not None and th_p.size else 1.0,
        }
        if replace_last:
            sub_layer_stats[-1] = layer_stats
            sub_diagnostics[-1] = diagnostics
        else:
            sub_layer_stats.append(layer_stats)
            sub_diagnostics.append(diagnostics)

    def project_to_3d(field: np.ndarray, outside_val: float = 0.0) -> np.ndarray:
        if use_rz:
            return _bilinear_rz_to_3d(field, grid, nx_exp, ny_exp, nz_exp, outside_val=outside_val)
        return _resample_3d_to_export(field, grid, nx_exp, ny_exp, nz_exp)

    def extract_slice(field: np.ndarray) -> np.ndarray:
        if use_rz:
            return _mirror_rz_slice(field)
        return field[grid.nz // 2, :, :]

    def record_stage(
        stage_t: float,
        micro_curr: Any,
        em_curr: EMResult,
        flow_curr: Any,
        therm_curr: ThermalResult,
        spec_curr: SpeciesResult,
        rho_kg_curr: np.ndarray,
        eps_curr: np.ndarray,
        profile_thiele: Optional[np.ndarray] = None,
    ) -> None:
        rho_g_curr = np.where(porous_mask, rho_kg_curr / 1000.0, 0.0)
        por_pct = np.where(porous_mask, eps_curr * 100.0, 0.0)
        temp_c = therm_curr.temperature_k - 273.15
        # Species concentrations expand thermally with the variable-density flow
        # field (div(rho u) = 0 -> c ~ P / (R * T_local)). Normalize exported
        # vol% by the local ideal-gas molar density while capping by active sum
        # so total active species percentage never exceeds 100%.
        c_tot_local = p_pa / (R_GAS * np.maximum(therm_curr.temperature_k, 250.0))
        c5_field = spec_curr.c5 if spec_curr.c5 is not None else np.zeros_like(spec_curr.c4)
        c_active_sum = spec_curr.c1 + spec_curr.c2 + spec_curr.c3 + spec_curr.c4 + c5_field
        if spec_curr.c_a2 is not None:
            c_active_sum = c_active_sum + spec_curr.c_a2
        if spec_curr.c6 is not None:
            c_active_sum = c_active_sum + spec_curr.c6
        if spec_curr.c_ch4 is not None:
            c_active_sum = c_active_sum + spec_curr.c_ch4
        c_norm = np.maximum(c_tot_local, c_active_sum)
        c1_pct = spec_curr.c1 / c_norm * 100.0
        c2_pct = spec_curr.c2 / c_norm * 100.0
        c3_pct = spec_curr.c3 / c_norm * 100.0
        c4_pct = spec_curr.c4 / c_norm * 100.0
        c5_pct = c5_field / c_norm * 100.0

        # Intrinsic felt fields are undefined in gas, not zero-valued samples.
        # Normalize the interpolation stencil over porous cells only. Keep the
        # original support (including thin sheets between export planes).
        support = project_to_3d(porous_mask.astype(float))

        def felt_export(field):
            weighted = project_to_3d(np.where(porous_mask, field, 0.0))
            return _encode_f32(np.divide(weighted, support, out=np.zeros_like(weighted), where=support > 1e-8))

        stage_times.append(stage_t)
        stage_density_3d.append(felt_export(rho_g_curr))
        stage_porosity_3d.append(felt_export(por_pct))
        stage_temp_3d.append(_encode_f32(project_to_3d(temp_c, 27.0)))
        stage_c1_3d.append(_encode_f32(project_to_3d(c1_pct, 0.0)))
        stage_c2_3d.append(_encode_f32(project_to_3d(c2_pct, 0.0)))
        stage_c3_3d.append(_encode_f32(project_to_3d(c3_pct, 0.0)))
        stage_c4_3d.append(_encode_f32(project_to_3d(c4_pct, 0.0)))
        stage_c5_3d.append(_encode_f32(project_to_3d(c5_pct, 0.0)))
        stage_thiele_3d.append(felt_export(spec_curr.thiele))
        stage_speed_3d.append(_encode_f32(project_to_3d(flow_curr.speed, 0.0)))
        # Intrinsic mass rate per felt volume (spec_curr.r_c is per mixed cell volume).
        eps_close_stage = (
            (dual_part.eps_micro_closed + dual_part.eps_macro_closed)
            if (is_dual and dual_part is not None)
            else effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
        )
        deposition = np.where(porous_mask & (eps_curr > eps_close_stage + 1e-8),
                              spec_curr.r_c * M_CARBON * 3600 / np.maximum(grid.porous_frac, 1e-9), 0.0)
        stage_deposition_3d.append(felt_export(deposition))
        closed = (porous_mask & (eps_curr <= eps_close_stage + 1e-8)).astype(float)
        stage_pore_closed_3d.append(felt_export(closed))
        stage_pressure_3d.append(_encode_f32(project_to_3d(flow_curr.p, 0.0)))
        stage_em_power_3d.append(_encode_f32(project_to_3d(em_curr.q_em / 1000.0, 0.0)))  # kW/m^3
        stage_j_3d.append(_encode_f32(project_to_3d(em_curr.j_mag, 0.0)))
        stage_b_3d.append(_encode_f32(project_to_3d(em_curr.b_mag * 1000.0, 0.0)))  # mT

        # 3D velocity vector field (nx_exp * ny_exp * nz_exp * 3)
        if use_rz:
            ur_3d = _bilinear_rz_to_3d(flow_curr.ur, grid, nx_exp, ny_exp, nz_exp, 0.0)
            uy_3d = _bilinear_rz_to_3d(flow_curr.uy, grid, nx_exp, ny_exp, nz_exp, 0.0)
            r_f = grid.r_furnace
            x_c = -r_f + (np.arange(nx_exp, dtype=np.float64) + 0.5) * (2.0 * r_f / nx_exp)
            z_c = -r_f + (np.arange(nz_exp, dtype=np.float64) + 0.5) * (2.0 * r_f / nz_exp)
            pz, px = np.meshgrid(z_c, x_c, indexing="ij")
            rad = np.maximum(np.hypot(px, pz), 1.0e-9)
            ux_3d = ur_3d * (px[:, None, :] / rad[:, None, :])
            uz_3d = ur_3d * (pz[:, None, :] / rad[:, None, :])
            zero_axis = (rad <= 1e-8)[:, None, :]
            ux_3d = np.where(zero_axis, 0.0, ux_3d)
            uz_3d = np.where(zero_axis, 0.0, uz_3d)
        else:
            ux_3d = _resample_3d_to_export(flow_curr.ux, grid, nx_exp, ny_exp, nz_exp)
            uy_3d = _resample_3d_to_export(flow_curr.uy, grid, nx_exp, ny_exp, nz_exp)
            uz_3d = _resample_3d_to_export(flow_curr.uz, grid, nx_exp, ny_exp, nz_exp)
        vel_interleaved = np.stack([ux_3d, uy_3d, uz_3d], axis=-1)  # (nz, ny, nx, 3)
        stage_velocity_3d.append(_encode_f32(vel_interleaved))

        slice_entry: dict[str, str] = {
            "density": _encode_f32(extract_slice(rho_g_curr)),
            "porosity": _encode_f32(extract_slice(por_pct)),
            "temperature": _encode_f32(extract_slice(temp_c)),
            "c1": _encode_f32(extract_slice(c1_pct)),
            "c2": _encode_f32(extract_slice(c2_pct)),
            "c3": _encode_f32(extract_slice(c3_pct)),
            "c4": _encode_f32(extract_slice(c4_pct)),
            "c5": _encode_f32(extract_slice(c5_pct)),
            "thiele": _encode_f32(extract_slice(spec_curr.thiele)),
            "speed": _encode_f32(extract_slice(flow_curr.speed)),
            "pressure": _encode_f32(extract_slice(flow_curr.p)),
            "magnetic": _encode_f32(extract_slice(em_curr.b_mag * 1000.0)),
            "emPower": _encode_f32(extract_slice(em_curr.q_em / 1000.0)),
            "currentDensity": _encode_f32(extract_slice(em_curr.j_mag)),
        }
        if is_dual and micro_curr.dual_geom is not None:
            slice_entry["deltaMacroUm"] = _encode_f32(
                extract_slice(np.where(porous_mask, micro_curr.dual_geom["delta_macro_um"], 0.0))
            )
        slice_frames.append(slice_entry)

        if use_rz:
            streamlines_stages.append(_compute_streamlines_2d(config, grid, flow_curr.ur, flow_curr.uy))
            thickness_profiles.append(_thickness_profile_2d(config, grid, rho_g_curr, spec_curr.thiele))
        else:
            streamlines_stages.append(_compute_streamlines_3d(config, grid, flow_curr.ux, flow_curr.uy, flow_curr.uz))
            thickness_profiles.append(_thickness_profile_3d(config, grid, rho_g_curr, profile_thiele if profile_thiele is not None else spec_curr.thiele, thickness_profiles[-1] if thickness_profiles else None, spec_curr.thiele))

    # Main coupled loop: solve fields at macro step m, integrate densification over dt_macro_s
    allocation_thiele: Optional[np.ndarray] = None
    preforms: list[Preform] = []
    cumulative_outlet_g = 0.0
    cumulative_wall_deposited_g = 0.0
    cumulative_soot_g = 0.0
    cumulative_soot_formed_g = 0.0
    cumulative_converted_c_g = 0.0
    byproduct_formed_g = 0.0
    byproduct_outlet_g = 0.0
    cumulative_removed_g = 0.0
    cumulative_overcoat_g = 0.0
    cumulative_overcoat_removed_g = 0.0
    last_buoyancy_diag: Optional[dict[str, Any]] = None
    last_active_config: Config = config
    u_mix_r: Optional[np.ndarray] = None
    u_mix_x: Optional[np.ndarray] = None
    u_mix_y: Optional[np.ndarray] = None
    u_mix_z: Optional[np.ndarray] = None
    stage_operations = []
    effective_flow_slm = 0.0
    last_boundary_audit: Optional[dict[str, Any]] = None
    step_boundary_warnings: list[tuple[str, dict[str, Any]]] = []
    step_expansion_ratios: list[float] = []
    step_felt_c_sum_ratios: list[float] = []
    step_peak_soot_areas: list[float] = []
    step_outlet_pah_ppm: list[float] = []
    step_peak_pah_mol_m3: list[float] = []
    step_outlet_light_pah_ppm: list[float] = []
    step_peak_light_pah_mol_m3: list[float] = []
    step_h_imbalance_pct: list[float] = []
    step_outlet_ch4_mol_pct: list[float] = []
    for step_idx, stage in enumerate(stages):
        _check_cancel()
        if stage.flip or stage.strip_depth_mm:
            # Remove visibly resolved near-surface deposit, then rotate the retained material.
            removed_g = 0.0
            removed_ext_g = 0.0
            if stage.strip_depth_mm:
                req_strip_mm = float(stage.strip_depth_mm)
                if use_overcoat and overcoat_iface is not None and h_face_m is not None and m_face_kg is not None:
                    removed_ext_g, req_strip_mm = strip_overcoat_first(
                        overcoat_iface, h_face_m, m_face_kg, req_strip_mm,
                    )
                    cumulative_overcoat_removed_g += removed_ext_g
                if req_strip_mm > 1.0e-9:
                    if stage.regeometry_strip:
                        spacing_m = (grid.dy, grid.dr) if use_rz else (grid.dz, grid.dy, grid.dx)
                        cell_vol_arr = grid.vol if use_rz else np.full_like(rho_felt_kg, grid.cell_vol)
                        old_pyc_g = (
                            float(np.sum(np.where(porous_mask, (rho_felt_kg - rho0_kg) * felt_vol, 0.0)) * 1000.0)
                            if use_overcoat
                            else 0.0
                        )
                        stripped = apply_geometric_strip(
                            porous_mask, grid.porous_frac, rho_felt_kg, grid.owner_layer,
                            cell_vol_arr, spacing_m, req_strip_mm, rho0_kg, regeometry=True,
                        )
                        if stripped["strippedCellCount"] == 0:
                            if not (use_overcoat and removed_ext_g > 0.0):
                                raise ValueError("去积碳深度小于当前网格能分辨的范围，请细化网格或增大深度")
                        else:
                            newly_removed_cells = porous_mask & (~stripped["porousMask"])
                            if use_overcoat and h_face_m is not None and m_face_kg is not None and np.any(newly_removed_cells):
                                extra_ext_g = float(np.sum(m_face_kg[:, newly_removed_cells]) * 1000.0)
                                removed_ext_g += extra_ext_g
                                cumulative_overcoat_removed_g += extra_ext_g
                                h_face_m[:, newly_removed_cells] = 0.0
                                m_face_kg[:, newly_removed_cells] = 0.0
                                grid.region[newly_removed_cells] = GAS
                            porous_mask = stripped["porousMask"]
                            if is_dual and eps_micro is not None and eps_macro is not None:
                                eps_micro[~porous_mask] = 0.0
                                eps_macro[~porous_mask] = 1.0
                                eps = eps_micro + eps_macro
                            else:
                                eps[~porous_mask] = 1.0
                            grid.porous_frac[:] = stripped["porousFrac"]
                            grid.owner_layer[:] = stripped["ownerLayer"]
                            rho_felt_kg = stripped["densityKgM3"]
                            felt_vol = cell_vol_arr * grid.porous_frac
                            total_felt_vol_m3 = max(float(np.sum(felt_vol)), 1.0e-12)
                            if use_overcoat:
                                new_pyc_g = float(np.sum(np.where(porous_mask, (rho_felt_kg - rho0_kg) * felt_vol, 0.0)) * 1000.0)
                                removed_g = old_pyc_g - new_pyc_g
                                overcoat_iface = (
                                    build_overcoat_interface_2d(grid)
                                    if use_rz
                                    else build_overcoat_interface_3d(grid, is_cylindrical=is_cyl_3d)
                                )
                                flow_prev = None
                                u_mix_r = u_mix_x = u_mix_y = u_mix_z = None
                            else:
                                removed_g = float(stripped["removedCarbonG"])
                            cumulative_removed_g += removed_g
                    elif strip_depth_mm is not None:
                        strip = porous_mask & (strip_depth_mm <= req_strip_mm)
                        if np.any(strip):
                            removed_g = float(np.sum((rho_felt_kg[strip] - rho0_kg) * felt_vol[strip]) * 1000.0)
                            rho_felt_kg[strip] = rho0_kg
                            if is_dual and dual_part is not None and eps_micro is not None and eps_macro is not None:
                                eps_micro[strip] = dual_part.eps_micro0
                                eps_macro[strip] = dual_part.eps_macro0
                                eps = eps_micro + eps_macro
                            else:
                                eps[strip] = eps0
                            cumulative_removed_g += removed_g
                        elif np.any(porous_mask):
                            # Sub-cell proportional surface stripping when requested machining depth
                            # is thinner than half a voxel (e.g. 2 mm crust removal on standard 3D grid).
                            min_dist = float(np.min(strip_depth_mm[porous_mask]))
                            surface = porous_mask & (strip_depth_mm <= min_dist + 1.0e-6)
                            frac = min(1.0, req_strip_mm / max(2.0 * min_dist, 1.0e-6))
                            delta_rho = frac * (rho_felt_kg[surface] - rho0_kg)
                            removed_g = float(np.sum(delta_rho * felt_vol[surface]) * 1000.0)
                            rho_felt_kg[surface] -= delta_rho
                            if is_dual and dual_part is not None and eps_micro is not None and eps_macro is not None:
                                eps_micro[surface] += frac * (dual_part.eps_micro0 - eps_micro[surface])
                                eps_macro[surface] += frac * (dual_part.eps_macro0 - eps_macro[surface])
                                eps = eps_micro + eps_macro
                            else:
                                eps[surface] += frac * (eps0 - eps[surface])
                            cumulative_removed_g += removed_g
                            _add_solver_warning(
                                "SOLVER_SUBCELL_STRIP",
                                f"表层去积碳深度 {stage.strip_depth_mm:g} mm 小于网格分辨尺度，已按表层单元体积比例等效剥离",
                                {"depthMm": float(stage.strip_depth_mm)},
                            )
                        elif not (use_overcoat and removed_ext_g > 0.0):
                            raise ValueError("去积碳深度小于当前网格能分辨的范围，请细化网格或增大深度")
            if stage.flip:
                rho_felt_kg = flip_loading_state(rho_felt_kg).copy()
                if is_dual and eps_micro is not None and eps_macro is not None:
                    eps_micro = flip_loading_state(eps_micro).copy()
                    eps_macro = flip_loading_state(eps_macro).copy()
                    eps = eps_micro + eps_macro
                else:
                    eps = flip_loading_state(eps).copy()
                if use_overcoat and h_face_m is not None and m_face_kg is not None:
                    h_face_m, m_face_kg = flip_overcoat_state(h_face_m, m_face_kg, is_3d=not use_rz)
            allocation_thiele = None
            op_entry: dict[str, Any] = {
                "timeHours": stage.start,
                "flipped": stage.flip,
                "stripDepthMm": stage.strip_depth_mm,
                "removedG": removed_g + removed_ext_g if use_overcoat else removed_g,
                "regeometryStrip": stage.regeometry_strip,
            }
            if use_overcoat:
                op_entry["removedInternalG"] = removed_g
                op_entry["removedOvercoatG"] = removed_ext_g
            stage_operations.append(op_entry)
        if stage.discontinuity:
            mean, uniformity, gain, porosity = compute_scalar_summary(rho_felt_kg / 1000)
            sub_times.append(stage.start)
            sub_means.append(mean)
            sub_uniformities.append(uniformity)
            sub_gains.append(gain)
            sub_porosities.append(porosity)
            sub_supplied.append(cumulative_supplied_g)
            sub_consumed.append(cumulative_deposited_g)
            if use_overcoat and overcoat_iface is not None and h_face_m is not None and m_face_kg is not None:
                oc_m, oc_x, oc_g = overcoat_frame_snapshot(overcoat_iface, h_face_m, m_face_kg)
                sub_oc_mean.append(oc_m)
                sub_oc_max.append(oc_x)
                sub_oc_mass.append(oc_g)
        active = stage.config
        last_active_config = active
        p_pa = active.pressure * 1000.0
        dt_macro_s = (stage.end - stage.start) * 3600.0
        gas_props = mixture_gas_properties(T_k, p_pa, active.gas, active.carrier, active.fraction)
        micro = _build_micro(eps, eps_micro, eps_macro, T_k, gas_props)
        if step_idx == 0:
            k0_list = micro.kappa[porous_mask]
            kappa0_val = float(np.mean(k0_list)) if k0_list.size else 1.0

        # 2 outer buoyancy-thermal coupling passes on step 0 and on schedule discontinuities
        # so temperature/pressure/flow jumps re-sync flow density with the new thermal field.
        solve_reactor = not two_scale or step_idx == 0
        use_m10_buoyancy_outer = active.buoyancyMode in ("boussinesq", "variable-density")
        use_m10_thermal_kw = (
            active.thermalBoundaryMode != "legacy"
            or active.axialWallProfileMode != "off"
            or abs(active.inletGasTempC - 26.85) > 1.0e-6
            or active.buoyancyMode != "legacy"
        )
        outer_done = 0
        outer_conv = True

        if solve_reactor and use_m10_buoyancy_outer:
            # Phase M10-A stabilized joint (u, T) damped outer Picard coupling
            if step_idx == 0 or stage.discontinuity or u_mix_y is None:
                _check_cancel()
                t_in_stats = inlet_temperature_stats(active, grid, T_k)
                t_in_curr = t_in_stats["inletTempHarmonicK"] if t_in_stats["inletTempHarmonicK"] is not None else 300.0
                effective_flow_slm, _ = resolve_inlet_flow_slm(active, grid, t_in_curr)
                if use_rz:
                    em_res = solve_em_2d(active, grid, micro.sigma)
                    f0 = solve_flow_2d(
                        active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                        max_iters=8, effective_flow_slm=effective_flow_slm,
                        kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
                        buoyancy_mode="off",
                    )
                    if isothermal_grid is not None:
                        t_iso = active.temperature
                        th0 = ThermalResult(
                            temperature_k=T_k, radiation_g=np.zeros_like(T_k),
                            mean_c=t_iso, min_c=t_iso, max_c=t_iso, felt_mean_c=t_iso, felt_delta_c=0.0,
                            thermal_power_w=0.0, iterations=0,
                        )
                    else:
                        th0 = solve_thermal_2d(
                            active, grid, gas_props, micro.k_eff, f0.ur, f0.uy,
                            q_em=em_res.q_em, initial_T_k=T_k,
                            effective_flow_slm=effective_flow_slm,
                        )
                    u_mix_r, u_mix_y = f0.ur.copy(), f0.uy.copy()
                else:
                    em_res = solve_em_3d(active, grid, micro.sigma)
                    f0 = solve_flow_3d(
                        active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                        max_iters=24, effective_flow_slm=effective_flow_slm,
                        kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
                        kappa_theta=micro.kappa_theta,
                        buoyancy_mode="off",
                    )
                    th0 = solve_thermal_3d(
                        active, grid, gas_props, micro.k_eff, f0.ux, f0.uy, f0.uz,
                        q_em=em_res.q_em, initial_T_k=T_k, surface_radiation=surface_radiation,
                        effective_flow_slm=effective_flow_slm, arrangement=objects,
                    )
                    u_mix_x, u_mix_y, u_mix_z = f0.ux.copy(), f0.uy.copy(), f0.uz.copy()
                flow_prev = f0
                T_k = th0.temperature_k
                therm_res = th0
                gas_props = mixture_gas_properties(T_k, p_pa, active.gas, active.carrier, active.fraction)
                micro = _build_micro(eps, eps_micro, eps_macro, T_k, gas_props)

            omega_outer = 0.45 if use_rz else 0.35
            max_o = (16 if use_rz else 10) if (step_idx == 0 or stage.discontinuity) else (8 if use_rz else 5)
            active_gas = grid.region == GAS
            has_active_gas = bool(np.any(active_gas))
            w_vol = vol[active_gas] if (use_rz and has_active_gas) else np.ones(int(np.sum(active_gas)), dtype=np.float64)
            w_vol_sum = max(float(np.sum(w_vol)), 1.0e-30)
            outer_conv = False

            for o_it in range(max_o):
                _check_cancel()
                outer_done = o_it + 1
                t_in_stats = inlet_temperature_stats(active, grid, T_k)
                t_in_curr = t_in_stats["inletTempHarmonicK"] if t_in_stats["inletTempHarmonicK"] is not None else 300.0
                effective_flow_slm, _ = resolve_inlet_flow_slm(active, grid, t_in_curr)
                if use_rz:
                    assert u_mix_r is not None and u_mix_y is not None
                    em_res = solve_em_2d(active, grid, micro.sigma)
                    f_new = solve_flow_2d(
                        active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                        max_iters=25, effective_flow_slm=effective_flow_slm,
                        kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
                        buoyancy_mode=active.buoyancyMode,
                    )
                    u_scale = max(f_new.inlet_velocity_ms, float(np.max(f_new.speed)), 1.0e-4)
                    du_rms = (
                        math.sqrt(float(np.sum(((f_new.uy[active_gas] - u_mix_y[active_gas]) ** 2) * w_vol) / w_vol_sum)) / u_scale
                        if has_active_gas
                        else 0.0
                    )
                    u_mix_r = omega_outer * f_new.ur + (1.0 - omega_outer) * u_mix_r
                    u_mix_y = omega_outer * f_new.uy + (1.0 - omega_outer) * u_mix_y
                    if isothermal_grid is not None:
                        t_iso = active.temperature
                        th_new = ThermalResult(
                            temperature_k=T_k, radiation_g=np.zeros_like(T_k),
                            mean_c=t_iso, min_c=t_iso, max_c=t_iso, felt_mean_c=t_iso, felt_delta_c=0.0,
                            thermal_power_w=0.0, iterations=0,
                        )
                    else:
                        th_new = solve_thermal_2d(
                            active, grid, gas_props, micro.k_eff, u_mix_r, u_mix_y,
                            q_em=em_res.q_em, initial_T_k=T_k,
                            effective_flow_slm=effective_flow_slm,
                        )
                else:
                    assert u_mix_x is not None and u_mix_y is not None and u_mix_z is not None
                    em_res = solve_em_3d(active, grid, micro.sigma)
                    f_new = solve_flow_3d(
                        active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                        max_iters=50, effective_flow_slm=effective_flow_slm,
                        kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
                        kappa_theta=micro.kappa_theta,
                        buoyancy_mode=active.buoyancyMode,
                    )
                    u_scale = max(f_new.inlet_velocity_ms, float(np.max(f_new.speed)), 1.0e-4)
                    du_rms = (
                        math.sqrt(float(np.mean((f_new.uy[active_gas] - u_mix_y[active_gas]) ** 2))) / u_scale
                        if has_active_gas
                        else 0.0
                    )
                    u_mix_x = omega_outer * f_new.ux + (1.0 - omega_outer) * u_mix_x
                    u_mix_y = omega_outer * f_new.uy + (1.0 - omega_outer) * u_mix_y
                    u_mix_z = omega_outer * f_new.uz + (1.0 - omega_outer) * u_mix_z
                    th_new = solve_thermal_3d(
                        active, grid, gas_props, micro.k_eff, u_mix_x, u_mix_y, u_mix_z,
                        q_em=em_res.q_em, initial_T_k=T_k, surface_radiation=surface_radiation,
                        effective_flow_slm=effective_flow_slm, arrangement=objects,
                    )
                assert therm_res is not None
                dT_felt = abs(th_new.felt_mean_c - therm_res.felt_mean_c)
                dT_rms = (
                    math.sqrt(float(np.sum(((th_new.temperature_k[active_gas] - T_k[active_gas]) ** 2) * w_vol) / w_vol_sum))
                    if has_active_gas
                    else 0.0
                )
                if isothermal_grid is None:
                    T_k = omega_outer * th_new.temperature_k + (1.0 - omega_outer) * T_k
                flow_prev = f_new
                therm_res = replace(th_new, temperature_k=T_k) if isothermal_grid is None else th_new
                gas_props = mixture_gas_properties(T_k, p_pa, active.gas, active.carrier, active.fraction)
                micro = _build_micro(eps, eps_micro, eps_macro, T_k, gas_props)

                if dT_rms < 2.0 and dT_felt < 0.25 and du_rms < 1.5e-2:
                    outer_conv = True
                    break
                outer_conv = dT_rms < 5.0 and dT_felt < 0.5 and du_rms < 3.0e-2

            # Final synchronized flow pass matching final damped T_k
            t_in_stats = inlet_temperature_stats(active, grid, T_k)
            t_in_curr = t_in_stats["inletTempHarmonicK"] if t_in_stats["inletTempHarmonicK"] is not None else 300.0
            effective_flow_slm, _ = resolve_inlet_flow_slm(active, grid, t_in_curr)
            if use_rz:
                flow_prev = solve_flow_2d(
                    active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                    max_iters=15, effective_flow_slm=effective_flow_slm,
                    kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
                    buoyancy_mode=active.buoyancyMode,
                )
            else:
                flow_prev = solve_flow_3d(
                    active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                    max_iters=35, effective_flow_slm=effective_flow_slm,
                    kappa_radial=micro.kappa_radial, kappa_axial=micro.kappa_axial,
                    kappa_theta=micro.kappa_theta,
                    buoyancy_mode=active.buoyancyMode,
                )
        else:
            n_outer = (2 if step_idx == 0 or stage.discontinuity else 1) if solve_reactor else 0
            outer_done = n_outer
            for _ in range(n_outer):
                _check_cancel()
                t_in_stats = inlet_temperature_stats(active, grid, T_k)
                t_in_curr = t_in_stats["inletTempHarmonicK"] if t_in_stats["inletTempHarmonicK"] is not None else 300.0
                effective_flow_slm, _ = resolve_inlet_flow_slm(active, grid, t_in_curr)
                if use_rz:
                    em_res = solve_em_2d(active, grid, micro.sigma)
                    if active.buoyancyMode == "off":
                        flow_res = solve_flow_2d(
                            active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                            max_iters=10 if flow_prev is None else 6,
                            effective_flow_slm=effective_flow_slm,
                            kappa_radial=micro.kappa_radial,
                            kappa_axial=micro.kappa_axial,
                            buoyancy_mode="off",
                        )
                    else:
                        flow_res = solve_flow_2d(
                            active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                            max_iters=4 if flow_prev is None else 2,
                            effective_flow_slm=effective_flow_slm,
                            kappa_radial=micro.kappa_radial,
                            kappa_axial=micro.kappa_axial,
                        )
                    if isothermal_grid is not None:
                        # Fixed hot inlet as well as hot zone. Flow, species and
                        # surface kinetics all see the same absolute temperature.
                        t = active.temperature
                        therm_res = ThermalResult(
                            temperature_k=T_k, radiation_g=np.zeros_like(T_k),
                            mean_c=t, min_c=t, max_c=t, felt_mean_c=t, felt_delta_c=0.0,
                            thermal_power_w=0.0, iterations=0,
                        )
                    else:
                        if use_m10_thermal_kw:
                            therm_res = solve_thermal_2d(
                                active, grid, gas_props, micro.k_eff, flow_res.ur, flow_res.uy,
                                q_em=em_res.q_em, initial_T_k=T_k,
                                effective_flow_slm=effective_flow_slm,
                            )
                        else:
                            therm_res = solve_thermal_2d(
                                active, grid, gas_props, micro.k_eff, flow_res.ur, flow_res.uy,
                                q_em=em_res.q_em, initial_T_k=T_k,
                            )
                else:
                    em_res = solve_em_3d(active, grid, micro.sigma)
                    if active.buoyancyMode == "off":
                        flow_res = solve_flow_3d(
                            active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                            max_iters=24 if flow_prev is None else 16,
                            effective_flow_slm=effective_flow_slm,
                            kappa_radial=micro.kappa_radial,
                            kappa_axial=micro.kappa_axial,
                            kappa_theta=micro.kappa_theta,
                            buoyancy_mode="off",
                        )
                    else:
                        flow_res = solve_flow_3d(
                            active, grid, gas_props, micro.kappa, T_k, initial_guess=flow_prev,
                            max_iters=22 if flow_prev is None else 14,
                            effective_flow_slm=effective_flow_slm,
                            kappa_radial=micro.kappa_radial,
                            kappa_axial=micro.kappa_axial,
                            kappa_theta=micro.kappa_theta,
                        )
                    if use_m10_thermal_kw:
                        therm_res = solve_thermal_3d(
                            active, grid, gas_props, micro.k_eff, flow_res.ux, flow_res.uy, flow_res.uz,
                            q_em=em_res.q_em, initial_T_k=T_k, surface_radiation=surface_radiation,
                            effective_flow_slm=effective_flow_slm,
                            arrangement=objects,
                        )
                    else:
                        therm_res = solve_thermal_3d(
                            active, grid, gas_props, micro.k_eff, flow_res.ux, flow_res.uy, flow_res.uz,
                            q_em=em_res.q_em, initial_T_k=T_k, surface_radiation=surface_radiation,
                        )
                flow_prev = flow_res
                T_k = therm_res.temperature_k
                gas_props = mixture_gas_properties(T_k, p_pa, active.gas, active.carrier, active.fraction)
                micro = _build_micro(eps, eps_micro, eps_macro, T_k, gas_props)

        if solve_reactor and active.buoyancyMode != "legacy":
            last_buoyancy_diag = compute_buoyancy_diagnostics(
                active, grid, gas_props, T_k, flow_prev,
                buoyancy_mode=active.buoyancyMode,
                outer_iters=outer_done,
                outer_converged=outer_conv,
            )
            if last_buoyancy_diag["rayleighNumber"] > 1.0e6 and not last_buoyancy_diag["converged"]:
                _add_solver_warning(
                    "SOLVER_BUOYANCY_HIGH_RA_UNSTEADY",
                    f"高瑞利数热浮力对流 (Ra={last_buoyancy_diag['rayleighNumber']:.2e} > 1e6) 呈非定常倾向，稳态外循环未完全收敛",
                    {
                        "rayleighNumber": float(last_buoyancy_diag["rayleighNumber"]),
                        "outerIterations": int(outer_done),
                    },
                )

        last_micro_final = micro
        assert em_res is not None and therm_res is not None
        _check_cancel()

        if solve_reactor:
            if use_overcoat and overcoat_iface is not None:
                g_open_step, _ = compute_open_pore_gate(
                    micro,
                    active.microstructureModel,
                    fiber_orientation=active.fiberOrientation,
                    eps=eps,
                    eps_macro=eps_macro,
                    eps_micro=eps_micro,
                )
                w_ext_step = overcoat_exposure_weight(g_open_step)
                sv_ext_step: Optional[np.ndarray] = compute_sv_ext(overcoat_iface, grid, w_ext_step)
                choke_scales_step: Optional[dict[str, np.ndarray]] = build_gas_porous_choke_scales(
                    overcoat_iface, g_open_step, floor=1.0e-6,
                )
            else:
                sv_ext_step = None
                choke_scales_step = None

            if use_rz:
                spec_res = solve_species_2d(
                    active, grid, gas_props, micro, T_k, flow_prev.ur_face, flow_prev.uy_face, em_res.j_mag,
                    picard_iters=species_iterations, mechanism=mechanism, cancel_event=cancel_event,
                    effective_flow_slm=effective_flow_slm,
                    sv_ext=sv_ext_step,
                    choke_scales=choke_scales_step,
                )
            else:
                spec_res = solve_species_3d(
                    active, grid, gas_props, micro, T_k, flow_prev.ux_face, flow_prev.uy_face, flow_prev.uz_face, em_res.j_mag,
                    picard_iters=species_iterations, mechanism=mechanism, cancel_event=cancel_event,
                    effective_flow_slm=effective_flow_slm,
                    sv_ext=sv_ext_step,
                    choke_scales=choke_scales_step,
                )
            if active.molarExpansionFlow and mechanism is None:
                # M4-P1 damped outer flow-species Stefan Picard coupling (max 4 passes, omega=0.7, rtol=1.5e-2)
                n_dot = np.zeros_like(T_k, dtype=np.float64)
                stefan_omega = 0.7
                stefan_b_kw = {"buoyancy_mode": active.buoyancyMode} if active.buoyancyMode != "legacy" else {}
                stefan_updated_flow = False
                for p_idx in range(4):
                    _check_cancel()
                    n_dot_new = compute_net_molar_source(
                        active, grid, micro, T_k, em_res.j_mag, spec_res, sv_ext=sv_ext_step,
                    )
                    if p_idx == 0:
                        n_dot = n_dot_new
                    else:
                        denom = max(float(np.max(np.abs(n_dot_new))), 1.0e-12)
                        diff_n = float(np.max(np.abs(n_dot_new - n_dot))) / denom
                        n_dot = stefan_omega * n_dot_new + (1.0 - stefan_omega) * n_dot
                        if diff_n < 1.5e-2:
                            break
                    if use_rz:
                        flow_prev = solve_flow_2d(
                            active, grid, gas_props, micro.kappa, T_k,
                            initial_guess=flow_prev,
                            max_iters=3 if active.buoyancyMode == "legacy" else 15,
                            effective_flow_slm=effective_flow_slm,
                            kappa_radial=micro.kappa_radial,
                            kappa_axial=micro.kappa_axial,
                            molar_source_mol_m3_s=n_dot,
                            **stefan_b_kw,
                        )
                        stefan_updated_flow = True
                        spec_res = solve_species_2d(
                            active, grid, gas_props, micro, T_k, flow_prev.ur_face, flow_prev.uy_face, em_res.j_mag,
                            picard_iters=species_iterations, mechanism=mechanism, cancel_event=cancel_event,
                            effective_flow_slm=effective_flow_slm,
                            sv_ext=sv_ext_step,
                            choke_scales=choke_scales_step,
                        )
                    else:
                        flow_prev = solve_flow_3d(
                            active, grid, gas_props, micro.kappa, T_k,
                            initial_guess=flow_prev,
                            max_iters=(16 if p_idx == 0 else 10) if active.buoyancyMode == "legacy" else 30,
                            effective_flow_slm=effective_flow_slm,
                            kappa_radial=micro.kappa_radial,
                            kappa_axial=micro.kappa_axial,
                            kappa_theta=micro.kappa_theta,
                            molar_source_mol_m3_s=n_dot,
                            **stefan_b_kw,
                        )
                        stefan_updated_flow = True
                        spec_res = solve_species_3d(
                            active, grid, gas_props, micro, T_k,
                            flow_prev.ux_face, flow_prev.uy_face, flow_prev.uz_face, em_res.j_mag,
                            picard_iters=species_iterations, mechanism=mechanism, cancel_event=cancel_event,
                            effective_flow_slm=effective_flow_slm,
                            sv_ext=sv_ext_step,
                            choke_scales=choke_scales_step,
                        )
                if stefan_updated_flow and active.buoyancyMode != "legacy":
                    last_buoyancy_diag = compute_buoyancy_diagnostics(
                        active, grid, gas_props, T_k, flow_prev,
                        buoyancy_mode=active.buoyancyMode,
                        outer_iters=outer_done,
                        outer_converged=outer_conv,
                    )
            step_expansion_ratios.append(float(flow_prev.expansion_ratio))
            step_peak_soot_areas.append(float(spec_res.peak_soot_area_m_inv))
            if is_dual and spec_res.eta_tow is not None:
                last_eta_tow_field = spec_res.eta_tow
            if has_heavy_pah:
                step_outlet_pah_ppm.append(float(spec_res.outlet_pah_ppm))
                step_peak_pah_mol_m3.append(float(spec_res.peak_pah_mol_m3))
                if spec_res.h_imbalance_pct is not None:
                    step_h_imbalance_pct.append(float(spec_res.h_imbalance_pct))
            if has_light_pah:
                step_outlet_light_pah_ppm.append(float(spec_res.outlet_light_pah_ppm or 0.0))
                step_peak_light_pah_mol_m3.append(float(spec_res.peak_light_pah_mol_m3 or 0.0))
            if has_ch4_bypass:
                step_outlet_ch4_mol_pct.append(float(spec_res.outlet_ch4_mol_pct))
            c_sum_diag = compute_c_sum_over_c_ideal(active, grid, micro, T_k, spec_res)
            c_sum_val = c_sum_diag["openFeltMean"] if c_sum_diag["openFeltMean"] is not None else c_sum_diag["activeMean"]
            if c_sum_val is not None:
                step_felt_c_sum_ratios.append(c_sum_val)
            step_audit = build_boundary_audit(
                active,
                grid,
                gas_props,
                T_k,
                flow_prev,
                spec_res,
                effective_flow_slm=effective_flow_slm,
                solver_mode_used="axisymmetric" if use_rz else "3d",
                isothermal=isothermal_grid is not None,
                include_b6a_warning=False,
            )
            step_vol_diff = step_audit["fluxConservation"]["flowVsSpeciesInletVolRelDiffPct"]
            if step_vol_diff is not None and abs(step_vol_diff) > B6A_VOL_DIFF_WARN_PCT:
                msg = format_b6a_warning(step_vol_diff, step_index=step_idx)
                if not any(existing_msg == msg for existing_msg, _ in step_boundary_warnings):
                    step_boundary_warnings.append((
                        msg,
                        {
                            "code": "BOUNDARY_B6A_VOL_RELAX",
                            "params": {"stepIndex": int(step_idx), "diffPct": round(float(step_vol_diff), 3)},
                        },
                    ))
            last_boundary_audit = step_audit
            step_conv = (
                dict(spec_res.convergence)
                if spec_res.convergence is not None
                else make_no_reaction_record(active.speciesConvergenceMode)
            )
            step_conv["stepIndex"] = step_idx
            step_conv["timeHours"] = finite_or_none(stage.start)
            species_convergence_steps.append(step_conv)
            residual_history.append({
                "timeHours": stage.start,
                "energyEquationDefectW": therm_res.energy_defect_w,
                "massImbalancePct": 100 * flow_prev.mass_imbalance,
                "flow": flow_prev.residuals,
                "thermal": therm_res.residuals,
                "species": spec_res.residuals,
            })
            if two_scale:
                preforms = build_preforms(config, grid.owner_layer, felt_vol, grid.porous_frac, spec_res)
                if len(preforms) != len(slabs):
                    raise ValueError("反应器网格未分辨所有预制体，请细化网格或提高层间距")
        else:
            species_convergence_steps.append(
                make_skipped_record(
                    mode=active.speciesConvergenceMode,
                    step_index=step_idx,
                    time_hours=float(stage.start),
                )
            )

        rho_g_now = np.where(porous_mask, rho_felt_kg / 1000.0, 0.0)
        temp_c_now = T_k - 273.15
        stage_t = stage.start
        stage_species = spec_res
        if two_scale:
            profile_rate = np.zeros_like(rho_felt_kg)
            for preform, rate in zip(preforms, preform_rates(config, preforms, eps0)):
                profile_rate[preform.mask] = preform.project(rate)
            total_c_rate = float(np.sum(profile_rate * felt_vol)) / M_CARBON
            stage_species = replace(
                spec_res, r_c=profile_rate * grid.porous_frac / M_CARBON,
                total_c_rate=total_c_rate,
                carbon_efficiency=total_c_rate / max(spec_res.inlet_c_flux, 1e-20),
            )
        rate_factor = M_CARBON * 1000.0
        outlet_rate = spec_res.outlet_c_flux
        if two_scale:
            outlet_rate += spec_res.total_c_rate - stage_species.total_c_rate
        cb_entry: dict[str, Any] = {
            "timeHours": stage_t,
            "inletRateGps": spec_res.inlet_c_flux * rate_factor,
            "outletRateGps": max(0.0, outlet_rate) * rate_factor,
            "depositionRateGps": stage_species.total_c_rate * rate_factor,
            "wallRateGps": spec_res.wall_c_rate * rate_factor,
            "sootRateGps": spec_res.soot_c_flux * rate_factor,
            "inletG": cumulative_supplied_g,
            "outletG": cumulative_outlet_g,
            "byproductFormedG": byproduct_formed_g,
            "byproductOutletG": byproduct_outlet_g,
            "depositedG": cumulative_deposited_g,
            "wallDepositedG": cumulative_wall_deposited_g,
            "wallFluxMolS": float(spec_res.wall_c_rate),
            "wallDepositionPct": float(spec_res.wall_deposition_pct),
            "sootAerosolG": cumulative_soot_g,
            "sootFluxMolS": float(spec_res.soot_c_flux),
            "sootCarbonLossPct": float(spec_res.soot_carbon_loss_pct),
            "sootYieldPct": float(spec_res.soot_yield_pct),
            "peakSootAreaMInv": float(spec_res.peak_soot_area_m_inv),
            "removedG": cumulative_removed_g,
            "imbalanceG": (
                (
                    cumulative_supplied_g
                    - cumulative_outlet_g
                    - cumulative_deposited_g
                    - cumulative_overcoat_g
                    - cumulative_wall_deposited_g
                    - cumulative_soot_g
                )
                if use_overcoat
                else (
                    cumulative_supplied_g
                    - cumulative_outlet_g
                    - cumulative_deposited_g
                    - cumulative_wall_deposited_g
                    - cumulative_soot_g
                )
            ),
            "instantaneousImbalancePct": spec_res.instantaneous_carbon_imbalance_pct if solve_reactor else None,
        }
        if use_overcoat:
            cb_entry["overcoatG"] = cumulative_overcoat_g
            cb_entry["overcoatRateGps"] = spec_res.overcoat_c_rate * rate_factor
            cb_entry["overcoatDepositionPct"] = float(spec_res.overcoat_deposition_pct)
            cb_entry["overcoatRemovedG"] = cumulative_overcoat_removed_g
        if has_heavy_pah:
            cb_entry["pahFluxMolS"] = float(spec_res.pah_flux_mol_s)
            cb_entry["pahCarbonFluxMolS"] = float(spec_res.pah_c_flux)
            cb_entry["outletPahPpm"] = float(spec_res.outlet_pah_ppm)
            cb_entry["peakPahMolM3"] = float(spec_res.peak_pah_mol_m3)
        if has_light_pah:
            cb_entry["lightPahCarbonFluxMolS"] = float(spec_res.light_pah_carbon_flux or 0.0)
            cb_entry["outletLightPahPpm"] = float(spec_res.outlet_light_pah_ppm or 0.0)
            cb_entry["peakLightPahMolM3"] = float(spec_res.peak_light_pah_mol_m3 or 0.0)
        if has_ch4_bypass:
            cb_entry["ch4CarbonFluxMolS"] = float(spec_res.ch4_c_flux)
            cb_entry["outletCh4MolPct"] = float(spec_res.outlet_ch4_mol_pct)
        carbon_balance.append(cb_entry)

        record_frame_diagnostics(
            rho_g_now, temp_c_now, micro.kappa, stage_species.carbon_efficiency,
            replace_last=step_idx > 0 and not stage.discontinuity,
        )

        record_stage(stage_t, micro, em_res, flow_prev, therm_res, stage_species, rho_felt_kg, eps, allocation_thiele)
        allocation_thiele = (spec_res.thiele_allocation if spec_res.thiele_allocation is not None else spec_res.thiele).copy()

        # Evaluate virtual sensors on final macro state
        if step_idx == n_macro or config.hours == 0.0:
            c_tot_local = p_pa / (R_GAS * np.maximum(T_k, 250.0))
            c5_sensor = spec_res.c5 if spec_res.c5 is not None else np.zeros_like(spec_res.c4)
            c_active_sensor = spec_res.c1 + spec_res.c2 + spec_res.c3 + spec_res.c4 + c5_sensor
            if spec_res.c_a2 is not None:
                c_active_sensor = c_active_sensor + spec_res.c_a2
            if spec_res.c6 is not None:
                c_active_sensor = c_active_sensor + spec_res.c6
            if spec_res.c_ch4 is not None:
                c_active_sensor = c_active_sensor + spec_res.c_ch4
            c_norm_sensor = np.maximum(c_tot_local, c_active_sensor)
            conc_pct_field = spec_res.c1 / c_norm_sensor * 100.0
            if use_rz:
                def sample_rz(px_mm: float, py_mm: float, pz_mm: float) -> tuple[float, float, float, float]:
                    r_m = math.hypot(px_mm, pz_mm) / 1000.0
                    y_m = py_mm / 1000.0
                    ir = int(np.clip(round(r_m / grid.dr - 0.5), 0, grid.nr - 1))
                    iy = int(np.clip(round((y_m + grid.height / 2.0) / grid.dy - 0.5), 0, grid.ny - 1))
                    return (
                        float(temp_c_now[iy, ir]),
                        float(conc_pct_field[iy, ir]),
                        float(flow_prev.speed[iy, ir]),
                        float(flow_prev.p[iy, ir]),
                    )
                last_sensors = _evaluate_sensors(config, sample_rz)
            else:
                def sample_3d(px_mm: float, py_mm: float, pz_mm: float) -> tuple[float, float, float, float]:
                    ix = int(np.clip(round((px_mm / 1000.0 + grid.r_furnace) / grid.dx - 0.5), 0, grid.nx - 1))
                    iy = int(np.clip(round((py_mm / 1000.0 + grid.height / 2.0) / grid.dy - 0.5), 0, grid.ny - 1))
                    iz = int(np.clip(round((pz_mm / 1000.0 + grid.r_furnace) / grid.dz - 0.5), 0, grid.nz - 1))
                    return (
                        float(temp_c_now[iz, iy, ix]),
                        float(conc_pct_field[iz, iy, ix]),
                        float(flow_prev.speed[iz, iy, ix]),
                        float(flow_prev.p[iz, iy, ix]),
                    )
                last_sensors = _evaluate_sensors(config, sample_3d)

        if progress_cb is not None:
            mean_d, unif, gain_g, por = compute_scalar_summary(rho_g_now)
            progress_cb({
                "step": step_idx,
                "totalSteps": n_macro,
                "timeHours": round(stage_t, 2),
                "meanDensity": round(mean_d, 4),
                "uniformity": round(unif, 2),
                "crustingRatio": thickness_profiles[-1]["crustingRatio"],
                "pressureDropPa": round(flow_prev.pressure_drop_pa, 2),
                "feltMeanTempC": round(therm_res.felt_mean_c, 1),
            })

        if step_idx >= n_macro or config.hours <= 0.0:
            break
        if stage.ramp_endpoint:
            continue

        # Sub-step integration of densification over dt_macro_s with adaptive S_v(eps) feedback
        n_sub = 12
        dt_sub = dt_macro_s / n_sub
        s_v_base = np.maximum(micro.s_v, 1.0)
        r_c_base = spec_res.r_c.copy()
        pulse_scale = 1.0
        if stage.mode == "pulse" and stage.pulse_cycles > 0:
            pf = pulse_cvi_effective_factors(
                mode=stage.mode,
                pulse_cycles=stage.pulse_cycles,
                high_pressure_kpa=stage.config.pressure,
                low_pressure_kpa=stage.pulse_low_pressure_kpa,
                hold_seconds=stage.pulse_hold_seconds,
                thiele_field=spec_res.thiele,
            )
            # Convective pore flushing boosts deep-pore utilization while scaling by hold duty
            pulse_scale = pf["dutyFactor"] / max(pf["thieleMultiplier"], 0.35)
            r_c_base = r_c_base * pulse_scale
        inlet_c_rate_g_s = spec_res.inlet_c_flux * M_CARBON * 1000.0
        # Composition is frozen during the macro step. Only NEW material has
        # this texture; previously deposited layers retain their solid volume.
        deposit_density = rho_pyc_kg
        if config.textureDensityCoupling:
            if config.textureDensityModel == "zhang2002-h2-ch4":
                c_ideal_local = p_pa / (R_GAS * np.maximum(T_k, 250.0))
                deposit_density = 1000.0 * texture_coupled_pyrocarbon_density_zhang2002(
                    spec_res.c1, spec_res.c4, c_ideal_local, T_k, config.pyrocarbonDensity,
                )
            else:
                c2_tot = spec_res.c2 + (spec_res.c5 if spec_res.c5 is not None else 0.0)
                c_pah_tex = spec_res.c3
                if spec_res.c_a2 is not None:
                    c_pah_tex = c_pah_tex + spec_res.c_a2
                if spec_res.c6 is not None:
                    c_pah_tex = c_pah_tex + spec_res.c6
                deposit_density = 1000.0 * texture_coupled_pyrocarbon_density(
                    c2_tot, c_pah_tex, spec_res.c4, config.pyrocarbonDensity,
                )

        eps_close_cap = effective_closure_porosity(config.microstructureModel, config.fiberOrientation)
        substep_mode = config.substepConservationMode
        if is_dual and dual_part is not None and micro.dual_geom is not None:
            r_c_micro_base = (
                spec_res.r_c_micro.copy() * pulse_scale
                if spec_res.r_c_micro is not None
                else np.zeros_like(r_c_base)
            )
            r_c_macro_base = (
                spec_res.r_c_macro.copy() * pulse_scale
                if spec_res.r_c_macro is not None
                else r_c_base.copy()
            )
            sv_mic_base = np.maximum(micro.dual_geom["sv_micro_open"], 1.0e-12)
            sv_mac_base = np.maximum(micro.dual_geom["sv_macro_open"], 1.0e-12)
            has_mic_base = micro.dual_geom["sv_micro_open"] > 1.0e-12
            has_mac_base = micro.dual_geom["sv_macro_open"] > 1.0e-12
            r_fiber_0_sub = float(np.clip(config.fiberRadiusUm * 1.0e-6, 1.0e-6, 50.0e-6))
        else:
            r_c_micro_base = r_c_macro_base = sv_mic_base = sv_mac_base = has_mic_base = has_mac_base = None
            r_fiber_0_sub = 4.5e-6

        if use_overcoat and overcoat_iface is not None and overcoat_iface.host_flat.size > 0 and spec_res.r_wall_flux_m2 is not None:
            dep_rho_arr_oc = np.broadcast_to(deposit_density, shape)
            j_face_mol_m2_s: Optional[np.ndarray] = spec_res.r_wall_flux_m2.ravel()[overcoat_iface.host_flat]
            if pulse_scale != 1.0:
                j_face_mol_m2_s = j_face_mol_m2_s * pulse_scale
            rho_face_pyc: Optional[np.ndarray] = dep_rho_arr_oc.ravel()[overcoat_iface.host_flat]
            p_coords_oc = np.unravel_index(overcoat_iface.porous_flat, shape)
            f_key_oc: Optional[tuple[Any, ...]] = (overcoat_iface.face_dir, *p_coords_oc)
        else:
            j_face_mol_m2_s = rho_face_pyc = f_key_oc = None

        for sub in range(n_sub):
            cumulative_supplied_g += inlet_c_rate_g_s * dt_sub
            step_outlet_g = spec_res.outlet_c_flux * rate_factor * dt_sub
            step_wall_g = spec_res.wall_c_rate * rate_factor * dt_sub
            step_soot_g = spec_res.soot_c_flux * rate_factor * dt_sub
            step_soot_formed_g = spec_res.soot_c_rate * rate_factor * dt_sub
            sub_t = stage.end if sub + 1 == n_sub else stage_t + ((sub + 1) / n_sub) * (stage.end - stage.start)
            base_dep_g = spec_res.total_c_rate * rate_factor * dt_sub
            step_ext_g = 0.0

            if use_overcoat:
                base_ext_g = spec_res.overcoat_c_rate * rate_factor * dt_sub
                budget_g = max(
                    0.0,
                    cumulative_supplied_g
                    - cumulative_deposited_g
                    - cumulative_overcoat_g
                    - cumulative_wall_deposited_g
                    - cumulative_soot_g
                    - step_wall_g
                    - step_soot_g,
                )
            elif (
                step_wall_g > 0.0
                or step_soot_g > 0.0
                or cumulative_wall_deposited_g > 0.0
                or cumulative_soot_g > 0.0
            ):
                base_ext_g = 0.0
                budget_g = max(
                    0.0,
                    cumulative_supplied_g
                    - cumulative_deposited_g
                    - cumulative_wall_deposited_g
                    - cumulative_soot_g
                    - step_wall_g
                    - step_soot_g,
                )
            else:
                base_ext_g = 0.0
                budget_g = max(0.0, cumulative_supplied_g - cumulative_deposited_g)

            if use_overcoat and overcoat_iface is not None and h_face_m is not None and m_face_kg is not None and not two_scale:
                # 1) Internal felt potential increment
                if (
                    is_dual
                    and dual_part is not None
                    and eps_micro is not None
                    and eps_macro is not None
                    and r_c_micro_base is not None
                    and r_c_macro_base is not None
                    and sv_mic_base is not None
                    and sv_mac_base is not None
                    and has_mic_base is not None
                    and has_mac_base is not None
                ):
                    g_sub = dual_scale_geometry(eps_micro, eps_macro, dual_part, r_fiber_0_sub)
                    r_mic_sub = np.where(porous_mask & has_mic_base, r_c_micro_base * (g_sub["sv_micro_open"] / sv_mic_base), 0.0)
                    r_mac_sub = np.where(porous_mask & has_mac_base, r_c_macro_base * (g_sub["sv_macro_open"] / sv_mac_base), 0.0)
                    if substep_mode == "pfr-damped":
                        cell_vol_arr = grid.vol if use_rz else grid.cell_vol
                        base_rc_g = float(np.sum(r_c_base * cell_vol_arr) * rate_factor * dt_sub)
                        raw_pot_mass_g = float(np.sum((r_mic_sub + r_mac_sub) * cell_vol_arr) * rate_factor * dt_sub)
                        gamma = raw_pot_mass_g / max(base_rc_g, 1.0e-18)
                        eta0 = float(np.clip(spec_res.carbon_efficiency, 0.0, 0.9999))
                        if gamma > 1.0e-9 and eta0 > 1.0e-9:
                            pfr_mult = (1.0 - (1.0 - eta0) ** gamma) / (gamma * eta0)
                            r_mic_sub = r_mic_sub * pfr_mult
                            r_mac_sub = r_mac_sub * pfr_mult
                    fill_frac = np.maximum(grid.porous_frac, 1.0e-9)
                    d_rho_mic = np.minimum(
                        np.where(porous_mask, r_mic_sub * M_CARBON * dt_sub / fill_frac, 0.0),
                        np.maximum(0.0, eps_micro - dual_part.eps_micro_closed) * deposit_density,
                    )
                    d_rho_mac = np.minimum(
                        np.where(porous_mask, r_mac_sub * M_CARBON * dt_sub / fill_frac, 0.0),
                        np.maximum(0.0, eps_macro - dual_part.eps_macro_closed) * deposit_density,
                    )
                    d_rho = d_rho_mic + d_rho_mac
                else:
                    _, s_v_curve = felt_surface_area(
                        eps, eps0, config.fiberRadiusUm * 1.0e-6,
                        model=config.microstructureModel,
                        fiber_orientation=config.fiberOrientation,
                    )
                    s_v_sub = np.where(porous_mask, s_v_curve, 0.0)
                    r_c_sub = r_c_base * (s_v_sub / s_v_base)
                    if substep_mode == "pfr-damped":
                        cell_vol_arr = grid.vol if use_rz else grid.cell_vol
                        base_rc_g = float(np.sum(r_c_base * cell_vol_arr) * rate_factor * dt_sub)
                        raw_pot_mass_g = float(np.sum(r_c_sub * cell_vol_arr) * rate_factor * dt_sub)
                        gamma = raw_pot_mass_g / max(base_rc_g, 1.0e-18)
                        eta0 = float(np.clip(spec_res.carbon_efficiency, 0.0, 0.9999))
                        if gamma > 1.0e-9 and eta0 > 1.0e-9:
                            r_c_sub = r_c_sub * ((1.0 - (1.0 - eta0) ** gamma) / (gamma * eta0))
                    fill_frac = np.maximum(grid.porous_frac, 1.0e-9)
                    d_rho_pot = np.where(porous_mask, r_c_sub * M_CARBON * dt_sub / fill_frac, 0.0)
                    cap = np.maximum(0.0, eps - eps_close_cap) * deposit_density
                    d_rho = np.minimum(d_rho_pot, cap)
                    d_rho_mic = d_rho_mac = None

                step_mass_g = float(np.sum(d_rho * felt_vol) * 1000.0)

                # 2) External overcoat potential increment with sub-step w_ext(eps_sub) feedback
                if j_face_mol_m2_s is not None and rho_face_pyc is not None and f_key_oc is not None:
                    g_open_sub, _ = compute_open_pore_gate(
                        micro,
                        active.microstructureModel,
                        fiber_orientation=active.fiberOrientation,
                        eps=eps,
                        eps_macro=eps_macro,
                        eps_micro=eps_micro,
                    )
                    w_face_sub = overcoat_exposure_weight(g_open_sub).ravel()[overcoat_iface.porous_flat]
                    dm_face_kg = overcoat_iface.area_m2 * w_face_sub * j_face_mol_m2_s * M_CARBON * dt_sub
                    dh_face_sub = dm_face_kg / np.maximum(overcoat_iface.area_m2 * rho_face_pyc, 1.0e-30)
                    step_ext_g = float(np.sum(dm_face_kg) * 1000.0)
                else:
                    dm_face_kg = dh_face_sub = None
                    step_ext_g = 0.0

                # 3) Joint reconciliation across internal felt + external overcoat
                step_preform_g = step_mass_g + step_ext_g
                scale_all = 1.0
                if substep_mode != "legacy-frozen":
                    sub_avail_g = max(0.0, step_outlet_g + base_dep_g + base_ext_g)
                    if step_preform_g > sub_avail_g and step_preform_g > 0.0:
                        scale_all *= sub_avail_g / step_preform_g
                        step_preform_g = sub_avail_g
                    if step_preform_g > budget_g and step_preform_g > 0.0:
                        scale_all *= budget_g / step_preform_g
                        step_preform_g = budget_g
                    step_mass_g *= scale_all
                    step_ext_g *= scale_all
                    step_outlet_g = max(0.0, step_outlet_g + (base_dep_g + base_ext_g) - (step_mass_g + step_ext_g))
                else:
                    if step_preform_g > budget_g and step_preform_g > 0.0:
                        scale_all *= budget_g / step_preform_g
                    step_mass_g *= scale_all
                    step_ext_g *= scale_all

                if scale_all != 1.0:
                    d_rho = d_rho * scale_all
                    if d_rho_mic is not None and d_rho_mac is not None:
                        d_rho_mic = d_rho_mic * scale_all
                        d_rho_mac = d_rho_mac * scale_all
                    if dm_face_kg is not None and dh_face_sub is not None:
                        dm_face_kg = dm_face_kg * scale_all
                        dh_face_sub = dh_face_sub * scale_all

                rho_felt_kg += d_rho
                if is_dual and dual_part is not None and eps_micro is not None and eps_macro is not None and d_rho_mic is not None and d_rho_mac is not None:
                    eps_micro = np.where(
                        porous_mask, np.maximum(dual_part.eps_micro_closed, eps_micro - d_rho_mic / deposit_density), 0.0,
                    )
                    eps_macro = np.where(
                        porous_mask, np.maximum(dual_part.eps_macro_closed, eps_macro - d_rho_mac / deposit_density), 1.0,
                    )
                    eps = eps_micro + eps_macro
                elif eps_close_cap == EPS_CLOSED:
                    eps = np.maximum(EPS_CLOSED, eps - d_rho / deposit_density)
                else:
                    eps = np.maximum(np.minimum(eps_close_cap, eps), eps - d_rho / deposit_density)

                if dm_face_kg is not None and dh_face_sub is not None and f_key_oc is not None:
                    np.add.at(m_face_kg, f_key_oc, dm_face_kg)
                    np.add.at(h_face_m, f_key_oc, dh_face_sub)
                cumulative_overcoat_g += step_ext_g
            elif (
                is_dual
                and dual_part is not None
                and eps_micro is not None
                and eps_macro is not None
                and r_c_micro_base is not None
                and r_c_macro_base is not None
                and sv_mic_base is not None
                and sv_mac_base is not None
                and has_mic_base is not None
                and has_mac_base is not None
            ):
                g_sub = dual_scale_geometry(eps_micro, eps_macro, dual_part, r_fiber_0_sub)
                r_mic_sub = np.where(porous_mask & has_mic_base, r_c_micro_base * (g_sub["sv_micro_open"] / sv_mic_base), 0.0)
                r_mac_sub = np.where(porous_mask & has_mac_base, r_c_macro_base * (g_sub["sv_macro_open"] / sv_mac_base), 0.0)
                if substep_mode == "pfr-damped":
                    cell_vol_arr = grid.vol if use_rz else grid.cell_vol
                    base_rc_g = float(np.sum(r_c_base * cell_vol_arr) * rate_factor * dt_sub)
                    raw_pot_mass_g = float(np.sum((r_mic_sub + r_mac_sub) * cell_vol_arr) * rate_factor * dt_sub)
                    gamma = raw_pot_mass_g / max(base_rc_g, 1.0e-18)
                    eta0 = float(np.clip(spec_res.carbon_efficiency, 0.0, 0.9999))
                    if gamma > 1.0e-9 and eta0 > 1.0e-9:
                        pfr_mult = (1.0 - (1.0 - eta0) ** gamma) / (gamma * eta0)
                        r_mic_sub = r_mic_sub * pfr_mult
                        r_mac_sub = r_mac_sub * pfr_mult

                fill_frac = np.maximum(grid.porous_frac, 1.0e-9)
                d_rho_mic_pot = np.where(porous_mask, r_mic_sub * M_CARBON * dt_sub / fill_frac, 0.0)
                d_rho_mac_pot = np.where(porous_mask, r_mac_sub * M_CARBON * dt_sub / fill_frac, 0.0)
                cap_mic = np.maximum(0.0, eps_micro - dual_part.eps_micro_closed) * deposit_density
                cap_mac = np.maximum(0.0, eps_macro - dual_part.eps_macro_closed) * deposit_density
                d_rho_mic = np.minimum(d_rho_mic_pot, cap_mic)
                d_rho_mac = np.minimum(d_rho_mac_pot, cap_mac)
                d_rho = d_rho_mic + d_rho_mac

                step_mass_g = float(np.sum(d_rho * felt_vol) * 1000.0)
                scale_dual = 1.0
                if substep_mode != "legacy-frozen":
                    sub_avail_g = max(0.0, step_outlet_g + base_dep_g)
                    if step_mass_g > sub_avail_g and step_mass_g > 0.0:
                        scale_dual *= sub_avail_g / step_mass_g
                        step_mass_g = sub_avail_g
                    if step_mass_g > budget_g and step_mass_g > 0.0:
                        scale_dual *= budget_g / step_mass_g
                        step_mass_g = budget_g
                    step_outlet_g = max(0.0, step_outlet_g + base_dep_g - step_mass_g)
                else:
                    if step_mass_g > budget_g and step_mass_g > 0.0:
                        scale_dual *= budget_g / step_mass_g
                        step_mass_g = budget_g

                if scale_dual != 1.0:
                    d_rho_mic *= scale_dual
                    d_rho_mac *= scale_dual
                    d_rho = d_rho_mic + d_rho_mac

                rho_felt_kg += d_rho
                eps_micro = np.where(
                    porous_mask, np.maximum(dual_part.eps_micro_closed, eps_micro - d_rho_mic / deposit_density), 0.0,
                )
                eps_macro = np.where(
                    porous_mask, np.maximum(dual_part.eps_macro_closed, eps_macro - d_rho_mac / deposit_density), 1.0,
                )
                eps = eps_micro + eps_macro
            else:
                # Re-evaluate the same literature-derived surface-area curve used by the
                # species solve as porosity drops during the macro step.
                _, s_v_curve = felt_surface_area(
                    eps, eps0, config.fiberRadiusUm * 1.0e-6,
                    model=config.microstructureModel,
                    fiber_orientation=config.fiberOrientation,
                )
                s_v_sub = np.where(porous_mask, s_v_curve, 0.0)
                r_c_sub = r_c_base * (s_v_sub / s_v_base)

                if not two_scale and substep_mode == "pfr-damped":
                    cell_vol_arr = grid.vol if use_rz else grid.cell_vol
                    base_rc_g = float(np.sum(r_c_base * cell_vol_arr) * rate_factor * dt_sub)
                    raw_pot_mass_g = float(np.sum(r_c_sub * cell_vol_arr) * rate_factor * dt_sub)
                    gamma = raw_pot_mass_g / max(base_rc_g, 1.0e-18)
                    eta0 = float(np.clip(spec_res.carbon_efficiency, 0.0, 0.9999))
                    if gamma > 1.0e-9 and eta0 > 1.0e-9:
                        r_c_sub = r_c_sub * ((1.0 - (1.0 - eta0) ** gamma) / (gamma * eta0))

                # r_c is already a rate per total mixed-grid-cell volume because the
                # species solver multiplies by porous_frac. rho_felt_kg is instead the
                # intrinsic bulk density of the felt portion, so converting the rate to
                # a felt-density increment requires dividing by that same cell fill
                # fraction; multiplying by felt_vol below then preserves total mass.
                fill_frac = np.maximum(grid.porous_frac, 1.0e-9)
                d_rho_pot = np.where(porous_mask, r_c_sub * M_CARBON * dt_sub / fill_frac, 0.0)
                cap = np.maximum(0.0, eps - eps_close_cap) * deposit_density
                d_rho = np.minimum(d_rho_pot, cap)

                if two_scale:
                    rates = preform_rates(config, preforms, eps0)
                    increments = [np.minimum(rate * dt_sub, rho_max_kg - preform.density)
                                  for preform, rate in zip(preforms, rates)]
                    step_mass_g = 1000 * sum(float(np.mean(delta)) * preform.volume
                                             for preform, delta in zip(preforms, increments))
                    budget_g = max(
                        0.0,
                        (inlet_c_rate_g_s - (spec_res.outlet_c_flux + spec_res.wall_c_rate + spec_res.soot_c_flux) * rate_factor)
                        * dt_sub,
                    )
                    scale = min(1.0, budget_g / step_mass_g) if step_mass_g > 0 else 1.0
                    for preform, delta in zip(preforms, increments):
                        preform.density += scale * delta
                        rho_felt_kg[preform.mask] = preform.project(preform.density)
                    step_mass_g *= scale
                    eps = np.where(porous_mask, np.maximum(EPS_CLOSED, eps0 - (rho_felt_kg - rho0_kg) / rho_pyc_kg), 1.0)
                    # Preserve the frozen reactor's carbon residual while
                    # accounting for the refined preform uptake at the outlet.
                    step_outlet_g = max(0.0, step_outlet_g + spec_res.total_c_rate * rate_factor * dt_sub - step_mass_g)
                else:
                    step_mass_g = float(np.sum(d_rho * felt_vol) * 1000.0)
                    if substep_mode != "legacy-frozen":
                        sub_avail_g = max(0.0, step_outlet_g + base_dep_g)
                        if step_mass_g > sub_avail_g and step_mass_g > 0.0:
                            d_rho *= sub_avail_g / step_mass_g
                            step_mass_g = sub_avail_g
                        if step_mass_g > budget_g and step_mass_g > 0.0:
                            d_rho *= budget_g / step_mass_g
                            step_mass_g = budget_g
                        # Reconcile ONLY the sub-step solid-uptake delta (base_dep_g - step_mass_g)
                        # into gas-phase outlet while leaving wall & soot channels untouched,
                        # preserving the exact instantaneous 4-channel species PDE residual.
                        step_outlet_g = max(0.0, step_outlet_g + base_dep_g - step_mass_g)
                    else:
                        if step_mass_g > budget_g and step_mass_g > 0.0:
                            d_rho *= budget_g / step_mass_g
                            step_mass_g = budget_g
                    rho_felt_kg += d_rho
                    if eps_close_cap == EPS_CLOSED:
                        eps = np.maximum(EPS_CLOSED, eps - d_rho / deposit_density)
                    else:
                        eps = np.maximum(np.minimum(eps_close_cap, eps), eps - d_rho / deposit_density)
            cumulative_outlet_g += step_outlet_g
            cumulative_wall_deposited_g += step_wall_g
            cumulative_soot_g += step_soot_g
            cumulative_soot_formed_g += step_soot_formed_g
            cumulative_converted_c_g += spec_res.converted_c_flux * rate_factor * dt_sub
            byproduct_formed_g += spec_res.byproduct_c_rate * rate_factor * dt_sub
            byproduct_outlet_g += spec_res.byproduct_c_flux * rate_factor * dt_sub
            cumulative_deposited_g += step_mass_g

            # Record smooth trajectory point
            rho_g_sub = np.where(porous_mask, rho_felt_kg / 1000.0, 0.0)
            mean_d, unif, gain_g, por = compute_scalar_summary(rho_g_sub)
            sub_times.append(sub_t)
            sub_means.append(mean_d)
            sub_uniformities.append(unif)
            sub_gains.append(gain_g)
            sub_porosities.append(por)
            sub_supplied.append(cumulative_supplied_g)
            sub_consumed.append(cumulative_deposited_g)
            if use_overcoat and overcoat_iface is not None and h_face_m is not None and m_face_kg is not None:
                oc_m, oc_x, oc_g = overcoat_frame_snapshot(overcoat_iface, h_face_m, m_face_kg)
                sub_oc_mean.append(oc_m)
                sub_oc_max.append(oc_x)
                sub_oc_mass.append(oc_g)

            micro_sub = _build_micro(eps, eps_micro, eps_macro, T_k, gas_props)
            last_micro_final = micro_sub
            record_frame_diagnostics(rho_g_sub, temp_c_now, micro_sub.kappa, stage_species.carbon_efficiency)
            if stage.target_mean_density is not None and mean_d >= stage.target_mean_density:
                stage_operations.append({"timeHours": round(sub_t, 3), "flipped": False, "stripDepthMm": 0.0, "removedG": 0.0, "targetStop": True})
                break

        if stage.target_mean_density is not None and sub_means and sub_means[-1] >= stage.target_mean_density:
            break

        if stages[step_idx + 1].discontinuity:
            # Bracket a process jump with left and right limits at the same hour.
            # The previous process conditions stay in effect up to the operation.
            record_stage(stage.end, micro_sub, em_res, flow_prev, therm_res, stage_species,
                         rho_felt_kg, eps, allocation_thiele)

    # Sample exactly 61 frames along timeline [0..config.hours]
    n_frames = 61
    frames: list[dict[str, Any]] = []
    sub_t_arr = np.asarray(sub_times, dtype=np.float64)
    time_epsilon = np.finfo(np.float64).eps * max(1.0, config.hours) * 8
    for f_idx in range(n_frames):
        target_t = (f_idx / 60.0) * config.hours if config.hours > 0.0 else 0.0
        nearest = int(np.argmin(np.abs(sub_t_arr - target_t)))
        # Linear interpolation on scalar arrays
        if config.hours > 0.0 and len(sub_times) > 1:
            idx_hi = int(np.searchsorted(sub_t_arr, target_t + time_epsilon, side="right"))
            idx_lo = max(0, idx_hi - 1)
            idx_hi = min(len(sub_times) - 1, idx_hi)
            span = max(sub_times[idx_hi] - sub_times[idx_lo], 1.0e-12)
            alpha = max(0.0, min(1.0, (target_t - sub_times[idx_lo]) / span)) if idx_hi != idx_lo else 0.0
            mean_v = sub_means[idx_lo] * (1 - alpha) + sub_means[idx_hi] * alpha
            unif_v = sub_uniformities[idx_lo] * (1 - alpha) + sub_uniformities[idx_hi] * alpha
            gain_v = sub_gains[idx_lo] * (1 - alpha) + sub_gains[idx_hi] * alpha
            por_v = sub_porosities[idx_lo] * (1 - alpha) + sub_porosities[idx_hi] * alpha
            sup_v = sub_supplied[idx_lo] * (1 - alpha) + sub_supplied[idx_hi] * alpha
            consumed_v = sub_consumed[idx_lo] * (1 - alpha) + sub_consumed[idx_hi] * alpha
            if use_overcoat:
                oc_mean_v = sub_oc_mean[idx_lo] * (1 - alpha) + sub_oc_mean[idx_hi] * alpha
                oc_max_v = sub_oc_max[idx_lo] * (1 - alpha) + sub_oc_max[idx_hi] * alpha
                oc_mass_v = sub_oc_mass[idx_lo] * (1 - alpha) + sub_oc_mass[idx_hi] * alpha
            nearest = idx_hi if alpha > 0.5 else idx_lo
        else:
            mean_v = sub_means[0]
            unif_v = sub_uniformities[0]
            gain_v = sub_gains[0]
            por_v = sub_porosities[0]
            sup_v = sub_supplied[0]
            consumed_v = sub_consumed[0]
            if use_overcoat:
                oc_mean_v = sub_oc_mean[0]
                oc_max_v = sub_oc_max[0]
                oc_mass_v = sub_oc_mass[0]

        frame_diagnostics = sub_diagnostics[nearest]
        if two_scale and frames and config.hours > 0:
            previous = frames[-1]
            supplied = sup_v - previous["suppliedCarbon"]
            deposited = consumed_v - previous["consumedCarbon"]
            frame_diagnostics = {
                **frame_diagnostics, "carbonEfficiency": 100.0 * deposited / supplied if supplied > 0 else 0.0,
            }
        frame_entry: dict[str, Any] = {
            "time": target_t,
            "densities": [],
            "concentrations": [],
            "speeds": [],
            "mean": float(mean_v),
            "uniformity": float(unif_v),
            "gain": float(gain_v),
            "porosity": float(por_v),
            "consumedCarbon": float(consumed_v),
            "suppliedCarbon": float(sup_v),
            "layerStats": sub_layer_stats[nearest],
            "diagnostics": frame_diagnostics,
        }
        if use_overcoat:
            frame_entry["overcoatMeanUm"] = float(oc_mean_v)
            frame_entry["overcoatMaxUm"] = float(oc_max_v)
            frame_entry["overcoatMassG"] = float(oc_mass_v)
        frames.append(frame_entry)

    if not (np.all(np.isfinite(rho_felt_kg)) and np.all(np.isfinite(T_k))):
        raise RuntimeError("数值求解出现非有限值，请检查边界与网格设置")

    # Compute final diagnostics summary
    final_rho_g = np.where(porous_mask, rho_felt_kg / 1000.0, 0.0)
    final_mean, final_unif, final_gain, final_por = compute_scalar_summary(final_rho_g)
    if use_overcoat:
        carbon_defect = (
            cumulative_supplied_g
            - cumulative_outlet_g
            - cumulative_deposited_g
            - cumulative_overcoat_g
            - cumulative_wall_deposited_g
            - cumulative_soot_g
        )
    else:
        carbon_defect = (
            cumulative_supplied_g
            - cumulative_outlet_g
            - cumulative_deposited_g
            - cumulative_wall_deposited_g
            - cumulative_soot_g
        )
    overcoat_summary: Optional[dict[str, Any]] = None
    if use_overcoat and overcoat_iface is not None and h_face_m is not None and m_face_kg is not None:
        g_open_final, _ = compute_open_pore_gate(
            last_micro_final if last_micro_final is not None else micro,
            config.microstructureModel,
            fiber_orientation=config.fiberOrientation,
            eps=eps,
            eps_macro=eps_macro,
            eps_micro=eps_micro,
        )
        overcoat_summary = summarize_overcoat_state(
            overcoat_iface,
            h_face_m,
            m_face_kg,
            g_open_final,
            cumulative_overcoat_g,
            cumulative_overcoat_removed_g,
            cumulative_supplied_g,
            float(spec_res.overcoat_c_rate),
            inlet_c_flux=float(spec_res.inlet_c_flux),
            model=config.overcoatModel,
        )
    soot_carbon_loss_pct_summary = (
        100.0 * cumulative_soot_g / cumulative_supplied_g
        if cumulative_supplied_g > 0.0
        else float(spec_res.soot_carbon_loss_pct)
    )
    soot_yield_pct_summary = (
        (100.0 * cumulative_soot_g / cumulative_converted_c_g if cumulative_converted_c_g > 1.0e-12 else 0.0)
        if cumulative_supplied_g > 0.0
        else float(spec_res.soot_yield_pct)
    )
    wall_deposition_pct_summary = (
        100.0 * cumulative_wall_deposited_g / cumulative_supplied_g
        if cumulative_supplied_g > 0.0
        else float(spec_res.wall_deposition_pct)
    )
    peak_soot_area_summary = (
        max(step_peak_soot_areas) if step_peak_soot_areas else float(spec_res.peak_soot_area_m_inv)
    )
    outlet_pah_ppm_summary = (
        step_outlet_pah_ppm[-1] if step_outlet_pah_ppm else float(spec_res.outlet_pah_ppm)
    )
    peak_pah_summary = (
        max(step_peak_pah_mol_m3) if step_peak_pah_mol_m3 else float(spec_res.peak_pah_mol_m3)
    )
    outlet_light_pah_ppm_summary = (
        step_outlet_light_pah_ppm[-1]
        if step_outlet_light_pah_ppm
        else float(spec_res.outlet_light_pah_ppm or 0.0)
    )
    peak_light_pah_summary = (
        max(step_peak_light_pah_mol_m3)
        if step_peak_light_pah_mol_m3
        else float(spec_res.peak_light_pah_mol_m3 or 0.0)
    )
    outlet_ch4_mol_pct_summary = (
        step_outlet_ch4_mol_pct[-1] if step_outlet_ch4_mol_pct else float(spec_res.outlet_ch4_mol_pct)
    )
    max_h_imbalance_pct_summary = finite_or_none(max(step_h_imbalance_pct)) if step_h_imbalance_pct else None
    species_summary = summarize_species_convergence(species_convergence_steps, config)
    inst_carbon_imbalances = [
        val
        for step in species_convergence_steps
        if (val := finite_or_none(step.get("instantaneousCarbonImbalancePct"))) is not None
    ]
    max_inst_carbon_imbalance_pct = max(inst_carbon_imbalances) if inst_carbon_imbalances else None
    audit = {
        "maxFlowImbalancePct": max(step["massImbalancePct"] for step in residual_history),
        "carbonLimitPct": CARBON_LIMIT_PCT,
        "carbonImbalanceG": carbon_defect,
        "byproductFormedG": byproduct_formed_g,
        "byproductOutletG": byproduct_outlet_g,
        "wallDepositedG": cumulative_wall_deposited_g,
        "wallFluxMolS": float(spec_res.wall_c_rate),
        "wallDepositionPct": float(wall_deposition_pct_summary),
        "sootAerosolG": cumulative_soot_g,
        "sootFormedG": cumulative_soot_formed_g,
        "sootFluxMolS": float(spec_res.soot_c_flux),
        "sootCarbonLossPct": float(soot_carbon_loss_pct_summary),
        "sootYieldPct": float(soot_yield_pct_summary),
        "peakSootAreaMInv": float(peak_soot_area_summary),
        "carbonImbalancePct": 100 * abs(carbon_defect) / cumulative_supplied_g if cumulative_supplied_g else None,
        "solidInventoryDefectG": (
            (final_gain + cumulative_removed_g - cumulative_deposited_g) + float(overcoat_summary["inventoryDefectG"])
            if overcoat_summary is not None
            else (final_gain + cumulative_removed_g - cumulative_deposited_g)
        ),
        "maxAbsEnergyEquationDefectW": None if isothermal_grid is not None else max(
            abs(step["energyEquationDefectW"]) for step in residual_history
        ),
        "maxFinalResiduals": {
            group: max((value for step in residual_history if step[group]
                        for value in step[group][-1].values()), default=None)
            for group in ("flow", "thermal", "species")
        },
        "maxInstantaneousCarbonImbalancePct": finite_or_none(max_inst_carbon_imbalance_pct),
        "molarExpansionRatio": finite_or_none(max(step_expansion_ratios)) if step_expansion_ratios else 1.0,
        "feltCSumOverCIdeal": (
            finite_or_none(sum(step_felt_c_sum_ratios) / len(step_felt_c_sum_ratios))
            if step_felt_c_sum_ratios
            else None
        ),
        "speciesConvergence": species_summary,
    }
    if has_heavy_pah:
        audit["pahFluxMolS"] = float(spec_res.pah_flux_mol_s)
        audit["pahCarbonFluxMolS"] = float(spec_res.pah_c_flux)
        audit["outletPahPpm"] = round(float(outlet_pah_ppm_summary), 4)
        audit["peakPahMolM3"] = float(peak_pah_summary)
        audit["maxHydrogenImbalancePct"] = max_h_imbalance_pct_summary
    if has_light_pah:
        audit["lightPahCarbonFluxMolS"] = float(spec_res.light_pah_carbon_flux or 0.0)
        audit["outletLightPahPpm"] = round(float(outlet_light_pah_ppm_summary), 4)
        audit["peakLightPahMolM3"] = float(peak_light_pah_summary)
    if has_ch4_bypass:
        audit["ch4CarbonFluxMolS"] = float(spec_res.ch4_c_flux)
        audit["outletCh4MolPct"] = round(float(outlet_ch4_mol_pct_summary), 4)
    if overcoat_summary is not None:
        audit["overcoatDepositionPct"] = overcoat_summary["overcoatDepositionPct"]
        audit["overcoatMassG"] = overcoat_summary["overcoatMassG"]
        audit["overcoatRemovedG"] = overcoat_summary["overcoatRemovedG"]
        audit["meanOvercoatThicknessUm"] = overcoat_summary["meanThicknessUm"]
        audit["maxOvercoatThicknessUm"] = overcoat_summary["maxThicknessUm"]
        audit["bottomOvercoatThicknessUm"] = overcoat_summary["bottomThicknessUm"]
        audit["topOvercoatThicknessUm"] = overcoat_summary["topThicknessUm"]
        audit["sideOvercoatThicknessUm"] = overcoat_summary["sideThicknessUm"]
        audit["sealedExternalAreaFractionPct"] = overcoat_summary["sealedExternalAreaFractionPct"]
        audit["overcoatInventoryDefectG"] = overcoat_summary["inventoryDefectG"]
    final_diag = sub_diagnostics[-1]
    assert em_res is not None and therm_res is not None

    slice_ny, slice_nr_or_nx = extract_slice(final_rho_g).shape
    elapsed_ms = (time.perf_counter() - t_start_wall) * 1000.0

    dx_exp_mm = config.diameter / nx_exp
    dy_exp_mm = config.height / ny_exp
    dz_exp_mm = config.diameter / nz_exp
    grid_shape = [int(grid.ny), int(grid.nr)] if use_rz else [int(grid.nz), int(grid.ny), int(grid.nx)]

    # P2 soot nucleation risk & optional thermo-mechanical residual stress analysis
    soot_risk_kwargs: dict[str, Any] = {}
    if is_m6_methane_kinetics(config.kineticsModel) or has_heavy_pah:
        soot_risk_kwargs = {
            "soot_carbon_loss_pct": float(soot_carbon_loss_pct_summary),
            "soot_yield_pct": float(soot_yield_pct_summary),
            "soot_flux_mol_s": float(spec_res.soot_c_flux),
            "peak_soot_area_m_inv": float(peak_soot_area_summary),
        }
        if has_heavy_pah:
            c_pah_extra = (
                (spec_res.c6 + spec_res.c_a2)
                if (spec_res.c6 is not None and spec_res.c_a2 is not None)
                else spec_res.c6
            )
            soot_risk_kwargs["c_heavy_pah"] = c_pah_extra
            soot_risk_kwargs["outlet_pah_ppm"] = float(outlet_pah_ppm_summary)
            soot_risk_kwargs["peak_pah_mol_m3"] = float(peak_pah_summary)
            if has_light_pah:
                soot_risk_kwargs["outlet_light_pah_ppm"] = float(outlet_light_pah_ppm_summary)
                soot_risk_kwargs["peak_light_pah_mol_m3"] = float(peak_light_pah_summary)
    soot_risk = compute_soot_risk(
        therm_res.temperature_k,
        config.pressure * 1000.0,
        spec_res.c3,
        flow_prev.speed,
        config.height / 1000.0,
        config.diameter / 1000.0,
        grid.region != OUTSIDE,
        **soot_risk_kwargs,
    )
    mechanics_report = (
        analyze_thermo_mechanics(config, final_rho_g, therm_res.temperature_k - 273.15, grid.owner_layer)
        if config.computeMechanics
        else None
    )

    # P1 lossless native-resolution field artifact registration
    artifact_id: Optional[str] = None
    try:
        native_density_3d = (
            _bilinear_rz_to_3d(final_rho_g, grid, nx_exp=max(24, grid.nr * 2), ny_exp=max(36, grid.ny), nz_exp=max(24, grid.nr * 2))
            if use_rz
            else final_rho_g
        )
        native_temp_3d = (
            _bilinear_rz_to_3d(therm_res.temperature_k - 273.15, grid, nx_exp=max(24, grid.nr * 2), ny_exp=max(36, grid.ny), nz_exp=max(24, grid.nr * 2))
            if use_rz
            else (therm_res.temperature_k - 273.15)
        )
        native_speed_3d = (
            _bilinear_rz_to_3d(flow_prev.speed, grid, nx_exp=max(24, grid.nr * 2), ny_exp=max(36, grid.ny), nz_exp=max(24, grid.nr * 2))
            if use_rz
            else flow_prev.speed
        )
        artifact_id = get_artifact_store().save_artifact(
            diameter_mm=config.diameter,
            height_mm=config.height,
            stage_times=[stage_times[-1]] if stage_times else [config.hours],
            fields_by_name={
                "density": [native_density_3d],
                "temperature": [native_temp_3d],
                "speed": [native_speed_3d],
            },
        )
    except Exception:
        artifact_id = None

    if last_boundary_audit is not None and step_boundary_warnings:
        existing_w = list(last_boundary_audit.get("warnings") or [])
        existing_codes = list(last_boundary_audit.get("warningCodes") or [])
        existing_entries = list(last_boundary_audit.get("warningEntries") or [])
        for msg, entry in step_boundary_warnings:
            if msg not in existing_w:
                existing_w.append(msg)
                existing_codes.append(str(entry["code"]))
                existing_entries.append(entry)
        last_boundary_audit["warnings"] = existing_w
        last_boundary_audit["warningCodes"] = existing_codes
        last_boundary_audit["warningEntries"] = existing_entries

    physics_provenance: dict[str, Any] = {}
    if is_m6_propane_kinetics(config.kineticsModel):
        physics_provenance["kinetics"] = M6_PROPANE_KINETICS_PROVENANCE
        physics_provenance["wallReactionMode"] = config.wallReactionMode
    elif is_m6_methane_kinetics(config.kineticsModel):
        physics_provenance["kinetics"] = M6_METHANE_KINETICS_PROVENANCE
        physics_provenance["wallReactionMode"] = config.wallReactionMode
    elif is_m7_pah:
        physics_provenance["kinetics"] = M7_PAH_KINETICS_PROVENANCE
        physics_provenance["wallReactionMode"] = config.wallReactionMode
    elif is_m8_propane_pah:
        physics_provenance["kinetics"] = M8_PROPANE_PAH_KINETICS_PROVENANCE
        physics_provenance["wallReactionMode"] = config.wallReactionMode
    elif is_m9_methane:
        physics_provenance["kinetics"] = M9_METHANE_CRECK_PROVENANCE
        physics_provenance["wallReactionMode"] = config.wallReactionMode
    elif is_m9_propane:
        physics_provenance["kinetics"] = M9_PROPANE_2TIER_PROVENANCE
        physics_provenance["wallReactionMode"] = config.wallReactionMode
    elif config.wallReactionMode != "off":
        physics_provenance["wallReactionMode"] = config.wallReactionMode
        physics_provenance["wallClosure"] = M6_METHANE_KINETICS_PROVENANCE["surfaceCeilings"]
    if is_dual:
        physics_provenance["microstructure"] = M7_DUAL_SCALE_PROVENANCE
    elif is_laminate:
        physics_provenance["microstructure"] = M8_LAMINATE_PROVENANCE
    if use_overcoat:
        physics_provenance["overcoatModel"] = config.overcoatModel

    diagnostics_payload: dict[str, Any] = {
        "pressureDropPa": round(flow_prev.pressure_drop_pa, 3),
        "massImbalancePct": round(flow_prev.mass_imbalance * 100.0, 3),
        "reynolds": round(flow_prev.reynolds_number, 2),
        "carbonEfficiencyPct": round(final_diag["carbonEfficiency"], 2),
        "meanThiele": round(final_diag["meanThiele"], 3),
        "maxThiele": round(final_diag["maxThiele"], 3),
        "crustingRatio": thickness_profiles[-1]["crustingRatio"],
        "feltMeanTempC": round(final_diag["feltMeanTempC"], 1),
        "feltDeltaTempC": round(final_diag["feltDeltaTempC"], 1),
        "thermalPowerKw": round(final_diag["thermalPowerKw"], 3),
        "emPowerKw": round(em_res.power_w / 1000.0, 3),
        "ecviVoltageV": round(em_res.voltage_v, 3),
        "ecviResistanceOhm": round(em_res.resistance_ohm, 4),
        "emApplicable": em_res.applicable,
        "finalMeanDensity": round(final_mean, 4),
        "finalUniformity": round(final_unif, 2),
        "finalGainG": round(final_gain, 2),
        "finalPorosityPct": round(final_por, 2),
        "sootCarbonLossPct": round(float(soot_carbon_loss_pct_summary), 4),
        "sootYieldPct": round(float(soot_yield_pct_summary), 4),
        "sootFluxMolS": float(spec_res.soot_c_flux),
        "sootAerosolG": round(float(cumulative_soot_g), 4),
        "wallDepositionPct": round(float(wall_deposition_pct_summary), 4),
        "wallFluxMolS": float(spec_res.wall_c_rate),
        "wallDepositedG": round(float(cumulative_wall_deposited_g), 4),
        "peakSootAreaMInv": round(float(peak_soot_area_summary), 4),
        "gridShape": grid_shape,
        "meshStats": {
            "cells": math.prod(grid_shape),
            "inletAreaMm2": grid.inlet_area * 1e6,
            "domainCells": int(np.count_nonzero(grid.region != OUTSIDE)),
            "porousCells": int(np.count_nonzero(porous_mask)),
            "spacingMm": [grid.dr * 1000, grid.dy * 1000] if use_rz else [grid.dx * 1000, grid.dy * 1000, grid.dz * 1000],
        },
        "stageOperations": stage_operations,
        "preformProfiles": [preform.profile() for preform in preforms],
        "converged": bool(flow_prev.mass_imbalance < 0.05) and (species_summary["speciesConverged"] is not False),
        "flowIterations": int(flow_prev.iterations),
        "thermalIterations": int(therm_res.iterations),
        "speciesIterations": int(species_summary["maxIterations"]),
        "speciesConvergence": species_convergence_steps,
        "residualHistory": residual_history,
        "carbonBalance": carbon_balance,
        "numericalAudit": audit,
        "boundaryAudit": last_boundary_audit,
        "cacheHit": False,
    }
    if has_heavy_pah:
        diagnostics_payload["outletPahPpm"] = round(float(outlet_pah_ppm_summary), 4)
        diagnostics_payload["peakPahMolM3"] = float(peak_pah_summary)
        diagnostics_payload["pahFluxMolS"] = float(spec_res.pah_flux_mol_s)
        diagnostics_payload["pahCarbonFluxMolS"] = float(spec_res.pah_c_flux)
    if has_light_pah:
        diagnostics_payload["outletLightPahPpm"] = round(float(outlet_light_pah_ppm_summary), 4)
        diagnostics_payload["peakLightPahMolM3"] = float(peak_light_pah_summary)
        diagnostics_payload["lightPahCarbonFluxMolS"] = float(spec_res.light_pah_carbon_flux or 0.0)
        diagnostics_payload["kineticsProvenance"] = physics_provenance["kinetics"]
    if has_ch4_bypass:
        diagnostics_payload["outletCh4MolPct"] = round(float(outlet_ch4_mol_pct_summary), 4)
        diagnostics_payload["ch4CarbonFluxMolS"] = float(spec_res.ch4_c_flux)
    if is_m8_propane_pah or has_light_pah:
        diagnostics_payload["maxHydrogenImbalancePct"] = max_h_imbalance_pct_summary
    if is_dual and dual_part is not None and eps_micro is not None and eps_macro is not None:
        diagnostics_payload["dualScale"] = dual_scale_diagnostics_summary(
            eps_micro,
            eps_macro,
            dual_part,
            float(np.clip(config.fiberRadiusUm * 1.0e-6, 1.0e-6, 50.0e-6)),
            last_eta_tow_field,
            porous_mask,
            felt_vol,
        )
    if config.buoyancyMode != "legacy" and last_buoyancy_diag is not None:
        diagnostics_payload["buoyancy"] = last_buoyancy_diag
    if last_active_config.axialWallProfileMode != "off" or abs(last_active_config.inletGasTempC - 26.85) > 1.0e-6:
        t_wall_prof_k = build_axial_wall_temperature_k(last_active_config, grid.y_centers, grid.height)
        diagnostics_payload["axialWallProfile"] = {
            "mode": last_active_config.axialWallProfileMode,
            "inletGasTempC": round(float(last_active_config.inletGasTempC), 3),
            "wallTempMinC": round(float(np.min(t_wall_prof_k) - 273.15), 2),
            "wallTempMaxC": round(float(np.max(t_wall_prof_k) - 273.15), 2),
            "inletPreheatLengthMm": round(float(last_active_config.inletPreheatLengthMm), 2),
            "outletCooldownLengthMm": round(float(last_active_config.outletCooldownLengthMm), 2),
        }
    if overcoat_summary is not None:
        diagnostics_payload["overcoat"] = overcoat_summary
        diagnostics_payload["overcoatDepositionPct"] = overcoat_summary["overcoatDepositionPct"]
        diagnostics_payload["overcoatMassG"] = overcoat_summary["overcoatMassG"]
        diagnostics_payload["meanOvercoatThicknessUm"] = overcoat_summary["meanThicknessUm"]
        diagnostics_payload["maxOvercoatThicknessUm"] = overcoat_summary["maxThicknessUm"]
    if physics_provenance:
        diagnostics_payload["provenance"] = physics_provenance

    return {
        "engine": "python-fvm-coupled",
        "artifactId": artifact_id,
        "sootRisk": soot_risk,
        "mechanics": mechanics_report,
        "solverModeUsed": "axisymmetric" if use_rz else "3d",
        "solverWarnings": solver_warnings,
        "solverWarningCodes": solver_warning_codes,
        "solverWarningEntries": solver_warning_entries,
        "solverReductions": solver_reductions,
        "elapsedMs": round(elapsed_ms, 1),
        "config": config.model_dump(),
        "cells": [],
        "frames": frames,
        "volume": total_felt_vol_m3 * 1e6,
        "initialMass": initial_mass_g,
        "flow": {
            "nx": nx_exp,
            "ny": ny_exp,
            "nz": nz_exp,
            "velocityB64": stage_velocity_3d[-1],
            "velocity": [],
            "iterations": flow_prev.iterations,
            "massImbalance": flow_prev.mass_imbalance,
            "pressureDropPa": flow_prev.pressure_drop_pa,
            "reynolds": flow_prev.reynolds_number,
        },
        "voxel": {
            "nx": nx_exp,
            "ny": ny_exp,
            "nz": nz_exp,
            "dx": dx_exp_mm,
            "dy": dy_exp_mm,
            "dz": dz_exp_mm,
            "stageTimes": stage_times,
            "densityStagesB64": stage_density_3d,
            "porosityStagesB64": stage_porosity_3d,
            "temperatureStagesB64": stage_temp_3d,
            "c1StagesB64": stage_c1_3d,
            "c2StagesB64": stage_c2_3d,
            "c3StagesB64": stage_c3_3d,
            "c4StagesB64": stage_c4_3d,
            "c5StagesB64": stage_c5_3d,
            "thieleStagesB64": stage_thiele_3d,
            "speedStagesB64": stage_speed_3d,
            "depositionStagesB64": stage_deposition_3d,
            "poreClosedStagesB64": stage_pore_closed_3d,
            "pressureStagesB64": stage_pressure_3d,
            "emPowerStagesB64": stage_em_power_3d,
            "jMagStagesB64": stage_j_3d,
            "bMagStagesB64": stage_b_3d,
            "velocityStagesB64": stage_velocity_3d,
            "maxMagnetic": float(np.max(em_res.b_mag) * 1000.0) if em_res.b_mag.size else 0.0,
            "maxEmPower": float(np.max(em_res.q_em) / 1000.0) if em_res.q_em.size else 0.0,
        },
        "slice2d": {
            "nx": slice_nr_or_nx,
            "ny": slice_ny,
            "widthMm": config.diameter,
            "heightMm": config.height,
            "stageTimes": stage_times,
            "stages": slice_frames,
        },
        "streamlinesStages": streamlines_stages,
        "thicknessProfiles": thickness_profiles,
        "sensors": last_sensors,
        "validation": simulation_validation_metadata(
            config,
            final_por,
            arrangement=arrangement,
            solver_mode_used="axisymmetric" if use_rz else "3d",
        ),
        "diagnostics": diagnostics_payload,
    }
