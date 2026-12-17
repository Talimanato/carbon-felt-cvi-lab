"""Phase M10-B First-Principles Post-Closure External Overcoat Crust Module (2D-RZ & 3D).

Derives exact cut-cell-accurate, mesh-independent gas-to-porous external interface faces,
W1 canonical post-closure exposure weights w_ext(eps_p) = 1 - g_open(eps_p),
gas-porous interface seal-choke diffusion multipliers, overcoat-first machining strip,
and 2D/3D flip state transformations with zero empirical fitting parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

import numpy as np

from .geometry import (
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
from .materials import (
    M4_P2_CLOSURE_BAND,
    FeltMicrostructure,
    effective_closure_porosity,
    smoothstep_closure_gate,
)
from .process import flip_loading_state
from .solver_species import _gas_void_fraction

# Face direction codes
DIR_BOT = 0   # -y face of porous preform
DIR_TOP = 1   # +y face of porous preform
DIR_ROUT = 2  # +r (2D) or +x (3D)
DIR_RIN = 3   # -r (2D) or -x (3D)
DIR_ZHI = 4   # +z (3D)
DIR_ZLO = 5   # -z (3D)


@dataclass
class OvercoatInterface:
    """Directed external gas-to-porous interface face list for 2D-RZ or 3D grids."""

    is_3d: bool
    shape: tuple[int, ...]
    n_dirs: int
    host_flat: np.ndarray      # flat index of gas/fluid host cell receiving species sink
    porous_flat: np.ndarray    # flat index of adjacent porous cell whose eps governs w_ext
    face_dir: np.ndarray       # int8 in 0..n_dirs-1
    owner_layer: np.ndarray    # int32 layer index of porous cell
    area_m2: np.ndarray        # exact cut-cell exposed geometric area A_f * void_ext * proj [m^2]
    is_interlayer: np.ndarray  # bool: True if coarse-grid sub-cell inter-layer face (host == porous)
    gas_porous_face_masks: dict[str, tuple[np.ndarray, np.ndarray]]
    total_area_m2: float
    bottom_area_m2: float
    top_area_m2: float
    side_area_m2: float


def compute_open_pore_gate(
    micro: FeltMicrostructure,
    microstructure_model: str,
    fiber_orientation: str = "isotropic",
    eps: Optional[np.ndarray] = None,
    eps_macro: Optional[np.ndarray] = None,
    eps_micro: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (g_open, eps_surface) in [0, 1] using each microstructure's canonical closure threshold.

    - g_open == 1.0 when pores are fully open (eps >= eps_close + 0.04)
    - g_open == 0.0 when surface pore mouths are completely sealed (eps <= eps_close)
    """
    if (
        microstructure_model == "m7-dual-scale-tow"
        and micro.dual_part is not None
    ):
        part = micro.dual_part
        e_mac = eps_macro if eps_macro is not None else micro.eps_macro
        e_mic = eps_micro if eps_micro is not None else micro.eps_micro
        assert e_mac is not None
        g_open = smoothstep_closure_gate(e_mac, part.eps_macro_closed, M4_P2_CLOSURE_BAND)
        eps_surf = np.clip((e_mic if e_mic is not None else 0.0) + e_mac, 0.0, 1.0)
        return g_open, eps_surf

    eps_arr = eps if eps is not None else micro.eps
    eps_close = effective_closure_porosity(microstructure_model, fiber_orientation)
    g_open = smoothstep_closure_gate(eps_arr, eps_close, M4_P2_CLOSURE_BAND)
    return g_open, np.clip(eps_arr, 0.0, 1.0)


def overcoat_exposure_weight(g_open: np.ndarray) -> np.ndarray:
    """Canonical W1 post-closure stereological partition-of-unity weight: w_ext = 1 - g_open."""
    return np.clip(1.0 - g_open, 0.0, 1.0)


def is_cylindrical_3d_load(config: Any, arrangement: Optional[list[Any]] = None) -> bool:
    """Return True when the porous load has curved cylindrical/annular lateral walls in 3D."""
    if getattr(config, "feltMesh", None):
        return True
    if arrangement is not None:
        porous_items = [it for it in arrangement if getattr(it, "role", None) == "porous"]
        if porous_items:
            return all(getattr(it, "shape", "") in ("cylinder", "annulus") for it in porous_items)
    layout = getattr(config, "layout", "channel")
    return layout in ("channel", "stack", "single", "annular", "tube")


def build_overcoat_interface_2d(grid: CylindricalGrid) -> OvercoatInterface:
    """Build exact cut-cell 2D-RZ external gas-to-porous interface face list."""
    ny, nr = grid.ny, grid.nr
    shape = (ny, nr)
    opaque = (
        (grid.region == SOLID_GRAPHITE) | (grid.region == HEATER) | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP) | (grid.region == ELECTRODE_BOT) | (grid.region == OUTSIDE)
    )
    p = grid.region == POROUS
    ext_fluid = (~opaque) & (~p)
    void_f = _gas_void_fraction(grid.region, grid.porous_frac, np.ones(shape, dtype=np.float64), grid.solid_frac)
    free_gas = np.maximum(1.0 - grid.porous_frac - grid.solid_frac, 0.0)

    # Exact rank-1 cut-cell factorization per owner_layer: porous_frac = fy * fr
    fy_cell = np.zeros(shape, dtype=np.float64)
    fr_cell = np.zeros(shape, dtype=np.float64)
    for li in np.unique(grid.owner_layer[p]):
        m = p & (grid.owner_layer == li)
        lmax = max(float(np.max(np.where(m, grid.porous_frac, 0.0))), 1.0e-12)
        fy_row = np.max(np.where(m, grid.porous_frac, 0.0), axis=1, keepdims=True)
        fr_col = np.max(np.where(m, grid.porous_frac, 0.0), axis=0, keepdims=True) / lmax
        fy_cell = np.where(m, np.clip(fy_row, 0.0, 1.0), fy_cell)
        fr_cell = np.where(m, np.clip(fr_col, 0.0, 1.0), fr_cell)

    r_lo = grid.r_faces[:-1][None, :]
    r_hi = grid.r_faces[1:][None, :]
    r_eff_out = np.sqrt(np.maximum(r_lo ** 2 + fr_cell * (r_hi ** 2 - r_lo ** 2), 0.0))
    r_eff_in = np.sqrt(np.maximum(r_hi ** 2 - fr_cell * (r_hi ** 2 - r_lo ** 2), 0.0))
    y_area = grid.area_y[1:-1, :]

    idx = np.arange(ny * nr, dtype=np.int32).reshape(shape)
    hosts: list[np.ndarray] = []
    porous_ids: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    layers_l: list[np.ndarray] = []
    areas: list[np.ndarray] = []
    inter_l: list[np.ndarray] = []

    def add_faces(mask, host_idx, por_idx, dir_id, area_arr, is_il):
        if not np.any(mask):
            return
        hosts.append(host_idx[mask])
        porous_ids.append(por_idx[mask])
        dirs.append(np.full(int(np.sum(mask)), dir_id, dtype=np.int8))
        layers_l.append(grid.owner_layer.ravel()[por_idx[mask]])
        areas.append(area_arr[mask])
        inter_l.append(np.full(int(np.sum(mask)), is_il, dtype=bool))

    # 1. Pure fluid-porous faces
    m_bot = ext_fluid[:-1, :] & p[1:, :]
    add_faces(m_bot, idx[:-1, :], idx[1:, :], DIR_BOT, y_area * fr_cell[1:, :] * void_f[:-1, :], False)

    m_top = ext_fluid[1:, :] & p[:-1, :]
    add_faces(m_top, idx[1:, :], idx[:-1, :], DIR_TOP, y_area * fr_cell[:-1, :] * void_f[1:, :], False)

    m_rout = ext_fluid[:, 1:] & p[:, :-1]
    add_faces(
        m_rout, idx[:, 1:], idx[:, :-1], DIR_ROUT,
        (2.0 * math.pi * r_eff_out[:, :-1] * grid.dy * fy_cell[:, :-1]) * void_f[:, 1:], False,
    )

    m_rin = ext_fluid[:, :-1] & p[:, 1:]
    add_faces(
        m_rin, idx[:, :-1], idx[:, 1:], DIR_RIN,
        (2.0 * math.pi * r_eff_in[:, 1:] * grid.dy * fy_cell[:, 1:]) * void_f[:, :-1], False,
    )

    # 2. Coarse-grid sub-cell inter-layer faces across y
    diff_layer_y = p[:-1, :] & p[1:, :] & (grid.owner_layer[:-1, :] != grid.owner_layer[1:, :])
    il_top = diff_layer_y & (free_gas[:-1, :] > 0.01)
    add_faces(il_top, idx[:-1, :], idx[:-1, :], DIR_TOP, y_area * fr_cell[:-1, :], True)
    il_bot = diff_layer_y & (free_gas[1:, :] > 0.01)
    add_faces(il_bot, idx[1:, :], idx[1:, :], DIR_BOT, y_area * fr_cell[1:, :], True)

    if hosts:
        host_flat = np.concatenate(hosts)
        porous_flat = np.concatenate(porous_ids)
        face_dir = np.concatenate(dirs)
        owner_layer = np.concatenate(layers_l)
        area_m2 = np.concatenate(areas)
        is_interlayer = np.concatenate(inter_l)
    else:
        host_flat = np.zeros(0, dtype=np.int32)
        porous_flat = np.zeros(0, dtype=np.int32)
        face_dir = np.zeros(0, dtype=np.int8)
        owner_layer = np.zeros(0, dtype=np.int32)
        area_m2 = np.zeros(0, dtype=np.float64)
        is_interlayer = np.zeros(0, dtype=bool)

    gp_masks = {
        "r": (m_rin, m_rout),
        "y": (m_bot, m_top),
    }
    a_bot_tot = float(np.sum(area_m2[face_dir == DIR_BOT]))
    a_top_tot = float(np.sum(area_m2[face_dir == DIR_TOP]))
    a_side_tot = float(np.sum(area_m2[(face_dir == DIR_ROUT) | (face_dir == DIR_RIN)]))
    return OvercoatInterface(
        is_3d=False,
        shape=shape,
        n_dirs=4,
        host_flat=host_flat,
        porous_flat=porous_flat,
        face_dir=face_dir,
        owner_layer=owner_layer,
        area_m2=area_m2,
        is_interlayer=is_interlayer,
        gas_porous_face_masks=gp_masks,
        total_area_m2=a_bot_tot + a_top_tot + a_side_tot,
        bottom_area_m2=a_bot_tot,
        top_area_m2=a_top_tot,
        side_area_m2=a_side_tot,
    )


def build_overcoat_interface_3d(
    grid: CartesianGrid3D,
    *,
    is_cylindrical: bool = True,
) -> OvercoatInterface:
    """Build exact cut-cell 3D external gas-to-porous interface face list."""
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    shape = (nz, ny, nx)
    opaque = (
        (grid.region == SOLID_GRAPHITE) | (grid.region == HEATER) | (grid.region == SUSCEPTOR)
        | (grid.region == ELECTRODE_TOP) | (grid.region == ELECTRODE_BOT) | (grid.region == OUTSIDE)
    )
    p = grid.region == POROUS
    ext_fluid = (~opaque) & (~p)
    void_f = _gas_void_fraction(grid.region, grid.porous_frac, np.ones(shape, dtype=np.float64), grid.solid_frac)
    free_gas = np.maximum(1.0 - grid.porous_frac - grid.solid_frac, 0.0)
    ax, ay, az = grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy
    lat_proj = (math.pi / 4.0) if is_cylindrical else 1.0

    fy_cell = np.zeros(shape, dtype=np.float64)
    fxz_cell = np.zeros(shape, dtype=np.float64)
    for li in np.unique(grid.owner_layer[p]):
        m = p & (grid.owner_layer == li)
        lmax = max(float(np.max(np.where(m, grid.porous_frac, 0.0))), 1.0e-12)
        fy_row = np.max(np.where(m, grid.porous_frac, 0.0), axis=(0, 2), keepdims=True)
        fxz_col = np.max(np.where(m, grid.porous_frac, 0.0), axis=1, keepdims=True) / lmax
        fy_cell = np.where(m, np.clip(fy_row, 0.0, 1.0), fy_cell)
        fxz_cell = np.where(m, np.clip(fxz_col, 0.0, 1.0), fxz_cell)

    def tan_frac(arr_p, arr_in, mask_in):
        return np.where(mask_in, arr_in, np.sqrt(np.clip(arr_p, 0.0, 1.0)))

    idx = np.arange(nz * ny * nx, dtype=np.int32).reshape(shape)
    hosts: list[np.ndarray] = []
    porous_ids: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    layers_l: list[np.ndarray] = []
    areas: list[np.ndarray] = []
    inter_l: list[np.ndarray] = []

    def add_faces(mask, host_idx, por_idx, dir_id, area_arr, is_il):
        if not np.any(mask):
            return
        hosts.append(host_idx[mask])
        porous_ids.append(por_idx[mask])
        dirs.append(np.full(int(np.sum(mask)), dir_id, dtype=np.int8))
        layers_l.append(grid.owner_layer.ravel()[por_idx[mask]])
        areas.append(area_arr[mask])
        inter_l.append(np.full(int(np.sum(mask)), is_il, dtype=bool))

    # 1. Pure fluid-porous faces
    m_bot = ext_fluid[:, :-1, :] & p[:, 1:, :]
    add_faces(m_bot, idx[:, :-1, :], idx[:, 1:, :], DIR_BOT, ay * fxz_cell[:, 1:, :] * void_f[:, :-1, :], False)

    m_top = ext_fluid[:, 1:, :] & p[:, :-1, :]
    add_faces(m_top, idx[:, 1:, :], idx[:, :-1, :], DIR_TOP, ay * fxz_cell[:, :-1, :] * void_f[:, 1:, :], False)

    in_xhi = np.zeros((nz, ny, nx - 1), dtype=bool)
    in_xhi[:, :, 1:] = p[:, :, :-2] & (grid.owner_layer[:, :, :-2] == grid.owner_layer[:, :, 1:-1])
    fxz_in_xhi = np.zeros((nz, ny, nx - 1), dtype=np.float64)
    fxz_in_xhi[:, :, 1:] = fxz_cell[:, :, :-2]
    m_xhi = ext_fluid[:, :, 1:] & p[:, :, :-1]
    add_faces(
        m_xhi, idx[:, :, 1:], idx[:, :, :-1], DIR_ROUT,
        ax * lat_proj * fy_cell[:, :, :-1] * tan_frac(fxz_cell[:, :, :-1], fxz_in_xhi, in_xhi) * void_f[:, :, 1:], False,
    )

    in_xlo = np.zeros((nz, ny, nx - 1), dtype=bool)
    in_xlo[:, :, :-1] = p[:, :, 2:] & (grid.owner_layer[:, :, 2:] == grid.owner_layer[:, :, 1:-1])
    fxz_in_xlo = np.zeros((nz, ny, nx - 1), dtype=np.float64)
    fxz_in_xlo[:, :, :-1] = fxz_cell[:, :, 2:]
    m_xlo = ext_fluid[:, :, :-1] & p[:, :, 1:]
    add_faces(
        m_xlo, idx[:, :, :-1], idx[:, :, 1:], DIR_RIN,
        ax * lat_proj * fy_cell[:, :, 1:] * tan_frac(fxz_cell[:, :, 1:], fxz_in_xlo, in_xlo) * void_f[:, :, :-1], False,
    )

    in_zhi = np.zeros((nz - 1, ny, nx), dtype=bool)
    in_zhi[1:, :, :] = p[:-2, :, :] & (grid.owner_layer[:-2, :, :] == grid.owner_layer[1:-1, :, :])
    fxz_in_zhi = np.zeros((nz - 1, ny, nx), dtype=np.float64)
    fxz_in_zhi[1:, :, :] = fxz_cell[:-2, :, :]
    m_zhi = ext_fluid[1:, :, :] & p[:-1, :, :]
    add_faces(
        m_zhi, idx[1:, :, :], idx[:-1, :, :], DIR_ZHI,
        az * lat_proj * fy_cell[:-1, :, :] * tan_frac(fxz_cell[:-1, :, :], fxz_in_zhi, in_zhi) * void_f[1:, :, :], False,
    )

    in_zlo = np.zeros((nz - 1, ny, nx), dtype=bool)
    in_zlo[:-1, :, :] = p[2:, :, :] & (grid.owner_layer[2:, :, :] == grid.owner_layer[1:-1, :, :])
    fxz_in_zlo = np.zeros((nz - 1, ny, nx), dtype=np.float64)
    fxz_in_zlo[:-1, :, :] = fxz_cell[2:, :, :]
    m_zlo = ext_fluid[:-1, :, :] & p[1:, :, :]
    add_faces(
        m_zlo, idx[:-1, :, :], idx[1:, :, :], DIR_ZLO,
        az * lat_proj * fy_cell[1:, :, :] * tan_frac(fxz_cell[1:, :, :], fxz_in_zlo, in_zlo) * void_f[:-1, :, :], False,
    )

    # 2. Coarse-grid sub-cell inter-layer faces across y
    diff_layer_y = p[:, :-1, :] & p[:, 1:, :] & (grid.owner_layer[:, :-1, :] != grid.owner_layer[:, 1:, :])
    il_top = diff_layer_y & (free_gas[:, :-1, :] > 0.01)
    add_faces(il_top, idx[:, :-1, :], idx[:, :-1, :], DIR_TOP, ay * fxz_cell[:, :-1, :], True)
    il_bot = diff_layer_y & (free_gas[:, 1:, :] > 0.01)
    add_faces(il_bot, idx[:, 1:, :], idx[:, 1:, :], DIR_BOT, ay * fxz_cell[:, 1:, :], True)

    if hosts:
        host_flat = np.concatenate(hosts)
        porous_flat = np.concatenate(porous_ids)
        face_dir = np.concatenate(dirs)
        owner_layer = np.concatenate(layers_l)
        area_m2 = np.concatenate(areas)
        is_interlayer = np.concatenate(inter_l)
    else:
        host_flat = np.zeros(0, dtype=np.int32)
        porous_flat = np.zeros(0, dtype=np.int32)
        face_dir = np.zeros(0, dtype=np.int8)
        owner_layer = np.zeros(0, dtype=np.int32)
        area_m2 = np.zeros(0, dtype=np.float64)
        is_interlayer = np.zeros(0, dtype=bool)

    gp_masks = {
        "x": (m_xlo, m_xhi),
        "y": (m_bot, m_top),
        "z": (m_zlo, m_zhi),
    }
    a_bot_tot = float(np.sum(area_m2[face_dir == DIR_BOT]))
    a_top_tot = float(np.sum(area_m2[face_dir == DIR_TOP]))
    a_side_tot = float(np.sum(area_m2[(face_dir != DIR_BOT) & (face_dir != DIR_TOP)]))
    return OvercoatInterface(
        is_3d=True,
        shape=shape,
        n_dirs=6,
        host_flat=host_flat,
        porous_flat=porous_flat,
        face_dir=face_dir,
        owner_layer=owner_layer,
        area_m2=area_m2,
        is_interlayer=is_interlayer,
        gas_porous_face_masks=gp_masks,
        total_area_m2=a_bot_tot + a_top_tot + a_side_tot,
        bottom_area_m2=a_bot_tot,
        top_area_m2=a_top_tot,
        side_area_m2=a_side_tot,
    )


def compute_sv_ext(
    iface: OvercoatInterface,
    grid: CylindricalGrid | CartesianGrid3D,
    w_ext: np.ndarray,
) -> np.ndarray:
    """Assemble active external overcoat specific surface area sv_ext [1/m] in host fluid cells."""
    a_host = np.zeros(int(np.prod(iface.shape)), dtype=np.float64)
    if iface.host_flat.size > 0:
        w_faces = w_ext.ravel()[iface.porous_flat]
        np.add.at(a_host, iface.host_flat, iface.area_m2 * w_faces)
    a_grid = a_host.reshape(iface.shape)
    if iface.is_3d:
        assert isinstance(grid, CartesianGrid3D)
        return a_grid / max(grid.cell_vol, 1.0e-18)
    assert isinstance(grid, CylindricalGrid)
    return a_grid / np.maximum(grid.vol, 1.0e-18)


def build_gas_porous_choke_scales(
    iface: OvercoatInterface,
    g_open: np.ndarray,
    *,
    floor: float = 1.0e-6,
) -> dict[str, np.ndarray]:
    """Scale harmonic face diffusion across gas-porous interfaces by max(g_open(eps_p), floor)."""
    out: dict[str, np.ndarray] = {}
    if not iface.is_3d:
        m_rin, m_rout = iface.gas_porous_face_masks["r"]
        sr = np.ones_like(m_rin, dtype=np.float64)
        sr = np.where(m_rin, np.maximum(g_open[:, 1:], floor), sr)
        sr = np.where(m_rout, np.maximum(g_open[:, :-1], floor), sr)
        m_bot, m_top = iface.gas_porous_face_masks["y"]
        sy = np.ones_like(m_bot, dtype=np.float64)
        sy = np.where(m_bot, np.maximum(g_open[1:, :], floor), sy)
        sy = np.where(m_top, np.maximum(g_open[:-1, :], floor), sy)
        out["r"] = sr
        out["y"] = sy
    else:
        m_xlo, m_xhi = iface.gas_porous_face_masks["x"]
        sx = np.ones_like(m_xlo, dtype=np.float64)
        sx = np.where(m_xlo, np.maximum(g_open[:, :, 1:], floor), sx)
        sx = np.where(m_xhi, np.maximum(g_open[:, :, :-1], floor), sx)
        m_bot, m_top = iface.gas_porous_face_masks["y"]
        sy = np.ones_like(m_bot, dtype=np.float64)
        sy = np.where(m_bot, np.maximum(g_open[:, 1:, :], floor), sy)
        sy = np.where(m_top, np.maximum(g_open[:, :-1, :], floor), sy)
        m_zlo, m_zhi = iface.gas_porous_face_masks["z"]
        sz = np.ones_like(m_zlo, dtype=np.float64)
        sz = np.where(m_zlo, np.maximum(g_open[1:, :, :], floor), sz)
        sz = np.where(m_zhi, np.maximum(g_open[:-1, :, :], floor), sz)
        out["x"] = sx
        out["y"] = sy
        out["z"] = sz
    return out


def flip_overcoat_state(
    h_face_m: np.ndarray,
    m_face_kg: np.ndarray,
    is_3d: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Flip overcoat per-face arrays identically to flip_loading_state and swap opposite directions."""
    n_dirs = h_face_m.shape[0]
    out_arrays: list[np.ndarray] = []
    for arr in (h_face_m, m_face_kg):
        flipped = np.stack([flip_loading_state(arr[d]) for d in range(n_dirs)], axis=0).copy()
        bot_tmp = flipped[DIR_BOT].copy()
        flipped[DIR_BOT] = flipped[DIR_TOP]
        flipped[DIR_TOP] = bot_tmp
        if is_3d:
            zlo_tmp = flipped[DIR_ZLO].copy()
            flipped[DIR_ZLO] = flipped[DIR_ZHI]
            flipped[DIR_ZHI] = zlo_tmp
        out_arrays.append(flipped)
    return out_arrays[0], out_arrays[1]


def strip_overcoat_first(
    iface: OvercoatInterface,
    h_face_m: np.ndarray,
    m_face_kg: np.ndarray,
    strip_depth_mm: float,
) -> tuple[float, float]:
    """Machine external overcoat crust FIRST before cutting into internal porous preform.

    Mutates h_face_m and m_face_kg in place and returns (removed_overcoat_g, remaining_strip_depth_mm).
    """
    d_req_mm = max(0.0, float(strip_depth_mm))
    d_req_m = d_req_mm / 1000.0
    if iface.host_flat.size == 0 or d_req_m <= 0.0:
        return 0.0, d_req_mm
    p_coords = np.unravel_index(iface.porous_flat, iface.shape)
    f_key = (iface.face_dir, *p_coords)
    h_curr = h_face_m[f_key]
    m_curr = m_face_kg[f_key]
    dh_strip = np.minimum(h_curr, d_req_m)
    frac_rem = np.where(h_curr > 1.0e-18, dh_strip / np.maximum(h_curr, 1.0e-18), 0.0)
    dm_strip = m_curr * frac_rem
    removed_ext_g = float(np.sum(dm_strip) * 1000.0)
    h_face_m[f_key] = np.maximum(h_curr - dh_strip, 0.0)
    m_face_kg[f_key] = np.maximum(m_curr - dm_strip, 0.0)
    mean_removed_ext_mm = (
        float(np.sum(dh_strip * iface.area_m2) / max(iface.total_area_m2, 1.0e-18)) * 1000.0
    )
    rem_depth_mm = max(0.0, d_req_mm - mean_removed_ext_mm)
    return removed_ext_g, rem_depth_mm


def overcoat_frame_snapshot(
    iface: OvercoatInterface,
    h_face_m: np.ndarray,
    m_face_kg: np.ndarray,
) -> tuple[float, float, float]:
    """Return lightweight (overcoatMeanUm, overcoatMaxUm, overcoatMassG) for frame timeline."""
    mass_g = float(np.sum(m_face_kg) * 1000.0)
    if iface.host_flat.size == 0:
        return 0.0, 0.0, mass_g
    p_coords = np.unravel_index(iface.porous_flat, iface.shape)
    f_key = (iface.face_dir, *p_coords)
    h_f_um = h_face_m[f_key] * 1.0e6
    a_f = iface.area_m2
    mean_um = float(np.sum(h_f_um * a_f) / max(iface.total_area_m2, 1.0e-18))
    max_um = float(np.max(h_f_um))
    return mean_um, max_um, mass_g


def summarize_overcoat_state(
    iface: OvercoatInterface,
    h_face_m: np.ndarray,
    m_face_kg: np.ndarray,
    g_open: np.ndarray,
    cumulative_overcoat_g: float,
    cumulative_overcoat_removed_g: float,
    cumulative_supplied_g: float,
    overcoat_c_rate: float,
    *,
    inlet_c_flux: float = 0.0,
    model: str = "external-crust",
) -> dict[str, Any]:
    """Build exact locked diagnostics['overcoat'] summary payload."""
    final_overcoat_mass_g = float(np.sum(m_face_kg) * 1000.0)
    if iface.host_flat.size > 0:
        p_coords = np.unravel_index(iface.porous_flat, iface.shape)
        f_key = (iface.face_dir, *p_coords)
        h_f_um = h_face_m[f_key] * 1.0e6
        a_f = iface.area_m2
        sealed_frac_pct = (
            100.0
            * float(np.sum(a_f * (1.0 - g_open.ravel()[iface.porous_flat])))
            / max(iface.total_area_m2, 1.0e-18)
        )

        def _dir_avg(mask: np.ndarray) -> float:
            w = a_f[mask]
            w_sum = float(np.sum(w))
            return float(np.sum(h_f_um[mask] * w) / w_sum) if (w.size and w_sum > 1.0e-18) else 0.0

        m_bot = iface.face_dir == DIR_BOT
        m_top = iface.face_dir == DIR_TOP
        m_side = (~m_bot) & (~m_top)
        mean_h_um = _dir_avg(np.ones_like(m_bot))
        max_h_um = float(np.max(h_f_um))
        bot_h_um = _dir_avg(m_bot)
        top_h_um = _dir_avg(m_top)
        side_h_um = _dir_avg(m_side)
    else:
        mean_h_um = max_h_um = bot_h_um = top_h_um = side_h_um = 0.0
        sealed_frac_pct = 0.0

    if cumulative_supplied_g > 0.0:
        dep_pct = 100.0 * cumulative_overcoat_g / cumulative_supplied_g
    elif inlet_c_flux > 0.0:
        dep_pct = 100.0 * overcoat_c_rate / inlet_c_flux
    else:
        dep_pct = 0.0

    inv_defect_g = final_overcoat_mass_g + cumulative_overcoat_removed_g - cumulative_overcoat_g
    return {
        "model": model,
        "overcoatDepositionPct": round(float(dep_pct), 4),
        "overcoatMassG": round(final_overcoat_mass_g, 6),
        "overcoatRemovedG": round(float(cumulative_overcoat_removed_g), 6),
        "meanThicknessUm": round(mean_h_um, 4),
        "maxThicknessUm": round(max_h_um, 4),
        "bottomThicknessUm": round(bot_h_um, 4),
        "topThicknessUm": round(top_h_um, 4),
        "sideThicknessUm": round(side_h_um, 4),
        "sealedExternalAreaFractionPct": round(sealed_frac_pct, 2),
        "externalAreaCm2": round(iface.total_area_m2 * 1.0e4, 4),
        "inventoryDefectG": float(inv_defect_g),
    }
