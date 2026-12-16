from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional
import numpy as np
from .mesh_import import voxelize_surface

from .config import ArrangementObject, Config, generate_arrangement, layer_count, loading_height

# Region labels
OUTSIDE = 0
GAS = 1
POROUS = 2
SOLID_GRAPHITE = 3
HEATER = 4
SUSCEPTOR = 5
ELECTRODE_TOP = 6
ELECTRODE_BOT = 7
DISTRIBUTOR = 8
CONDUCTIVE_SPACER = 9
GRATE = 10


def is_axisymmetric_case(config: Config, arrangement: list[ArrangementObject]) -> bool:
    if config.solverMode == "3d":
        return False
    if config.feltMesh or config.route == "side":
        return False
    if any(abs(v) > 1.0e-9 for v in (config.inletX, config.inletZ, config.outletX, config.outletZ)):
        return False
    if config.layout in ("rack", "staggered"):
        return False
    porous_items = [item for item in arrangement if item.role == "porous"]
    if not porous_items:
        return False
    for item in porous_items:
        if item.shape not in ("cylinder", "annulus"):
            return False
        if math.hypot(item.x, item.z) > 1.0:
            return False

    # Auto mode must not silently erase real furnace hardware. Posts, discrete heater tubes,
    # and grate spokes are intentionally non-axisymmetric; treating them as rings in RZ would
    # change both the flow obstacle area and the conductive support paths. They can still be
    # approximated only when the user explicitly selects the reduced axisymmetric solver.
    if config.solverMode != "axisymmetric":
        hardware = [item for item in arrangement if item.role != "porous"]
        for item in hardware:
            if item.shape not in ("cylinder", "annulus"):
                return False
            if math.hypot(item.x, item.z) > 1.0:
                return False
    return True


@dataclass
class CylindricalGrid:
    """2D-RZ axisymmetric FVM grid in SI units (meters).

    Array convention is (ny, nr) where:
      - axis 0 (iy) is vertical y in [-H/2, +H/2]
      - axis 1 (ir) is radial r in [0, R_furnace]
    """

    nr: int
    ny: int
    r_furnace: float
    height: float
    dr: float
    dy: float
    r_centers: np.ndarray     # (nr,)
    r_faces: np.ndarray       # (nr + 1,)
    y_centers: np.ndarray     # (ny,)
    y_faces: np.ndarray       # (ny + 1,)
    vol: np.ndarray           # (ny, nr) cell volume [m^3]
    area_r: np.ndarray        # (ny, nr + 1) radial face area [m^2]
    area_y: np.ndarray        # (ny + 1, nr) axial face area [m^2]
    region: np.ndarray        # (ny, nr) int32
    porous_frac: np.ndarray   # (ny, nr) float64 in [0, 1]
    solid_frac: np.ndarray    # (ny, nr) float64 in [0, 1]
    owner_layer: np.ndarray   # (ny, nr) int32 (-1 if not porous)
    inlet_mask: np.ndarray    # (ny, nr) bool
    outlet_mask: np.ndarray   # (ny, nr) bool
    inlet_area: float         # m^2
    layer_centers_m: list[float]
    layer_thickness_m: float
    r_load_m: float
    outlet_area: float = 0.0  # m^2
    unoccluded_inlet_area: float = 0.0  # m^2
    inlet_fallback_relocated: bool = False


@dataclass
class CartesianGrid3D:
    """3D Cartesian FVM grid in SI units (meters).

    Array convention is (nz, ny, nx) where:
      - y is vertical [-H/2, +H/2]
      - x, z in [-R_furnace, +R_furnace]
    """

    nx: int
    ny: int
    nz: int
    r_furnace: float
    height: float
    dx: float
    dy: float
    dz: float
    x_centers: np.ndarray
    y_centers: np.ndarray
    z_centers: np.ndarray
    cell_vol: float
    region: np.ndarray        # (nz, ny, nx) int32
    porous_frac: np.ndarray   # (nz, ny, nx) float64
    solid_frac: np.ndarray    # (nz, ny, nx) float64
    owner_layer: np.ndarray   # (nz, ny, nx) int32
    inlet_mask: np.ndarray    # (nz, ny, nx) bool
    outlet_mask: np.ndarray   # (nz, ny, nx) bool
    inlet_area: float
    layer_centers_m: list[float]
    layer_thickness_m: float
    r_load_m: float
    outlet_area: float = 0.0
    unoccluded_inlet_area: float = 0.0
    inlet_fallback_relocated: bool = False


def _rz_dimensions(resolution: str) -> tuple[int, int]:
    if resolution == "fast":
        return 30, 64
    if resolution == "fine":
        return 52, 108
    return 40, 84


def _3d_dimensions(resolution: str) -> tuple[int, int, int]:
    if resolution == "fast":
        return 18, 28, 18
    if resolution == "fine":
        return 28, 42, 28
    return 22, 34, 22


def build_axisymmetric_grid(
    config: Config,
    arrangement: Optional[list[ArrangementObject]] = None,
    *,
    bare_dimensions: tuple[int, int] | None = None,
) -> CylindricalGrid:
    objects = arrangement if arrangement is not None else generate_arrangement(config)
    # Reference grids contain only the supplied specimens and seals, not
    # the furnace heater or distributor defaults. Align faces to the gap.
    bare = bare_dimensions is not None
    nr, ny = bare_dimensions or _rz_dimensions(config.gridResolution)
    r_furnace = config.diameter / 2000.0
    height = config.height / 1000.0
    dr = r_furnace / nr
    dy = height / ny

    r_faces = np.arange(nr + 1, dtype=np.float64) * dr
    r_centers = (np.arange(nr, dtype=np.float64) + 0.5) * dr
    y_faces = -height / 2.0 + np.arange(ny + 1, dtype=np.float64) * dy
    y_centers = -height / 2.0 + (np.arange(ny, dtype=np.float64) + 0.5) * dy

    area_y_row = math.pi * (r_faces[1:] ** 2 - r_faces[:-1] ** 2)  # (nr,)
    vol = np.broadcast_to(area_y_row[None, :] * dy, (ny, nr)).copy()
    area_r = np.broadcast_to((2.0 * math.pi * r_faces * dy)[None, :], (ny, nr + 1)).copy()
    area_y = np.broadcast_to(area_y_row[None, :], (ny + 1, nr)).copy()

    region = np.full((ny, nr), GAS, dtype=np.int32)
    porous_frac = np.zeros((ny, nr), dtype=np.float64)
    solid_frac = np.zeros((ny, nr), dtype=np.float64)
    owner_layer = np.full((ny, nr), -1, dtype=np.int32)

    porous_items = [item for item in objects if item.role == "porous"]
    layer_ys = sorted({round(item.y, 3) for item in porous_items})
    if not layer_ys:
        layer_ys = [0.0]

    r_load_m = config.diameter * config.loadingDiameter / 200000.0

    for item in porous_items:
        r_out = (item.diameter or 0.0) / 2000.0
        r_in = (item.innerDiameter or 0.0) / 2000.0 if item.shape == "annulus" else 0.0
        if item.shape == "box":
            r_out = math.hypot(item.width or 0.0, item.depth or 0.0) / 2000.0
        y0 = item.y / 1000.0
        t_m = (item.height or item.thickness or config.thickness) / 1000.0
        y_lo_item, y_hi_item = y0 - t_m / 2.0, y0 + t_m / 2.0

        # Exact vertical and radial-area overlap fractions
        y_overlap = np.maximum(
            0.0,
            np.minimum(y_faces[1:], y_hi_item) - np.maximum(y_faces[:-1], y_lo_item),
        ) / dy
        r2_lo = r_faces[:-1] ** 2
        r2_hi = r_faces[1:] ** 2
        r2_overlap = np.maximum(
            0.0,
            np.minimum(r2_hi, r_out ** 2) - np.maximum(r2_lo, r_in ** 2),
        ) / np.maximum(r2_hi - r2_lo, 1e-18)

        frac = y_overlap[:, None] * r2_overlap[None, :]
        mask = frac > 0.05
        layer_idx = min(range(len(layer_ys)), key=lambda idx: abs(layer_ys[idx] - item.y))
        porous_frac[mask] = np.minimum(1.0, porous_frac[mask] + frac[mask])
        region[mask] = POROUS
        owner_layer[mask] = layer_idx

    # Axisymmetric solid annular shells/sleeves supplied in the arrangement.
    for item in objects:
        if item.role != "solid" or item.shape != "annulus" or item.height is None:
            continue
        r_out_s = (item.diameter or 0.0) / 2000.0
        r_in_s = (item.innerDiameter or 0.0) / 2000.0
        y0s = item.y / 1000.0
        h_half = item.height / 2000.0
        shell_mask = (
            (np.abs(y_centers - y0s) <= h_half)[:, None]
            & (r_centers >= r_in_s)[None, :]
            & (r_centers <= r_out_s)[None, :]
            & (region != POROUS)
        )
        region[shell_mask] = SOLID_GRAPHITE
        solid_frac[shell_mask] = 1.0

    # Axisymmetric solid cylindrical plates supplied in the arrangement. These are
    # used for impermeable bottom/top support plates in small literature reactors;
    # annular sleeves retain the specialized loop above for backwards compatibility.
    for item in objects:
        if item.role != "solid" or item.shape != "cylinder":
            continue
        r_out_s = (item.diameter or 0.0) / 2000.0
        y0s = item.y / 1000.0
        t_m = (item.height or item.thickness or 2.0) / 1000.0
        y_lo_s, y_hi_s = y0s - t_m / 2.0, y0s + t_m / 2.0
        y_overlap = np.maximum(0.0, np.minimum(y_faces[1:], y_hi_s) - np.maximum(y_faces[:-1], y_lo_s)) / dy
        r2_overlap = np.maximum(0.0, np.minimum(r_faces[1:] ** 2, r_out_s ** 2) - r_faces[:-1] ** 2) / np.maximum(r_faces[1:] ** 2 - r_faces[:-1] ** 2, 1e-18)
        if math.hypot(item.x, item.z) > 1.0:
            # A cylindrical plate in an RZ grid is by definition centered. Off-axis
            # posts are discrete 3-D hardware and must never be remapped to the axis.
            continue
        frac = y_overlap[:, None] * r2_overlap[None, :]
        plate_mask = frac > 0.05
        porous_overlap = plate_mask & (region == POROUS)
        # Plate and felt occupy disjoint subvolumes in a mixed contact cell. Cap the
        # felt fraction by the volume not occupied by graphite rather than scaling the
        # two fractions independently; scaling would invent free gas that is not present.
        porous_frac[porous_overlap] = np.minimum(
            porous_frac[porous_overlap],
            np.maximum(1.0 - frac[porous_overlap], 0.0),
        )
        owner_layer[porous_overlap & (porous_frac <= 1.0e-6)] = -1
        solid_frac[plate_mask] = np.maximum(solid_frac[plate_mask], frac[plate_mask])
        solid_only = plate_mask & ~(porous_overlap & (porous_frac > 1.0e-6))
        region[solid_only] = SOLID_GRAPHITE

    # Mode-specific furnace hardware
    load_h_m = loading_height(config) / 1000.0
    if not bare and config.heatingMode == "resistance":
        heaters = [item for item in objects if item.role == "heater"]
        if heaters:
            centered_annulus = next((h for h in heaters if h.shape == "annulus" and math.hypot(h.x, h.z) <= 1.0), None)
            if centered_annulus is not None:
                r_h = ((centered_annulus.diameter or 0.0) + (centered_annulus.innerDiameter or 0.0)) / 4000.0
            else:
                r_h = float(np.mean([math.hypot(h.x, h.z) for h in heaters])) / 1000.0
            h_half = float(np.mean([(h.height or config.height * 0.78) for h in heaters])) / 2000.0
            y_h_center = float(np.mean([h.y for h in heaters])) / 1000.0
        else:
            r_h = min(r_furnace - dr * 1.5, r_load_m + max(dr, (r_furnace - r_load_m) * 0.5))
            h_half = height * 0.39
            y_h_center = 0.0
        ir_h = int(np.clip(np.argmin(np.abs(r_centers - r_h)), 1, nr - 2))
        y_mask = np.abs(y_centers - y_h_center) <= h_half
        # Keep heater clear of porous region
        heater_mask = y_mask[:, None] & (np.arange(nr)[None, :] == ir_h) & (region != POROUS)
        region[heater_mask] = HEATER
        solid_frac[heater_mask] = 1.0
    elif not bare and config.heatingMode == "induction":
        # Graphite susceptor sleeve near inner wall, outside the load
        r_sus_in = max(r_load_m + max(dr, min(0.008, 0.12 * r_furnace)), r_furnace - max(3.0 * dr, min(0.026, 0.32 * r_furnace)))
        r_sus_out = min(r_furnace - dr * 0.4, r_sus_in + max(dr * 1.5, min(0.014, 0.20 * r_furnace)))
        sus_r_mask = (r_centers >= r_sus_in) & (r_centers <= r_sus_out)
        if not np.any(sus_r_mask):
            ir_s = max(1, nr - 2)
            sus_r_mask = np.arange(nr) == ir_s
        sus_y_mask = np.abs(y_centers) <= height * 0.42
        sus_mask = sus_y_mask[:, None] & sus_r_mask[None, :] & (region != POROUS)
        region[sus_mask] = SUSCEPTOR
        solid_frac[sus_mask] = 1.0
    elif not bare and config.heatingMode == "ecvi":
        # Top and bottom graphite contact electrodes clamping the felt stack cleanly outside porous rows
        porous_rows = np.where(np.any(region == POROUS, axis=1))[0]
        if len(porous_rows) > 0:
            iy_bot = int(max(1, porous_rows[0] - 1))
            iy_top = int(min(ny - 2, porous_rows[-1] + 1))
        else:
            iy_bot, iy_top = ny // 4, 3 * ny // 4
        r_elec = min(r_load_m - 0.5 * dr, r_furnace - 2.0 * dr)
        r_elec = max(r_elec, 2.0 * dr)
        elec_r_mask = r_centers <= r_elec
        region[iy_bot, elec_r_mask] = ELECTRODE_BOT
        solid_frac[iy_bot, elec_r_mask] = 1.0
        region[iy_top, elec_r_mask] = ELECTRODE_TOP
        solid_frac[iy_top, elec_r_mask] = 1.0
        # Perforated conductive graphite contact spacers only on inter-layer gap rows (never in annular channels)
        if len(layer_ys) > 1:
            gap_y_mask = ~np.any(region == POROUS, axis=1)
            porous_r_cols = np.any(region == POROUS, axis=0)
            spacer_mask = (
                (np.arange(ny)[:, None] > iy_bot)
                & (np.arange(ny)[:, None] < iy_top)
                & gap_y_mask[:, None]
                & (region == GAS)
                & (elec_r_mask & porous_r_cols)[None, :]
            )
            region[spacer_mask] = CONDUCTIVE_SPACER

    # Perforated gas distributor plate in inlet plenum (spreads inlet jet radially)
    inlet_mask = np.zeros((ny, nr), dtype=bool)
    outlet_mask = np.zeros((ny, nr), dtype=bool)
    r_nozzle = max(2.0 * dr, 0.24 * r_furnace)
    inlet_radius = config.inletRadiusMm / 1000.0
    outlet_radius = config.outletRadiusMm / 1000.0
    if config.inletOpeningMm > 0.0:
        inlet_nozzle_r = r_centers <= config.inletOpeningMm / 1000.0
    elif inlet_radius > 0.0:
        inlet_nozzle_r = np.abs(r_centers - min(inlet_radius, r_furnace)) <= max(dr * 1.05, 0.001)
    else:
        inlet_nozzle_r = r_centers <= r_nozzle
    if config.outletOpeningMm > 0.0:
        outlet_nozzle_r = r_centers <= config.outletOpeningMm / 1000.0
    elif outlet_radius > 0.0:
        outlet_nozzle_r = np.abs(r_centers - min(outlet_radius, r_furnace)) <= max(dr * 1.05, 0.001)
    else:
        outlet_nozzle_r = r_centers <= r_nozzle
    permeable_port = (region == GAS) | (region == POROUS) | (region == GRATE) | (region == DISTRIBUTOR) | (region == CONDUCTIVE_SPACER)
    inlet_cap_idx = 0 if config.route == "bottom" else -1
    outlet_cap_idx = -1 if config.route == "bottom" else 0
    unoccluded_inlet_area = float(np.sum(area_y[inlet_cap_idx, inlet_nozzle_r]))
    inlet_nozzle_r = inlet_nozzle_r & permeable_port[inlet_cap_idx]
    outlet_nozzle_r = outlet_nozzle_r & permeable_port[outlet_cap_idx]

    if config.route == "bottom":
        inlet_mask[0, inlet_nozzle_r] = True
        outlet_mask[-1, outlet_nozzle_r] = True
        y_dist = max(-height / 2.0 + 2.5 * dy, -load_h_m / 2.0 - config.thickness / 2000.0 - 0.04 * height)
        iy_dist = int(np.clip(np.argmin(np.abs(y_centers - y_dist)), 2, ny - 3))
        dist_mask = (np.arange(nr) < int(0.86 * nr)) & (region[iy_dist] == GAS)
    else:  # 'top'
        inlet_mask[-1, inlet_nozzle_r] = True
        outlet_mask[0, outlet_nozzle_r] = True
        y_dist = min(height / 2.0 - 2.5 * dy, load_h_m / 2.0 + config.thickness / 2000.0 + 0.04 * height)
        iy_dist = int(np.clip(np.argmin(np.abs(y_centers - y_dist)), 2, ny - 3))
        dist_mask = (np.arange(nr) < int(0.86 * nr)) & (region[iy_dist] == GAS)
    if not bare:
        region[iy_dist, dist_mask] = DISTRIBUTOR

    inlet_area = float(np.sum(area_y[inlet_cap_idx, inlet_nozzle_r]))
    outlet_area = float(np.sum(area_y[outlet_cap_idx, outlet_nozzle_r]))

    return CylindricalGrid(
        nr=nr,
        ny=ny,
        r_furnace=r_furnace,
        height=height,
        dr=dr,
        dy=dy,
        r_centers=r_centers,
        r_faces=r_faces,
        y_centers=y_centers,
        y_faces=y_faces,
        vol=vol,
        area_r=area_r,
        area_y=area_y,
        region=region,
        porous_frac=porous_frac,
        solid_frac=solid_frac,
        owner_layer=owner_layer,
        inlet_mask=inlet_mask,
        outlet_mask=outlet_mask,
        inlet_area=inlet_area,
        layer_centers_m=[y / 1000.0 for y in layer_ys],
        layer_thickness_m=config.thickness / 1000.0,
        r_load_m=r_load_m,
        outlet_area=outlet_area,
        unoccluded_inlet_area=unoccluded_inlet_area,
        inlet_fallback_relocated=False,
    )


def _matches_generated_layout(config: Config, objects: list[ArrangementObject]) -> bool:
    # The solver passes even generated arrangements explicitly. Compare the whole
    # assembly, not IDs alone: an edited piece or fixture makes it a custom case.
    # Browser-generated post/heater coordinates can differ by a few ulps.
    expected = generate_arrangement(config)
    if len(objects) != len(expected):
        return False
    by_id = {item.id: item for item in objects}
    for item in expected:
        actual = by_id.get(item.id)
        if actual is None:
            return False
        for key, value in item:
            if key == "label":
                continue  # Renaming a component must not change its discretization.
            other = getattr(actual, key)
            if isinstance(value, float) and isinstance(other, float):
                if not math.isclose(value, other, rel_tol=0.0, abs_tol=1e-9):
                    return False
            elif value != other:
                return False
    return True


def _interval_overlap(faces: np.ndarray, center: float, size: float) -> np.ndarray:
    return np.diff(np.clip(faces, center - size / 2, center + size / 2))


def _disk_cell_areas(radius: float, x_faces: np.ndarray, z_faces: np.ndarray) -> np.ndarray:
    """Exact disk/rectangle intersections from signed areas at the cell corners."""
    x = np.minimum(np.abs(x_faces), radius)
    z = np.minimum(np.abs(z_faces[:, None]), radius)

    def strip(u: np.ndarray) -> np.ndarray:
        # Integral of sqrt(radius² - t²) from 0 to u.
        return 0.5 * (u * np.sqrt((radius - u) * (radius + u)) + radius**2 * np.arcsin(u / radius))

    # If (x,z) is outside the disk, the two strips cover the entire
    # quadrant. Their intersection is the part inside [0,x] × [0,z].
    area = np.where(x**2 + z**2 <= radius**2, x * z, strip(x) + strip(z) - math.pi * radius**2 / 4)
    signed = area * np.sign(x_faces) * np.sign(z_faces[:, None])
    return np.diff(np.diff(signed, axis=0), axis=1)


def _merge_thin_wall_cuts(
    area: np.ndarray, radius: float, x_faces: np.ndarray, z_faces: np.ndarray,
) -> np.ndarray:
    """Keep a sub-cell wall on its mid-surface, not two apparent radial layers."""
    dx, dz = x_faces[1] - x_faces[0], z_faces[1] - z_faces[0]
    x = np.abs(x_faces[:-1] + dx / 2)
    z = np.abs(z_faces[:-1, None] + dz / 2)
    nearest = np.hypot(np.maximum(x - dx / 2, 0), np.maximum(z - dz / 2, 0))
    farthest = np.hypot(x + dx / 2, z + dz / 2)
    wall = (nearest <= radius) & (radius <= farthest)

    def face_sum(field: np.ndarray) -> np.ndarray:
        p = np.pad(field, 1)
        return p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1]

    # Split each fringe cell evenly among face-adjacent wall cells. Only
    # transfer shares that fit, leaving rejected area in its original cell.
    neighbors = face_sum(wall.astype(float))
    share = np.where(wall, 0.0, np.maximum(area, 0.0) / np.maximum(neighbors, 1))
    incoming = face_sum(share)
    accept = wall & (area + incoming <= dx * dz)
    return area + incoming * accept - share * face_sum(accept.astype(float))


def _felt_layer_area(items: list[ArrangementObject], x_faces: np.ndarray, z_faces: np.ndarray) -> np.ndarray:
    """Sum disjoint built-in pieces before rejecting slivers of a cell."""
    area = np.zeros((len(z_faces) - 1, len(x_faces) - 1))
    for item in items:
        if item.shape == "box":
            width = _interval_overlap(x_faces, item.x, item.width)
            depth = _interval_overlap(z_faces, item.z, item.depth)
            area += depth[:, None] * width
        else:
            area += _disk_cell_areas(item.diameter / 2, x_faces, z_faces)
            if item.innerDiameter:
                area -= _disk_cell_areas(item.innerDiameter / 2, x_faces, z_faces)
                thickness = (item.diameter - item.innerDiameter) / 2
                if len(items) == 1 and thickness < min(x_faces[1] - x_faces[0], z_faces[1] - z_faces[0]):
                    mid_radius = (item.diameter + item.innerDiameter) / 4
                    area = _merge_thin_wall_cuts(area, mid_radius, x_faces, z_faces)
    return area


def _horizontal_mask_3d(
    item: ArrangementObject,
    px: np.ndarray,
    pz: np.ndarray,
    config: Config,
    cell_dx: float,
) -> np.ndarray:
    """Evaluate 2D horizontal footprint fraction [0..1] over (nz, nx) coordinates in mm."""
    dx = px - item.x
    dz = pz - item.z
    angle = -item.rotationY * math.pi / 180.0
    ca, sa = math.cos(angle), math.sin(angle)
    lx = dx * ca - dz * sa
    lz = dx * sa + dz * ca
    radial = np.hypot(dx, dz)

    if item.shape in ("cylinder", "annulus"):
        outer = (item.diameter or 0.0) / 2.0
        inner = (item.innerDiameter or 0.0) / 2.0 if item.shape == "annulus" else 0.0
        return np.where((radial >= inner) & (radial <= outer), 1.0, 0.0)
    if item.shape == "box":
        hw = (item.width or 0.0) / 2.0
        hd = (item.depth or 0.0) / 2.0
        return np.where((np.abs(lx) <= hw) & (np.abs(lz) <= hd), 1.0, 0.0)
    if item.shape == "grate-disc":
        outer = (item.diameter or 0.0) / 2.0
        inner = (item.innerDiameter or 0.0) / 2.0
        bar = max((item.barWidth or 9.0) / 2.0, cell_dx * 0.35)
        inside = radial <= outer + bar
        ring_hit = (np.abs(radial - outer) <= bar) | ((inner > 0.0) & (np.abs(radial - inner) <= bar))
        coverage = np.where(ring_hit & inside, 0.75, 0.0)
        spokes = int(np.clip(item.spokes or 6, 1, 64))
        for spoke in range(spokes):
            angle = spoke * 2.0 * math.pi / spokes
            along = lx * math.cos(angle) + lz * math.sin(angle)
            across = np.abs(-lx * math.sin(angle) + lz * math.cos(angle))
            start = max(0.0, inner - bar)
            spoke_hit = (across <= bar) & (along >= start) & inside
            coverage = np.maximum(coverage, np.where(spoke_hit, 0.65 if inner > 0.0 else 0.45, 0.0))
        return coverage
    # grate-box perimeter frame plus the orthogonal load-bearing grid
    hw = (item.width or 0.0) / 2.0
    hd = (item.depth or 0.0) / 2.0
    bar = max((item.barWidth or 10.0) / 2.0, cell_dx * 0.35)
    in_bounds = (np.abs(lx) <= hw + bar) & (np.abs(lz) <= hd + bar)
    edge_hit = (np.abs(np.abs(lx) - hw) <= bar) | (np.abs(np.abs(lz) - hd) <= bar)
    coverage = np.where(in_bounds & edge_hit, 0.75, 0.0)
    for column in range(1, max(1, config.columns)):
        x_line = -hw + item.width * column / max(1, config.columns)
        coverage = np.maximum(coverage, np.where(in_bounds & (np.abs(lx - x_line) <= bar), 0.55, 0.0))
    for row in range(1, max(1, config.rows)):
        z_line = -hd + item.depth * row / max(1, config.rows)
        coverage = np.maximum(coverage, np.where(in_bounds & (np.abs(lz - z_line) <= bar), 0.55, 0.0))
    return coverage


def build_3d_grid(
    config: Config,
    arrangement: Optional[list[ArrangementObject]] = None,
) -> CartesianGrid3D:
    objects = arrangement if arrangement is not None else generate_arrangement(config)
    if config.feltMesh:
        objects = [item for item in objects if item.role != "porous" and item.kind not in ("tray", "post")]
    nx, ny, nz = _3d_dimensions(config.gridResolution)
    r_furnace = config.diameter / 2000.0
    height = config.height / 1000.0
    dx = (2.0 * r_furnace) / nx
    dy = height / ny
    dz = (2.0 * r_furnace) / nz
    dx_mm = config.diameter / nx
    dy_mm = config.height / ny

    x_centers = -r_furnace + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y_centers = -height / 2.0 + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    z_centers = -r_furnace + (np.arange(nz, dtype=np.float64) + 0.5) * dz

    x_mm = x_centers * 1000.0
    z_mm = z_centers * 1000.0
    pz_2d, px_2d = np.meshgrid(z_mm, x_mm, indexing="ij")  # (nz, nx)
    radial_2d = np.hypot(px_2d, pz_2d)

    # Reserve the centerline bore of every annular heated tube before drawing
    # any wall. Coarse-grid wall compensation for one tube must never occupy
    # the distinct bore of an adjacent tube.
    bore_reservations = []
    for bore_item in objects:
        if bore_item.role != "heater" or bore_item.shape != "annulus":
            continue
        bore_inner = max(((bore_item.innerDiameter if bore_item.innerDiameter is not None else max((bore_item.diameter or 18.0) - 2.0, 0.0)) / 2.0), 0.0)
        if bore_inner <= 0.0:
            continue
        bore_dist = np.hypot(px_2d - bore_item.x, pz_2d - bore_item.z)
        bore_mask = bore_dist < bore_inner
        bore_dist_valid = np.where(radial_2d <= (config.diameter / 2.0), bore_dist, 1.0e9)
        izb, ixb = np.unravel_index(np.argmin(bore_dist_valid), bore_dist_valid.shape)
        bore_mask[izb, ixb] = True
        bore_v_size = bore_item.thickness if bore_item.thickness is not None else (bore_item.height or 0.0)
        bore_reservations.append((bore_mask, bore_item.y - bore_v_size / 2.0, bore_item.y + bore_v_size / 2.0))

    region = np.full((nz, ny, nx), GAS, dtype=np.int32)
    outside_2d = radial_2d > (config.diameter / 2.0)
    region[:, :, :] = np.where(outside_2d[:, None, :], OUTSIDE, GAS)

    porous_frac = np.zeros((nz, ny, nx), dtype=np.float64)
    solid_frac = np.zeros((nz, ny, nx), dtype=np.float64)
    owner_layer = np.full((nz, ny, nx), -1, dtype=np.int32)
    max_layer_frac = np.zeros((nz, ny, nx), dtype=np.float64)

    porous_items = [item for item in objects if item.role == "porous"]
    layer_ys = sorted({round(item.y, 3) for item in porous_items})
    if not layer_ys or config.feltMesh:
        layer_ys = [0.0]

    y_faces_mm = -config.height / 2.0 + np.arange(ny + 1, dtype=np.float64) * dy_mm
    if config.feltMesh:
        occupancy = voxelize_surface(config.feltMesh, x_mm, y_faces_mm, z_mm, dx_mm, dz * 1000)
        p_mask = (occupancy > 0.05) & (region != OUTSIDE)
        if not np.any(p_mask):
            raise ValueError("当前网格无法分辨 STL 装填，请使用更细的网格")
        porous_frac[p_mask] = occupancy[p_mask]
        region[p_mask] = POROUS
        owner_layer[p_mask] = 0
    elif arrangement is None or _matches_generated_layout(config, objects):
        x_faces_mm = (np.arange(nx + 1) - nx / 2) * dx_mm
        dz_mm = config.diameter / nz
        z_faces_mm = (np.arange(nz + 1) - nz / 2) * dz_mm
        for layer_idx, y in enumerate(layer_ys):
            pieces = [item for item in porous_items if round(item.y, 3) == y]
            first = pieces[0]  # Built-in pieces at a layer share the same axial extent.
            depth = _interval_overlap(y_faces_mm, first.y, first.thickness or first.height)
            area = _felt_layer_area(pieces, x_faces_mm, z_faces_mm)
            frac = area[:, None, :] * depth[None, :, None] / (dx_mm * dy_mm * dz_mm)
            # A cut cell gets a single material label. Ignore sub-percent slivers
            # rather than turning nearly empty gas cells into felt.
            p_mask = (frac > 0.01) & (region != OUTSIDE)
            porous_frac[p_mask] = np.minimum(1.0, porous_frac[p_mask] + frac[p_mask])
            region[p_mask] = POROUS
            take_owner = p_mask & (frac > max_layer_frac)
            owner_layer[take_owner] = layer_idx
            max_layer_frac[take_owner] = frac[take_owner]
        objects = [item for item in objects if item.role != "porous"]

    # Keep the existing point stencil for custom arrangements and hardware.
    sub_offsets = [-0.25 * dx_mm, 0.25 * dx_mm]

    # Solid blockers physically displace porous media when a coarse voxel
    # straddles their interface. Rasterize porous items first so this precedence
    # does not depend on user/import ordering.
    for item in sorted(objects, key=lambda obj: 0 if obj.role == "porous" else 1):
        if config.feltMesh and item.role == "porous":
            continue
        v_size = item.thickness if item.thickness is not None else (item.height or 0.0)
        if v_size <= 0.0:
            continue
        y_overlap = np.maximum(
            0.0,
            np.minimum(y_faces_mm[1:], item.y + v_size / 2.0)
            - np.maximum(y_faces_mm[:-1], item.y - v_size / 2.0),
        ) / dy_mm
        if not np.any(y_overlap > 1e-6):
            continue

        if item.role == "porous":
            cov = np.zeros((nz, nx), dtype=np.float64)
            for ox in sub_offsets:
                for oz in sub_offsets:
                    cov += _horizontal_mask_3d(item, px_2d + ox, pz_2d + oz, config, dx_mm)
            cov *= 0.25
            frac_3d = cov[:, None, :] * y_overlap[None, :, None]
            p_mask = (frac_3d > 0.05) & (region != OUTSIDE)
            layer_idx = min(range(len(layer_ys)), key=lambda idx: abs(layer_ys[idx] - item.y))
            porous_frac[p_mask] = np.minimum(1.0, porous_frac[p_mask] + frac_3d[p_mask])
            region[p_mask] = POROUS
            same_owner = p_mask & (owner_layer == layer_idx)
            max_layer_frac[same_owner] += frac_3d[same_owner]
            take_owner = p_mask & (owner_layer != layer_idx) & (frac_3d > max_layer_frac)
            owner_layer[take_owner] = layer_idx
            max_layer_frac[take_owner] = frac_3d[take_owner]
        elif item.role == "heater" and config.heatingMode == "resistance":
            rad_h = max((item.diameter or 18.0) / 2.0, dx_mm * 0.65)
            dist_h = np.hypot(px_2d - item.x, pz_2d - item.z)
            h_cov = dist_h <= rad_h
            if item.shape == "annulus":
                item_y_min = item.y - v_size / 2.0
                item_y_max = item.y + v_size / 2.0
                reserved_bore_2d = np.zeros_like(radial_2d, dtype=bool)
                for bore_mask, bore_y_min, bore_y_max in bore_reservations:
                    if bore_y_min <= item_y_max and bore_y_max >= item_y_min:
                        reserved_bore_2d |= bore_mask
                # Mark every Cartesian cell whose horizontal square intersects the
                # annular band. Point stencils can still miss a thin wall between
                # samples; this closest/farthest radial test is conservative and
                # therefore preserves closure on coarse grids.
                outer_r = max((item.diameter or 18.0) / 2.0, 0.0)
                inner_r = max(((item.innerDiameter if item.innerDiameter is not None else max((item.diameter or 18.0) - 2.0, 0.0)) / 2.0), 0.0)
                rx = np.abs(px_2d - item.x)
                rz = np.abs(pz_2d - item.z)
                half_h = dx_mm / 2.0
                nearest_x = np.maximum(rx - half_h, 0.0)
                nearest_z = np.maximum(rz - half_h, 0.0)
                min_radial = np.hypot(nearest_x, nearest_z)
                max_radial = np.hypot(rx + half_h, rz + half_h)
                h_cov = (min_radial <= outer_r) & (max_radial >= inner_r)
                if inner_r > 0.0:
                    # A cell whose center lies in the bore must remain permeable;
                    # otherwise a narrow but real bore disappears entirely on a
                    # coarse Cartesian grid. If the bore is narrower than one
                    # cell, keep at least the nearest centerline cell open rather
                    # than silently converting the tube into a solid plug.
                    bore_center = dist_h < inner_r
                    dist_bore = np.where(~outside_2d, dist_h, 1.0e9)
                    iz_bore, ix_bore = np.unravel_index(np.argmin(dist_bore), dist_bore.shape)
                    bore_center[iz_bore, ix_bore] = True
                    cleared_wall = h_cov & bore_center
                    h_cov &= ~bore_center
                    # If the thin wall and bore fall into the same coarse cell,
                    # opening the bore must not delete the wall. Displace that
                    # unresolved wall fraction to the nearest outward neighbour;
                    # this preserves an impermeable face-connected barrier while
                    # keeping the physical centerline channel open.
                    for izc, ixc in np.argwhere(cleared_wall):
                        candidates = []
                        for dzc, dxc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            jzc, jxc = izc + dzc, ixc + dxc
                            if 0 <= jzc < h_cov.shape[0] and 0 <= jxc < h_cov.shape[1] and not outside_2d[jzc, jxc] and not bore_center[jzc, jxc] and not reserved_bore_2d[jzc, jxc]:
                                candidates.append((dist_h[jzc, jxc], jzc, jxc))
                        if candidates:
                            _, jzc, jxc = max(candidates)
                            h_cov[jzc, jxc] = True
            if not np.any(h_cov & (~outside_2d)):
                dist_2d = np.where(~outside_2d, np.abs(dist_h - max(rad_h - dx_mm * 0.5, 0.0)) if item.shape == "annulus" else dist_h, 1e9)
                min_dist = float(np.min(dist_2d))
                if min_dist < 1.0e8:
                    h_cov = h_cov | (np.isclose(dist_2d, min_dist, rtol=0.0, atol=1.0e-9) & (~outside_2d))
            h_mask = h_cov[:, None, :] & (y_overlap[None, :, None] > 0.2) & (region == GAS)
            region[h_mask] = HEATER
            solid_frac[h_mask] = 1.0
        elif item.kind == "post":
            rad_p = max((item.diameter or 10.8) / 2.0, dx_mm * 0.55)
            dist_p = np.hypot(px_2d - item.x, pz_2d - item.z)
            p_cov = dist_p <= rad_p
            if not np.any(p_cov & (~outside_2d)):
                dist_2d = np.where(~outside_2d, dist_p, 1e9)
                min_dist = float(np.min(dist_2d))
                if min_dist < 1.0e8:
                    p_cov = np.isclose(dist_2d, min_dist, rtol=0.0, atol=1.0e-9) & (~outside_2d)
            p_mask = p_cov[:, None, :] & (y_overlap[None, :, None] > 0.2) & ((region == GAS) | (region == GRATE))
            region[p_mask] = SOLID_GRAPHITE
            solid_frac[p_mask] = 1.0
        elif item.role == "solid":
            cov = np.zeros((nz, nx), dtype=np.float64)
            for ox in sub_offsets:
                for oz in sub_offsets:
                    cov += _horizontal_mask_3d(item, px_2d + ox, pz_2d + oz, config, dx_mm)
            cov *= 0.25
            frac_3d = cov[:, None, :] * y_overlap[None, :, None]
            # Baffles/holder walls are impermeable flow blockers. When a coarse
            # cell straddles the wall/felt interface, giving precedence to the
            # porous phase would silently delete the wall and overestimate direct
            # gas access; resolve that ambiguity in favor of the solid blocker.
            can_overwrite = (region == GAS) | ((region == POROUS) if item.kind == "baffle" else False)
            s_mask = (frac_3d > 0.05) & can_overwrite
            is_grate = item.kind == "tray" and item.shape in ("grate-disc", "grate-box")
            overwritten_porous = s_mask & (region == POROUS)
            porous_frac[overwritten_porous] = 0.0
            owner_layer[overwritten_porous] = -1
            max_layer_frac[overwritten_porous] = 0.0
            region[s_mask] = GRATE if is_grate else SOLID_GRAPHITE
            solid_frac[s_mask] = np.maximum(solid_frac[s_mask], frac_3d[s_mask])

    r_load_m = config.diameter * config.loadingDiameter / 200000.0
    if config.heatingMode == "induction":
        # Place the graphite susceptor as a thin 1-voxel shell near the outer liner wall
        # so coarse 3D grids do not inflate susceptor wall thickness or shield the coil.
        annular_gap = max(r_furnace - r_load_m, 0.0)
        if annular_gap < 0.4 * dx:
            raise ValueError("炉膛与装填之间的环隙过小，无法布置三维感应石墨受感体")
        outer_clear = min(0.30 * dx, 0.12 * annular_gap)
        r_sus_out = r_furnace - outer_clear
        shell_t = max(1.05 * dx, min(0.016, 0.45 * annular_gap))
        r_sus_in = max(r_load_m + min(0.45 * dx, 0.20 * annular_gap), r_sus_out - shell_t)
        if r_sus_out - r_sus_in < 0.4 * dx:
            r_sus_in = r_load_m + 0.20 * annular_gap
            r_sus_out = r_furnace - 0.20 * annular_gap
        if r_sus_out - r_sus_in < 0.4 * dx:
            raise ValueError("炉膛与装填之间的环隙过小，无法布置三维感应石墨受感体")
        rad_m = radial_2d / 1000.0
        sus_xz = (rad_m >= r_sus_in) & (rad_m <= r_sus_out) & (~outside_2d)
        if not np.any(sus_xz):
            r_target = 0.5 * (r_sus_in + r_sus_out)
            sus_xz = (np.abs(rad_m - r_target) <= 0.65 * dx) & (~outside_2d)
        sus_y = np.abs(y_centers) <= height * 0.42
        sus_mask = sus_xz[:, None, :] & sus_y[None, :, None] & (region == GAS)
        region[sus_mask] = SUSCEPTOR
        solid_frac[sus_mask] = 1.0
    elif config.heatingMode == "ecvi":
        porous_y = np.where(np.any(region == POROUS, axis=(0, 2)))[0]
        if len(porous_y) > 0:
            iy_bot = int(max(1, porous_y[0] - 1))
            iy_top = int(min(ny - 2, porous_y[-1] + 1))
        else:
            iy_bot, iy_top = ny // 4, 3 * ny // 4
        r_elec = min(r_load_m - 0.5 * dx, r_furnace - dx)
        r_elec = max(r_elec, 1.5 * dx)
        elec_xz = (radial_2d / 1000.0) <= r_elec
        region[:, iy_bot, :] = np.where(elec_xz & (region[:, iy_bot, :] != OUTSIDE), ELECTRODE_BOT, region[:, iy_bot, :])
        region[:, iy_top, :] = np.where(elec_xz & (region[:, iy_top, :] != OUTSIDE), ELECTRODE_TOP, region[:, iy_top, :])
        if len(layer_ys) > 1:
            gap_y_mask = ~np.any(region == POROUS, axis=(0, 2))
            porous_xz_cols = np.any(region == POROUS, axis=1)
            spacer_mask = (
                (np.arange(ny)[None, :, None] > iy_bot)
                & (np.arange(ny)[None, :, None] < iy_top)
                & gap_y_mask[None, :, None]
                & (region == GAS)
                & (elec_xz & porous_xz_cols)[:, None, :]
            )
            region[spacer_mask] = CONDUCTIVE_SPACER

    inlet_mask = np.zeros((nz, ny, nx), dtype=bool)
    outlet_mask = np.zeros((nz, ny, nx), dtype=bool)
    load_h_m = loading_height(config) / 1000.0
    port_permeable = (
        (region == GAS)
        | (region == POROUS)
        | (region == GRATE)
        | (region == DISTRIBUTOR)
        | (region == CONDUCTIVE_SPACER)
    )

    if config.route in ("bottom", "top"):
        def end_opening(x: float, z: float, opening: float, annular_radius: float) -> np.ndarray:
            radius_mm = config.diameter / 2.0
            if opening > 0.0:
                size = opening
                offset = math.hypot(x, z)
                scale = min(1.0, (radius_mm - size) / offset) if offset else 1.0
                return ((px_2d - x * scale) ** 2 + (pz_2d - z * scale) ** 2 <= size ** 2) & (~outside_2d)
            if annular_radius > 0.0:
                r_target = min(annular_radius, radius_mm)
                half_w = max(dx_mm * 1.05, 1.0)
                return (np.abs(radial_2d - r_target) <= half_w) & (~outside_2d)
            size = 0.24 * radius_mm
            offset = math.hypot(x, z)
            scale = min(1.0, (radius_mm - size) / offset) if offset else 1.0
            return ((px_2d - x * scale) ** 2 + (pz_2d - z * scale) ** 2 <= size ** 2) & (~outside_2d)

        inlet_xz = end_opening(config.inletX, config.inletZ, config.inletOpeningMm, config.inletRadiusMm)
        outlet_xz = end_opening(config.outletX, config.outletZ, config.outletOpeningMm, config.outletRadiusMm)
        unoccluded_inlet_area = float(np.sum(inlet_xz)) * dx * dz
        if config.route == "bottom":
            inlet_mask[:, 0, :] = inlet_xz & port_permeable[:, 0, :]
            outlet_mask[:, -1, :] = outlet_xz & port_permeable[:, -1, :]
            y_dist = max(-height / 2.0 + 2.0 * dy, -load_h_m / 2.0 - config.thickness / 2000.0 - 0.04 * height)
            iy_dist = int(np.clip(np.argmin(np.abs(y_centers - y_dist)), 2, ny - 3))
        else:
            inlet_mask[:, -1, :] = inlet_xz & port_permeable[:, -1, :]
            outlet_mask[:, 0, :] = outlet_xz & port_permeable[:, 0, :]
            y_dist = min(height / 2.0 - 2.0 * dy, load_h_m / 2.0 + config.thickness / 2000.0 + 0.04 * height)
            iy_dist = int(np.clip(np.argmin(np.abs(y_centers - y_dist)), 2, ny - 3))
        dist_xz = (radial_2d / 1000.0 <= 0.86 * r_furnace) & (~outside_2d)
        region[:, iy_dist, :] = np.where(dist_xz & (region[:, iy_dist, :] == GAS), DISTRIBUTOR, region[:, iy_dist, :])
        inlet_area = float(np.sum(inlet_mask)) * dx * dz
        outlet_area = float(np.sum(outlet_mask)) * dx * dz
    else:  # 'side' inlet on -x wall -> outlet on +x wall
        def side_opening(y_mm: float, z_mm: float, opening_mm: float) -> tuple[np.ndarray, np.ndarray]:
            half_z = opening_mm / 1000.0 or 0.26 * r_furnace
            half_y = opening_mm / 1000.0 or 0.30 * height
            y_limit = height / 2 - half_y
            z_limit = r_furnace - half_z
            y = np.clip(y_mm / 1000.0, -y_limit, y_limit)
            z = np.clip(z_mm / 1000.0, -z_limit, z_limit)
            return np.abs(y_centers - y) <= half_y, np.abs(z_centers - z) <= half_z

        inlet_y, inlet_z = side_opening(config.inletY, config.inletZ, config.inletOpeningMm)
        outlet_y, outlet_z = side_opening(config.outletY, config.outletZ, config.outletOpeningMm)
        # The first chamber cell is the wall face, even when a fixture covers it.
        unoccluded_inlet_count = 0
        for iz in np.where(inlet_z)[0]:
            chamber_x = np.flatnonzero(~outside_2d[iz])
            if not chamber_x.size:
                continue
            ix = chamber_x[0]
            for iy in np.where(inlet_y)[0]:
                unoccluded_inlet_count += 1
                inlet_mask[iz, iy, ix] = port_permeable[iz, iy, ix]
        for iz in np.where(outlet_z)[0]:
            chamber_x = np.flatnonzero(~outside_2d[iz])
            if not chamber_x.size:
                continue
            ix = chamber_x[-1]
            for iy in np.where(outlet_y)[0]:
                outlet_mask[iz, iy, ix] = port_permeable[iz, iy, ix]
        unoccluded_inlet_area = float(unoccluded_inlet_count) * dy * dz
        inlet_area = float(np.sum(inlet_mask)) * dy * dz
        outlet_area = float(np.sum(outlet_mask)) * dy * dz

    return CartesianGrid3D(
        nx=nx,
        ny=ny,
        nz=nz,
        r_furnace=r_furnace,
        height=height,
        dx=dx,
        dy=dy,
        dz=dz,
        x_centers=x_centers,
        y_centers=y_centers,
        z_centers=z_centers,
        cell_vol=dx * dy * dz,
        region=region,
        porous_frac=porous_frac,
        solid_frac=solid_frac,
        owner_layer=owner_layer,
        inlet_mask=inlet_mask,
        outlet_mask=outlet_mask,
        inlet_area=inlet_area,
        layer_centers_m=[y / 1000.0 for y in layer_ys],
        layer_thickness_m=config.thickness / 1000.0,
        r_load_m=r_load_m,
        outlet_area=outlet_area,
        unoccluded_inlet_area=unoccluded_inlet_area,
        inlet_fallback_relocated=False,
    )
