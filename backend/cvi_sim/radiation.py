"""Diffuse-gray surface exchange on Cartesian FVM faces in a transparent cavity."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags

from .geometry import CartesianGrid3D, GAS, OUTSIDE
from .materials import SIGMA_SB
from .diagnostics import relative_residual


@dataclass(frozen=True)
class SurfaceRadiation:
    view: csr_matrix
    area: np.ndarray
    solid: np.ndarray
    ports: np.ndarray
    cell_count: int

    def linearize(self, temperature: np.ndarray, wall_k: float) -> tuple[np.ndarray, np.ndarray, float]:
        attached = self.solid >= 0
        faces_k = np.where(attached, temperature.ravel()[self.solid], np.where(self.ports, 300.0, wall_k))
        emissivity = np.where(self.ports, 1.0, 0.85)
        emission = emissivity * SIGMA_SB * faces_k**4
        radiosity = emission.copy()
        for _ in range(12):
            radiosity = emission + (1 - emissivity) * (self.view @ radiosity)
        incident = self.view @ radiosity
        residual = relative_residual(radiosity, emission + (1 - emissivity) * incident)
        # Incoming flux is held fixed during the temperature solve. Linearize the
        # local emission implicitly to keep the iteration stable at high temperature.
        coefficient = 4 * self.area * emissivity * SIGMA_SB * faces_k**3
        source = self.area * (emissivity * incident + 3 * emission)
        counts = self.solid[attached]
        return (
            np.bincount(counts, weights=coefficient[attached], minlength=self.cell_count).reshape(temperature.shape),
            np.bincount(counts, weights=source[attached], minlength=self.cell_count).reshape(temperature.shape),
            residual,
        )


def _face_intersections(cells, side, gas, face_ids, spacing, ray_count):
    axis, sign = side // 2, 2 * (side % 2) - 1
    tangents = [i for i in range(3) if i != axis]
    hits = np.full((len(cells), ray_count), -1, dtype=int)
    limits = np.array(gas.shape) - 1
    for ray in range(ray_count):
        # Sample a cosine-weighted hemisphere using a deterministic Fibonacci spiral.
        u = (ray + 0.5) / ray_count
        phi = ray * math.pi * (3 - math.sqrt(5))
        direction = np.zeros(3)
        direction[axis] = -sign * math.sqrt(1 - u)
        direction[tangents] = [math.sqrt(u) * math.cos(phi), math.sqrt(u) * math.sin(phi)]
        step = np.sign(direction).astype(int)
        stride = np.divide(spacing, np.abs(direction), out=np.full(3, np.inf), where=direction != 0)
        distance = 0.5 * stride
        distance[axis] = stride[axis]
        shift = np.zeros(3, dtype=int)
        active = np.arange(len(cells))
        for _ in range(sum(gas.shape)):
            cross = int(np.argmin(distance))
            previous = cells[active] + shift
            shift[cross] += step[cross]
            distance[cross] += stride[cross]
            next_cells = cells[active] + shift
            bounded = np.clip(next_cells, 0, limits)
            continues = np.all(next_cells == bounded, axis=1) & gas[tuple(bounded.T)]
            exited = ~continues
            direction_id = 2 * cross + int(step[cross] > 0)
            hits[active[exited], ray] = face_ids[(*previous[exited].T, direction_id)]
            active = active[continues]
            if not len(active):
                break
    return hits


def build_surface_radiation(
    grid: CartesianGrid3D, ray_count: int = 48, *, route: str = "bottom",
) -> SurfaceRadiation:
    gas = grid.region == GAS
    spacing = np.array([grid.dz, grid.dy, grid.dx])
    shape = gas.shape
    limits = np.array(shape) - 1
    coords = np.argwhere(gas)
    face_ids = np.full((*shape, 6), -1, dtype=int)
    cells_by_side, areas, solids, ports = [], [], [], []
    inlet_side, outlet_side = {"bottom": (2, 3), "top": (3, 2), "side": (4, 5)}[route]
    offset = 0
    for side in range(6):
        axis, sign = side // 2, 2 * (side % 2) - 1
        neighbor = coords.copy()
        neighbor[:, axis] += sign
        clipped = np.clip(neighbor, 0, limits)
        inside = np.all(neighbor == clipped, axis=1)
        exposed = ~(inside & gas[tuple(clipped.T)])
        cells = coords[exposed]
        neighbor = clipped[exposed]
        boundary = ~inside[exposed] | (grid.region[tuple(neighbor.T)] == OUTSIDE)
        index = np.ravel_multi_index(neighbor.T, shape)
        count = len(cells)
        cells_by_side.append(cells)
        areas.extend([float(np.prod(spacing) / spacing[axis])] * count)
        solids.extend(np.where(boundary, -1, index))
        ports.extend(boundary & (
            ((side == inlet_side) & grid.inlet_mask[tuple(cells.T)])
            | ((side == outlet_side) & grid.outlet_mask[tuple(cells.T)])
        ))
        face_ids[(*cells.T, side)] = np.arange(offset, offset + count)
        offset += count

    area = np.asarray(areas)
    hit = np.concatenate([
        _face_intersections(cells, side, gas, face_ids, spacing, ray_count)
        for side, cells in enumerate(cells_by_side)
    ])
    rows = np.repeat(np.arange(len(area)), ray_count)
    cols = hit.ravel()
    valid = cols >= 0
    transfer = coo_matrix((area[rows[valid]] / ray_count, (rows[valid], cols[valid])),
                          shape=(len(area), len(area))).tocsr()
    # Enforce reciprocity in area-weighted exchange. Limit excess sampled solid
    # angle symmetrically and return unresolved angle to the emitting patch.
    transfer = 0.5 * (transfer + transfer.T)
    scale = np.minimum(1.0, area / np.maximum(np.asarray(transfer.sum(axis=1)).ravel(), 1e-30))
    weighted = transfer.tocoo()
    weighted.data *= np.minimum(scale[weighted.row], scale[weighted.col])
    closed = weighted.tocsr()
    closed += diags(np.maximum(0.0, area - np.asarray(closed.sum(axis=1)).ravel()))
    view = (diags(1 / area) @ closed).tocsr()
    return SurfaceRadiation(view, area, np.asarray(solids, dtype=int), np.asarray(ports, dtype=bool), gas.size)
