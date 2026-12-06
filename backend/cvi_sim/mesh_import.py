"""Rasterize a centered, closed triangular loading surface on the Cartesian grid."""

from collections import Counter

import numpy as np


def validate_surface_mesh(vertices: list[float], diameter: float, height: float) -> None:
    if len(vertices) < 36 or len(vertices) % 9:
        raise ValueError("STL 表面须由闭合三角面组成")
    triangles = np.asarray(vertices).reshape(-1, 3, 3)
    if not np.isfinite(triangles).all():
        raise ValueError("STL 坐标须为有限数值")
    if np.any(np.hypot(triangles[..., 0], triangles[..., 2]) >= diameter / 2) or np.any(np.abs(triangles[..., 1]) >= 0.41 * height):
        raise ValueError("STL 装填超出炉膛范围，请检查单位及零件尺寸")
    edges = Counter()
    for triangle in triangles:
        points = [tuple(point) for point in triangle]
        if len(set(points)) != 3 or np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])) < 1e-9:
            raise ValueError("STL 含有退化三角面")
        edges.update(tuple(sorted((points[i], points[i - 1]))) for i in range(3))
    if any(n != 2 for n in edges.values()):
        raise ValueError("STL 表面未封闭或包含非流形边")


def voxelize_surface(vertices: list[float], x: np.ndarray, y_edges: np.ndarray, z: np.ndarray, dx: float, dz: float) -> np.ndarray:
    """Integrate vertical segments of a closed mesh on four rays per XZ cell."""
    triangles = np.asarray(vertices).reshape(-1, 3, 3)
    a = triangles[:, 0]
    ab, ac = triangles[:, 1] - a, triangles[:, 2] - a
    det = ab[:, 0] * ac[:, 2] - ab[:, 2] * ac[:, 0]
    valid = np.abs(det) > 1e-12
    det = np.where(valid, det, 1)
    occupancy = np.zeros((len(z), len(y_edges) - 1, len(x)))
    xz_min = triangles.min(axis=(0, 1))
    xz_max = triangles.max(axis=(0, 1))
    for iz, cz in enumerate(z):
        for ix, cx in enumerate(x):
            if not (xz_min[0] - dx / 4 < cx < xz_max[0] + dx / 4 and xz_min[2] - dz / 4 < cz < xz_max[2] + dz / 4):
                continue
            for ox in (-0.25, 0.25):
                for oz in (-0.25, 0.25):
                    # Tiny deterministic offsets avoid sampling precisely on projected triangle edges.
                    rx = cx + (ox + 1.321e-7) * dx - a[:, 0]
                    rz = cz + (oz + 2.753e-7) * dz - a[:, 2]
                    u = (rx * ac[:, 2] - rz * ac[:, 0]) / det
                    v = (ab[:, 0] * rz - ab[:, 2] * rx) / det
                    hit = valid & (u >= 0) & (v >= 0) & (u + v <= 1)
                    ys = np.sort((a[:, 1] + u * ab[:, 1] + v * ac[:, 1])[hit])
                    if len(ys) % 2:
                        raise ValueError("STL 纵向交点无法配对，请修复自相交的表面")
                    for lo, hi in zip(ys[::2], ys[1::2]):
                        overlap = np.minimum(y_edges[1:], hi) - np.maximum(y_edges[:-1], lo)
                        occupancy[iz, :, ix] += np.maximum(overlap, 0) / np.diff(y_edges) / 4
    return occupancy
