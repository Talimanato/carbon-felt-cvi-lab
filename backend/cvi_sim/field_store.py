"""Lossless full-resolution field artifact store with on-demand slicing, line probing, and VTU export."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional
import numpy as np


class FieldArtifactStore:
    """Stores full-resolution 3D/2D simulation fields on disk without forced 24x36x24 downsampling."""

    def __init__(self, root: Optional[Path] = None, max_artifacts: int = 20) -> None:
        default_root = Path(os.getenv("CVI_ARTIFACT_DIR", str(Path(__file__).resolve().parents[2] / ".cvi_artifacts")))
        self.root = Path(root) if root is not None else default_root
        self.max_artifacts = max(1, int(max_artifacts))
        self._lock = threading.Lock()

    def _prune_locked(self) -> None:
        if not self.root.exists():
            return
        dirs = [p for p in self.root.iterdir() if p.is_dir() and (p / "meta.json").is_file()]
        if len(dirs) <= self.max_artifacts:
            return
        dirs.sort(key=lambda p: (p / "meta.json").stat().st_mtime)
        for old in dirs[: len(dirs) - self.max_artifacts]:
            shutil.rmtree(old, ignore_errors=True)

    def save_artifact(
        self,
        *,
        diameter_mm: float,
        height_mm: float,
        stage_times: list[float],
        fields_by_name: dict[str, list[np.ndarray]],
    ) -> str:
        """Save full-resolution 3D (nz, ny, nx) field stages to disk and return artifact_id."""
        artifact_id = uuid.uuid4().hex[:16]
        arrays: dict[str, np.ndarray] = {}
        shape: list[int] = []
        valid_fields: list[str] = []

        for name, stages in fields_by_name.items():
            if not stages:
                continue
            stacked = np.stack([np.asarray(s, dtype=np.float32) for s in stages], axis=0)
            if stacked.ndim != 4:
                continue
            if not shape:
                shape = [int(stacked.shape[3]), int(stacked.shape[2]), int(stacked.shape[1])]  # [nx, ny, nz]
            arrays[name] = stacked
            valid_fields.append(name)

        if not valid_fields:
            raise ValueError("没有可保存的三维场数据")

        meta = {
            "artifactId": artifact_id,
            "shape": shape,  # [nx, ny, nz]
            "fields": sorted(valid_fields),
            "stageTimes": [float(t) for t in stage_times],
            "diameterMm": float(diameter_mm),
            "heightMm": float(height_mm),
            "createdAt": time.time(),
        }

        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            art_dir = self.root / artifact_id
            art_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(art_dir / "fields.npz", **arrays)
            (art_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self._prune_locked()
        return artifact_id

    def _artifact_dir(self, artifact_id: str) -> Path:
        if not artifact_id or any(c not in "0123456789abcdef" for c in artifact_id):
            raise ValueError("场数据编号无效")
        art_dir = self.root / artifact_id
        if not (art_dir / "meta.json").is_file() or not (art_dir / "fields.npz").is_file():
            raise FileNotFoundError("场数据已过期或不存在")
        return art_dir

    def get_meta(self, artifact_id: str) -> dict[str, Any]:
        art_dir = self._artifact_dir(artifact_id)
        return json.loads((art_dir / "meta.json").read_text(encoding="utf-8"))

    def _load_stage(self, artifact_id: str, field: str, stage: int) -> tuple[dict[str, Any], np.ndarray]:
        art_dir = self._artifact_dir(artifact_id)
        meta = json.loads((art_dir / "meta.json").read_text(encoding="utf-8"))
        if field not in meta["fields"]:
            raise ValueError(f"不支持的场量: {field}")
        with np.load(art_dir / "fields.npz") as npz:
            arr = npz[field]  # (n_stages, nz, ny, nx)
            idx = stage if stage >= 0 else arr.shape[0] + stage
            idx = max(0, min(arr.shape[0] - 1, idx))
            return meta, np.array(arr[idx], dtype=np.float32)

    def extract_slice(
        self,
        artifact_id: str,
        field: str,
        axis: Literal["xy", "zy", "xz"] = "xy",
        offset: float = 0.0,
        stage: int = -1,
    ) -> dict[str, Any]:
        """Extract a full-resolution 2D slice at normalized offset in [-1, 1]."""
        meta, vol = self._load_stage(artifact_id, field, stage)  # (nz, ny, nx)
        nz, ny, nx = vol.shape
        off = max(-1.0, min(1.0, float(offset)))
        if axis == "xy":
            k = int(round((off + 1.0) * 0.5 * (nz - 1)))
            mat = vol[k, :, :]  # (ny, nx)
            width_mm, height_mm = meta["diameterMm"], meta["heightMm"]
        elif axis == "zy":
            i = int(round((off + 1.0) * 0.5 * (nx - 1)))
            mat = vol[:, :, i].T  # (ny, nz)
            width_mm, height_mm = meta["diameterMm"], meta["heightMm"]
        elif axis == "xz":
            j = int(round((off + 1.0) * 0.5 * (ny - 1)))
            mat = vol[:, j, :]  # (nz, nx)
            width_mm, height_mm = meta["diameterMm"], meta["diameterMm"]
        else:
            raise ValueError("切片轴须为 xy、zy 或 xz")

        return {
            "artifactId": artifact_id,
            "field": field,
            "axis": axis,
            "offset": off,
            "stage": stage,
            "rows": int(mat.shape[0]),
            "cols": int(mat.shape[1]),
            "widthMm": float(width_mm),
            "heightMm": float(height_mm),
            "min": float(np.nanmin(mat)),
            "max": float(np.nanmax(mat)),
            "values": np.round(mat.astype(np.float64), 5).tolist(),
        }

    def extract_line(
        self,
        artifact_id: str,
        field: str,
        p0_mm: tuple[float, float, float],
        p1_mm: tuple[float, float, float],
        samples: int = 64,
        stage: int = -1,
    ) -> dict[str, Any]:
        """Trilinearly sample a full-resolution 3D field along an arbitrary line segment [mm]."""
        meta, vol = self._load_stage(artifact_id, field, stage)  # (nz, ny, nx)
        nz, ny, nx = vol.shape
        n = max(2, min(512, int(samples)))
        t = np.linspace(0.0, 1.0, n)
        pts = np.outer(1.0 - t, np.asarray(p0_mm, dtype=np.float64)) + np.outer(t, np.asarray(p1_mm, dtype=np.float64))
        total_len = float(np.linalg.norm(np.asarray(p1_mm) - np.asarray(p0_mm)))
        distances = (t * total_len).tolist()

        # Map mm in [-D/2, D/2], [-H/2, H/2], [-D/2, D/2] to continuous voxel indices
        d_mm, h_mm = float(meta["diameterMm"]), float(meta["heightMm"])
        fx = np.clip((pts[:, 0] / max(d_mm, 1e-6) + 0.5) * nx - 0.5, 0.0, nx - 1.0001)
        fy = np.clip((pts[:, 1] / max(h_mm, 1e-6) + 0.5) * ny - 0.5, 0.0, ny - 1.0001)
        fz = np.clip((pts[:, 2] / max(d_mm, 1e-6) + 0.5) * nz - 0.5, 0.0, nz - 1.0001)

        ix0, iy0, iz0 = np.floor(fx).astype(int), np.floor(fy).astype(int), np.floor(fz).astype(int)
        ix1, iy1, iz1 = np.minimum(ix0 + 1, nx - 1), np.minimum(iy0 + 1, ny - 1), np.minimum(iz0 + 1, nz - 1)
        wx, wy, wz = fx - ix0, fy - iy0, fz - iz0

        c000 = vol[iz0, iy0, ix0]
        c001 = vol[iz0, iy0, ix1]
        c010 = vol[iz0, iy1, ix0]
        c011 = vol[iz0, iy1, ix1]
        c100 = vol[iz1, iy0, ix0]
        c101 = vol[iz1, iy0, ix1]
        c110 = vol[iz1, iy1, ix0]
        c111 = vol[iz1, iy1, ix1]

        c00 = c000 * (1 - wx) + c001 * wx
        c01 = c010 * (1 - wx) + c011 * wx
        c10 = c100 * (1 - wx) + c101 * wx
        c11 = c110 * (1 - wx) + c111 * wx
        c0 = c00 * (1 - wy) + c01 * wy
        c1 = c10 * (1 - wy) + c11 * wy
        vals = c0 * (1 - wz) + c1 * wz

        return {
            "artifactId": artifact_id,
            "field": field,
            "stage": stage,
            "distancesMm": [round(d, 3) for d in distances],
            "values": [round(float(v), 5) for v in vals],
        }

    def build_vtu_bytes(self, artifact_id: str, stage: int = -1) -> bytes:
        """Export a full-resolution VTK XML ImageData (.vti/.vtu compatible) for ParaView."""
        art_dir = self._artifact_dir(artifact_id)
        meta = json.loads((art_dir / "meta.json").read_text(encoding="utf-8"))
        nx, ny, nz = meta["shape"]
        dx = meta["diameterMm"] / 1000.0 / max(nx, 1)
        dy = meta["heightMm"] / 1000.0 / max(ny, 1)
        dz = meta["diameterMm"] / 1000.0 / max(nz, 1)
        ox, oy, oz = -meta["diameterMm"] / 2000.0, -meta["heightMm"] / 2000.0, -meta["diameterMm"] / 2000.0

        cell_arrays: list[str] = []
        with np.load(art_dir / "fields.npz") as npz:
            for name in meta["fields"]:
                arr = npz[name]
                idx = stage if stage >= 0 else arr.shape[0] + stage
                idx = max(0, min(arr.shape[0] - 1, idx))
                flat = np.asarray(arr[idx], dtype=np.float32).ravel(order="C")
                text = " ".join(f"{v:.5g}" for v in flat)
                cell_arrays.append(
                    f'<DataArray type="Float32" Name="{name}" NumberOfComponents="1" format="ascii">{text}</DataArray>'
                )

        xml = (
            '<?xml version="1.0"?>\n'
            '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n'
            f'  <ImageData WholeExtent="0 {nx} 0 {ny} 0 {nz}" Origin="{ox:.6f} {oy:.6f} {oz:.6f}" Spacing="{dx:.6f} {dy:.6f} {dz:.6f}">\n'
            f'    <Piece Extent="0 {nx} 0 {ny} 0 {nz}">\n'
            '      <CellData>\n'
            + "\n".join("        " + c for c in cell_arrays)
            + "\n      </CellData>\n"
            "    </Piece>\n"
            "  </ImageData>\n"
            "</VTKFile>\n"
        )
        return xml.encode("utf-8")


_DEFAULT_STORE: Optional[FieldArtifactStore] = None


def get_artifact_store() -> FieldArtifactStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = FieldArtifactStore()
    return _DEFAULT_STORE
