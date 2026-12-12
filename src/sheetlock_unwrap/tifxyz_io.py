"""Read, write, and inspect Volume Cartographer 3D (VC3D) tifxyz surface patches.

A VC3D tifxyz directory contains:
  - x.tif, y.tif, z.tif: float32 (H, W) arrays storing full-resolution voxel XYZ coordinates
  - mask.tif (optional): uint8 (H, W) validity mask (>0 valid)
  - meta.json (optional): metadata including `scale` (grid cells per voxel, e.g. [0.05, 0.05])

Invalid vertices are conventionally encoded with coordinate <= 0 (often -1.0) or non-finite values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile


@dataclass
class TifxyzPatch:
    """In-memory representation of a VC3D tifxyz quad surface."""

    name: str
    x: np.ndarray  # float32 (H, W)
    y: np.ndarray  # float32 (H, W)
    z: np.ndarray  # float32 (H, W)
    valid: np.ndarray  # bool (H, W)
    meta: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.float32)
        self.z = np.asarray(self.z, dtype=np.float32)
        if not (self.x.shape == self.y.shape == self.z.shape and self.x.ndim == 2):
            raise ValueError(
                f"tifxyz arrays must share 2D shape; got x={self.x.shape}, y={self.y.shape}, z={self.z.shape}"
            )
        self.valid = np.asarray(self.valid, dtype=bool)
        if self.valid.shape != self.x.shape:
            raise ValueError(f"valid mask shape {self.valid.shape} != {self.x.shape}")
        finite = np.isfinite(self.x) & np.isfinite(self.y) & np.isfinite(self.z)
        self.valid &= finite

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.x.shape[0]), int(self.x.shape[1])

    @property
    def points_xyz(self) -> np.ndarray:
        """Return (H, W, 3) float32 array in XYZ voxel order."""
        return np.stack([self.x, self.y, self.z], axis=-1)

    @property
    def points_zyx(self) -> np.ndarray:
        """Return (H, W, 3) float32 array in ZYX voxel order (spiral-fitting convention)."""
        return np.stack([self.z, self.y, self.x], axis=-1)

    def quad_valid_mask(self) -> np.ndarray:
        """Return (H-1, W-1) bool mask where all 4 quad corners are valid."""
        v = self.valid
        return v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]

    def quad_geometry(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute valid quad geometry in XYZ voxel coordinates.

        Returns:
            quad_rc: (Q, 2) int32 top-left grid indices (row, col)
            corners: (Q, 4, 3) float32 corners [p00, p01, p11, p10] in XYZ
            centroids: (Q, 3) float32 quad centroids in XYZ
            normals: (Q, 3) float32 unit normals (oriented by (p01-p00) x (p10-p00))
            radii: (Q,) float32 bounding sphere radii around each centroid
        """
        qmask = self.quad_valid_mask()
        rows, cols = np.nonzero(qmask)
        if len(rows) == 0:
            empty3 = np.empty((0, 3), dtype=np.float32)
            return (
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 4, 3), dtype=np.float32),
                empty3,
                empty3,
                np.empty((0,), dtype=np.float32),
            )
        pts = self.points_xyz
        p00 = pts[rows, cols]
        p01 = pts[rows, cols + 1]
        p11 = pts[rows + 1, cols + 1]
        p10 = pts[rows + 1, cols]
        corners = np.stack([p00, p01, p11, p10], axis=1)
        centroids = corners.mean(axis=1)

        # Diagonal cross product gives robust average normal of non-planar quad
        d1 = p11 - p00
        d2 = p10 - p01
        raw_n = np.cross(d1, d2)
        n_norm = np.linalg.norm(raw_n, axis=1, keepdims=True)
        valid_n = (n_norm[:, 0] > 1e-6)
        normals = np.zeros_like(raw_n, dtype=np.float32)
        normals[valid_n] = (raw_n[valid_n] / n_norm[valid_n]).astype(np.float32)

        radii = np.linalg.norm(corners - centroids[:, None, :], axis=2).max(axis=1).astype(np.float32)
        quad_rc = np.stack([rows, cols], axis=1).astype(np.int32)
        return quad_rc, corners, centroids, normals, radii

    def area_vx2(self) -> float:
        """Surface area in square full-resolution voxels."""
        _, corners, _, _, _ = self.quad_geometry()
        if len(corners) == 0:
            return 0.0
        p00, p01, p11, p10 = corners[:, 0], corners[:, 1], corners[:, 2], corners[:, 3]
        a1 = 0.5 * np.linalg.norm(np.cross(p01 - p00, p11 - p00), axis=1)
        a2 = 0.5 * np.linalg.norm(np.cross(p11 - p00, p10 - p00), axis=1)
        return float(a1.sum() + a2.sum())

    def area_cm2(self, voxel_size_um: float = 9.362) -> float:
        """Surface area in cm^2 given isotropic voxel size in microns."""
        vx_cm = voxel_size_um * 1e-4
        return self.area_vx2() * (vx_cm * vx_cm)

    def subset_by_vertex_mask(
        self,
        keep_mask: np.ndarray,
        new_name: str,
        tight_crop: bool = True,
        extra_meta: dict[str, Any] | None = None,
    ) -> TifxyzPatch:
        """Create a sub-patch retaining only vertices where keep_mask & self.valid."""
        km = np.asarray(keep_mask, dtype=bool) & self.valid
        if tight_crop and np.any(km):
            rs, cs = np.nonzero(km)
            r0, r1 = int(rs.min()), int(rs.max()) + 1
            c0, c1 = int(cs.min()), int(cs.max()) + 1
        else:
            r0, r1, c0, c1 = 0, self.x.shape[0], 0, self.x.shape[1]

        sub_valid = km[r0:r1, c0:c1].copy()
        sx = np.where(sub_valid, self.x[r0:r1, c0:c1], np.float32(-1.0))
        sy = np.where(sub_valid, self.y[r0:r1, c0:c1], np.float32(-1.0))
        sz = np.where(sub_valid, self.z[r0:r1, c0:c1], np.float32(-1.0))
        meta = dict(self.meta)
        meta["parent_patch"] = self.name
        meta["crop_rc_bounds"] = [r0, r1, c0, c1]
        if extra_meta:
            meta.update(extra_meta)
        sub_patch = TifxyzPatch(name=new_name, x=sx, y=sy, z=sz, valid=sub_valid, meta=meta)
        _refresh_geometry_meta(sub_patch)
        return sub_patch


def _refresh_geometry_meta(patch: TifxyzPatch) -> dict[str, Any]:
    """Recompute exact bbox, area_vx2, and area_cm2 (never preserving stale parent bounds/areas)."""
    area_vx2 = round(float(patch.area_vx2()), 2)
    patch.meta["area_vx2"] = area_vx2
    if np.any(patch.valid):
        pts = patch.points_xyz[patch.valid]
        lo = pts.min(axis=0).astype(float)
        hi = pts.max(axis=0).astype(float)
        patch.meta["bbox"] = [
            [round(float(lo[0]), 4), round(float(lo[1]), 4), round(float(lo[2]), 4)],
            [round(float(hi[0]), 4), round(float(hi[1]), 4), round(float(hi[2]), 4)],
        ]
    else:
        patch.meta.pop("bbox", None)
    um = patch.meta.get("voxel_size_um") or patch.meta.get("voxelsize")
    if isinstance(um, (int, float)) and not isinstance(um, bool) and np.isfinite(float(um)) and float(um) > 0:
        patch.meta["area_cm2"] = round(float(patch.area_cm2(float(um))), 6)
    else:
        patch.meta.pop("area_cm2", None)
    return patch.meta


def read_tifxyz(patch_dir: str | Path) -> TifxyzPatch:
    """Load a VC3D tifxyz patch directory."""
    root = Path(patch_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"tifxyz directory not found: {root}")
    x = tifffile.imread(root / "x.tif").astype(np.float32, copy=False)
    y = tifffile.imread(root / "y.tif").astype(np.float32, copy=False)
    z = tifffile.imread(root / "z.tif").astype(np.float32, copy=False)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0) & (y > 0) & (z > 0)
    mask_path = root / "mask.tif"
    if mask_path.is_file():
        mask = tifffile.imread(mask_path)
        valid &= mask > 0

    meta: dict[str, Any] = {}
    meta_path = root / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return TifxyzPatch(
        name=root.name,
        x=x,
        y=y,
        z=z,
        valid=valid,
        meta=meta,
        source_path=root,
    )


def write_tifxyz(patch: TifxyzPatch, out_dir: str | Path) -> Path:
    """Write a TifxyzPatch to a standard VC3D tifxyz directory."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    x_out = np.where(patch.valid, patch.x, np.float32(-1.0)).astype(np.float32)
    y_out = np.where(patch.valid, patch.y, np.float32(-1.0)).astype(np.float32)
    z_out = np.where(patch.valid, patch.z, np.float32(-1.0)).astype(np.float32)
    mask_out = (patch.valid.astype(np.uint8)) * np.uint8(255)

    tifffile.imwrite(root / "x.tif", x_out, compression="zlib")
    tifffile.imwrite(root / "y.tif", y_out, compression="zlib")
    tifffile.imwrite(root / "z.tif", z_out, compression="zlib")
    tifffile.imwrite(root / "mask.tif", mask_out, compression="zlib")

    meta = dict(_refresh_geometry_meta(patch))
    meta.setdefault("type", "seg")
    meta.setdefault("format", "tifxyz")
    meta.setdefault("scale", [0.05, 0.05])
    (root / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return root


def discover_tifxyz_dirs(root: str | Path) -> list[Path]:
    """Find all direct or nested tifxyz directories containing x.tif, y.tif, z.tif."""
    base = Path(root)
    if (base / "x.tif").is_file() and (base / "y.tif").is_file() and (base / "z.tif").is_file():
        return [base]
    found: list[Path] = []
    for x_path in sorted(base.rglob("x.tif")):
        p = x_path.parent
        if (p / "y.tif").is_file() and (p / "z.tif").is_file():
            found.append(p)
    return found
