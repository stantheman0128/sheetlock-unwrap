"""Multi-seed Merger-Safe Sheet Lock auto-unwrapper orchestrating VC3D `vc_grow_seg_from_seed`.

Works identically on:
  - Full scrolls (with umbilicus + lasagna)
  - Split scrolls without an umbilicus or lasagna field (e.g. PHerc. 0846B) that have ONLY surface
    predictions + normal grids and NO umbilicus or lasagna.

Workflow:
  1. Generate a spatial coverage-optimal grid of candidate seeds inside a target bounding box
     (or sampled directly from high-confidence recto voxels in a surface prediction volume).
  2. Maintain a coarse 3D spatial occupancy grid of already-grown sheets so seeds falling on an
     already-traced sheet are skipped automatically (avoiding redundant CPU work).
  3. Launch PR #2900's Merger-Safe Sheet Lock `vc_grow_seg_from_seed` for each uncovered seed
     with reproducible merger-lock JSON parameters, optional CT gap barrier, and per-seed time cap.
  4. Feed all grown patches directly into `run_holonomy_audit_and_crop` and
     `export_winding_inference_store` to yield clean `tifxyz` patches + `fit_spiral.py` rays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from .ct_snap import CTCalibrationConfig, calibrate_ct_gap_thresholds
from .tifxyz_io import TifxyzPatch, read_tifxyz


DEFAULT_MERGER_LOCK_PARAMS: dict[str, Any] = {
    "step_size": 20.0,
    "voxelsize": 9.362,
    "thread_limit": 4,
    "generations": 100,
    "min_area_cm": 0.0,
    "sdir_weight": 2.0,
    "straight_weight": 0.6,
    "merger_lock_enable": True,
    "merger_max_snap_dist": 3.0,
    "merger_max_seg_turn_deg": 16.0,
    "merger_max_bend_deg": 9.0,
    "merger_max_normal_jump_vx": 3.5,
    "merger_extrap_deadzone_vx": 1.0,
    "merger_extrap_weight": 1.0,
    "merger_ct_gap_enable": True,
    "merger_ct_sheet_min": 95.0,
    "merger_ct_gap_drop": 28.0,
    "merger_warmup_gens": 4,
}


def calibrate_merger_ct_thresholds(
    ct_u8: np.ndarray,
    *,
    cal_cfg: CTCalibrationConfig | None = None,
    fallback_sheet_min: float = float(DEFAULT_MERGER_LOCK_PARAMS["merger_ct_sheet_min"]),
    fallback_gap_drop: float = float(DEFAULT_MERGER_LOCK_PARAMS["merger_ct_gap_drop"]),
) -> dict[str, Any]:
    """Derive per-scan VC3D PR #2900 CT junction-guard thresholds from raw CT voxel percentiles.

    Eliminates fixed-uint8 cross-scan fragility (e.g. 116 keV vs 113 keV scans or rescaled
    dynamic ranges) by computing positive-affine-invariant `merger_ct_sheet_min` and
    `merger_ct_gap_drop` using `CTCalibrationConfig.for_junction_guard()`.

    Args:
        ct_u8: Arbitrary-shape CT intensity sample (e.g. a uint8/float32 subvolume crop).
        cal_cfg: Optional override for percentile settings (defaults to `for_junction_guard()`).
        fallback_sheet_min: Fallback `merger_ct_sheet_min` if input has insufficient samples/range.
        fallback_gap_drop: Fallback `merger_ct_gap_drop` if input has insufficient samples/range.

    Returns:
        Dictionary containing exact PR #2900 keys (`merger_ct_sheet_min`, `merger_ct_gap_drop`),
        calibration status, and diagnostic scan quantiles.
    """
    cfg = cal_cfg or CTCalibrationConfig.for_junction_guard()
    res = calibrate_ct_gap_thresholds(
        ct_u8,
        cfg,
        fallback_sheet_min=fallback_sheet_min,
        fallback_gap_drop=fallback_gap_drop,
    )
    pr2900 = res.to_pr2900_params()
    return {
        "merger_ct_sheet_min": pr2900["merger_ct_sheet_min"],
        "merger_ct_gap_drop": pr2900["merger_ct_gap_drop"],
        "calibrated": bool(res.calibrated),
        "fallback_reason": res.fallback_reason,
        "quantiles": {
            "p_low": round(float(res.p_low), 3),
            "p_sheet": round(float(res.p_sheet), 3),
            "p_median": round(float(res.p_median), 3),
            "p_high": round(float(res.p_high), 3),
            "iqr": round(float(res.iqr), 3),
            "span": round(float(res.span), 3),
            "n_samples": int(res.n_samples),
        },
    }


@dataclass
class AutoGrowConfig:
    """Configuration for multi-seed merger-safe growing."""

    vc_grow_bin: str = "vc_grow_seg_from_seed"
    volume_zarr: str = ""
    normal_grid_dir: str = ""
    surface_zarr: str = ""
    out_dir: str = "./auto_grow_out"
    omp_threads: int = 4
    seed_time_limit_s: int = 120
    occupancy_cell_vx: float = 24.0
    seed_min_spacing_vx: float = 80.0
    min_patch_area_cm2: float = 0.25
    voxel_size_um: float = 9.362
    rng_seed: int = 42
    bounds_xyz: tuple[int, int, int, int, int, int] | None = None  # x0,x1,y0,y1,z0,z1
    merger_params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_MERGER_LOCK_PARAMS))


class SpatialOccupancyGrid:
    """Sheet-aware 3D occupancy tracker that skips same-sheet seeds without blocking adjacent parallel wraps.

    For surface patches marked via `mark_patch`, stores local surface points and unit normals so
    `is_covered(x, y, z)` checks BOTH normal distance (`|dot(p - q, n_q)| <= normal_tol_vx`) and
    tangent distance (`<= tangent_tol_vx`), preventing a grown wrap from falsely skipping seeds on
    neighboring wraps ~10-14 vx away. Point-only marks (`mark_points_xyz`) retain coarse cell lookup.
    """

    def __init__(
        self,
        cell_size_vx: float = 24.0,
        *,
        normal_tol_vx: float = 5.0,
        tangent_tol_vx: float | None = None,
    ) -> None:
        self.cell_size = max(float(cell_size_vx), 1.0)
        self.normal_tol_vx = max(float(normal_tol_vx), 0.5)
        self.tangent_tol_vx = max(float(tangent_tol_vx if tangent_tol_vx is not None else self.cell_size), 1.0)
        self._occupied: set[tuple[int, int, int]] = set()
        self._point_only_cells: set[tuple[int, int, int]] = set()
        self._surface_cells: dict[tuple[int, int, int], list[tuple[np.ndarray, np.ndarray]]] = {}

    def _key(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        inv = 1.0 / self.cell_size
        return (int(np.floor(x * inv)), int(np.floor(y * inv)), int(np.floor(z * inv)))

    def mark_points_xyz(self, pts_xyz: np.ndarray, pad_cells: int = 0) -> None:
        if len(pts_xyz) == 0:
            return
        keys = np.floor(pts_xyz / self.cell_size).astype(np.int64)
        uniq = np.unique(keys, axis=0)
        for k in uniq:
            ix, iy, iz = int(k[0]), int(k[1]), int(k[2])
            if pad_cells <= 0:
                self._occupied.add((ix, iy, iz))
                self._point_only_cells.add((ix, iy, iz))
            else:
                for dx in range(-pad_cells, pad_cells + 1):
                    for dy in range(-pad_cells, pad_cells + 1):
                        for dz in range(-pad_cells, pad_cells + 1):
                            cell = (ix + dx, iy + dy, iz + dz)
                            self._occupied.add(cell)
                            self._point_only_cells.add(cell)

    def mark_patch(self, patch: TifxyzPatch, pad_cells: int = 0) -> None:
        _, _, centroids, normals, _ = patch.quad_geometry()
        if len(centroids) > 0:
            keys = np.floor(centroids / self.cell_size).astype(np.int64)
            for pt, nrm, k in zip(centroids, normals, keys):
                cell = (int(k[0]), int(k[1]), int(k[2]))
                self._occupied.add(cell)
                self._surface_cells.setdefault(cell, []).append(
                    (pt.astype(np.float32, copy=False), nrm.astype(np.float32, copy=False))
                )
            return
        # Fallback for degenerate patches with valid vertices but zero quads
        pts = patch.points_xyz[patch.valid]
        self.mark_points_xyz(pts, pad_cells=pad_cells)

    def is_covered(self, x: float, y: float, z: float) -> bool:
        key = self._key(x, y, z)
        if key in self._point_only_cells:
            return True
        if not self._surface_cells:
            return False
        p = np.array([float(x), float(y), float(z)], dtype=np.float32)
        search_r = max(self.tangent_tol_vx, self.normal_tol_vx)
        rad_cells = int(np.ceil(search_r / self.cell_size))
        tang_r2 = self.tangent_tol_vx * self.tangent_tol_vx
        ix, iy, iz = key
        for dx in range(-rad_cells, rad_cells + 1):
            for dy in range(-rad_cells, rad_cells + 1):
                for dz in range(-rad_cells, rad_cells + 1):
                    entries = self._surface_cells.get((ix + dx, iy + dy, iz + dz))
                    if not entries:
                        continue
                    for q, nq in entries:
                        diff = p - q
                        dn = abs(float(np.dot(diff, nq)))
                        if dn > self.normal_tol_vx:
                            continue
                        lat2 = float(np.dot(diff, diff)) - dn * dn
                        if lat2 <= tang_r2:
                            return True
        return False

    def __len__(self) -> int:
        return len(self._occupied)


def select_seeds_from_surface_mask(
    mask_zyx: np.ndarray,
    origin_zyx: tuple[int, int, int] = (0, 0, 0),
    scale: float = 1.0,
    min_spacing_vx: float = 80.0,
    max_seeds: int = 200,
    border_margin: int = 8,
) -> list[tuple[int, int, int]]:
    """Select well-spaced XYZ seed coordinates on positive recto surface voxels.

    Args:
        mask_zyx: 3D boolean or probability array (>0.5 treated as recto surface).
        origin_zyx: full-resolution ZYX offset of mask_zyx[0, 0, 0].
        scale: full-res voxels per array voxel (e.g. 1.0 for L0, 2.0 for L1).
        min_spacing_vx: minimum 3D Euclidean spacing between chosen seeds (full-res vx).
        max_seeds: upper bound on number of seeds returned.
        border_margin: exclude voxels within this array margin of the crop border.

    Returns:
        List of (x, y, z) integer full-resolution seed coordinates.
    """
    arr = np.asarray(mask_zyx)
    if arr.ndim != 3:
        raise ValueError(f"mask_zyx must be 3D, got shape {arr.shape}")
    d, h, w = arr.shape
    bm = max(0, min(border_margin, min(d, h, w) // 4))
    sub = arr[bm : d - bm, bm : h - bm, bm : w - bm]
    pos = np.argwhere(sub > 0.5) if np.issubdtype(arr.dtype, np.floating) else np.argwhere(sub > 0)
    if len(pos) == 0:
        return []

    # Shift back to full-res XYZ
    zyx = (pos.astype(np.float64) + bm) * float(scale) + np.asarray(origin_zyx, dtype=np.float64)[None, :]
    xyz = zyx[:, ::-1]

    # Deterministic strided ordering (spread across Z first, then Y, then X)
    if len(xyz) > 20_000:
        stride = max(1, len(xyz) // 20_000)
        xyz = xyz[::stride]

    min_sq = float(min_spacing_vx) ** 2
    chosen: list[np.ndarray] = []
    for pt in xyz:
        if len(chosen) >= max_seeds:
            break
        if chosen:
            diffs = np.asarray(chosen) - pt[None, :]
            if float(np.min(np.sum(diffs * diffs, axis=1))) < min_sq:
                continue
        chosen.append(pt)

    return [(int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in chosen]


def build_vc_grow_command(
    cfg: AutoGrowConfig,
    seed_xyz: tuple[int, int, int],
    params_json_path: Path,
    target_dir: Path,
    segment_name: str | None = None,
) -> list[str]:
    """Build the exact `vc_grow_seg_from_seed` command line verified on ScrollPrize/villa."""
    seg_name = segment_name or target_dir.name
    cmd = [
        cfg.vc_grow_bin,
        "-v", cfg.volume_zarr,
        "-t", str(target_dir),
        "--segment-name", seg_name,
        "-p", str(params_json_path),
        "-s", f"{float(seed_xyz[0]):.4f}", f"{float(seed_xyz[1]):.4f}", f"{float(seed_xyz[2]):.4f}",
        "--rng-seed", str(cfg.rng_seed),
    ]
    return cmd


def run_multi_seed_auto_grow(
    seeds_xyz: list[tuple[int, int, int]],
    cfg: AutoGrowConfig,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Grow merger-safe patches across a list of candidate seeds, skipping covered regions."""
    out_root = Path(cfg.out_dir)
    patches_dir = out_root / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    params = dict(DEFAULT_MERGER_LOCK_PARAMS)
    params.update(cfg.merger_params)
    params["thread_limit"] = int(cfg.omp_threads)
    params["voxelsize"] = float(cfg.voxel_size_um)
    if cfg.normal_grid_dir:
        params["normal_grid_path"] = cfg.normal_grid_dir
    if cfg.bounds_xyz is not None:
        x0, x1, y0, y1, z0, z1 = cfg.bounds_xyz
        params.update(
            {
                "x_min": int(x0),
                "x_max": int(x1),
                "y_min": int(y0),
                "y_max": int(y1),
                "z_min": int(z0),
                "z_max": int(z1),
            }
        )
    if cfg.seed_time_limit_s > 0:
        params["time_limit_s"] = int(cfg.seed_time_limit_s)
    params_path = out_root / "merger_lock_params.json"
    params_path.write_text(json.dumps(params, indent=2, sort_keys=True), encoding="utf-8")

    occupancy = SpatialOccupancyGrid(cell_size_vx=cfg.occupancy_cell_vx)
    # Pre-register any previously grown patches in patches_dir for resume safety
    existing_dirs = sorted(p.parent for p in patches_dir.rglob("x.tif"))
    for pdir in existing_dirs:
        try:
            occupancy.mark_patch(read_tifxyz(pdir))
        except Exception:
            continue

    records: list[dict[str, Any]] = []
    grown_count = 0
    skipped_covered = 0
    failed_count = 0
    total_area_cm2 = 0.0

    for idx, seed in enumerate(seeds_xyz):
        if occupancy.is_covered(seed[0], seed[1], seed[2]):
            skipped_covered += 1
            records.append({"seed_idx": idx, "seed_xyz": list(seed), "status": "skipped_covered"})
            continue

        seed_out = patches_dir / f"seed_{idx:04d}_{seed[0]}_{seed[1]}_{seed[2]}"
        cmd = build_vc_grow_command(cfg, seed, params_path, seed_out)
        if dry_run:
            records.append({"seed_idx": idx, "seed_xyz": list(seed), "status": "dry_run", "cmd": cmd})
            occupancy.mark_points_xyz(np.array([seed], dtype=np.float32))
            continue

        seed_out.mkdir(parents=True, exist_ok=True)
        env = dict(**__import__("os").environ, OMP_NUM_THREADS=str(cfg.omp_threads))
        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        elapsed = round(time.monotonic() - t0, 2)

        produced = sorted(p.parent for p in seed_out.rglob("x.tif"))
        if proc.returncode != 0 or not produced:
            failed_count += 1
            records.append(
                {
                    "seed_idx": idx,
                    "seed_xyz": list(seed),
                    "status": "failed",
                    "returncode": proc.returncode,
                    "elapsed_s": elapsed,
                    "stderr_tail": proc.stderr[-400:],
                }
            )
            continue

        patch = read_tifxyz(produced[0])
        area = patch.area_cm2(cfg.voxel_size_um)
        occupancy.mark_patch(patch)
        if area >= cfg.min_patch_area_cm2:
            grown_count += 1
            total_area_cm2 += area
            status = "grown"
        else:
            status = "too_small"
        records.append(
            {
                "seed_idx": idx,
                "seed_xyz": list(seed),
                "status": status,
                "patch_dir": str(produced[0]),
                "area_cm2": round(area, 4),
                "elapsed_s": elapsed,
            }
        )

    summary = {
        "num_candidate_seeds": len(seeds_xyz),
        "grown_patches": grown_count,
        "skipped_covered": skipped_covered,
        "failed": failed_count,
        "total_grown_area_cm2": round(total_area_cm2, 3),
        "occupied_cells": len(occupancy),
        "records": records,
    }
    (out_root / "auto_grow_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
