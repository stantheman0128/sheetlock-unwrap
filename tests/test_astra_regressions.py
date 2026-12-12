"""Regression tests closing all 4 geometry/metadata issues found in independent audit (07-sheetlock.md)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from sheetlock_unwrap.auto_seed_grow import SpatialOccupancyGrid
from sheetlock_unwrap.ct_snap import CTSnapConfig, snap_patches_non_colliding
from sheetlock_unwrap.ray_holonomy import HolonomyConfig, run_holonomy_audit_and_crop
from sheetlock_unwrap.tifxyz_io import TifxyzPatch, read_tifxyz, write_tifxyz


def _make_flat_patch(name: str, z_val: float, nx: int = 12, ny: int = 12, step: float = 10.0, tilt_x: float = 0.0) -> TifxyzPatch:
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    x = 100.0 + xx * step
    y = 100.0 + yy * step
    z = np.full_like(x, z_val) + tilt_x * (x - 100.0)
    return TifxyzPatch(
        name=name,
        x=x,
        y=y,
        z=z,
        valid=np.ones((ny, nx), dtype=bool),
        meta={"voxel_size_um": 9.362},
    )


def test_ct_snap_symmetric_gap_zero_collisions_parallel_and_curved() -> None:
    """Two opposing sheets 6 vx apart pulled toward midpoint must keep >= 4.0 vx clearance (0 collisions)."""
    p_lo = _make_flat_patch("lo", z_val=50.0, nx=10, ny=10, step=8.0)
    p_hi = _make_flat_patch("hi", z_val=56.0, nx=10, ny=10, step=8.0)
    # Add gentle curvature to verify post-snap backoff holds on non-planar pairs too
    p_lo.z = p_lo.z + 1.5 * np.sin((p_lo.x - 100.0) / 30.0)
    p_hi.z = p_hi.z + 1.5 * np.sin((p_hi.x - 100.0) / 30.0)

    # Synthetic CT bright ridge dead-center between the two sheets (z_mid) trying to pull both sheets together!
    def ct_mid_pull(pts_xyz: np.ndarray) -> np.ndarray:
        z_mid = 53.0 + 1.5 * np.sin((pts_xyz[:, 0] - 100.0) / 30.0)
        return (200.0 * np.exp(-0.5 * ((pts_xyz[:, 2] - z_mid) / 2.2) ** 2)).astype(np.float32)

    cfg = CTSnapConfig(max_snap_vx=4.0, min_sheet_gap_vx=4.0, ct_gap_drop=250.0)
    snapped, _ = snap_patches_non_colliding([p_lo, p_hi], ct_mid_pull, cfg)
    pts0 = snapped[0].points_xyz[snapped[0].valid]
    pts1 = snapped[1].points_xyz[snapped[1].valid]
    dists, _ = cKDTree(pts1).query(pts0, k=1)
    violations = int(np.count_nonzero(dists < cfg.min_sheet_gap_vx - 1e-3))
    assert violations == 0, f"Expected 0 gap violations, got {violations} (min_dist={dists.min():.4f})"


def test_tifxyz_crop_and_write_recomputes_bbox_and_area_cm2(tmp_path: Path) -> None:
    """Cropping a patch must recompute bbox and area_cm2 rather than copying stale parent metadata."""
    p = _make_flat_patch("parent", z_val=50.0, nx=12, ny=12, step=10.0)
    p.meta["area_cm2"] = round(p.area_cm2(9.362), 6)
    p.meta["bbox"] = [[100.0, 100.0, 50.0], [210.0, 210.0, 50.0]]
    keep = np.zeros(p.shape, dtype=bool)
    keep[:6, :6] = True
    sub = p.subset_by_vertex_mask(keep, new_name="child", tight_crop=True)
    assert sub.meta["area_cm2"] < p.meta["area_cm2"] * 0.35
    assert abs(sub.meta["bbox"][1][0] - 150.0) < 1e-3
    assert abs(sub.meta["bbox"][1][1] - 150.0) < 1e-3

    out = write_tifxyz(sub, tmp_path / "child")
    disk_meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert abs(disk_meta["area_cm2"] - sub.area_cm2(9.362)) < 1e-5
    assert abs(disk_meta["bbox"][1][0] - 150.0) < 1e-3

    # Without voxel size in meta, stale parent area_cm2 must be dropped instead of kept stale
    p_no_um = _make_flat_patch("parent_no_um", z_val=50.0, nx=12, ny=12, step=10.0)
    p_no_um.meta = {"area_cm2": 99.99}
    sub2 = p_no_um.subset_by_vertex_mask(keep, new_name="child2", tight_crop=True)
    assert "area_cm2" not in sub2.meta


def test_ray_holonomy_distinguishes_insufficient_overlap_and_reports_area() -> None:
    """Isolated single patch (0 tested pairs) must report insufficient_overlap, NOT holonomy_certified=True."""
    single = _make_flat_patch("isolated", z_val=100.0, nx=14, ny=14, step=10.0)
    clean, _, rep = run_holonomy_audit_and_crop([single], HolonomyConfig(ray_spacing_vx=30.0))
    assert len(clean) == 1
    assert clean[0].meta["holonomy_status"] == "insufficient_overlap"
    assert clean[0].meta["holonomy_certified"] is False
    assert clean[0].meta["holonomy_tested_pairs"] == 0
    assert rep.input_area_vx2 > 0.0 and rep.retained_area_fraction > 0.99

    # Two cleanly stacked parallel wraps with shared rays must certify as certified_consistent
    p1 = _make_flat_patch("w1", z_val=100.0, nx=14, ny=14, step=10.0)
    p2 = _make_flat_patch("w2", z_val=112.0, nx=14, ny=14, step=10.0)
    clean2, _, rep2 = run_holonomy_audit_and_crop([p1, p2], HolonomyConfig(ray_spacing_vx=30.0))
    assert len(clean2) == 2 and rep2.final_inconsistent_pairs == 0
    assert all(p.meta["holonomy_status"] == "certified_consistent" and p.meta["holonomy_certified"] is True for p in clean2)


def test_spatial_occupancy_grid_does_not_skip_adjacent_parallel_wrap() -> None:
    """Parallel wrap 12 vx away must yield 0/24 false seed skips while same-sheet seeds are 24/24 skipped."""
    sheet_a = _make_flat_patch("wrap_a", z_val=100.0, nx=14, ny=14, step=10.0)
    grid = SpatialOccupancyGrid(cell_size_vx=24.0, normal_tol_vx=5.0)
    grid.mark_patch(sheet_a)

    xs = np.linspace(115.0, 215.0, 6)
    ys = np.linspace(115.0, 215.0, 4)
    same_sheet_skipped = 0
    adj_wrap_false_skips = 0
    for x in xs:
        for y in ys:
            if grid.is_covered(float(x), float(y), 100.5):
                same_sheet_skipped += 1
            if grid.is_covered(float(x), float(y), 112.0):
                adj_wrap_false_skips += 1

    assert same_sheet_skipped == 24, f"Expected 24/24 same-sheet skips, got {same_sheet_skipped}"
    assert adj_wrap_false_skips == 0, f"Expected 0/24 adjacent-wrap false skips, got {adj_wrap_false_skips}"
