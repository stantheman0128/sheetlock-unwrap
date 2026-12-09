"""Tests for multi-seed merger-safe auto-unwrapper orchestration."""

from __future__ import annotations

import json
import numpy as np

from sheetlock_unwrap.auto_seed_grow import (
    AutoGrowConfig,
    SpatialOccupancyGrid,
    run_multi_seed_auto_grow,
    select_seeds_from_surface_mask,
)


def test_select_seeds_respects_spacing_scale_and_border():
    mask = np.zeros((40, 40, 40), dtype=np.float32)
    mask[:, 10:30, 10:30] = 1.0
    seeds = select_seeds_from_surface_mask(
        mask,
        origin_zyx=(1000, 2000, 3000),
        scale=2.0,
        min_spacing_vx=30.0,
        max_seeds=20,
        border_margin=4,
    )
    assert len(seeds) >= 4
    arr = np.asarray(seeds, dtype=np.float64)
    # Check pairwise spacing >= 29.0 vx (allowing integer rounding)
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            assert float(np.linalg.norm(arr[i] - arr[j])) >= 28.5
    # Verify origin shift applied (XYZ order!)
    assert np.all(arr[:, 0] >= 3000)
    assert np.all(arr[:, 1] >= 2000)
    assert np.all(arr[:, 2] >= 1000)


def test_occupancy_grid_and_dry_run_orchestration(tmp_path):
    occ = SpatialOccupancyGrid(cell_size_vx=20.0)
    occ.mark_points_xyz(np.array([[105.0, 205.0, 305.0]], dtype=np.float32))
    assert occ.is_covered(112.0, 218.0, 301.0)
    assert not occ.is_covered(140.0, 205.0, 305.0)

    cfg = AutoGrowConfig(
        vc_grow_bin="/opt/vc/vc_grow_seg_from_seed",
        volume_zarr="s3://bucket/vol.zarr/0",
        normal_grid_dir="/data/ngrids",
        out_dir=str(tmp_path / "run"),
        occupancy_cell_vx=20.0,
        seed_time_limit_s=90,
        bounds_xyz=(0, 1000, 0, 1000, 0, 1000),
    )
    seeds = [(100, 200, 300), (105, 205, 305), (500, 500, 500)]
    summary = run_multi_seed_auto_grow(seeds, cfg, dry_run=True)
    # Second seed falls in same 20-vx cell as first -> skipped!
    assert summary["skipped_covered"] == 1
    assert summary["num_candidate_seeds"] == 3
    params = json.loads((tmp_path / "run" / "merger_lock_params.json").read_text(encoding="utf-8"))
    assert params["merger_lock_enable"] is True
    assert params["merger_ct_gap_enable"] is True
    assert params["time_limit_s"] == 90
