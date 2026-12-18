"""Black-box tests for Step 1 Air-Gap Face Census (`sheetlock_unwrap.air_gap_census`)."""

from __future__ import annotations

import sys

import numpy as np

from sheetlock_unwrap.air_gap_census import (
    AirGapCandidate,
    AirGapConfig,
    detect_air_papyrus_crossings,
    peel_single_face,
    scan_air_gap_census,
)


def test_detect_air_papyrus_crossings_air_gap_rule_and_subvoxel() -> None:
    """Requires >=2 air voxels < t_air (92) before papyrus >= t_sheet (100), with sub-voxel depth."""
    d, h, w = 32, 32, 32
    slab = np.full((d, h, w), 35.0, dtype=np.float32)

    # Left half (x < 16): clean air-gapped sheet at k=10->11 (70 -> 130 => 10.5) and second sheet at k=22
    slab[10, :, :16] = 70.0
    slab[11:15, :, :16] = 130.0
    slab[15:21, :, :16] = 40.0
    slab[21, :, :16] = 80.0
    slab[22:26, :, :16] = 140.0

    # Right half (x >= 16): crushed sheet with only 1 air voxel < 92 before k=11 (k=9 is 95 >= 92!)
    slab[0:10, :, 16:] = 105.0
    slab[9, :, 16:] = 95.0
    slab[10, :, 16:] = 80.0  # only 1 voxel < 92 immediately preceding k=11
    slab[11:16, :, 16:] = 140.0

    air_to_pap, pap_to_air = detect_air_papyrus_crossings(
        slab, t_sheet=100.0, t_air=92.0, n_air=2, sigma_lat=0.5
    )

    assert air_to_pap.dtype == np.float32
    assert air_to_pap.ndim == 3 and air_to_pap.shape[1:] == (h, w)
    assert pap_to_air.shape[1:] == (h, w)

    # Interior of left half must detect both crossings sorted ascending, first near 10.5
    c0 = float(air_to_pap[0, 16, 6])
    c1 = float(air_to_pap[1, 16, 6])
    assert 10.1 <= c0 <= 10.9, f"Expected sub-voxel crossing near 10.5, got {c0}"
    assert 21.0 <= c1 <= 22.0, f"Expected second crossing near 21.33, got {c1}"
    assert c0 < c1

    # Interior of right half has only 1 voxel < 92 before k=11 -> rejected!
    assert np.isnan(air_to_pap[0, 16, 26])


def test_peel_single_face_locks_to_one_sheet_and_respects_allow_mask() -> None:
    """Seeded peeling tracks a single smooth layer without jumping to an adjacent sheet."""
    h, w = 40, 40
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    crossings = np.full((2, h, w), np.nan, dtype=np.float32)
    layer0 = 10.0 + 0.05 * xx + 0.02 * yy
    layer1 = 18.0 + 0.05 * xx + 0.02 * yy
    crossings[0] = layer0
    crossings[1] = layer1

    seed_y, seed_x = 20, 20
    height_hw, reached = peel_single_face(
        crossings, (seed_y, seed_x, float(layer0[seed_y, seed_x])), tol=2.0
    )
    assert reached.dtype == bool
    assert int(np.count_nonzero(reached)) == h * w
    assert float(np.nanmax(np.abs(height_hw[reached] - layer0[reached]))) < 0.25

    allow = np.ones((h, w), dtype=bool)
    allow[:, 28:] = False
    _, reached_masked = peel_single_face(
        crossings, (seed_y, seed_x, float(layer0[seed_y, seed_x])), tol=2.0, allow_mask=allow
    )
    assert not np.any(reached_masked[:, 28:])
    assert np.any(reached_masked[:, :28])


def test_scan_air_gap_census_ranks_candidates_and_filters_small_fragments() -> None:
    """Filters regions < min_area_cm2 (4.0 cm^2) and ranks cleaner open-air face higher."""
    # Scale 1 voxel = 500 um (0.05 cm) -> 1 px^2 = 0.0025 cm^2; 4.0 cm^2 = 1600 px^2.
    d, h, w = 48, 120, 120
    rng = np.random.default_rng(123)
    vol = np.full((d, h, w), 35.0, dtype=np.float32)

    # Candidate A (clean, large: 50x50 = 2500 px^2 = 6.25 cm^2 >= 4.0 cm^2)
    vol[10:15, 5:55, 5:55] = 175.0
    # Candidate B (also >= 4.0 cm^2: 45x45 = 2025 px^2 = 5.06 cm^2, noisier/lower CT, shallower gap)
    vol[27:29, 65:110, 65:110] = 65.0  # narrow gap buffer
    vol[29:33, 65:110, 65:110] = np.clip(
        118.0 + rng.normal(0.0, 14.0, size=(4, 45, 45)), 95.0, 160.0
    ).astype(np.float32)
    # Tiny fragment C (16x16 = 256 px^2 = 0.64 cm^2 < 4.0 cm^2 -> must be filtered out)
    vol[38:42, 10:26, 80:96] = 180.0

    cfg = AirGapConfig(
        t_sheet=100.0,
        t_air=92.0,
        n_air=2,
        auto_calibrate_ct=False,
        sigma_lat=1.0,
        peel_stride=2,
        min_area_cm2=4.0,
        voxel_size_um=500.0,
        radial_inner_frac=(0.0, 1.0),
    )
    candidates = scan_air_gap_census(vol, cfg=cfg)

    assert len(candidates) >= 2
    assert all(isinstance(c, AirGapCandidate) for c in candidates)
    assert all(c.area_cm2 >= 4.0 for c in candidates)
    scores = [c.cleanliness_score for c in candidates]
    assert scores == sorted(scores, reverse=True)

    # Top-ranked candidate should correspond to clean bright Candidate A (lower z / left-top quadrant)
    top = candidates[0]
    assert top.mean_papyrus_ct > 140.0
    assert top.center_xyz[0] < 60.0 and top.center_xyz[1] < 60.0


def test_scan_air_gap_census_lazy_zarr_dispatch_without_zarr(monkeypatch) -> None:
    """ndarray and callable/sliceable CT readers work even when `zarr` is unavailable."""
    monkeypatch.setitem(sys.modules, "zarr", None)

    d, h, w = 28, 80, 80
    vol = np.full((d, h, w), 32.0, dtype=np.float32)
    vol[10:15, 10:65, 10:65] = 165.0

    class _DuckReader:
        shape = vol.shape
        chunks = (14, 40, 40)

        def __getitem__(self, slc):
            return vol[slc]

    cfg = AirGapConfig(
        t_sheet=100.0,
        t_air=92.0,
        n_air=2,
        auto_calibrate_ct=False,
        sigma_lat=1.0,
        min_area_cm2=4.0,
        voxel_size_um=500.0,
        radial_inner_frac=(0.0, 1.0),
    )
    cands_np = scan_air_gap_census(vol, cfg=cfg)
    cands_duck = scan_air_gap_census(_DuckReader(), cfg=cfg)
    assert len(cands_np) >= 1
    assert len(cands_duck) == len(cands_np)
    assert abs(cands_duck[0].area_cm2 - cands_np[0].area_cm2) < 1e-3
