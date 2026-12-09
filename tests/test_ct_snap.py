"""Tests for Non-Colliding CT Label Snapping (`sheetlock_unwrap.ct_snap`).

Verifies both core guarantees:
  1. Drifted mesh vertices (+2.0 vx off true CT papyrus peak) snap accurately back onto the
     physical CT ridge with high CT intensity gain.
  2. Two tightly compressed sheets (one brighter neighbor only 6 vx away across a dark air
     valley!) NEVER collapse onto each other — zero collisions guaranteed!
"""

from __future__ import annotations

import numpy as np

from sheetlock_unwrap.ct_snap import (
    CTSnapConfig,
    make_numpy_ct_sampler,
    make_zarr_ct_sampler,
    snap_patches_non_colliding,
)
from sheetlock_unwrap.tifxyz_io import TifxyzPatch


def _make_flat_patch(name: str, y_const: float, n_u: int = 16, n_v: int = 16) -> TifxyzPatch:
    zs = np.linspace(12.0, 52.0, n_u, dtype=np.float32)
    xs = np.linspace(12.0, 52.0, n_v, dtype=np.float32)
    zg, xg = np.meshgrid(zs, xs, indexing="ij")
    yg = np.full_like(xg, y_const, dtype=np.float32)
    return TifxyzPatch(name=name, x=xg, y=yg, z=zg, valid=np.ones_like(xg, dtype=bool))


def test_ct_snap_recovers_drifted_sheet_without_neighbor_collapse():
    # Build 64x64x64 CT volume with two parallel sheets:
    #   Sheet A true peak at y = 26.0 (moderate brightness 120)
    #   Dark air valley at y = 29.5 (intensity 25)
    #   Sheet B true peak at y = 33.0 (VERY bright 220 -> naive snapper collapses Sheet A onto B!)
    d, h, w = 64, 64, 64
    yy = np.arange(h, dtype=np.float32)[None, :, None]
    ct = np.full((d, h, w), 25.0, dtype=np.float32)
    ct = np.maximum(ct, 25.0 + 95.0 * np.exp(-0.5 * ((yy - 26.0) / 1.1) ** 2))
    ct = np.maximum(ct, 25.0 + 195.0 * np.exp(-0.5 * ((yy - 33.0) / 1.1) ** 2))

    # Start Sheet A drifted by +2.0 vx (at y=28.0, closer to bright Sheet B than its own peak!)
    # Start Sheet B slightly drifted by +1.0 vx (at y=34.0)
    patch_a = _make_flat_patch("sheet_a", y_const=28.0)
    patch_b = _make_flat_patch("sheet_b", y_const=34.0)

    sampler = make_numpy_ct_sampler(ct)
    cfg = CTSnapConfig(
        max_snap_vx=4.0,
        min_sheet_gap_vx=4.0,
        ct_gap_drop=25.0,
        ct_min_sheet_intensity=50.0,
        smooth_iters=6,
    )
    snapped, stats = snap_patches_non_colliding([patch_a, patch_b], sampler, cfg)
    sa, sb = snapped[0], snapped[1]

    ya_med = float(np.median(sa.y[sa.valid]))
    yb_med = float(np.median(sb.y[sb.valid]))

    # Sheet A must snap DOWN onto its true peak y=26.0, NOT jump UP onto brighter Sheet B (y=33.0)!
    assert abs(ya_med - 26.0) < 0.6, f"Sheet A failed to snap to 26.0 (got {ya_med:.2f})"
    assert abs(yb_med - 33.0) < 0.6, f"Sheet B failed to snap to 33.0 (got {yb_med:.2f})"
    # Strictly non-colliding separation preserved (>= 6.0 vx)
    assert (yb_med - ya_med) >= 6.0
    assert stats[0].ct_gain > 30.0
    assert stats[1].ct_gain > 20.0
    assert stats[0].vertices_clamped_by_neighbor > 0


def test_chunked_zarr_ct_sampler_matches_dense_trilinear_across_chunk_boundaries():
    rng = np.random.default_rng(7)
    vol = rng.integers(0, 255, size=(40, 40, 40), dtype=np.uint8)

    class _FakeChunkedZarr:
        shape = vol.shape
        chunks = (16, 16, 16)
        def __getitem__(self, slc):
            return vol[slc]

    dense = make_numpy_ct_sampler(vol)
    chunked = make_zarr_ct_sampler(_FakeChunkedZarr(), max_cached_chunks=4)
    pts = rng.uniform(0.0, 38.9, size=(500, 3)).astype(np.float32)
    # Explicitly test exact chunk boundaries (15.5, 16.0, 31.5)
    pts[0] = [15.5, 15.5, 15.5]
    pts[1] = [16.0, 31.5, 15.8]
    v_dense = dense(pts)
    v_chunk = chunked(pts)
    assert np.max(np.abs(v_dense - v_chunk)) < 1e-4
