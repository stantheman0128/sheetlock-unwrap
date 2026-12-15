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


def test_ct_snap_preserves_zero_quad_folds_on_high_curvature():
    from sheetlock_unwrap.ray_holonomy import HolonomyConfig, audit_patch_geometry

    # Tightly spaced curved grid (2.5 vx spacing) where alternating bright CT peaks at y +- 4 vx
    # pull adjacent vertices in opposite directions — creating real quad folds without damping.
    n_u, n_v = 18, 18
    zs = np.linspace(12.0, 12.0 + 2.5 * (n_u - 1), n_u, dtype=np.float32)
    xs = np.linspace(12.0, 12.0 + 2.5 * (n_v - 1), n_v, dtype=np.float32)
    zg, xg = np.meshgrid(zs, xs, indexing="ij")
    yg = 32.0 + 3.0 * np.sin((xg - 12.0) / 14.0)
    patch = TifxyzPatch(
        name="curved_sheet",
        x=xg.astype(np.float32),
        y=yg.astype(np.float32),
        z=zg.astype(np.float32),
        valid=np.ones((n_u, n_v), dtype=bool),
    )

    hcfg = HolonomyConfig(max_fold_deg=45.0)
    audit_before = audit_patch_geometry(patch, hcfg)
    assert audit_before.bad_fold_quads == 0
    assert audit_before.self_intersect_quads == 0

    # Synthetic CT volume: smooth sheet slightly shifted by +1.5 vx, plus a sharp local
    # alternating step dipole (-4 vx on left half of a localized spot, +4 vx on right half).
    d, h, w = 72, 72, 72
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    base_y = 32.0 + 3.0 * np.sin((xx - 12.0) / 14.0) + 1.5
    step_sign = np.where(((xx >= 26.0) & (xx <= 30.0) & (zz >= 26.0) & (zz <= 34.0)), -4.0, 0.0)
    step_sign = np.where(((xx > 30.0) & (xx <= 35.0) & (zz >= 26.0) & (zz <= 34.0)), 4.0, step_sign)
    peak_y = base_y + step_sign
    ct = 25.0 + 185.0 * np.exp(-0.5 * ((yy - peak_y) / 1.0) ** 2)
    sampler = make_numpy_ct_sampler(ct)

    # Confirm the unguarded mode actually creates quad folds on this adversarial geometry
    cfg_raw = CTSnapConfig(
        max_snap_vx=4.0,
        ct_gap_drop=200.0,
        smooth_iters=1,
        displacement_prior_weight=0.05,
        preserve_quad_folds=False,
    )
    snapped_raw, _ = snap_patches_non_colliding([patch], sampler, cfg_raw)
    audit_raw = audit_patch_geometry(snapped_raw[0], hcfg)
    assert audit_raw.bad_fold_quads > 0, "Synthetic stress test must induce folds when guard is off"

    # Now verify default fold-safe snapping preserves 0 folds & 0 self-intersections with positive CT gain
    cfg_safe = CTSnapConfig(
        max_snap_vx=4.0,
        ct_gap_drop=200.0,
        smooth_iters=1,
        displacement_prior_weight=0.05,
        preserve_quad_folds=True,
        max_fold_deg=45.0,
    )
    snapped_safe, stats_safe = snap_patches_non_colliding([patch], sampler, cfg_safe)
    audit_safe = audit_patch_geometry(snapped_safe[0], hcfg)
    assert audit_safe.bad_fold_quads == 0, f"Expected 0 folds, got {audit_safe.bad_fold_quads}"
    assert audit_safe.self_intersect_quads == 0
    assert stats_safe[0].vertices_damped_for_folds > 0
    assert stats_safe[0].ct_gain > 10.0
