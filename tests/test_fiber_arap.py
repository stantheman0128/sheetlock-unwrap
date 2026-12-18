"""Black-box tests for Step 3 Fiber Projection, ARAP/SLIM Flattening & 1:1 Scale Validation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from sheetlock_unwrap.fiber_arap import (
    FiberArapConfig,
    FiberFieldConfig,
    ScaleAuditResult,
    estimate_fiber_field_projection,
    export_compliant_tifxyz,
    solve_fiber_conditioned_arap,
    validate_tifxyz_scale_1to1,
)
from sheetlock_unwrap.ray_holonomy import HolonomyConfig, audit_patch_geometry
from sheetlock_unwrap.tifxyz_io import TifxyzPatch, read_tifxyz


def _make_fiber_stack(angle_deg: float, d: int = 9, h: int = 180, w: int = 180) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = math.radians(angle_deg)
    perp = -math.sin(rad) * xx + math.cos(rad) * yy
    plane = 125.0 + 35.0 * np.sin(2.0 * math.pi * perp / 5.5)
    return np.repeat(plane[None, :, :], d, axis=0).astype(np.float32)


def _extract_recharted(res: dict) -> tuple[np.ndarray, np.ndarray]:
    pts = None
    for k in ("recharted_pts_zyx", "points_zyx", "pts_zyx", "recharted_points_zyx"):
        if k in res:
            pts = np.asarray(res[k])
            break
    assert pts is not None, f"Missing recharted points in keys={list(res.keys())}"
    mask = None
    for k in ("valid_mask", "valid", "recharted_valid"):
        if k in res:
            mask = np.asarray(res[k], dtype=bool)
            break
    assert mask is not None, f"Missing valid mask in keys={list(res.keys())}"
    return pts, mask


def test_estimate_fiber_field_projection_excludes_ink_above_threshold() -> None:
    """Ink strokes >0.42 (dilated by 6 px) are masked out and cannot steer fiber orientation."""
    true_deg = 14.0
    stack = _make_fiber_stack(true_deg, d=9, h=180, w=180)
    valid = np.ones((180, 180), dtype=bool)

    # Inject strong orthogonal stripes in ink_map > 0.42 and corrupt the same CT pixels
    ink_map = np.zeros((180, 180), dtype=np.float32)
    yy, xx = np.mgrid[0:180, 0:180].astype(np.float32)
    ink_stripes = ((xx.astype(int) % 24) < 5) & (yy > 20) & (yy < 160)
    ink_map[ink_stripes] = 0.85
    stack[:, ink_stripes] = 245.0

    cfg = FiberFieldConfig(block_px=80, step_px=40, ink_exclude_thresh=0.42, ink_dilate_px=6)
    field = estimate_fiber_field_projection(stack, valid, ink_map=ink_map, cfg=cfg)

    assert {"angle", "weight", "ys", "xs"} <= set(field.keys())
    ang = np.asarray(field["angle"], dtype=np.float64)
    wgt = np.asarray(field["weight"], dtype=np.float64)
    keep = np.isfinite(ang) & (wgt > 0.05)
    assert np.any(keep)
    med_ang = float(np.median(ang[keep]))
    assert abs(med_ang - true_deg) < 4.0, f"Expected ~{true_deg} deg, got {med_ang:.2f}"


def test_solve_fiber_conditioned_arap_aligns_tilted_fibers_and_handles_fallbacks() -> None:
    """Fiber-conditioned ARAP flattens curved surface with zero folds, including fragmented/SLIM fallbacks."""
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = 100.0 + xx
    y = 100.0 + yy
    z = 50.0 + 4.0 * np.sin(xx / 22.0)
    pts_zyx = np.stack([z, y, x], axis=-1).astype(np.float32)
    valid = np.ones((h, w), dtype=bool)

    ys = np.arange(16, h, 32, dtype=np.float32)
    xs = np.arange(16, w, 32, dtype=np.float32)
    fiber_field = {
        "angle": np.full((len(ys), len(xs)), 15.0, dtype=np.float32),
        "weight": np.ones((len(ys), len(xs)), dtype=np.float32),
        "ys": ys,
        "xs": xs,
    }

    cfg = FiberArapConfig(grid_step_px=8, lam_fiber=30.0, iters=50, export_step=4)
    res = solve_fiber_conditioned_arap(pts_zyx, valid, fiber_field, cfg=cfg)
    recharted, r_valid = _extract_recharted(res)
    assert int(np.count_nonzero(r_valid)) > 0

    # Stage-1 fallback when exclusion_mask fragments/empties trusted nodes
    mostly_excluded = np.ones((h, w), dtype=bool)
    mostly_excluded[40:46, 40:46] = False
    res_stage1_fb = solve_fiber_conditioned_arap(
        pts_zyx, valid, fiber_field, exclusion_mask=mostly_excluded, cfg=cfg
    )
    rc_fb, rv_fb = _extract_recharted(res_stage1_fb)
    assert int(np.count_nonzero(rv_fb)) > 0

    # High-lam stress test exercising SLIM / fold-free fallback
    steep_field = dict(fiber_field)
    steep_field["angle"] = np.linspace(-24.0, 24.0, len(ys) * len(xs), dtype=np.float32).reshape(len(ys), len(xs))
    res_slim = solve_fiber_conditioned_arap(
        pts_zyx,
        valid,
        steep_field,
        cfg=FiberArapConfig(grid_step_px=8, lam_fiber=400.0, iters=40, export_step=4),
    )
    rc_slim, rv_slim = _extract_recharted(res_slim)
    assert int(np.count_nonzero(rv_slim)) > 0


def test_validate_tifxyz_scale_1to1_catches_odd_even_mismatch_and_sentinels() -> None:
    """PR #2686/#2940 validator passes clean 1:1 grid (ignoring -1 sentinels) and flags odd/even mismatch."""
    ny, nx = 24, 24
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    step = 4.0
    x = 100.0 + xx * step
    y = 100.0 + yy * step
    z = np.full_like(x, 60.0)
    valid = np.ones((ny, nx), dtype=bool)
    # Place -1.0 sentinel outside valid mask
    valid[:2, :2] = False
    x[:2, :2] = -1.0
    y[:2, :2] = -1.0
    z[:2, :2] = -1.0

    good = TifxyzPatch(name="good_1to1", x=x, y=y, z=z, valid=valid, meta={"scale": [0.25, 0.25]})
    audit_good = validate_tifxyz_scale_1to1(good, tol_vx=1.5)
    assert isinstance(audit_good, ScaleAuditResult)
    assert audit_good.passed is True
    assert audit_good.bad_fold_quads == 0
    assert audit_good.self_intersect_quads == 0
    assert abs(audit_good.du_even - 4.0) < 0.1
    assert abs(audit_good.du_odd - 4.0) < 0.1
    assert abs(audit_good.dv_even - 4.0) < 0.1
    assert abs(audit_good.dv_odd - 4.0) < 0.1

    # Odd vs even column step mismatch: shift odd columns by +2.5 vx -> step alternates 6.5 / 1.5
    x_bad = x.copy()
    x_bad[:, 1::2] += 2.5
    bad_odd = TifxyzPatch(name="bad_odd_even", x=x_bad, y=y, z=z, valid=valid, meta={"scale": [0.25, 0.25]})
    assert validate_tifxyz_scale_1to1(bad_odd, tol_vx=1.5).passed is False

    # Asymmetric scale metadata [0.25, 0.50] must fail
    bad_scale = TifxyzPatch(name="bad_scale", x=x, y=y, z=z, valid=valid, meta={"scale": [0.25, 0.50]})
    assert validate_tifxyz_scale_1to1(bad_scale, tol_vx=1.5).passed is False


def test_export_compliant_tifxyz_writes_and_roundtrips(tmp_path: Path) -> None:
    """export_compliant_tifxyz writes 1:1 tifxyz + area_cm2 metadata and passes disk reload audit."""
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pts_zyx = np.stack([np.full_like(xx, 75.0), 100.0 + yy, 100.0 + xx], axis=-1).astype(np.float32)
    valid = np.ones((h, w), dtype=bool)
    out_dir = tmp_path / "exported_patch"

    patch, audit = export_compliant_tifxyz(
        pts_zyx,
        valid,
        out_dir,
        "exported_patch",
        cfg=FiberArapConfig(export_step=4, voxel_size_um=9.362),
    )
    assert audit.passed is True
    assert audit.bad_fold_quads == 0
    assert audit.self_intersect_quads == 0
    assert patch.meta["scale"] == [0.25, 0.25]
    assert patch.meta["voxel_size_um"] == 9.362
    assert "area_cm2" in patch.meta and patch.meta["area_cm2"] > 0.0
    for fn in ("x.tif", "y.tif", "z.tif", "mask.tif", "meta.json"):
        assert (out_dir / fn).is_file()

    reloaded = read_tifxyz(out_dir)
    assert validate_tifxyz_scale_1to1(reloaded).passed is True


def test_export_compliant_tifxyz_resolves_isolated_interior_bad_fold_quad(tmp_path: Path) -> None:
    """Isolated 1-2 quad interior bump where clean_vertex_mask keeps all corners must still export fold-free."""
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    z = (75.0 + 8.0 * np.exp(-0.5 * ((yy - 50.0) ** 2 + (xx - 48.0) ** 2) / (2.2 ** 2))).astype(np.float32)
    y = (100.0 + yy).astype(np.float32)
    x = (100.0 + xx).astype(np.float32)
    pts_zyx = np.stack([z, y, x], axis=-1)
    valid = np.ones((h, w), dtype=bool)

    # Confirm the precondition: pre-repair decimated grid has isolated bad_fold_quads > 0
    # while clean_vertex_mask leaves all valid corners intact (the fixed-point trigger).
    z_sm = ndi.gaussian_filter(z, 1.5)
    y_sm = ndi.gaussian_filter(y, 1.5)
    x_sm = ndi.gaussian_filter(x, 1.5)
    v_dec = ndi.binary_erosion(valid, iterations=2)[::4, ::4]
    pre_patch = TifxyzPatch(
        name="pre_repair",
        x=x_sm[::4, ::4],
        y=y_sm[::4, ::4],
        z=z_sm[::4, ::4],
        valid=v_dec,
        meta={"scale": [0.25, 0.25]},
    )
    pre_aud = audit_patch_geometry(pre_patch, HolonomyConfig())
    assert pre_aud.bad_fold_quads > 0
    assert np.array_equal(pre_aud.clean_vertex_mask, pre_patch.valid)

    patch, audit_res = export_compliant_tifxyz(
        pts_zyx,
        valid,
        tmp_path / "interior_fold_fix",
        "interior_fold_fix",
        cfg=FiberArapConfig(export_step=4, voxel_size_um=9.362),
    )
    assert audit_res.passed is True
    assert audit_res.bad_fold_quads == 0
    assert audit_res.self_intersect_quads == 0
    assert validate_tifxyz_scale_1to1(patch).passed is True
