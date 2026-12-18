"""Black-box tests for Step 2 Hole Bridging, Two-Sided Check & Holonomy Closure."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sheetlock_unwrap.air_gap_census import AirGapCandidate, AirGapSurface
from sheetlock_unwrap.ct_snap import CTSnapConfig, make_numpy_ct_sampler
from sheetlock_unwrap.fiber_arap import (
    FiberArapConfig,
    export_compliant_tifxyz,
    solve_fiber_conditioned_arap,
    validate_tifxyz_scale_1to1,
)
from sheetlock_unwrap.hole_bridge_closure import (
    BridgeClosureReport,
    HoleBridgeConfig,
    TwoSidedAuditResult,
    bridge_thin_contact_holes,
    check_two_sided_return_consistency,
    close_and_certify_surface,
)
from sheetlock_unwrap.ray_holonomy import HolonomyConfig, audit_patch_geometry
from sheetlock_unwrap.tifxyz_io import TifxyzPatch


def _make_surface(
    cid: str,
    z_fn,
    *,
    h: int = 48,
    w: int = 48,
    valid: np.ndarray | None = None,
    support: np.ndarray | None = None,
    crossings_k: np.ndarray | None = None,
) -> AirGapSurface:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = 16.0 + xx * 2.0
    y = 16.0 + yy * 2.0
    z = np.asarray(z_fn(y, x), dtype=np.float32)
    if valid is None:
        valid = np.ones((h, w), dtype=bool)
    if support is None:
        support = valid.copy()
    pts_zyx = np.stack([z, y, x], axis=0).astype(np.float32)
    normals_zyx = np.zeros_like(pts_zyx)
    normals_zyx[0] = -1.0
    if crossings_k is None:
        crossings_k = z[None, :, :].copy()
    cand = AirGapCandidate(
        candidate_id=cid,
        bbox_zyx=(int(z.min()), int(y.min()), int(x.min()), int(z.max()) + 1, int(y.max()) + 1, int(x.max()) + 1),
        center_xyz=(float(x.mean()), float(y.mean()), float(z.mean())),
        area_cm2=4.5,
        open_air_fraction=0.95,
        mean_papyrus_ct=150.0,
        gap_depth_p50_vx=4.0,
        cleanliness_score=0.9,
        seed_xyz=(float(x[h // 2, w // 2]), float(y[h // 2, w // 2]), float(z[h // 2, w // 2])),
    )
    return AirGapSurface(
        candidate=cand,
        points_zyx=pts_zyx,
        normals_zyx=normals_zyx,
        valid=valid,
        support=support,
        crossings_k=crossings_k,
    )


def test_bridge_thin_contact_holes_fills_interior_dropout() -> None:
    """Interior dropout in a 2-sheet CT volume is bridged accurately without jumping to neighbor."""
    d, h_ct, w_ct = 56, 128, 128
    zz = np.arange(d, dtype=np.float32)[:, None, None]
    ct = np.full((d, h_ct, w_ct), 30.0, dtype=np.float32)
    # True target sheet around z=18, dark air valley at z=25, neighbor sheet at z=34
    ct = np.maximum(ct, 30.0 + 140.0 * np.exp(-0.5 * ((zz - 18.0) / 1.1) ** 2))
    ct = np.maximum(ct, 30.0 + 180.0 * np.exp(-0.5 * ((zz - 34.0) / 1.1) ** 2))

    h, w = 44, 44
    valid = np.ones((h, w), dtype=bool)
    support = np.ones((h, w), dtype=bool)
    # Carve a 12x12 thin-contact hole in the center
    valid[16:28, 16:28] = False
    support[16:28, 16:28] = False

    surf = _make_surface("hole_surf", lambda y, x: np.full_like(x, 18.0), h=h, w=w, valid=valid, support=support)
    # Corrupt hole values to invalid -1.0 before bridging
    surf.points_zyx[:, ~valid] = -1.0

    bridged, info = bridge_thin_contact_holes(
        surf, make_numpy_ct_sampler(ct), HoleBridgeConfig(max_iters=8, gap_prominence=12.0)
    )
    assert isinstance(info, dict)
    assert int(np.count_nonzero(bridged.valid)) > int(np.count_nonzero(valid))
    assert np.all(bridged.valid[18:26, 18:26])
    filled_z = bridged.points_zyx[0, 18:26, 18:26]
    assert float(np.max(np.abs(filled_z - 18.0))) < 1.0


def test_check_two_sided_return_consistency_admits_sheet_and_rejects_jump() -> None:
    """Two opposite sectors confirm a consistent block; a layer jump inside the block is rejected."""
    h, w = 220, 220
    block_mask = np.zeros((h, w), dtype=bool)
    block_mask[95:125, 95:125] = True

    # Case 1: Consistent single sheet at k=12.0 across ring and block
    crossings_ok = np.full((1, h, w), 12.0, dtype=np.float32)
    ref_ok = np.full((h, w), 12.0, dtype=np.float32)
    res_ok = check_two_sided_return_consistency(crossings_ok, ref_ok, block_mask)
    assert isinstance(res_ok, TwoSidedAuditResult)
    assert res_ok.admitted is True
    assert res_ok.t4_two_opposite_sides is True
    assert len(res_ok.contradicting_sides) == 0

    # Case 2: Layer jump inside block (+5.0 vx jump on ref & block crossings while k=12.0 sheet runs under)
    crossings_jump = np.full((2, h, w), np.nan, dtype=np.float32)
    crossings_jump[0, :, :] = 12.0
    crossings_jump[1, 95:125, 95:125] = 17.0
    ref_jump = np.full((h, w), 12.0, dtype=np.float32)
    ref_jump[95:125, 95:125] = 17.0
    res_jump = check_two_sided_return_consistency(crossings_jump, ref_jump, block_mask)
    assert isinstance(res_jump, TwoSidedAuditResult)
    assert res_jump.admitted is False


def test_close_and_certify_surface_enforces_zero_folds_self_intersections_collisions() -> None:
    """Post-snap certification guarantees 0 folds, 0 self-intersections, 0 collisions, 0 holonomy errors."""
    d, h_ct, w_ct = 64, 128, 128
    zz = np.arange(d, dtype=np.float32)[:, None, None]
    ct = np.full((d, h_ct, w_ct), 25.0, dtype=np.float32)
    ct = np.maximum(ct, 25.0 + 130.0 * np.exp(-0.5 * ((zz - 18.0) / 1.1) ** 2))
    ct = np.maximum(ct, 25.0 + 170.0 * np.exp(-0.5 * ((zz - 28.0) / 1.1) ** 2))

    h, w = 28, 28
    v0 = np.ones((h, w), dtype=bool)
    v0[11:16, 11:16] = False  # interior hole on sheet 0
    s0 = _make_surface("sheet_0", lambda y, x: 18.6 + 0.3 * np.sin(x / 20.0), h=h, w=w, valid=v0, support=v0.copy())
    s0.points_zyx[:, ~v0] = -1.0
    s1 = _make_surface("sheet_1", lambda y, x: 28.4 + 0.3 * np.sin(x / 20.0), h=h, w=w)

    patches, report = close_and_certify_surface(
        [s0, s1],
        make_numpy_ct_sampler(ct),
        holonomy_cfg=HolonomyConfig(ray_spacing_vx=16.0, ray_half_len_vx=30.0, min_subpatch_quads=16),
        bridge_cfg=HoleBridgeConfig(max_iters=6, gap_prominence=12.0),
        snap_cfg=CTSnapConfig(max_snap_vx=3.0, min_sheet_gap_vx=4.0, ct_gap_drop=25.0, ct_min_sheet_intensity=45.0),
    )
    assert isinstance(report, BridgeClosureReport)
    assert len(patches) >= 2
    assert report.bad_fold_quads == 0
    assert report.self_intersect_quads == 0
    assert report.collisions == 0
    assert report.holonomy_inconsistent_pairs == 0

    for p in patches:
        g = audit_patch_geometry(p, HolonomyConfig())
        assert g.bad_fold_quads == 0
        assert g.self_intersect_quads == 0


def test_noisy_curved_cylindrical_surface_closure_and_arap_roundtrip(tmp_path: Path) -> None:
    """Noisy (+/-1.2 vx) curved cylindrical AirGapSurface survives Step 2 closure and Step 3 ARAP cleanly."""
    h, w = 180, 180
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = 40.0 + xx * 2.0
    y = 40.0 + yy * 2.0
    z_true = 40.0 + 240.0 * (1.0 - np.cos((x - 220.0) / 240.0))

    rng = np.random.default_rng(42)
    z_noisy = (z_true + rng.uniform(-1.2, 1.2, size=(h, w))).astype(np.float32)

    valid = np.ones((h, w), dtype=bool)
    support = np.ones((h, w), dtype=bool)
    pts_zyx = np.stack([z_noisy, y, x], axis=0).astype(np.float32)
    normals_zyx = np.zeros_like(pts_zyx)
    normals_zyx[0] = -1.0
    cand = AirGapCandidate(
        candidate_id="noisy_cyl",
        bbox_zyx=(int(z_noisy.min()), int(y.min()), int(x.min()), int(z_noisy.max()) + 1, int(y.max()) + 1, int(x.max()) + 1),
        center_xyz=(float(x.mean()), float(y.mean()), float(z_noisy.mean())),
        area_cm2=4.5,
        open_air_fraction=0.95,
        mean_papyrus_ct=150.0,
        gap_depth_p50_vx=4.0,
        cleanliness_score=0.9,
        seed_xyz=(float(x[h // 2, w // 2]), float(y[h // 2, w // 2]), float(z_noisy[h // 2, w // 2])),
    )
    surf = AirGapSurface(
        candidate=cand,
        points_zyx=pts_zyx,
        normals_zyx=normals_zyx,
        valid=valid,
        support=support,
        crossings_k=z_noisy[None, :, :].copy(),
    )
    area_in_vx2 = TifxyzPatch(name="in_ref", x=x, y=y, z=z_true, valid=valid).area_vx2()

    def ct_sampler(pts_xyz: np.ndarray) -> np.ndarray:
        zt = 40.0 + 240.0 * (1.0 - np.cos((pts_xyz[:, 0] - 220.0) / 240.0))
        return (35.0 + 135.0 * np.exp(-0.5 * ((pts_xyz[:, 2] - zt) / 1.1) ** 2)).astype(np.float32)

    patches, report = close_and_certify_surface([surf], ct_sampler)
    assert len(patches) >= 1
    assert sum(p.area_vx2() for p in patches) / area_in_vx2 >= 0.85
    assert report.bad_fold_quads == 0
    assert report.self_intersect_quads == 0
    assert report.collisions == 0
    assert report.holonomy_inconsistent_pairs == 0

    arap_cfg = FiberArapConfig(export_step=4, voxel_size_um=9.362)
    exp_area = 0.0
    for idx, cp in enumerate(patches):
        h_p, w_p = cp.shape
        field = {
            "angle": np.zeros((1, 1), dtype=np.float32),
            "weight": np.ones((1, 1), dtype=np.float32),
            "ys": np.array([h_p / 2.0], dtype=np.float32),
            "xs": np.array([w_p / 2.0], dtype=np.float32),
        }
        solved = solve_fiber_conditioned_arap(cp.points_zyx, cp.valid, field, cfg=arap_cfg)
        recharted_zyx = solved.get("recharted_points_zyx", solved.get("recharted_pts_zyx", solved.get("points_zyx")))
        recharted_valid = solved.get("valid_mask", solved.get("valid", cp.valid))
        exp_patch, scale_res = export_compliant_tifxyz(
            recharted_zyx,
            recharted_valid,
            tmp_path / f"exp_{idx}",
            f"noisy_cyl_{idx}",
            cfg=arap_cfg,
        )
        assert scale_res.passed is True
        assert validate_tifxyz_scale_1to1(exp_patch).passed is True
        exp_area += exp_patch.area_vx2()

    assert exp_area / area_in_vx2 >= 0.85
