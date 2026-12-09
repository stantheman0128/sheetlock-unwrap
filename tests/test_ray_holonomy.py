"""Synthetic curved-scroll & sheet-switch holonomy tests for sheetlock_unwrap.ray_holonomy."""

from __future__ import annotations

import json
import numpy as np

from sheetlock_unwrap.cli import main as cli_main
from sheetlock_unwrap.ray_holonomy import (
    HolonomyConfig,
    audit_patch_geometry,
    run_holonomy_audit_and_crop,
)
from sheetlock_unwrap.tifxyz_io import TifxyzPatch, read_tifxyz, write_tifxyz


def _make_cylindrical_patch(
    name: str,
    radius_fn,
    *,
    theta_range: tuple[float, float] = (-0.6, 0.6),
    z_range: tuple[float, float] = (40.0, 260.0),
    n_u: int = 24,
    n_v: int = 36,
    center_xy: tuple[float, float] = (500.0, 500.0),
) -> TifxyzPatch:
    """Construct a smooth cylindrical papyrus wrap patch in VC3D XYZ coordinates."""
    zs = np.linspace(z_range[0], z_range[1], n_u, dtype=np.float32)
    thetas = np.linspace(theta_range[0], theta_range[1], n_v, dtype=np.float32)
    zg, tg = np.meshgrid(zs, thetas, indexing="ij")
    rg = np.asarray(radius_fn(zg, tg), dtype=np.float32)
    xg = center_xy[0] + rg * np.cos(tg)
    yg = center_xy[1] + rg * np.sin(tg)
    valid = np.ones_like(xg, dtype=bool)
    return TifxyzPatch(name=name, x=xg, y=yg, z=zg, valid=valid)


def test_holonomy_detects_and_splits_curved_sheet_switch():
    """5 curved wraps spaced 12 vx apart; patch_2 jumps smoothly from wrap 2 to wrap 3 at theta=0.
    Only patch_2 should be blamed and split into two clean holonomy-zero sub-patches!
    """
    r0 = 200.0
    dr = 12.0

    def smooth_jump_r(z, t):
        # Smooth sigmoid transition across theta=0 from wrap 2 (r0+2*dr) to wrap 3 (r0+3*dr)
        s = 1.0 / (1.0 + np.exp(-t / 0.035))
        return r0 + (2.0 + s) * dr

    patches = [
        _make_cylindrical_patch("wrap_0", lambda z, t: np.full_like(t, r0 + 0 * dr)),
        _make_cylindrical_patch("wrap_1", lambda z, t: np.full_like(t, r0 + 1 * dr)),
        _make_cylindrical_patch("wrap_2_jumper", smooth_jump_r),
        _make_cylindrical_patch("wrap_4", lambda z, t: np.full_like(t, r0 + 4 * dr)),
        _make_cylindrical_patch("wrap_5", lambda z, t: np.full_like(t, r0 + 5 * dr)),
    ]

    cfg = HolonomyConfig(
        ray_spacing_vx=25.0,
        ray_half_len_vx=90.0,
        min_shared_rays_for_pair=4,
        min_region_rays=3,
        jump_margin_cells=1,
        min_subpatch_quads=20,
        z_to_umbilicus_yx=lambda z: np.column_stack(
            [np.full_like(z, 500.0), np.full_like(z, 500.0)]
        ),
    )

    clean_patches, cert_rays, report = run_holonomy_audit_and_crop(patches, cfg)

    assert report.num_inconsistent_pairs >= 3
    assert report.blamed_patches == ["wrap_2_jumper"], f"Expected only jumper blamed, got {report.blamed_patches}"
    # 4 clean wraps + 2 split halves of wrap_2_jumper = 6 clean patches
    split_names = [p.name for p in clean_patches if p.name.startswith("wrap_2_jumper_split")]
    assert len(split_names) == 2, f"Expected 2 clean split halves, got {split_names}"

    # Verify each split half lies strictly on ONE wrap (either r0+2*dr or r0+3*dr) with tight radius spread!
    radii_medians = []
    for sp in clean_patches:
        if sp.name.startswith("wrap_2_jumper_split"):
            pts = sp.points_xyz[sp.valid]
            rad = np.hypot(pts[:, 0] - 500.0, pts[:, 1] - 500.0)
            assert float(np.std(rad)) < 1.5, f"Split half {sp.name} still spans jump: std={np.std(rad):.2f}"
            radii_medians.append(float(np.median(rad)))
    radii_medians.sort()
    assert abs(radii_medians[0] - (r0 + 2 * dr)) < 1.0
    assert abs(radii_medians[1] - (r0 + 3 * dr)) < 1.0

    # Certified rays should exist and have >= 2 crossings each
    assert report.num_certified_rays > 10
    assert len(cert_rays) == report.num_certified_rays
    assert all(len(r.crossings) >= 2 for r in cert_rays)


def test_same_winding_overlap_recognized_without_false_split():
    """Two overlapping patches on the exact same sheet (offset 0.6 vx) must not be blamed."""
    r0 = 220.0
    dr = 12.0
    patches = [
        _make_cylindrical_patch("w0", lambda z, t: np.full_like(t, r0)),
        _make_cylindrical_patch("w1_a", lambda z, t: np.full_like(t, r0 + dr), theta_range=(-0.5, 0.3)),
        _make_cylindrical_patch("w1_b", lambda z, t: np.full_like(t, r0 + dr + 0.6), theta_range=(-0.2, 0.5)),
        _make_cylindrical_patch("w2", lambda z, t: np.full_like(t, r0 + 2 * dr)),
    ]
    cfg = HolonomyConfig(ray_spacing_vx=25.0, ray_half_len_vx=60.0, min_subpatch_quads=20)
    clean, cert_rays, report = run_holonomy_audit_and_crop(patches, cfg)

    assert report.num_inconsistent_pairs == 0
    assert report.blamed_patches == []
    assert len(clean) == 4
    overlap_names = {(a, b) for a, b, _ in report.same_winding_overlap_pairs}
    assert ("w1_a", "w1_b") in overlap_names
    assert len(cert_rays) > 5


def test_compression_varying_spacing_has_zero_false_alarms():
    """5 clean wraps whose inter-sheet spacing varies 2x (8 vx compressed -> 16 vx loose)
    across theta must trigger ZERO false sheet-switch alarms!
    """
    r0 = 200.0
    patches = [
        _make_cylindrical_patch(
            f"comp_w{k}",
            lambda z, t, kk=k: r0 + kk * (12.0 + 4.0 * np.sin(t * 2.5)),
        )
        for k in range(5)
    ]
    cfg = HolonomyConfig(ray_spacing_vx=25.0, ray_half_len_vx=90.0, min_subpatch_quads=20)
    clean, cert_rays, report = run_holonomy_audit_and_crop(patches, cfg)
    assert report.num_inconsistent_pairs == 0, f"False alarm under 2x compression: {report}"
    assert report.blamed_patches == []
    assert len(clean) == 5
    assert len(cert_rays) > 10


def test_full_270deg_curved_scroll_without_umbilicus_has_zero_false_alarms():
    """Curved patches spanning 270 degrees (crossing x=0 and y=0 normal quadrants) WITHOUT
    any umbilicus hint must have ZERO false sign-flip alarms!
    """
    r0, dr = 200.0, 12.0
    patches = [
        _make_cylindrical_patch(
            f"arc_w{k}",
            lambda z, t, rk=r0 + k * dr: np.full_like(t, rk),
            theta_range=(-2.2, 2.2),
            n_u=16,
            n_v=60,
        )
        for k in range(4)
    ]
    cfg = HolonomyConfig(
        ray_spacing_vx=35.0,
        ray_half_len_vx=70.0,
        min_subpatch_quads=20,
        z_to_umbilicus_yx=None,
    )
    clean, cert_rays, report = run_holonomy_audit_and_crop(patches, cfg)
    assert report.num_inconsistent_pairs == 0, f"Ray sign flip false alarm: {report}"
    assert report.blamed_patches == []
    assert len(clean) == 4
    assert len(cert_rays) > 20


def test_local_geometry_audit_catches_self_intersection_and_fold():
    """A patch that folds back onto itself within 1.5 vx is flagged by audit_patch_geometry."""
    # U-turn sheet: first half moves +x, second half doubles back 1.0 vx above in z
    n_u, n_v = 12, 24
    x = np.zeros((n_u, n_v), dtype=np.float32)
    y = np.zeros((n_u, n_v), dtype=np.float32)
    z = np.zeros((n_u, n_v), dtype=np.float32)
    for r in range(n_u):
        for c in range(n_v):
            y[r, c] = 100.0 + r * 10.0
            if c < 12:
                x[r, c] = 100.0 + c * 10.0
                z[r, c] = 50.0
            else:
                x[r, c] = 100.0 + (23 - c) * 10.0
                z[r, c] = 51.0  # 1.0 vx above -> self-intersection + 180-deg fold at crease!
    patch = TifxyzPatch(name="folded", x=x, y=y, z=z, valid=np.ones((n_u, n_v), dtype=bool))
    audit = audit_patch_geometry(patch, HolonomyConfig(self_intersect_dist_vx=3.5))
    assert audit.bad_fold_quads > 0
    assert audit.self_intersect_quads > 0


def test_tifxyz_roundtrip_and_cli_audit(tmp_path):
    """End-to-end tifxyz disk IO + CLI `audit --export-rays`."""
    in_dir = tmp_path / "in_patches"
    out_dir = tmp_path / "out_audit"
    r0, dr = 200.0, 12.0
    for k in range(3):
        p = _make_cylindrical_patch(f"sheet_{k}", lambda z, t, rk=r0 + k * dr: np.full_like(t, rk))
        write_tifxyz(p, in_dir / p.name)
        reloaded = read_tifxyz(in_dir / p.name)
        assert reloaded.shape == p.shape
        assert np.allclose(reloaded.x, p.x)

    rc = cli_main(
        [
            "audit",
            "--input-dir", str(in_dir),
            "--out-dir", str(out_dir),
            "--ray-spacing", "30",
            "--export-rays",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "holonomy_report.json").read_text(encoding="utf-8"))
    assert report["num_output_patches"] == 3
    assert report["num_inconsistent_pairs"] == 0
    assert (out_dir / "winding_inference" / "manifest.json").is_file()
    assert (out_dir / "relative_winding_pcls.json").is_file()


def test_dense_multiseed_mutual_jumps_converge_to_zero_inconsistent_pairs():
    """Two different patches jump wraps in different regions of a 5-wrap curved stack;
    multi-pass holonomy must converge to strictly 0 final inconsistent pairs and yield
    rich certified crossing rays on re-audit.
    """
    r0 = 200.0
    dr = 12.0

    def jumper_a(z, t):
        s = 1.0 / (1.0 + np.exp(-(t + 0.15) / 0.035))
        return r0 + (1.0 + s) * dr

    def jumper_b(z, t):
        s = 1.0 / (1.0 + np.exp(-(t - 0.15) / 0.035))
        return r0 + (4.0 - s) * dr

    patches = [
        _make_cylindrical_patch("w0", lambda z, t: np.full_like(t, r0)),
        _make_cylindrical_patch("w1_jump_up", jumper_a),
        _make_cylindrical_patch("w4_jump_down", jumper_b),
        _make_cylindrical_patch("w5", lambda z, t: np.full_like(t, r0 + 5 * dr)),
        _make_cylindrical_patch("w6", lambda z, t: np.full_like(t, r0 + 6 * dr)),
    ]
    cfg = HolonomyConfig(
        ray_spacing_vx=25.0,
        ray_half_len_vx=100.0,
        min_shared_rays_for_pair=4,
        min_region_rays=3,
        jump_margin_cells=1,
        min_subpatch_quads=20,
        max_holonomy_passes=3,
        z_to_umbilicus_yx=lambda z: np.column_stack(
            [np.full_like(z, 500.0), np.full_like(z, 500.0)]
        ),
    )

    clean, cert_rays, report = run_holonomy_audit_and_crop(patches, cfg)
    assert report.num_inconsistent_pairs >= 4
    assert report.final_inconsistent_pairs == 0
    assert len(cert_rays) > 10

    # Independent re-audit of the returned clean stack must also confirm 0 inconsistent pairs!
    _, re_rays, re_report = run_holonomy_audit_and_crop(clean, cfg)
    assert re_report.num_inconsistent_pairs == 0
    assert re_report.final_inconsistent_pairs == 0
    assert len(re_rays) > 10
