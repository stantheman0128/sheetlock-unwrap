"""Unit tests for pure-CPU scroll-axis canonicalization and papyrus fiber alignment."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sheetlock_unwrap.cli import main as cli_main
from sheetlock_unwrap.fiber_align import (
    align_surface_stack_to_horizontal_fibers,
    canonicalize_tifxyz_scroll_orientation,
    estimate_papyrus_fiber_angle_deg,
    invert_surface_map_alignment,
)
from sheetlock_unwrap.tifxyz_io import TifxyzPatch, read_tifxyz, write_tifxyz


def _make_cylindrical_patch(h: int = 24, w: int = 32, radius: float = 200.0) -> TifxyzPatch:
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    theta = (cc - 0.5 * w) * 0.02
    x = 500.0 + radius * np.cos(theta)
    y = 500.0 + radius * np.sin(theta)
    z = 1000.0 + rr * 20.0
    valid = np.ones((h, w), dtype=bool)
    return TifxyzPatch(name="cyl_test", x=x, y=y, z=z, valid=valid, meta={"scale": [0.05, 0.05]})


def _make_oriented_fiber_image(angle_deg: float, shape: tuple[int, int] = (160, 160)) -> np.ndarray:
    h, w = shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    rad = math.radians(angle_deg)
    # Fiber direction = (cos(rad), sin(rad)); intensity oscillates perpendicular to fibers.
    perp = -math.sin(rad) * xx + math.cos(rad) * yy
    img = 120.0 + 35.0 * np.sin(2.0 * math.pi * perp / 9.0) + 12.0 * np.cos(2.0 * math.pi * perp / 15.0)
    return img.astype(np.float32)


def test_canonicalize_tifxyz_recovers_all_rotations_and_flip_losslessly():
    base = _make_cylindrical_patch()
    umb = lambda zs: np.column_stack([np.full_like(zs, 500.0), np.full_like(zs, 500.0)])

    for k in range(4):
        for flip in (False, True):
            x = np.rot90(base.x, k=k)
            y = np.rot90(base.y, k=k)
            z = np.rot90(base.z, k=k)
            v = np.rot90(base.valid, k=k)
            if flip:
                x, y, z, v = np.fliplr(x), np.fliplr(y), np.fliplr(z), np.fliplr(v)
            rot_patch = TifxyzPatch(name=f"rot_{k}_{int(flip)}", x=x, y=y, z=z, valid=v, meta={"scale": [0.05, 0.05]})

            aligned, rep = canonicalize_tifxyz_scroll_orientation(rot_patch, z_to_umbilicus_yx=umb)
            assert rep.dz_drow_after > 15.0
            assert abs(rep.dz_dcol_after) < 1e-4
            assert rep.outward_normal_dot_after is not None and rep.outward_normal_dot_after > 0.5
            assert math.isclose(rep.area_cm2_before, rep.area_cm2_after, rel_tol=1e-5)
            assert aligned.shape == base.shape


def test_estimate_and_align_papyrus_fiber_angles_across_orientations():
    for true_deg in (-32.0, 0.0, 27.0, 68.0):
        img = _make_oriented_fiber_image(true_deg)
        est = estimate_papyrus_fiber_angle_deg(img)
        diff = ((est["angle_deg"] - true_deg + 90.0) % 180.0) - 90.0
        assert abs(diff) < 2.0, f"true={true_deg}, est={est}"
        assert est["coherence"] > 0.85

        stack = np.stack([img, img * 0.98 + 2.0, img * 1.01], axis=0)
        rot_stack, meta = align_surface_stack_to_horizontal_fibers(stack)
        est_after = estimate_papyrus_fiber_angle_deg(rot_stack)
        assert abs(est_after["angle_deg"]) < 2.0, f"post-align residual={est_after} for true={true_deg}"

        # Verify reversible 2D prediction round-trip on a localized interior blob.
        yy, xx = np.meshgrid(np.arange(160, dtype=np.float32), np.arange(160, dtype=np.float32), indexing="ij")
        orig_map = np.exp(-((yy - 80.0) ** 2 + (xx - 85.0) ** 2) / (2.0 * 14.0 ** 2)).astype(np.float32)
        rot_map, _ = align_surface_stack_to_horizontal_fibers(orig_map, angle_deg=meta["applied_rotate_deg"])
        restored = invert_surface_map_alignment(rot_map, meta)
        assert restored.shape == orig_map.shape
        crop_a = orig_map[20:-20, 20:-20].ravel()
        crop_b = restored[20:-20, 20:-20].ravel()
        corr = float(np.corrcoef(crop_a, crop_b)[0, 1])
        assert corr > 0.995, f"round-trip corr={corr:.5f} for true={true_deg}"


def test_cli_orient_roundtrip(tmp_path: Path):
    base = _make_cylindrical_patch()
    rotated = TifxyzPatch(
        name="rot90",
        x=np.rot90(base.x, k=1),
        y=np.rot90(base.y, k=1),
        z=np.rot90(base.z, k=1),
        valid=np.rot90(base.valid, k=1),
        meta={"scale": [0.05, 0.05]},
    )
    in_dir = tmp_path / "in_patch"
    out_dir = tmp_path / "out_patch"
    write_tifxyz(rotated, in_dir)
    rc = cli_main(["orient", "--patch-dir", str(in_dir), "--out-dir", str(out_dir)])
    assert rc == 0
    loaded = read_tifxyz(out_dir)
    assert loaded.shape == base.shape
