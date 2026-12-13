"""Tests for per-scan VC3D PR #2900 CT threshold calibration (`calibrate_merger_ct_thresholds` & CLI)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from sheetlock_unwrap import calibrate_merger_ct_thresholds
from sheetlock_unwrap.cli import main as cli_main
from sheetlock_unwrap.ct_snap import (
    CTSnapConfig,
    evaluate_adaptive_junction_guard,
    make_numpy_ct_sampler,
    snap_patches_non_colliding,
)
from sheetlock_unwrap.tifxyz_io import TifxyzPatch


def _synthetic_bimodal_ct(
    *,
    air_mean: float = 48.0,
    sheet_mean: float = 138.0,
    spread: float = 12.0,
    shape: tuple[int, int, int] = (24, 32, 32),
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    air = rng.normal(air_mean, spread, size=n // 2)
    sheet = rng.normal(sheet_mean, spread, size=n - n // 2)
    vals = np.concatenate([air, sheet])
    rng.shuffle(vals)
    return np.clip(vals, 1.0, 255.0).reshape(shape).astype(np.float32)


def test_calibrate_merger_ct_thresholds_affine_invariance() -> None:
    """Positive affine intensity rescaling `a * CT + b` scales sheet_min linearly and gap_drop by `a`."""
    base = _synthetic_bimodal_ct(air_mean=48.0, sheet_mean=138.0, spread=10.0)
    res_base = calibrate_merger_ct_thresholds(base)
    assert res_base["calibrated"] is True
    assert res_base["fallback_reason"] is None

    scale_a, offset_b = 0.65, 14.0
    rescaled = scale_a * base + offset_b
    res_scaled = calibrate_merger_ct_thresholds(rescaled)
    assert res_scaled["calibrated"] is True

    expected_sheet_min = scale_a * res_base["merger_ct_sheet_min"] + offset_b
    expected_gap_drop = scale_a * res_base["merger_ct_gap_drop"]
    assert abs(res_scaled["merger_ct_sheet_min"] - expected_sheet_min) < 1e-2
    assert abs(res_scaled["merger_ct_gap_drop"] - expected_gap_drop) < 1e-2


def test_calibrate_merger_ct_thresholds_handles_contrast_shift_and_degenerate_inputs() -> None:
    """Lower-contrast scan yields smaller gap_drop; flat/empty inputs safely fall back."""
    high_c = _synthetic_bimodal_ct(air_mean=45.0, sheet_mean=155.0, spread=8.0, seed=11)
    low_c = _synthetic_bimodal_ct(air_mean=70.0, sheet_mean=115.0, spread=6.0, seed=11)
    r_hi = calibrate_merger_ct_thresholds(high_c)
    r_lo = calibrate_merger_ct_thresholds(low_c)
    assert r_hi["calibrated"] and r_lo["calibrated"]
    assert r_lo["merger_ct_gap_drop"] < r_hi["merger_ct_gap_drop"] * 0.6

    # All-zero background -> safe fallback
    zeros = np.zeros((16, 16, 16), dtype=np.uint8)
    r_zero = calibrate_merger_ct_thresholds(zeros, fallback_sheet_min=95.0, fallback_gap_drop=28.0)
    assert r_zero["calibrated"] is False
    assert r_zero["fallback_reason"] == "insufficient_positive_samples"
    assert r_zero["merger_ct_sheet_min"] == 95.0
    assert r_zero["merger_ct_gap_drop"] == 28.0

    # Constant non-zero volume -> low_dynamic_range fallback
    const = np.full((16, 16, 16), 110, dtype=np.uint8)
    r_const = calibrate_merger_ct_thresholds(const, fallback_sheet_min=95.0, fallback_gap_drop=28.0)
    assert r_const["calibrated"] is False
    assert r_const["fallback_reason"] == "low_dynamic_range"
    assert r_const["merger_ct_sheet_min"] == 95.0
    assert r_const["merger_ct_gap_drop"] == 28.0


def test_cli_calibrate_ct_writes_valid_pr2900_params_json(tmp_path: Path, capsys) -> None:
    """CLI `sheetlock-unwrap calibrate-ct --input-npz ... --out-params-json ...` produces runnable JSON."""
    ct_u8 = np.clip(_synthetic_bimodal_ct(air_mean=48.0, sheet_mean=142.0), 1, 255).astype(np.uint8)
    npz_path = tmp_path / "sample_ct.npz"
    np.savez(npz_path, ct_u8=ct_u8)
    out_json = tmp_path / "pr2900_calibrated.json"

    rc = cli_main(
        [
            "calibrate-ct",
            "--input-npz",
            str(npz_path),
            "--out-params-json",
            str(out_json),
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["calibrated"] is True
    assert out_json.exists()

    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["merger_lock_enable"] is True
    assert written["merger_ct_gap_enable"] is True
    assert written["merger_ct_sheet_min"] == stdout_payload["merger_ct_sheet_min"]
    assert written["merger_ct_gap_drop"] == stdout_payload["merger_ct_gap_drop"]


def test_adaptive_junction_guard_and_auto_calibrated_snap_affine_invariant() -> None:
    """Both adaptive junction guard and auto_calibrate_ct snap stay invariant under intensity rescaling."""
    ref = _synthetic_bimodal_ct(air_mean=45.0, sheet_mean=150.0, spread=8.0)
    # Row 0: clear dark air valley between two bright sheets; Row 1: flat continuous sheet (no valley)
    profiles = np.array(
        [
            [140.0, 125.0, 48.0, 128.0, 145.0],
            [140.0, 138.0, 135.0, 139.0, 142.0],
        ],
        dtype=np.float32,
    )
    ev1 = evaluate_adaptive_junction_guard(profiles, reference_samples=ref)
    ev2 = evaluate_adaptive_junction_guard(0.5 * profiles + 20.0, reference_samples=0.5 * ref + 20.0)
    assert list(ev1["has_dark_valley"]) == [True, False]
    assert list(ev2["has_dark_valley"]) == [True, False]

    # Auto-calibrated snapping on a rescaled 3D two-sheet volume
    d, h, w = 48, 48, 48
    yy = np.arange(h, dtype=np.float32)[None, :, None]
    ct_base = np.full((d, h, w), 30.0, dtype=np.float32)
    ct_base = np.maximum(ct_base, 30.0 + 110.0 * np.exp(-0.5 * ((yy - 20.0) / 1.1) ** 2))
    ct_base = np.maximum(ct_base, 30.0 + 160.0 * np.exp(-0.5 * ((yy - 27.0) / 1.1) ** 2))
    ct_dim = 0.5 * ct_base + 15.0

    zs = np.linspace(10.0, 36.0, 10, dtype=np.float32)
    xs = np.linspace(10.0, 36.0, 10, dtype=np.float32)
    zg, xg = np.meshgrid(zs, xs, indexing="ij")
    patch = TifxyzPatch(name="p", x=xg, y=np.full_like(xg, 21.5), z=zg, valid=np.ones_like(xg, dtype=bool))

    cfg = CTSnapConfig(max_snap_vx=4.0, auto_calibrate_ct=True, smooth_iters=4)
    s1, st1 = snap_patches_non_colliding([patch], make_numpy_ct_sampler(ct_base), cfg)
    s2, st2 = snap_patches_non_colliding([patch], make_numpy_ct_sampler(ct_dim), cfg)
    assert st1[0].ct_auto_calibrated and st2[0].ct_auto_calibrated
    assert abs(float(np.median(s1[0].y[s1[0].valid])) - 20.0) < 0.6
    assert abs(float(np.median(s2[0].y[s2[0].valid])) - 20.0) < 0.6
