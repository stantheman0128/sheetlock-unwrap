"""Black-box tests for v2 CLI backward compatibility, subcommands, and offline `--self-test`."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from sheetlock_unwrap.cli import build_parser, main as cli_main
from sheetlock_unwrap.tifxyz_io import TifxyzPatch, write_tifxyz


def test_cli_backward_compatible_subcommands_and_missing_arg_error() -> None:
    """Existing v1 subcommands keep identical defaults; empty args raise SystemExit(2)."""
    parser = build_parser()

    args_audit = parser.parse_args(["audit", "--input-dir", "in", "--out-dir", "out"])
    assert args_audit.command == "audit"
    assert args_audit.ray_spacing == 40.0
    assert args_audit.max_passes == 3

    args_snap = parser.parse_args(["snap", "--input-dir", "in", "--ct-zarr", "ct.zarr", "--out-dir", "out"])
    assert args_snap.command == "snap"
    assert args_snap.max_snap_vx == 3.5

    args_ink = parser.parse_args(["ink-anchors", "--patch-dir", "p", "--ink-tif", "i.tif", "--out-json", "o.json"])
    assert args_ink.command == "ink-anchors"
    assert args_ink.ink_threshold == 0.55

    parser.parse_args(["calibrate-ct", "--input-npz", "ct.npz"])
    parser.parse_args(["orient", "--patch-dir", "p", "--out-dir", "o"])

    with pytest.raises(SystemExit) as exc:
        cli_main([])
    assert exc.value.code != 0


def test_cli_self_test_runs_offline_under_10s(capsys) -> None:
    """`sheetlock-unwrap --self-test` passes Steps 1-4 offline on synthetic CPU data in < 10s."""
    t0 = time.perf_counter()
    rc = cli_main(["--self-test"])
    elapsed = time.perf_counter() - t0
    out = capsys.readouterr().out

    assert rc == 0
    assert elapsed < 10.0, f"--self-test exceeded 10s budget ({elapsed:.2f}s)"
    assert out.strip() != ""


def test_cli_v2_subcommands_registered_and_verify_scale_runs(tmp_path: Path) -> None:
    """All 6 v2 subcommands are registered and respond to --help; verify-scale validates patches."""
    v2_cmds = ("census", "bridge-close", "fiber-arap", "radar", "verify-scale", "run-v2")
    for cmd in v2_cmds:
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0, f"{cmd} --help failed with {exc.value.code}"

    # Verify `verify-scale` works end-to-end on a valid 1:1 patch
    ny, nx = 16, 16
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    patch = TifxyzPatch(
        name="good_v2",
        x=100.0 + xx * 4.0,
        y=100.0 + yy * 4.0,
        z=np.full((ny, nx), 50.0, dtype=np.float32),
        valid=np.ones((ny, nx), dtype=bool),
        meta={"scale": [0.25, 0.25], "voxel_size_um": 9.362},
    )
    patch_dir = tmp_path / "patches" / "good_v2"
    write_tifxyz(patch, patch_dir)
    rc = cli_main(["verify-scale", "--input-dir", str(tmp_path / "patches")])
    assert rc == 0
