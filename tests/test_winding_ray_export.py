"""Verify byte-for-byte compatibility of exported `winding_inference_crossings` stores
directly against UPSTREAM `ScrollPrize/villa` (`origin/main:spiral-fitting/winding_supervision.py`).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from sheetlock_unwrap.ray_holonomy import CastRay, HolonomyConfig, RayCrossing, run_holonomy_audit_and_crop
from sheetlock_unwrap.tifxyz_io import TifxyzPatch
from sheetlock_unwrap.winding_ray_export import (
    export_winding_inference_store,
    split_rays_at_missing_sheet_gaps,
)


VILLA_REPO = Path(os.environ.get("VILLA_REPO") or (Path(__file__).resolve().parents[2] / "villa"))


def _load_upstream_winding_supervision(tmp_path: Path):
    """Extract verbatim upstream spiral-fitting modules from local villa origin/main."""
    if not VILLA_REPO.is_dir():
        pytest.skip("Local ScrollPrize/villa clone not available")

    mod_dir = tmp_path / "upstream_spiral"
    mod_dir.mkdir(exist_ok=True)
    for rel in (
        "winding_supervision.py",
        "sample_spiral.py",
        "loss_maps.py",
        "surface_orientation.py",
        "geom_utils.py",
        "devices.py",
        "umbilicus.py",
    ):
        src = subprocess.check_output(
            ["git", "-C", str(VILLA_REPO), "show", f"origin/main:spiral-fitting/{rel}"],
            text=True,
            encoding="utf-8",
        )
        (mod_dir / rel).write_text(src, encoding="utf-8")

    sys.path.insert(0, str(mod_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "upstream_winding_supervision", mod_dir / "winding_supervision.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(mod_dir))


def test_exported_store_loads_strictly_in_upstream_winding_supervision(tmp_path):
    """Exported rays pass upstream `WindingInferenceStore(..., verify=True)`, ray_orientation,
    `sample_relative`, `sample_adjacent`, and `get_winding_inference_losses`!
    """
    torch = pytest.importorskip("torch")
    upstream = _load_upstream_winding_supervision(tmp_path)

    # Create a clean 4-wrap cylindrical scroll centered at (y=500, x=500), spacing dr=12.0 vx
    r0, dr = 180.0, 12.0
    zs = np.linspace(50.0, 230.0, 20, dtype=np.float32)
    thetas = np.linspace(-0.5, 0.5, 24, dtype=np.float32)
    zg, tg = np.meshgrid(zs, thetas, indexing="ij")
    patches = []
    for k in range(4):
        rk = r0 + k * dr
        xg = 500.0 + rk * np.cos(tg)
        yg = 500.0 + rk * np.sin(tg)
        patches.append(TifxyzPatch(name=f"wrap_{k}", x=xg, y=yg, z=zg, valid=np.ones_like(xg, dtype=bool)))

    def umbilicus_yx(z):
        z_arr = np.asarray(z, dtype=np.float64)
        return np.column_stack([np.full_like(z_arr, 500.0), np.full_like(z_arr, 500.0)])

    cfg = HolonomyConfig(
        ray_spacing_vx=28.0,
        ray_half_len_vx=80.0,
        min_subpatch_quads=16,
        z_to_umbilicus_yx=umbilicus_yx,
    )
    _, cert_rays, report = run_holonomy_audit_and_crop(patches, cfg)
    assert report.num_certified_rays > 10

    store_dir = tmp_path / "winding_store"
    manifest = export_winding_inference_store(cert_rays, store_dir, rays_per_shard=8)
    assert manifest["num_rays"] == len(cert_rays)
    assert len(manifest["shards"]) >= 2  # Exercises multi-shard loading & offset concatenation!

    # Strict upstream load with SHA-256 + canonical manifest fingerprint verification!
    store = upstream.load_winding_inference_store(
        store_dir,
        device="cpu",
        verify=True,
        z_range=(40.0, 240.0),
        z_to_umbilicus_yx=umbilicus_yx,
    )
    assert store.num_z_eligible_rays == len(cert_rays)
    assert store.num_inward_rays == 0  # All rays properly oriented outward!

    gen = torch.Generator().manual_seed(0)
    rel = store.sample_relative(32, 1, 3, generator=gen)
    adj = store.sample_adjacent(32, generator=gen)
    assert rel["points"].shape == (32, 2, 3)
    assert adj["points"].shape == (32, 2, 3)
    assert torch.all(rel["target"] >= 1.0)
    assert torch.allclose(adj["target"], torch.ones_like(adj["target"]))

    # Evaluate upstream `get_winding_inference_losses` using the exact true cylindrical centering!
    def true_spiral_transform(pts_zyx: torch.Tensor) -> torch.Tensor:
        out = pts_zyx.clone()
        out[..., 1] = out[..., 1] - 500.0
        out[..., 2] = out[..., 2] - 500.0
        return out

    class _FullShellMap:
        def lookup(self, scan_zyx: torch.Tensor):
            rad = torch.linalg.norm(scan_zyx[..., 1:] - 500.0, dim=-1)
            shell_r = torch.full_like(rad, 400.0)
            conf = torch.ones_like(rad)
            valid = torch.ones(rad.shape, dtype=torch.bool, device=rad.device)
            return shell_r, rad, conf, valid

    fit_cfg = {
        "sample_count_winding_model_relative_pairs": 64,
        "sample_count_winding_model_density_pairs": 64,
        "loss_weight_dense_spacing": 1.0,
        "loss_weight_dense_spacing_density": 1.0,
        "winding_model_relative_pair_delta": (1, 3),
        "winding_model_huber_delta": 1.0,
    }
    losses, metrics = upstream.get_winding_inference_losses(
        true_spiral_transform,
        torch.tensor(dr, dtype=torch.float32),
        store,
        _FullShellMap(),
        fit_cfg,
        z_begin=40.0,
        z_end=240.0,
        generator=gen,
        with_metrics=True,
    )
    assert metrics["dense_spacing_winding_model_relative_valid_fraction"] == 1.0
    assert metrics["dense_spacing_winding_model_density_valid_fraction"] == 1.0
    # True radial spacing == dr -> predicted winding difference == exact integer target -> near-zero loss!
    assert float(losses["dense_spacing_winding_model_relative"].item()) < 1e-3
    assert float(losses["dense_spacing_winding_model_density"].item()) < 1e-3


def test_gapless_split_eliminates_missing_sheet_undercount():
    """When a ray crosses wraps [0, 1, 2] then misses 3 untracked sheets (gap=40 vx) and hits
    wraps [6, 7], gapless splitting breaks it into two clean 1-wrap runs ([0,1,2] and [0,1])
    so fit_spiral.py never sees a false Δw=1 across a 40 vx missing-sheet void!
    """
    n_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    crossings = [
        RayCrossing(t=0.0, patch_idx=0, u=0.0, v=0.0, normal_xyz=n_vec, level=0),
        RayCrossing(t=10.0, patch_idx=1, u=0.0, v=0.0, normal_xyz=n_vec, level=1),
        RayCrossing(t=20.0, patch_idx=2, u=0.0, v=0.0, normal_xyz=n_vec, level=2),
        # 40 vx missing-sheet void!
        RayCrossing(t=60.0, patch_idx=6, u=0.0, v=0.0, normal_xyz=n_vec, level=3),
        RayCrossing(t=70.0, patch_idx=7, u=0.0, v=0.0, normal_xyz=n_vec, level=4),
    ]
    ray = CastRay(
        ray_id=0,
        origin_xyz=np.array([100.0, 100.0, 100.0], dtype=np.float32),
        dir_xyz=n_vec,
        source_patch_idx=0,
        crossings=crossings,
    )
    split_rays, max_gap = split_rays_at_missing_sheet_gaps([ray])
    assert max_gap < 25.0
    assert len(split_rays) == 2
    assert [c.level for c in split_rays[0].crossings] == [0, 1, 2]
    assert [c.level for c in split_rays[1].crossings] == [0, 1]
