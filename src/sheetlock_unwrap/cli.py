"""Unified command-line interface for `sheetlock-unwrap` (v1 + v2)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from .auto_seed_grow import DEFAULT_MERGER_LOCK_PARAMS, calibrate_merger_ct_thresholds
from .ct_snap import CTSnapConfig, make_numpy_ct_sampler, make_zarr_ct_sampler, snap_patches_non_colliding
from .fiber_align import canonicalize_tifxyz_scroll_orientation
from .ink_column_constraints import (
    InkConstraintConfig,
    export_same_winding_constraints_json,
    extract_ink_line_constraints,
    extract_intercolumnar_gap_constraints,
)
from .ray_holonomy import HolonomyConfig, run_holonomy_audit_and_crop
from .tifxyz_io import TifxyzPatch, discover_tifxyz_dirs, read_tifxyz, write_tifxyz
from .winding_ray_export import export_relative_winding_pcls, export_winding_inference_store


def _load_umbilicus_json_z_to_yx(path: str | Path, coordinate_scale: float = 1.0):
    """Load an official ScrollPrize `umbilicus.json` control_points table into z -> (y, x)."""
    import numpy as np

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pts = sorted(data["control_points"], key=lambda p: float(p["z"]))
    zs = np.asarray([float(p["z"]) for p in pts], dtype=np.float64) * float(coordinate_scale)
    ys = np.asarray([float(p["y"]) for p in pts], dtype=np.float64) * float(coordinate_scale)
    xs = np.asarray([float(p["x"]) for p in pts], dtype=np.float64) * float(coordinate_scale)

    def _fn(z_arr):
        za = np.asarray(z_arr, dtype=np.float64)
        return np.column_stack([np.interp(za, zs, ys), np.interp(za, zs, xs)])

    return _fn


def _parse_crop_bounds(spec: str, shape: tuple[int, int, int]) -> tuple[slice, slice, slice]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--crop must have 3 comma-separated z0:z1,y0:y1,x0:x1 slices, got {spec!r}")
    slices: list[slice] = []
    for part, dim in zip(parts, shape):
        lo_s, hi_s = part.split(":")
        lo = max(0, int(lo_s)) if lo_s.strip() else 0
        hi = min(int(dim), int(hi_s)) if hi_s.strip() else int(dim)
        if hi <= lo:
            raise ValueError(f"Empty crop range {part!r} for axis size {dim}")
        slices.append(slice(lo, hi))
    return slices[0], slices[1], slices[2]


def _load_npz_volume(path: str | Path, npz_key: str | None = None):
    import numpy as np

    with np.load(path) as npz:
        if npz_key:
            if npz_key not in npz:
                raise KeyError(f"Key {npz_key!r} not found in {path}; available: {list(npz.keys())}")
            return np.asarray(npz[npz_key])
        preferred = ("ct_u8", "ct", "volume", "stack", "arr_0")
        chosen_key = next((k for k in preferred if k in npz), None)
        if chosen_key is None:
            chosen_key = next((k for k in npz.keys() if npz[k].ndim >= 2), None)
        if chosen_key is None:
            raise ValueError(f"No >=2D array found in {path}")
        return np.asarray(npz[chosen_key])


def _load_ct_source(input_npz: str | None, npz_key: str | None, ct_zarr: str | None, crop: str | None):
    import numpy as np

    if bool(input_npz) == bool(ct_zarr):
        raise ValueError("Specify exactly one of --input-npz or --ct-zarr.")
    if input_npz:
        vol = _load_npz_volume(input_npz, npz_key)
        if crop and vol.ndim == 3:
            sz, sy, sx = _parse_crop_bounds(crop, tuple(int(s) for s in vol.shape))
            vol = vol[sz, sy, sx]
        return vol, make_numpy_ct_sampler(vol)

    import zarr

    arr = zarr.open(ct_zarr, mode="r")
    shape = tuple(int(s) for s in arr.shape)
    if len(shape) != 3:
        raise ValueError(f"Expected 3D Zarr CT volume, got shape {shape}")
    if crop:
        sz, sy, sx = _parse_crop_bounds(crop, shape)
        sub = np.asarray(arr[sz, sy, sx])
        return sub, make_numpy_ct_sampler(sub, origin_zyx=(sz.start, sy.start, sx.start))
    return arr, make_zarr_ct_sampler(arr, max_cached_chunks=64)


# ---------------------------------------------------------------------------
# Preserved v1 subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_audit(args: argparse.Namespace) -> int:
    patch_dirs = discover_tifxyz_dirs(args.input_dir)
    if not patch_dirs:
        print(f"No tifxyz patches found under {args.input_dir}", file=sys.stderr)
        return 1

    patches = [read_tifxyz(p) for p in patch_dirs]
    z_to_umb = _load_umbilicus_json_z_to_yx(args.umbilicus_json) if args.umbilicus_json else None
    cfg = HolonomyConfig(
        ray_spacing_vx=args.ray_spacing,
        ray_half_len_vx=args.ray_half_len,
        same_winding_tol_vx=args.same_winding_tol,
        jump_margin_cells=args.jump_margin_cells,
        min_subpatch_quads=args.min_subpatch_quads,
        max_holonomy_passes=args.max_passes,
        z_to_umbilicus_yx=z_to_umb,
    )
    clean_patches, certified_rays, report = run_holonomy_audit_and_crop(patches, cfg)

    out_root = Path(args.out_dir)
    out_patches = out_root / "clean_patches"
    out_patches.mkdir(parents=True, exist_ok=True)
    for cp in clean_patches:
        write_tifxyz(cp, out_patches / cp.name)

    if args.export_rays:
        ray_store_dir = out_root / "winding_inference"
        export_winding_inference_store(
            certified_rays,
            ray_store_dir,
            source_metadata={"input_dir": str(Path(args.input_dir).resolve())},
        )
        export_relative_winding_pcls(certified_rays, out_root / "relative_winding_pcls.json")

    report_path = out_root / "holonomy_report.json"
    report_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(json.dumps(asdict(report), indent=2))
    return 0


def _cmd_snap(args: argparse.Namespace) -> int:
    import zarr

    patch_dirs = discover_tifxyz_dirs(args.input_dir)
    if not patch_dirs:
        print(f"No tifxyz patches found under {args.input_dir}", file=sys.stderr)
        return 1
    patches = [read_tifxyz(p) for p in patch_dirs]
    arr = zarr.open(args.ct_zarr, mode="r")
    sampler = make_zarr_ct_sampler(arr, max_cached_chunks=64)
    cfg = CTSnapConfig(
        max_snap_vx=args.max_snap_vx,
        min_sheet_gap_vx=args.min_sheet_gap,
        ct_gap_drop=args.ct_gap_drop,
        auto_calibrate_ct=args.auto_calibrate_ct,
    )
    snapped, stats = snap_patches_non_colliding(patches, sampler, cfg)
    out_root = Path(args.out_dir)
    out_patches = out_root / "snapped_patches"
    out_patches.mkdir(parents=True, exist_ok=True)
    for sp in snapped:
        write_tifxyz(sp, out_patches / sp.name)
    summary = [asdict(s) for s in stats]
    (out_root / "ct_snap_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ink_anchors(args: argparse.Namespace) -> int:
    import tifffile

    patch = read_tifxyz(args.patch_dir)
    ink_map = tifffile.imread(args.ink_tif)
    cfg = InkConstraintConfig(ink_threshold=args.ink_threshold)
    text_lines = extract_ink_line_constraints(patch, ink_map, cfg)
    gaps = extract_intercolumnar_gap_constraints(patch, ink_map, cfg)
    out_path = export_same_winding_constraints_json(text_lines + gaps, args.out_json)
    print(
        json.dumps(
            {
                "patch": patch.name,
                "ink_text_lines": len(text_lines),
                "intercolumnar_gaps": len(gaps),
                "output": str(out_path),
            },
            indent=2,
        )
    )
    return 0


def _cmd_calibrate_ct(args: argparse.Namespace) -> int:
    import numpy as np

    if bool(args.input_npz) == bool(args.ct_zarr):
        print("Specify exactly one of --input-npz or --ct-zarr.", file=sys.stderr)
        return 2

    if args.input_npz:
        with np.load(args.input_npz) as npz:
            if args.npz_key:
                if args.npz_key not in npz:
                    print(
                        f"Key {args.npz_key!r} not found in {args.input_npz}; available: {list(npz.keys())}",
                        file=sys.stderr,
                    )
                    return 1
                ct_sample = np.asarray(npz[args.npz_key])
            else:
                preferred = ("ct_u8", "ct", "volume", "arr_0")
                chosen_key = next((k for k in preferred if k in npz), None)
                if chosen_key is None:
                    chosen_key = next((k for k in npz.keys() if npz[k].ndim >= 2), None)
                if chosen_key is None:
                    print(f"No >=2D array found in {args.input_npz}", file=sys.stderr)
                    return 1
                ct_sample = np.asarray(npz[chosen_key])
    else:
        import zarr

        arr = zarr.open(args.ct_zarr, mode="r")
        shape = tuple(int(s) for s in arr.shape)
        if len(shape) != 3:
            print(f"Expected 3D Zarr CT volume, got shape {shape}", file=sys.stderr)
            return 1
        if args.crop:
            sz, sy, sx = _parse_crop_bounds(args.crop, shape)
            ct_sample = np.asarray(arr[sz, sy, sx])
        else:
            # Sample a bounded central subvolume (at most 128^3) to avoid large OME-Zarr pulls
            half = 64
            cz, cy, cx = shape[0] // 2, shape[1] // 2, shape[2] // 2
            ct_sample = np.asarray(
                arr[
                    max(0, cz - half) : min(shape[0], cz + half),
                    max(0, cy - half) : min(shape[1], cy + half),
                    max(0, cx - half) : min(shape[2], cx + half),
                ]
            )

    report = calibrate_merger_ct_thresholds(ct_sample)
    if args.out_params_json:
        merged = dict(DEFAULT_MERGER_LOCK_PARAMS)
        if args.base_params_json:
            merged.update(json.loads(Path(args.base_params_json).read_text(encoding="utf-8")))
        merged["merger_ct_gap_enable"] = True
        merged["merger_ct_sheet_min"] = report["merger_ct_sheet_min"]
        merged["merger_ct_gap_drop"] = report["merger_ct_gap_drop"]
        out_path = Path(args.out_params_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")
        report["out_params_json"] = str(out_path)

    print(json.dumps(report, indent=2))
    return 0


def _cmd_orient(args: argparse.Namespace) -> int:
    patch = read_tifxyz(args.patch_dir)
    z_to_umb = _load_umbilicus_json_z_to_yx(args.umbilicus_json) if args.umbilicus_json else None
    aligned, report = canonicalize_tifxyz_scroll_orientation(patch, z_to_umbilicus_yx=z_to_umb)
    out_dir = Path(args.out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    write_tifxyz(aligned, out_dir)
    payload = report.to_dict()
    payload["patch"] = patch.name
    payload["output"] = str(out_dir)
    print(json.dumps(payload, indent=2))
    return 0


# ---------------------------------------------------------------------------
# v2 subcommand handlers (Steps 1-4)
# ---------------------------------------------------------------------------


def _cmd_census(args: argparse.Namespace) -> int:
    from .air_gap_census import AirGapConfig, scan_air_gap_census

    if bool(args.input_npz) == bool(args.ct_zarr):
        print("Specify exactly one of --input-npz or --ct-zarr.", file=sys.stderr)
        return 2

    ct_src, _ = _load_ct_source(args.input_npz, args.npz_key, args.ct_zarr, args.crop)
    cfg = AirGapConfig(
        t_sheet=args.t_sheet,
        t_air=args.t_air,
        n_air=args.n_air,
        min_area_cm2=args.min_area_cm2,
        voxel_size_um=args.voxel_size_um,
        auto_calibrate_ct=args.auto_calibrate_ct,
    )
    candidates = scan_air_gap_census(ct_src, cfg=cfg)
    payload = {
        "num_candidates": len(candidates),
        "candidates": [asdict(c) for c in candidates],
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_bridge_close(args: argparse.Namespace) -> int:
    from .hole_bridge_closure import HoleBridgeConfig, close_and_certify_surface

    if bool(args.input_npz) == bool(args.ct_zarr):
        print("Specify exactly one of --input-npz or --ct-zarr.", file=sys.stderr)
        return 2

    patch_dirs = discover_tifxyz_dirs(args.input_dir)
    if not patch_dirs:
        print(f"No tifxyz patches found under {args.input_dir}", file=sys.stderr)
        return 1
    patches = [read_tifxyz(p) for p in patch_dirs]
    _, ct_sampler = _load_ct_source(args.input_npz, args.npz_key, args.ct_zarr, args.crop)

    bcfg = HoleBridgeConfig(
        max_iters=args.max_iters,
        max_residual_vx=args.max_residual_vx,
        gap_prominence=args.gap_prominence,
    )
    certified, report = close_and_certify_surface(patches, ct_sampler, bridge_cfg=bcfg)

    out_root = Path(args.out_dir)
    out_patches = out_root / "certified_patches"
    out_patches.mkdir(parents=True, exist_ok=True)
    for cp in certified:
        write_tifxyz(cp, out_patches / cp.name)
    rep_dict = asdict(report)
    (out_root / "bridge_closure_report.json").write_text(json.dumps(rep_dict, indent=2), encoding="utf-8")
    print(json.dumps(rep_dict, indent=2))
    return 0


def _cmd_fiber_arap(args: argparse.Namespace) -> int:
    import numpy as np

    from .fiber_arap import (
        FiberArapConfig,
        FiberFieldConfig,
        estimate_fiber_field_projection,
        export_compliant_tifxyz,
        solve_fiber_conditioned_arap,
    )

    patch = read_tifxyz(args.patch_dir)
    h, w = patch.shape
    if args.stack_npz:
        stack_dhw = _load_npz_volume(args.stack_npz, args.npz_key)
        field = estimate_fiber_field_projection(stack_dhw, patch.valid, cfg=FiberFieldConfig())
    else:
        field = {
            "angle": np.zeros((1, 1), dtype=np.float32),
            "weight": np.ones((1, 1), dtype=np.float32),
            "ys": np.array([h / 2.0], dtype=np.float32),
            "xs": np.array([w / 2.0], dtype=np.float32),
        }

    arap_cfg = FiberArapConfig(
        grid_step_px=args.grid_step_px,
        lam_fiber=args.lam_fiber,
        export_step=args.export_step,
        voxel_size_um=args.voxel_size_um,
    )
    solved = solve_fiber_conditioned_arap(patch.points_zyx, patch.valid, field, cfg=arap_cfg)
    recharted_zyx = solved.get("recharted_points_zyx", solved.get("recharted_pts_zyx", solved.get("points_zyx")))
    recharted_valid = solved.get("valid_mask", solved.get("valid", patch.valid))

    out_name = args.name or f"{patch.name}_arap"
    exported, scale_res = export_compliant_tifxyz(
        recharted_zyx,
        recharted_valid,
        args.out_dir,
        out_name,
        cfg=arap_cfg,
    )
    payload = {
        "patch": exported.name,
        "out_dir": str(Path(args.out_dir)),
        "scale_audit": asdict(scale_res),
    }
    print(json.dumps(payload, indent=2))
    return 0 if scale_res.passed else 1


def _load_map_file(directory: Path, stem: str):
    import numpy as np
    import tifffile

    for ext in (".tif", ".tiff", ".png", ".npy"):
        cand = directory / f"{stem}{ext}"
        if cand.is_file():
            if ext == ".npy":
                return np.load(cand)
            return tifffile.imread(cand)
    raise FileNotFoundError(f"Missing map for {stem!r} under {directory}")


def _cmd_radar(args: argparse.Namespace) -> int:
    import numpy as np
    import tifffile

    from .artifact_radar import MODEL_REGISTRY, RadarConfig, compute_forward_reverse_radar
    from .greek_lexicon import score_unspaced_greek_ngrams

    fwd_dir = Path(args.fwd_dir)
    rev_dir = Path(args.rev_dir)
    fwd_maps = {name: _load_map_file(fwd_dir, name) for name in MODEL_REGISTRY}
    rev_maps = {name: _load_map_file(rev_dir, name) for name in MODEL_REGISTRY}
    shape = next(iter(fwd_maps.values())).shape[:2]
    if args.mask_tif:
        valid_mask = tifffile.imread(args.mask_tif) > 0
    else:
        valid_mask = np.ones(shape, dtype=bool)

    rcfg = RadarConfig(
        min_agree_models=args.min_agree_models,
        max_rev_activation=args.max_rev_activation,
        min_pixel_osr=args.min_pixel_osr,
    )
    res = compute_forward_reverse_radar(fwd_maps, rev_maps, valid_mask, cfg=rcfg)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        out_dir / "consensus_map.tif",
        np.clip(np.rint(res.consensus_map * 255.0), 0, 255).astype(np.uint8),
        compression="zlib",
    )
    summary = res.summary_dict()
    if args.candidate_greek:
        summary["greek_lexicon"] = score_unspaced_greek_ngrams(args.candidate_greek)
    (out_dir / "radar_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_verify_scale(args: argparse.Namespace) -> int:
    from .fiber_arap import validate_tifxyz_scale_1to1

    patch_dirs = discover_tifxyz_dirs(args.input_dir)
    if not patch_dirs:
        print(f"No tifxyz patches found under {args.input_dir}", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    all_ok = True
    for pdir in patch_dirs:
        patch = read_tifxyz(pdir)
        res = validate_tifxyz_scale_1to1(patch, tol_vx=args.tol_vx)
        all_ok = all_ok and bool(res.passed)
        results.append({"patch": patch.name, **asdict(res)})

    payload = {"all_passed": all_ok, "patches": results}
    print(json.dumps(payload, indent=2))
    return 0 if all_ok else 1


def _cmd_run_v2(args: argparse.Namespace) -> int:
    import numpy as np

    from .air_gap_census import AirGapConfig, extract_air_gap_surface, scan_air_gap_census
    from .artifact_radar import resample_stack_864um
    from .fiber_arap import (
        FiberArapConfig,
        export_compliant_tifxyz,
        solve_fiber_conditioned_arap,
    )
    from .hole_bridge_closure import HoleBridgeConfig, close_and_certify_surface

    if bool(args.input_npz) == bool(args.ct_zarr):
        print("Specify exactly one of --input-npz or --ct-zarr.", file=sys.stderr)
        return 2

    ct_src, ct_sampler = _load_ct_source(args.input_npz, args.npz_key, args.ct_zarr, args.crop)
    acfg = AirGapConfig(
        min_area_cm2=args.min_area_cm2,
        voxel_size_um=args.voxel_size_um,
        auto_calibrate_ct=True,
    )
    candidates = scan_air_gap_census(ct_src, cfg=acfg)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if not candidates:
        payload = {"candidates": 0, "exported_patches": []}
        (out_root / "run_v2_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    top = candidates[0]
    surf = extract_air_gap_surface(ct_src, top, cfg=acfg, pad_vx=8)
    certified, bridge_rep = close_and_certify_surface([surf], ct_sampler, bridge_cfg=HoleBridgeConfig())

    z0, z1, y0, y1, x0, x1 = top.bbox_zyx
    dz = int(ct_src.shape[0])
    bz0 = max(0, int(z0) - 16)
    bz1 = min(dz, int(z1) + 17)
    slab = np.asarray(ct_src[bz0:bz1, y0:y1, x0:x1], dtype=np.float32)

    exported_summaries: list[dict[str, Any]] = []
    arap_cfg = FiberArapConfig(
        lam_fiber=args.lam_fiber,
        export_step=args.export_step,
        voxel_size_um=args.voxel_size_um,
    )
    for idx, cp in enumerate(certified):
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
            out_root / "exported_patches" / f"{cp.name}_v2_{idx:02d}",
            f"{cp.name}_v2_{idx:02d}",
            cfg=arap_cfg,
        )
        # Also verify Step 4 8.64 um stack resampling on a bounded central window
        win_stack = slab[: min(33, slab.shape[0]), : min(48, slab.shape[1]), : min(48, slab.shape[2])]
        win864, _ = resample_stack_864um(win_stack, native_um=args.voxel_size_um)
        exported_summaries.append(
            {
                "patch": exp_patch.name,
                "scale_audit": asdict(scale_res),
                "resampled_864um_shape": list(win864.shape),
            }
        )

    payload = {
        "candidates": len(candidates),
        "top_candidate": asdict(top),
        "bridge_closure": asdict(bridge_rep),
        "exported_patches": exported_summaries,
    }
    (out_root / "run_v2_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Offline synthetic 4-step end-to-end --self-test
# ---------------------------------------------------------------------------


def _run_self_test() -> int:
    """Offline synthetic CPU check of Steps 1-4 + Greek lexicon in < 10s."""
    import numpy as np

    from .air_gap_census import (
        AirGapCandidate,
        AirGapConfig,
        AirGapSurface,
        detect_air_papyrus_crossings,
        peel_single_face,
        scan_air_gap_census,
    )
    from .artifact_radar import (
        MODEL_REGISTRY,
        RadarConfig,
        compute_forward_reverse_radar,
        resample_stack_864um,
        slice_stack_for_model,
    )
    from .fiber_arap import (
        FiberArapConfig,
        FiberFieldConfig,
        estimate_fiber_field_projection,
        export_compliant_tifxyz,
        solve_fiber_conditioned_arap,
        validate_tifxyz_scale_1to1,
    )
    from .greek_lexicon import score_unspaced_greek_ngrams
    from .hole_bridge_closure import (
        HoleBridgeConfig,
        bridge_thin_contact_holes,
        check_two_sided_return_consistency,
        close_and_certify_surface,
    )

    t0 = time.perf_counter()

    # --- Step 1: Air-gap crossings + single-face peel + census ---
    d_vol, h_vol, w_vol = 40, 80, 80
    zz = np.arange(d_vol, dtype=np.float32)[:, None, None]
    yy, xx = np.mgrid[0:h_vol, 0:w_vol].astype(np.float32)
    z_sheet = 16.0 + 1.2 * np.sin((xx - 40.0) / 18.0) + 0.02 * (yy - 40.0)
    # Sharp air (< 40) -> papyrus (~165) sheet band (3-4 vx thick) and second wrap at +12 vx
    ct_vol = np.full((d_vol, h_vol, w_vol), 35.0, dtype=np.float32)
    in_sheet1 = (zz >= z_sheet[None, :, :]) & (zz <= z_sheet[None, :, :] + 3.0)
    in_sheet2 = (zz >= z_sheet[None, :, :] + 12.0) & (zz <= z_sheet[None, :, :] + 15.0)
    ct_vol = np.where(in_sheet1, 165.0, ct_vol)
    ct_vol = np.where(in_sheet2, 160.0, ct_vol)
    ct_vol = np.clip(ct_vol, 0.0, 255.0)

    crossings, _ = detect_air_papyrus_crossings(ct_vol, t_sheet=100.0, t_air=92.0, n_air=2, sigma_lat=1.0)
    assert crossings.shape[1:] == (h_vol, w_vol)
    seed_k = float(crossings[0, h_vol // 2, w_vol // 2])
    assert np.isfinite(seed_k), "Expected valid air->papyrus crossing at center"
    height_hw, reached = peel_single_face(crossings, (h_vol // 2, w_vol // 2, seed_k), tol=2.0)
    assert int(reached.sum()) > 0.7 * h_vol * w_vol, "Peel covered too little of synthetic sheet"

    census_cfg = AirGapConfig(min_area_cm2=0.0001, auto_calibrate_ct=False, voxel_size_um=9.362)
    candidates = scan_air_gap_census(ct_vol, cfg=census_cfg)
    assert len(candidates) >= 1, "Air-gap census found 0 candidates on synthetic scroll"

    # --- Step 2: Hole bridge + two-sided consistency + holonomy + non-colliding snap ---
    valid_s2 = reached.copy()
    support_s2 = reached.copy()
    support_s2[32:44, 32:44] = False
    valid_s2[35:41, 35:41] = False

    pts_zyx_3hw = np.stack(
        [
            np.where(valid_s2, height_hw, np.float32(-1.0)),
            np.where(valid_s2, yy, np.float32(-1.0)),
            np.where(valid_s2, xx, np.float32(-1.0)),
        ],
        axis=0,
    ).astype(np.float32)
    nrm_zyx_3hw = np.zeros_like(pts_zyx_3hw)
    nrm_zyx_3hw[0, valid_s2] = -1.0

    cand0 = AirGapCandidate(
        candidate_id="selftest_face",
        bbox_zyx=(0, 0, 0, d_vol, h_vol, w_vol),
        center_xyz=(40.0, 40.0, float(np.nanmedian(height_hw[reached]))),
        area_cm2=0.01,
        open_air_fraction=0.95,
        mean_papyrus_ct=150.0,
        gap_depth_p50_vx=4.0,
        cleanliness_score=0.95,
        seed_xyz=(40.0, 40.0, seed_k),
    )
    surf = AirGapSurface(
        candidate=cand0,
        points_zyx=pts_zyx_3hw,
        normals_zyx=nrm_zyx_3hw,
        valid=valid_s2,
        support=support_s2,
        crossings_k=crossings,
    )
    sampler = make_numpy_ct_sampler(ct_vol)
    bridged_surf, bridge_info = bridge_thin_contact_holes(surf, sampler, HoleBridgeConfig(max_iters=4))
    assert int(bridged_surf.valid.sum()) >= int(valid_s2.sum())

    # Two-sided return check on an interior block
    block_mask = np.zeros((h_vol, w_vol), dtype=bool)
    block_mask[32:48, 32:48] = True
    two_sided = check_two_sided_return_consistency(crossings, height_hw, block_mask)
    assert hasattr(two_sided, "admitted")

    certified_patches, closure_rep = close_and_certify_surface([bridged_surf], sampler)
    assert len(certified_patches) >= 1
    assert closure_rep.bad_fold_quads == 0
    assert closure_rep.self_intersect_quads == 0
    assert closure_rep.holonomy_inconsistent_pairs == 0
    assert closure_rep.collisions == 0

    # --- Step 3: Fiber projection + ARAP + compliant export + 1:1 scale validation ---
    d_st, h_st, w_st = 33, 64, 64
    yy_s, xx_s = np.mgrid[0:h_st, 0:w_st].astype(np.float32)
    fiber_tex = 128.0 + 35.0 * np.sin(2.0 * np.pi * (0.15 * xx_s + yy_s) / 7.0)
    stack_dhw = np.repeat(fiber_tex[None, :, :], d_st, axis=0).astype(np.float32)
    valid_st = np.ones((h_st, w_st), dtype=bool)

    pts_zyx_hw3 = np.stack(
        [
            100.0 + 0.05 * xx_s,
            50.0 + yy_s,
            50.0 + xx_s,
        ],
        axis=-1,
    ).astype(np.float32)

    field = estimate_fiber_field_projection(
        stack_dhw,
        valid_st,
        cfg=FiberFieldConfig(block_px=32, step_px=16),
    )
    solved = solve_fiber_conditioned_arap(
        pts_zyx_hw3,
        valid_st,
        field,
        cfg=FiberArapConfig(grid_step_px=4, iters=30, export_step=2),
    )
    recharted_zyx = solved.get("recharted_points_zyx", solved.get("recharted_pts_zyx", solved.get("points_zyx")))
    recharted_valid = solved.get("valid_mask", solved.get("valid", valid_st))

    with tempfile.TemporaryDirectory() as tmpd:
        exp_patch, scale_res = export_compliant_tifxyz(
            recharted_zyx,
            recharted_valid,
            tmpd,
            "selftest_arap",
            cfg=FiberArapConfig(export_step=2, voxel_size_um=9.362),
        )
        assert scale_res.passed, f"Scale validation failed: {scale_res}"
        recheck = validate_tifxyz_scale_1to1(exp_patch)
        assert recheck.passed
        assert recheck.bad_fold_quads == 0
        assert recheck.self_intersect_quads == 0

    # --- Step 4: 8.64 um resampling + 4-model forward-vs-reversed radar + Greek lexicon ---
    win864, z_off = resample_stack_864um(stack_dhw, native_um=9.362, target_um=8.64, depth=17)
    assert win864.shape[0] == 17 and len(z_off) == 17
    for m_name, spec in MODEL_REGISTRY.items():
        sl_f = slice_stack_for_model(stack_dhw, model_name=m_name, in_depth=spec.default_depth, reverse=False)
        sl_r = slice_stack_for_model(stack_dhw, model_name=m_name, in_depth=spec.default_depth, reverse=True)
        assert sl_f.shape == sl_r.shape
        assert np.allclose(sl_r, sl_f[::-1])

    rh, rw = 96, 128
    valid_r = np.ones((rh, rw), dtype=bool)
    fwd_sig = np.zeros((rh, rw), dtype=np.float32)
    rev_sig = np.zeros((rh, rw), dtype=np.float32)
    # 3 crisp Greek text rows (letter-scale strokes) that appear strongly in forward only
    for r in (20, 44, 68):
        for c in range(16, 112, 14):
            fwd_sig[r - 3 : r + 3, c : c + 6] = 0.85
            rev_sig[r - 3 : r + 3, c : c + 6] = 0.05
    # Bidirectional crack / hole-edge artifact lighting up in BOTH forward & reversed
    fwd_sig[80:90, 20:100] = 0.80
    rev_sig[80:90, 20:100] = 0.72

    fwd_maps = {m: fwd_sig.copy() for m in MODEL_REGISTRY}
    rev_maps = {m: rev_sig.copy() for m in MODEL_REGISTRY}
    radar_res = compute_forward_reverse_radar(fwd_maps, rev_maps, valid_r, cfg=RadarConfig())
    assert radar_res.consensus_map[85, 60] == 0.0, "Bidirectional crack artifact was not suppressed"
    assert radar_res.consensus_map[20, 18] > 0.5, "Forward ink stroke was lost"
    assert radar_res.artifact_rejected_frac > 0.2
    assert radar_res.row_score > 0.4
    assert len(radar_res.candidate_rows) >= 3

    lex = score_unspaced_greek_ngrams("ΔΙΚΑΙΑΛΟΓΟΝΕΡΓΟΝ")
    assert "ΔΙΚΑΙΑ" in lex["top_words"] and "ΛΟΓΟΝ" in lex["top_words"]
    assert lex["plausibility_score"] > 0.7

    elapsed = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "self_test": "PASS",
                "elapsed_s": round(elapsed, 3),
                "step1_candidates": len(candidates),
                "step2_bridge_info": {k: v for k, v in bridge_info.items() if isinstance(v, (int, float, bool, str))},
                "step2_closure": asdict(closure_rep),
                "step3_scale_passed": scale_res.passed,
                "step4_resampled_shape": list(win864.shape),
                "step4_radar": radar_res.summary_dict(),
                "step4_greek_lexicon": {
                    "top_words": lex["top_words"],
                    "plausibility_score": lex["plausibility_score"],
                },
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sheetlock-unwrap")
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline synthetic Steps 1-4 CPU verification suite and exit.",
    )
    sub = p.add_subparsers(dest="command", required=False)

    # --- Preserved v1 subcommands ---
    pa = sub.add_parser(
        "audit",
        help="Audit tifxyz patches for sheet switches, auto-crop jumps, and export spiral-fitting rays.",
    )
    pa.add_argument("--input-dir", required=True, help="Directory containing tifxyz patch folders.")
    pa.add_argument("--out-dir", required=True, help="Output directory for clean patches and rays.")
    pa.add_argument("--ray-spacing", type=float, default=40.0)
    pa.add_argument("--ray-half-len", type=float, default=120.0)
    pa.add_argument("--same-winding-tol", type=float, default=3.0)
    pa.add_argument("--jump-margin-cells", type=int, default=1)
    pa.add_argument("--min-subpatch-quads", type=int, default=25)
    pa.add_argument("--max-passes", type=int, default=3, help="Max multi-pass holonomy iterations.")
    pa.add_argument("--umbilicus-json", default=None, help="Optional ScrollPrize umbilicus.json for outward ray orientation.")
    pa.add_argument("--export-rays", action="store_true", help="Also export native winding_inference store.")
    pa.set_defaults(func=_cmd_audit)

    ps = sub.add_parser(
        "snap",
        help="Non-colliding CT label snapping onto physical papyrus ridges with dark-gap barriers.",
    )
    ps.add_argument("--input-dir", required=True, help="Directory containing tifxyz patch folders.")
    ps.add_argument("--ct-zarr", required=True, help="Path to CT Zarr level-0 array (e.g. volume.zarr/0).")
    ps.add_argument("--out-dir", required=True, help="Output directory for snapped patches.")
    ps.add_argument("--max-snap-vx", type=float, default=3.5)
    ps.add_argument("--min-sheet-gap", type=float, default=4.0)
    ps.add_argument("--ct-gap-drop", type=float, default=25.0)
    ps.add_argument(
        "--auto-calibrate-ct",
        action="store_true",
        help="Calibrate CT sheet-floor and dark-gap thresholds from local scan percentiles.",
    )
    ps.set_defaults(func=_cmd_snap)

    pi = sub.add_parser(
        "ink-anchors",
        help="Extract 3D same-winding hard constraints from ink text lines and intercolumnar gaps.",
    )
    pi.add_argument("--patch-dir", required=True, help="Single tifxyz patch directory.")
    pi.add_argument("--ink-tif", required=True, help="Aligned 2D ink prediction TIFF/PNG.")
    pi.add_argument("--out-json", required=True, help="Output JSON path for 3D constraints.")
    pi.add_argument("--ink-threshold", type=float, default=0.55)
    pi.set_defaults(func=_cmd_ink_anchors)

    pc = sub.add_parser(
        "calibrate-ct",
        help="Derive per-scan VC3D PR #2900 merger_ct_sheet_min / merger_ct_gap_drop thresholds from CT percentiles.",
    )
    pc.add_argument("--input-npz", default=None, help="Path to an .npz file containing a CT intensity crop.")
    pc.add_argument("--npz-key", default=None, help="Optional array key inside --input-npz (auto-detected if omitted).")
    pc.add_argument("--ct-zarr", default=None, help="Path to a 3D OME-Zarr CT array (e.g. volume.zarr/0).")
    pc.add_argument(
        "--crop",
        default=None,
        help="Optional z0:z1,y0:y1,x0:x1 slice for --ct-zarr (defaults to centered <=128^3 crop).",
    )
    pc.add_argument(
        "--base-params-json",
        default=None,
        help="Optional existing vc_grow_seg_from_seed params JSON to update.",
    )
    pc.add_argument(
        "--out-params-json",
        default=None,
        help="Optional output path to write a ready-to-run PR #2900 merger_lock_params.json.",
    )
    pc.set_defaults(func=_cmd_calibrate_ct)

    po = sub.add_parser(
        "orient",
        help="Losslessly canonicalize a tifxyz patch so axial +Z runs along rows and normals face outward.",
    )
    po.add_argument("--patch-dir", required=True, help="Single tifxyz patch directory.")
    po.add_argument("--out-dir", required=True, help="Output tifxyz patch directory.")
    po.add_argument("--umbilicus-json", default=None, help="Optional ScrollPrize umbilicus.json for outward normal check.")
    po.set_defaults(func=_cmd_orient)

    # --- New v2 subcommands ---
    p_cen = sub.add_parser(
        "census",
        help="Step 1: Run automated air-gap face census on a CT volume without hand-drawn masks.",
    )
    p_cen.add_argument("--input-npz", default=None, help="Path to an .npz CT crop.")
    p_cen.add_argument("--npz-key", default=None, help="Optional array key inside --input-npz.")
    p_cen.add_argument("--ct-zarr", default=None, help="Path to a 3D OME-Zarr CT array.")
    p_cen.add_argument("--crop", default=None, help="Optional z0:z1,y0:y1,x0:x1 slice.")
    p_cen.add_argument("--out-json", default=None, help="Optional JSON output path.")
    p_cen.add_argument("--t-sheet", type=float, default=100.0)
    p_cen.add_argument("--t-air", type=float, default=92.0)
    p_cen.add_argument("--n-air", type=int, default=2)
    p_cen.add_argument("--min-area-cm2", type=float, default=4.0)
    p_cen.add_argument("--voxel-size-um", type=float, default=9.362)
    p_cen.add_argument("--no-auto-calibrate-ct", dest="auto_calibrate_ct", action="store_false")
    p_cen.set_defaults(func=_cmd_census, auto_calibrate_ct=True)

    p_bc = sub.add_parser(
        "bridge-close",
        help="Step 2: Bridge thin-contact holes, run two-sided return audit, holonomy crop, and CT snap.",
    )
    p_bc.add_argument("--input-dir", required=True, help="Directory containing tifxyz patch folders.")
    p_bc.add_argument("--input-npz", default=None, help="Path to an .npz CT crop.")
    p_bc.add_argument("--npz-key", default=None, help="Optional array key inside --input-npz.")
    p_bc.add_argument("--ct-zarr", default=None, help="Path to a 3D OME-Zarr CT array.")
    p_bc.add_argument("--crop", default=None, help="Optional z0:z1,y0:y1,x0:x1 slice.")
    p_bc.add_argument("--out-dir", required=True, help="Output directory for certified patches & report.")
    p_bc.add_argument("--max-iters", type=int, default=12)
    p_bc.add_argument("--max-residual-vx", type=float, default=3.5)
    p_bc.add_argument("--gap-prominence", type=float, default=12.0)
    p_bc.set_defaults(func=_cmd_bridge_close)

    p_fa = sub.add_parser(
        "fiber-arap",
        help="Step 3: Fiber-conditioned ARAP/SLIM flattening and 1:1 scale-compliant tifxyz export.",
    )
    p_fa.add_argument("--patch-dir", required=True, help="Single tifxyz patch directory.")
    p_fa.add_argument("--stack-npz", default=None, help="Optional .npz containing (D, H, W) surface CT stack.")
    p_fa.add_argument("--npz-key", default=None, help="Optional array key inside --stack-npz.")
    p_fa.add_argument("--out-dir", required=True, help="Output parent directory for exported tifxyz.")
    p_fa.add_argument("--name", default=None, help="Output patch folder name.")
    p_fa.add_argument("--grid-step-px", type=int, default=8)
    p_fa.add_argument("--lam-fiber", type=float, default=30.0)
    p_fa.add_argument("--export-step", type=int, default=4)
    p_fa.add_argument("--voxel-size-um", type=float, default=9.362)
    p_fa.set_defaults(func=_cmd_fiber_arap)

    p_rad = sub.add_parser(
        "radar",
        help="Step 4: 4-model forward-vs-reversed artifact suppression and Greek n-gram scoring.",
    )
    p_rad.add_argument("--fwd-dir", required=True, help="Directory with forward model probability maps.")
    p_rad.add_argument("--rev-dir", required=True, help="Directory with reversed-depth control probability maps.")
    p_rad.add_argument("--mask-tif", default=None, help="Optional valid surface mask TIFF/PNG.")
    p_rad.add_argument("--out-dir", required=True, help="Output directory for consensus map and radar report.")
    p_rad.add_argument("--min-agree-models", type=int, default=2)
    p_rad.add_argument("--max-rev-activation", type=float, default=0.55)
    p_rad.add_argument("--min-pixel-osr", type=float, default=1.25)
    p_rad.add_argument("--candidate-greek", default=None, help="Optional candidate Greek string to score.")
    p_rad.set_defaults(func=_cmd_radar)

    p_vs = sub.add_parser(
        "verify-scale",
        help="Verify odd/even 1:1 grid spacing vs meta.json scale and zero folds/self-intersections.",
    )
    p_vs.add_argument("--input-dir", required=True, help="Single tifxyz folder or parent directory of patches.")
    p_vs.add_argument("--tol-vx", type=float, default=1.5)
    p_vs.set_defaults(func=_cmd_verify_scale)

    p_rv2 = sub.add_parser(
        "run-v2",
        help="Run end-to-end automated v2 pipeline (Steps 1-3 + Step 4 resampling) on a bounded CT volume.",
    )
    p_rv2.add_argument("--input-npz", default=None, help="Path to an .npz CT crop.")
    p_rv2.add_argument("--npz-key", default=None, help="Optional array key inside --input-npz.")
    p_rv2.add_argument("--ct-zarr", default=None, help="Path to a 3D OME-Zarr CT array.")
    p_rv2.add_argument("--crop", default=None, help="Optional z0:z1,y0:y1,x0:x1 slice.")
    p_rv2.add_argument("--out-dir", required=True, help="Output directory.")
    p_rv2.add_argument("--min-area-cm2", type=float, default=4.0)
    p_rv2.add_argument("--voxel-size-um", type=float, default=9.362)
    p_rv2.add_argument("--lam-fiber", type=float, default=30.0)
    p_rv2.add_argument("--export-step", type=int, default=4)
    p_rv2.set_defaults(func=_cmd_run_v2)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return int(_run_self_test())
    if args.command is None:
        parser.error("A subcommand or --self-test is required.")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
