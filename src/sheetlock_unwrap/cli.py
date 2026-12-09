"""Unified command-line interface for `sheetlock-unwrap`."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .ct_snap import CTSnapConfig, make_zarr_ct_sampler, snap_patches_non_colliding
from .ink_column_constraints import (
    InkConstraintConfig,
    export_same_winding_constraints_json,
    extract_ink_line_constraints,
    extract_intercolumnar_gap_constraints,
)
from .ray_holonomy import HolonomyConfig, run_holonomy_audit_and_crop
from .tifxyz_io import discover_tifxyz_dirs, read_tifxyz, write_tifxyz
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sheetlock-unwrap")
    sub = p.add_subparsers(dest="command", required=True)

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
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
