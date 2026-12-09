"""Export holonomy-certified normal rays to ScrollPrize/villa's native `winding_inference_crossings`
store format (`spiral-fitting/winding_supervision.py`, format_version=1, verify=True compliant)
and optional relative-winding point collections for VC3D / vc_object_ingest.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .ray_holonomy import CastRay, RayCrossing

ARTIFACT_TYPE = "winding_inference_crossings"
FORMAT_VERSION = 1


def _canonical_digest(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_array_entry(shard_dir: Path, filename: str, arr: np.ndarray) -> dict[str, Any]:
    out_path = shard_dir / filename
    np.save(out_path, arr, allow_pickle=False)
    return {
        "file": filename,
        "sha256": _file_sha256(out_path),
        "shape": [int(s) for s in arr.shape],
        "dtype": str(arr.dtype.str),
    }


def split_rays_at_missing_sheet_gaps(
    rays: list[CastRay],
    *,
    min_adjacent_gap_vx: float = 4.5,
    max_contiguous_gap_vx: float | None = None,
) -> tuple[list[CastRay], float]:
    """Split rays wherever an untracked missing sheet creates a gap larger than 1 wrap.

    Guarantees that every exported crossing sequence has exact unit wrap increments
    (`level = 0, 1, 2, ...`) instead of guessing wrap counts across unsegmented voids,
    eliminating systematic undercounting in `fit_spiral.py` `winding_model` supervision.
    """
    if max_contiguous_gap_vx is None:
        adj_dts = [
            b.t - a.t
            for r in rays
            for a, b in zip(r.crossings[:-1], r.crossings[1:])
            if min_adjacent_gap_vx <= (b.t - a.t) <= 16.0
        ]
        # 25th percentile inside [4.5, 16.0] resists upward bias from compressed 2-wrap voids
        sp_est = float(np.percentile(adj_dts, 25)) if adj_dts else 10.0
        max_gap = max(1.55 * sp_est, min_adjacent_gap_vx + 2.0)
    else:
        max_gap = float(max_contiguous_gap_vx)

    out: list[CastRay] = []
    next_rid = 0
    for r in rays:
        if len(r.crossings) < 2:
            continue
        run: list[RayCrossing] = [r.crossings[0]]
        for cr in r.crossings[1:]:
            dt = cr.t - run[-1].t
            if min_adjacent_gap_vx <= dt <= max_gap:
                run.append(cr)
            else:
                if len(run) >= 2:
                    relabeled = [
                        RayCrossing(
                            t=c.t,
                            patch_idx=c.patch_idx,
                            u=c.u,
                            v=c.v,
                            normal_xyz=c.normal_xyz,
                            level=idx,
                        )
                        for idx, c in enumerate(run)
                    ]
                    out.append(
                        CastRay(
                            ray_id=next_rid,
                            origin_xyz=r.origin_xyz,
                            dir_xyz=r.dir_xyz,
                            source_patch_idx=r.source_patch_idx,
                            crossings=relabeled,
                        )
                    )
                    next_rid += 1
                run = [cr]
        if len(run) >= 2:
            relabeled = [
                RayCrossing(
                    t=c.t,
                    patch_idx=c.patch_idx,
                    u=c.u,
                    v=c.v,
                    normal_xyz=c.normal_xyz,
                    level=idx,
                )
                for idx, c in enumerate(run)
            ]
            out.append(
                CastRay(
                    ray_id=next_rid,
                    origin_xyz=r.origin_xyz,
                    dir_xyz=r.dir_xyz,
                    source_patch_idx=r.source_patch_idx,
                    crossings=relabeled,
                )
            )
            next_rid += 1
    return out, max_gap


def export_winding_inference_store(
    rays: list[CastRay],
    out_dir: str | Path,
    *,
    rays_per_shard: int = 50_000,
    source_metadata: dict[str, Any] | None = None,
    split_missing_sheet_gaps: bool = True,
    min_adjacent_gap_vx: float = 4.5,
    max_contiguous_gap_vx: float | None = None,
) -> dict[str, Any]:
    """Write a canonical `winding_inference_crossings` v1 directory accepted natively by
    `spiral-fitting/fit_spiral.py --winding-inference <out_dir>` and `WindingInferenceStore(..., verify=True)`.

    Notes:
      - `CastRay` coordinates are stored in VC3D XYZ order and converted here to ZYX order
        as required by `manifest["coordinate_order"] == "zyx"`.
      - When `split_missing_sheet_gaps=True` (default), rays are split across unsegmented
        missing-sheet voids into gapless contiguous 1-wrap runs (`level = 0, 1, 2, ...`).
      - Only rays with >= 2 strictly ascending crossings are exported.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    gap_threshold_used: float | None = None
    if split_missing_sheet_gaps:
        rays_to_export, gap_threshold_used = split_rays_at_missing_sheet_gaps(
            rays,
            min_adjacent_gap_vx=min_adjacent_gap_vx,
            max_contiguous_gap_vx=max_contiguous_gap_vx,
        )
    else:
        rays_to_export = rays

    valid_rays = [
        r for r in rays_to_export
        if len(r.crossings) >= 2
        and all(a.t < b.t and a.level < b.level for a, b in zip(r.crossings[:-1], r.crossings[1:]))
    ]

    shards_meta: list[dict[str, Any]] = []
    total_rays = 0
    total_crossings = 0

    chunk_size = max(int(rays_per_shard), 1)
    shard_batches = (
        [valid_rays[i : i + chunk_size] for i in range(0, len(valid_rays), chunk_size)]
        if valid_rays
        else [[]]
    )

    for shard_idx, batch in enumerate(shard_batches):
        shard_name = f"shard_{shard_idx:04d}"
        shard_dir = root / shard_name
        shard_dir.mkdir(parents=True, exist_ok=True)

        n_r = len(batch)
        if n_r == 0:
            origin_zyx = np.empty((0, 3), dtype=np.float32)
            step_zyx = np.empty((0, 3), dtype=np.float32)
            crossing_t = np.empty((0,), dtype=np.float32)
            crossing_level = np.empty((0,), dtype=np.int16)
            seed_winding = np.empty((0,), dtype=np.int32)
            crossing_offsets = np.zeros((1,), dtype=np.int64)
        else:
            origin_zyx = np.empty((n_r, 3), dtype=np.float32)
            step_zyx = np.empty((n_r, 3), dtype=np.float32)
            seed_winding = np.zeros((n_r,), dtype=np.int32)
            crossing_offsets = np.zeros((n_r + 1,), dtype=np.int64)

            t_list: list[float] = []
            lvl_list: list[int] = []
            for idx, ray in enumerate(batch):
                # Convert XYZ -> ZYX
                origin_zyx[idx] = ray.origin_xyz[::-1].astype(np.float32)
                step_zyx[idx] = ray.dir_xyz[::-1].astype(np.float32)
                seed_winding[idx] = int(ray.crossings[0].level)
                for cr in ray.crossings:
                    t_list.append(float(cr.t))
                    lvl_list.append(int(cr.level))
                crossing_offsets[idx + 1] = len(t_list)

            crossing_t = np.asarray(t_list, dtype=np.float32)
            crossing_level = np.asarray(lvl_list, dtype=np.int16)

        arrays_desc = {
            "ray_origin_zyx": _save_array_entry(shard_dir, "ray_origin_zyx.npy", origin_zyx),
            "ray_step_zyx": _save_array_entry(shard_dir, "ray_step_zyx.npy", step_zyx),
            "crossing_t": _save_array_entry(shard_dir, "crossing_t.npy", crossing_t),
            "crossing_level": _save_array_entry(shard_dir, "crossing_level.npy", crossing_level),
            "seed_winding": _save_array_entry(shard_dir, "seed_winding.npy", seed_winding),
            "crossing_offsets": _save_array_entry(shard_dir, "crossing_offsets.npy", crossing_offsets),
        }
        shards_meta.append(
            {
                "name": shard_name,
                "num_rays": int(n_r),
                "num_crossings": int(len(crossing_t)),
                "arrays": arrays_desc,
            }
        )
        total_rays += int(n_r)
        total_crossings += int(len(crossing_t))

    manifest: dict[str, Any] = {
        "artifact_type": ARTIFACT_TYPE,
        "format_version": FORMAT_VERSION,
        "coordinate_order": "zyx",
        "producer": "sheetlock-unwrap",
        "num_rays": int(total_rays),
        "num_crossings": int(total_crossings),
        "shards": shards_meta,
    }
    if source_metadata or gap_threshold_used is not None:
        meta = dict(source_metadata or {})
        if gap_threshold_used is not None:
            meta["gapless_max_contiguous_gap_vx"] = round(float(gap_threshold_used), 3)
        manifest["source_metadata"] = meta

    # Canonical digest matches spiral-fitting/winding_supervision.py exactly
    identity_view = copy.deepcopy(manifest)
    manifest["fingerprint"] = _canonical_digest(identity_view)

    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def export_relative_winding_pcls(
    rays: list[CastRay],
    out_json: str | Path,
    *,
    max_rays: int = 2000,
    min_crossings: int = 3,
) -> Path:
    """Export high-confidence multi-crossing rays as human-inspectable relative-winding point
    collections (VC3D XYZ voxel coordinates + integer relative `wind_a`).
    """
    selected = [r for r in rays if len(r.crossings) >= min_crossings]
    if len(selected) > max_rays:
        step = len(selected) / float(max_rays)
        selected = [selected[int(i * step)] for i in range(max_rays)]

    collections = []
    for cid, ray in enumerate(selected):
        pts = []
        base_lvl = ray.crossings[0].level
        for cr in ray.crossings:
            p_xyz = ray.origin_xyz + float(cr.t) * ray.dir_xyz
            pts.append(
                {
                    "p": [round(float(p_xyz[0]), 2), round(float(p_xyz[1]), 2), round(float(p_xyz[2]), 2)],
                    "wind_a": int(cr.level - base_lvl),
                }
            )
        collections.append(
            {
                "id": cid,
                "name": f"sheetlock_rel_ray_{ray.ray_id:05d}",
                "winding_is_absolute": False,
                "points": pts,
            }
        )

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"format": "sheetlock_relative_winding_pcls_v1", "collections": collections}, indent=2),
        encoding="utf-8",
    )
    return out_path
