#!/usr/bin/env python3
"""Full-ROI >100 cm^2 free-CPU `sheetlock-unwrap` pipeline on real PHerc. 0846B:
  1. Coverage-aware multi-seed Merger-Safe Sheet Lock growing (SpatialOccupancyGrid skips covered sheets)
  2. Topological Ray-Holonomy sheet-switch detection & surgical auto-cropping
  3. Bounded-RAM Chunked-Zarr Non-Colliding CT Label Snapping
  4. Native ScrollPrize/villa `winding_inference_crossings` export + upstream verify=True check
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np
import zarr

REPO_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))
UPSTREAM_SPIRAL = os.environ.get("VILLA_SPIRAL_FITTING_DIR", "")
if UPSTREAM_SPIRAL and UPSTREAM_SPIRAL not in sys.path:
    sys.path.insert(0, UPSTREAM_SPIRAL)

from sheetlock_unwrap.auto_seed_grow import SpatialOccupancyGrid
from sheetlock_unwrap.ct_snap import CTSnapConfig, make_zarr_ct_sampler, snap_patches_non_colliding
from sheetlock_unwrap.ray_holonomy import HolonomyConfig, run_holonomy_audit_and_crop
from sheetlock_unwrap.tifxyz_io import discover_tifxyz_dirs, read_tifxyz, write_tifxyz
from sheetlock_unwrap.winding_ray_export import export_relative_winding_pcls, export_winding_inference_store

W = pathlib.Path(os.environ.get("SHEETLOCK_WORK_DIR", "./work_0846b"))
BIN = pathlib.Path(os.environ.get("VC_GROW_BIN", str(W / "vc-build/bin/vc_grow_seg_from_seed")))
CT_LOCAL = W / "roi_data/ct_roi.zarr"
NG_LOCAL = W / "roi_data/normal_grids"
SEED_ROOT = pathlib.Path(os.environ.get("SHEETLOCK_SEED_ROOT", "./seed_crops"))
OUT = pathlib.Path(os.environ.get("SHEETLOCK_OUT_DIR", "./out_0846b_100cm2"))
LOG = OUT / "full100.log"

ROI = {"x_min": 1820, "x_max": 5180, "y_min": 2760, "y_max": 3840, "z_min": 3860, "z_max": 5360}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def collect_candidate_seeds() -> list[tuple[str, list[float]]]:
    candidates = []
    seed_dirs = [SEED_ROOT] if SEED_ROOT.is_dir() else []
    for cdir in seed_dirs:
        if not cdir.is_dir():
            continue
        for d in discover_tifxyz_dirs(cdir):
            p = read_tifxyz(d)
            pts = p.points_xyz[p.valid]
            if len(pts) < 10:
                continue
            in_roi = (
                (pts[:, 0] >= 2000) & (pts[:, 0] <= 5000)
                & (pts[:, 1] >= 2800) & (pts[:, 1] <= 3800)
                & (pts[:, 2] >= 3980) & (pts[:, 2] <= 5220)
            )
            sub_pts = pts[in_roi]
            if len(sub_pts) < 15:
                continue
            for tx in (2500.0, 3500.0, 4400.0):
                ym = float(np.median(sub_pts[:, 1]))
                zm = float(np.median(sub_pts[:, 2]))
                target = np.array([tx, ym, zm], dtype=np.float32)
                dists = np.linalg.norm(sub_pts - target[None, :], axis=1)
                bi = int(np.argmin(dists))
                if float(dists[bi]) < 450.0:
                    candidates.append((f"{sub}_{d.name}", sub_pts[bi]))

    candidates.sort(key=lambda item: (round(float(item[1][1]) / 12.0), float(item[1][0])))
    chosen: list[tuple[str, list[float]]] = []
    chosen_arr: list[np.ndarray] = []
    for label, pt in candidates:
        if chosen_arr:
            diffs = np.asarray(chosen_arr) - pt[None, :]
            too_close = np.any(
                (np.abs(diffs[:, 1]) < 11.0) & (np.abs(diffs[:, 0]) < 650.0) & (np.abs(diffs[:, 2]) < 450.0)
            )
            if too_close:
                continue
        chosen.append((label, [round(float(pt[0]), 2), round(float(pt[1]), 2), round(float(pt[2]), 2)]))
        chosen_arr.append(pt)
        if len(chosen) >= 60:
            break
    return chosen


def grow_one(idx: int, sname: str, xyz: list[float], pfile: pathlib.Path, raw_dir: pathlib.Path) -> dict:
    rdir = raw_dir / f"s{idx:03d}_{sname}"
    rdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BIN), "-v", str(CT_LOCAL), "-t", str(rdir),
        "--segment-name", f"sl_{idx:03d}_{sname}", "-p", str(pfile),
        "-s", f"{xyz[0]:.2f}", f"{xyz[1]:.2f}", f"{xyz[2]:.2f}", "--rng-seed", "42",
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return {"idx": idx, "seed": sname, "ok": False, "rc": -1, "dt": 180.0}
    dt = round(time.monotonic() - t0, 1)
    x_files = list(rdir.rglob("x.tif"))
    if p.returncode != 0 or not x_files:
        return {"idx": idx, "seed": sname, "ok": False, "rc": p.returncode, "dt": dt}
    pdir = x_files[0].parent
    area = round(read_tifxyz(pdir).area_cm2(9.362), 3)
    return {"idx": idx, "seed": sname, "ok": True, "area_cm2": area, "dt": dt, "dir": str(pdir)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    t_start = time.monotonic()
    candidates = collect_candidate_seeds()
    log(f"Collected {len(candidates)} real PHerc. 0846B candidate seeds across ROI (3 workers x 4 OMP = 12 idle CPU cores, 0 GPU)")

    params = {
        "normal_grid_path": str(NG_LOCAL), "step_size": 20.0, "voxelsize": 9.362,
        "thread_limit": 4, "generations": 110, "min_area_cm": 0.0,
        "sdir_weight": 2.0, "straight_weight": 0.6,
        "merger_lock_enable": True, "merger_max_snap_dist": 3.0,
        "merger_max_seg_turn_deg": 16.0, "merger_max_bend_deg": 9.0,
        "merger_max_normal_jump_vx": 3.5, "merger_extrap_deadzone_vx": 1.0,
        "merger_extrap_weight": 1.0, "merger_ct_gap_enable": True,
        "merger_ct_sheet_min": 95.0, "merger_ct_gap_drop": 28.0,
        "merger_warmup_gens": 4, **ROI,
    }
    raw_dir = OUT / "raw_patches"
    shutil.rmtree(raw_dir, ignore_errors=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    pfile = OUT / "params.json"
    pfile.write_text(json.dumps(params, indent=2), encoding="utf-8")

    occ = SpatialOccupancyGrid(cell_size_vx=20.0)
    grown_dirs: list[pathlib.Path] = []
    skipped = 0
    total_raw_area = 0.0
    cursor = 0

    while cursor < len(candidates):
        wave = []
        while cursor < len(candidates) and len(wave) < 3:
            idx = cursor
            sname, xyz = candidates[cursor]
            cursor += 1
            if occ.is_covered(xyz[0], xyz[1], xyz[2]):
                skipped += 1
                continue
            wave.append((idx, sname, xyz))
        if not wave:
            break
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(grow_one, idx, sn, xyz, pfile, raw_dir) for (idx, sn, xyz) in wave]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res["ok"]:
                    patch = read_tifxyz(res["dir"])
                    occ.mark_patch(patch)
                    if res["area_cm2"] >= 0.30:
                        grown_dirs.append(pathlib.Path(res["dir"]))
                        total_raw_area += res["area_cm2"]
                log(f"  s{res['idx']:03d} ({res['seed']}): ok={res['ok']} area={res.get('area_cm2', 0):.2f} cm2 ({res['dt']}s) | cum_raw={total_raw_area:.1f} cm2 skipped={skipped}")

    grow_s = round(time.monotonic() - t_start, 1)
    patches = [read_tifxyz(d) for d in grown_dirs]
    log(f"=== GROW PHASE DONE ({grow_s}s): {len(patches)} patches >=0.30 cm2, raw_area={total_raw_area:.2f} cm2, skipped_covered={skipped} ===")

    t1 = time.monotonic()
    cfg = HolonomyConfig(ray_spacing_vx=55.0, ray_half_len_vx=120.0, min_subpatch_quads=20)
    clean, cert_rays, rep = run_holonomy_audit_and_crop(patches, cfg)
    audit_s = round(time.monotonic() - t1, 2)
    clean_area = round(sum(p.area_cm2(9.362) for p in clean), 2)
    log(f"=== HOLONOMY AUDIT DONE ({audit_s}s): {len(clean)} clean patches, clean_area={clean_area:.2f} cm2, inconsistent={rep.num_inconsistent_pairs}/{rep.num_pairs_tested}, rays={rep.num_certified_rays} ===")

    t2 = time.monotonic()
    ct_arr = zarr.open(str(CT_LOCAL / "0"), mode="r")
    sampler = make_zarr_ct_sampler(ct_arr, max_cached_chunks=32)
    snapped, snap_stats = snap_patches_non_colliding(
        clean, sampler, CTSnapConfig(max_snap_vx=3.5, min_sheet_gap_vx=4.0, ct_gap_drop=25.0)
    )
    snap_s = round(time.monotonic() - t2, 2)
    mean_gain = round(float(np.mean([s.ct_gain for s in snap_stats])) if snap_stats else 0.0, 2)
    tot_neigh_guard = int(sum(s.vertices_clamped_by_neighbor for s in snap_stats))
    log(f"=== NON-COLLIDING CT SNAP DONE ({snap_s}s): mean_ct_gain=+{mean_gain}, neigh_guarded_verts={tot_neigh_guard} ===")

    t3 = time.monotonic()
    final_clean, final_rays, final_rep = run_holonomy_audit_and_crop(snapped, cfg)
    final_area = round(sum(p.area_cm2(9.362) for p in final_clean), 2)
    out_clean_dir = OUT / "final_certified_patches"
    shutil.rmtree(out_clean_dir, ignore_errors=True)
    for cp in final_clean:
        write_tifxyz(cp, out_clean_dir / cp.name)

    store_dir = OUT / "winding_inference"
    man = export_winding_inference_store(final_rays, store_dir, source_metadata={"scroll": "PHerc0846B", "run": "full100_cpu"})
    export_relative_winding_pcls(final_rays, OUT / "relative_winding_pcls.json")

    upstream_ok = False
    try:
        import winding_supervision as ws
        st = ws.load_winding_inference_store(store_dir, device="cpu", verify=True)
        upstream_ok = (st.num_z_eligible_rays == man["num_rays"])
    except Exception as exc:
        log(f"Upstream verify error: {exc}")

    summary = {
        "scroll": "PHerc0846B", "candidates": len(candidates), "skipped_covered": skipped,
        "grown_patches": len(patches), "raw_area_cm2": round(total_raw_area, 2),
        "pre_snap_clean_patches": len(clean), "pre_snap_clean_area_cm2": clean_area,
        "ct_snap_mean_gain": mean_gain, "ct_snap_neigh_guarded_verts": tot_neigh_guard,
        "final_certified_patches": len(final_clean), "final_certified_area_cm2": final_area,
        "final_inconsistent_pairs": final_rep.num_inconsistent_pairs,
        "final_pairs_tested": final_rep.num_pairs_tested,
        "final_certified_rays": final_rep.num_certified_rays,
        "final_certified_crossings": final_rep.num_certified_crossings,
        "upstream_winding_store_verified": upstream_ok,
        "fingerprint": man["fingerprint"][:16],
        "timings_s": {
            "grow": grow_s, "audit": audit_s, "ct_snap": snap_s,
            "post_verify": round(time.monotonic() - t3, 2), "total": round(time.monotonic() - t_start, 1),
        },
    }
    (OUT / "full100_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"ALL DONE! final_area={final_area} cm2, final_rays={final_rep.num_certified_rays} ({final_rep.num_certified_crossings} xings), upstream_ok={upstream_ok}")


if __name__ == "__main__":
    main()
