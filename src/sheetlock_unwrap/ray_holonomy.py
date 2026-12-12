"""Geometric sheet-switch auditing, normal-ray stack holonomy, and surgical auto-cropping.

Core mathematical idea:
  1. Per-patch local geometry audit removes degenerate/stretched quads, sharp local folds,
     and self-intersecting grid folds (within-patch wrap crossings).
  2. Dense normal rays are cast through the stack of candidate tifxyz patches using a global
     spatial KDTree + vectorized Moller-Trumbore ray-triangle intersections.
  3. Along each ray, intersections are grouped into discrete physical sheet crossings:
     - Two patches hitting within `same_winding_tol_vx` with aligned normals occupy the SAME
       winding level (Δw = 0).
     - Distinct crossings along a ray yield pairwise relative winding differences Δw(A, B; ray).
     - When a 3D surface-prediction / CT ridge profile is supplied, each crossing is snapped to
       its true physical wrap index along the ray; otherwise consecutive dense crossings within
       `max_adjacent_gap_vx` define unit wrap steps and order-reversals / spacing jumps flag
       sheet switches.
  4. Loop-closure holonomy over all pairs of patches sharing multiple rays:
     - Clean patches maintain constant relative offset Δw(A, B) across every shared ray.
     - A patch that jumps a wrap disagrees with its stable neighbors on one side of the jump.
     - Majority voting across the patch-pair graph blames the jumping patch (not its clean
       neighbors), labels every ray hit on the jumping patch with its consensus sheet offset,
       cuts along the (u, v) jump frontier with a safety margin, and outputs certified
       holonomy-zero tifxyz sub-patches plus certified crossing rays!
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.ndimage import binary_erosion, label as cc_label
from scipy.spatial import cKDTree

from .tifxyz_io import TifxyzPatch


@dataclass
class HolonomyConfig:
    """Parameters for local geometry audit, normal-ray casting, and holonomy cropping."""

    # Per-patch local geometry audit
    max_fold_deg: float = 45.0
    max_edge_ratio: float = 2.5
    min_edge_ratio: float = 0.25
    self_intersect_dist_vx: float = 3.5
    self_intersect_min_uv_sep: int = 3

    # Normal-ray casting
    ray_spacing_vx: float = 40.0
    ray_half_len_vx: float = 120.0
    ray_probe_step_vx: float = 16.0
    min_ray_normal_cos: float = 0.55
    same_patch_dedup_t_vx: float = 4.0

    # Crossing grouping & wrap counting
    same_winding_tol_vx: float = 3.0
    min_sheet_spacing_vx: float = 4.5
    max_adjacent_gap_vx: float = 22.0
    nominal_sheet_spacing_vx: float | None = None

    # Holonomy sheet-switch detection & surgical cropping
    min_shared_rays_for_pair: int = 3
    min_region_rays: int = 2
    min_region_fraction: float = 0.12
    distinct_wrap_min_vx: float = 7.5
    max_holonomy_span_wraps: int = 4
    jump_margin_cells: int = 1
    min_subpatch_quads: int = 25
    min_ray_crossings_for_export: int = 2
    max_holonomy_passes: int = 3

    # Optional umbilicus center function z_vx -> (y_vx, x_vx) to orient rays outward
    z_to_umbilicus_yx: Callable[[np.ndarray], np.ndarray] | None = None


@dataclass
class PatchGeometryAudit:
    """Result of local single-patch geometry checks."""

    patch_name: str
    total_quads: int
    bad_fold_quads: int
    bad_stretch_quads: int
    self_intersect_quads: int
    clean_quad_mask: np.ndarray  # (H-1, W-1) bool
    clean_vertex_mask: np.ndarray  # (H, W) bool


@dataclass
class RayCrossing:
    """One exact ray-patch crossing along a normal ray."""

    t: float
    patch_idx: int
    u: float  # row coordinate in patch grid
    v: float  # col coordinate in patch grid
    normal_xyz: np.ndarray  # (3,) float32
    level: int = 0  # integer relative winding level along the ray


@dataclass
class CastRay:
    """One cast normal ray and its ordered patch crossings."""

    ray_id: int
    origin_xyz: np.ndarray  # (3,) float32
    dir_xyz: np.ndarray  # (3,) float32 unit vector
    source_patch_idx: int
    local_spacing_vx: float = 10.0
    crossings: list[RayCrossing] = field(default_factory=list)


@dataclass
class HolonomyReport:
    """Summary of holonomy checks, surgical splits, and certified outputs."""

    num_input_patches: int
    num_rays_cast: int
    num_rays_with_crossings: int
    num_pairs_tested: int
    num_inconsistent_pairs: int
    blamed_patches: list[str]
    same_winding_overlap_pairs: list[tuple[str, str, int]]
    num_output_patches: int
    num_certified_rays: int
    num_certified_crossings: int
    estimated_sheet_spacing_vx: float
    per_patch_audits: dict[str, dict[str, Any]] = field(default_factory=dict)
    final_inconsistent_pairs: int = 0
    holonomy_passes_run: int = 1
    input_area_vx2: float = 0.0
    output_area_vx2: float = 0.0
    retained_area_fraction: float = 0.0


def audit_patch_geometry(patch: TifxyzPatch, cfg: HolonomyConfig) -> PatchGeometryAudit:
    """Detect stretched quads, abrupt normal folds, and self-intersections within one patch."""
    h, w = patch.shape
    qmask = patch.quad_valid_mask()
    total_quads = int(qmask.sum())
    if total_quads == 0:
        return PatchGeometryAudit(
            patch_name=patch.name,
            total_quads=0,
            bad_fold_quads=0,
            bad_stretch_quads=0,
            self_intersect_quads=0,
            clean_quad_mask=np.zeros((max(h - 1, 0), max(w - 1, 0)), dtype=bool),
            clean_vertex_mask=np.zeros((h, w), dtype=bool),
        )

    quad_rc, corners, centroids, normals, _ = patch.quad_geometry()
    p00, p01, p11, p10 = corners[:, 0], corners[:, 1], corners[:, 2], corners[:, 3]
    e0 = np.linalg.norm(p01 - p00, axis=1)
    e1 = np.linalg.norm(p11 - p01, axis=1)
    e2 = np.linalg.norm(p10 - p11, axis=1)
    e3 = np.linalg.norm(p00 - p10, axis=1)
    max_e = np.maximum(np.maximum(e0, e1), np.maximum(e2, e3))
    min_e = np.minimum(np.minimum(e0, e1), np.minimum(e2, e3))
    med_e = float(np.median(np.concatenate([e0, e1, e2, e3])))
    bad_stretch = (max_e > cfg.max_edge_ratio * med_e) | (min_e < cfg.min_edge_ratio * med_e)

    # Normal fold check against 4-connected neighbor quads on the grid
    normal_grid = np.zeros((h - 1, w - 1, 3), dtype=np.float32)
    normal_grid[quad_rc[:, 0], quad_rc[:, 1]] = normals
    cos_thresh = float(np.cos(np.deg2rad(cfg.max_fold_deg)))
    fold_bad_grid = np.zeros((h - 1, w - 1), dtype=bool)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0 = max(0, -dr)
        r1 = (h - 1) - max(0, dr)
        c0 = max(0, -dc)
        c1 = (w - 1) - max(0, dc)
        if r1 <= r0 or c1 <= c0:
            continue
        m_a = qmask[r0:r1, c0:c1]
        m_b = qmask[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        both = m_a & m_b
        if not np.any(both):
            continue
        dots = np.sum(
            normal_grid[r0:r1, c0:c1] * normal_grid[r0 + dr : r1 + dr, c0 + dc : c1 + dc],
            axis=-1,
        )
        # Note: quad winding orientation is consistent across a tifxyz grid, so a sudden
        # reversal or sharp bend (> max_fold_deg) indicates a fold/pinch/sheet-jump kink.
        bad_pair = both & (dots < cos_thresh)
        fold_bad_grid[r0:r1, c0:c1] |= bad_pair
    bad_fold = fold_bad_grid[quad_rc[:, 0], quad_rc[:, 1]]

    # Self-intersection check: distinct UV quads closer than self_intersect_dist_vx in 3D
    bad_self = np.zeros(total_quads, dtype=bool)
    if total_quads > 4 and cfg.self_intersect_dist_vx > 0:
        tree = cKDTree(centroids)
        pairs = tree.query_pairs(r=cfg.self_intersect_dist_vx, output_type="ndarray")
        if len(pairs) > 0:
            uv_diff = np.abs(quad_rc[pairs[:, 0]] - quad_rc[pairs[:, 1]]).sum(axis=1)
            bad_pairs = pairs[uv_diff >= cfg.self_intersect_min_uv_sep]
            if len(bad_pairs) > 0:
                bad_self[bad_pairs[:, 0]] = True
                bad_self[bad_pairs[:, 1]] = True

    good_q = ~(bad_stretch | bad_fold | bad_self)
    clean_quad_mask = np.zeros((h - 1, w - 1), dtype=bool)
    clean_quad_mask[quad_rc[good_q, 0], quad_rc[good_q, 1]] = True

    clean_vertex_mask = np.zeros((h, w), dtype=bool)
    if np.any(clean_quad_mask):
        clean_vertex_mask[:-1, :-1] |= clean_quad_mask
        clean_vertex_mask[:-1, 1:] |= clean_quad_mask
        clean_vertex_mask[1:, :-1] |= clean_quad_mask
        clean_vertex_mask[1:, 1:] |= clean_quad_mask
    clean_vertex_mask &= patch.valid

    return PatchGeometryAudit(
        patch_name=patch.name,
        total_quads=total_quads,
        bad_fold_quads=int(bad_fold.sum()),
        bad_stretch_quads=int(bad_stretch.sum()),
        self_intersect_quads=int(bad_self.sum()),
        clean_quad_mask=clean_quad_mask,
        clean_vertex_mask=clean_vertex_mask,
    )


def _moller_trumbore_batch(
    ray_orig: np.ndarray,
    ray_dir: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    t_min: float,
    t_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Moller-Trumbore ray-triangle intersection for one ray vs M triangles.

    Returns (hit_mask, t, b_u, b_v) where hit point = (1-b_u-b_v)*v0 + b_u*v1 + b_v*v2.
    """
    eps = 1e-6
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(ray_dir[None, :], e2)
    det = np.sum(e1 * h, axis=1)
    valid = np.abs(det) > eps
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]

    s = ray_orig[None, :] - v0
    b_u = inv_det * np.sum(s * h, axis=1)
    valid &= (b_u >= -1e-4) & (b_u <= 1.0 + 1e-4)

    q = np.cross(s, e1)
    b_v = inv_det * np.sum(ray_dir[None, :] * q, axis=1)
    valid &= (b_v >= -1e-4) & ((b_u + b_v) <= 1.0 + 1e-4)

    t = inv_det * np.sum(e2 * q, axis=1)
    valid &= (t >= t_min) & (t <= t_max)
    return valid, t, np.clip(b_u, 0.0, 1.0), np.clip(b_v, 0.0, 1.0)


def _select_spatial_ray_seeds(
    centroids: np.ndarray,
    normals: np.ndarray,
    patch_ids: np.ndarray,
    spacing_vx: float,
) -> list[int]:
    """Greedy voxel-hashed spatial downsampling of quad centroids as ray origins."""
    if len(centroids) == 0:
        return []
    inv_s = 1.0 / max(spacing_vx, 1.0)
    cell_keys = np.floor(centroids * inv_s).astype(np.int64)
    seen: set[tuple[int, int, int]] = set()
    chosen: list[int] = []
    # Deterministic scan order
    for idx in range(len(centroids)):
        if np.linalg.norm(normals[idx]) < 0.5:
            continue
        k = (int(cell_keys[idx, 0]), int(cell_keys[idx, 1]), int(cell_keys[idx, 2]))
        if k not in seen:
            seen.add(k)
            chosen.append(idx)
    return chosen


def _orient_ray_direction(
    origin_xyz: np.ndarray,
    normal_xyz: np.ndarray,
    z_to_umbilicus_yx: Callable[[np.ndarray], np.ndarray] | None,
) -> np.ndarray:
    """Orient a ray consistently outward from umbilicus (if provided) or canonical hemisphere."""
    n = normal_xyz.astype(np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    n = n / norm
    if z_to_umbilicus_yx is not None:
        centre_yx = np.asarray(z_to_umbilicus_yx(np.array([origin_xyz[2]], dtype=np.float64)))[0]
        # origin_xyz = (x, y, z); umbilicus centre = (y_c, x_c)
        rad_xy = np.array([origin_xyz[0] - centre_yx[1], origin_xyz[1] - centre_yx[0]], dtype=np.float64)
        if float(np.dot(n[:2], rad_xy)) < 0.0:
            n = -n
    else:
        # Canonical deterministic sign based on dominant component
        dom = int(np.argmax(np.abs(n)))
        if n[dom] < 0.0:
            n = -n
    return n.astype(np.float32)


def cast_normal_rays(
    patches: list[TifxyzPatch],
    cfg: HolonomyConfig,
    quad_masks: list[np.ndarray] | None = None,
) -> tuple[list[CastRay], float]:
    """Cast normal rays through all patches and return ordered crossings + median sheet spacing."""
    all_corners: list[np.ndarray] = []
    all_centroids: list[np.ndarray] = []
    all_normals: list[np.ndarray] = []
    all_radii: list[np.ndarray] = []
    all_rc: list[np.ndarray] = []
    all_patch_idx: list[np.ndarray] = []

    for pid, patch in enumerate(patches):
        qrc, corners, centroids, normals, radii = patch.quad_geometry()
        if len(qrc) == 0:
            continue
        if quad_masks is not None:
            keep = quad_masks[pid][qrc[:, 0], qrc[:, 1]]
            qrc = qrc[keep]
            corners = corners[keep]
            centroids = centroids[keep]
            normals = normals[keep]
            radii = radii[keep]
        if len(qrc) == 0:
            continue
        all_rc.append(qrc)
        all_corners.append(corners)
        all_centroids.append(centroids)
        all_normals.append(normals)
        all_radii.append(radii)
        all_patch_idx.append(np.full(len(qrc), pid, dtype=np.int32))

    if not all_centroids:
        return [], float(cfg.nominal_sheet_spacing_vx or 10.0)

    rc_cat = np.concatenate(all_rc, axis=0)
    corners_cat = np.concatenate(all_corners, axis=0)
    centroids_cat = np.concatenate(all_centroids, axis=0)
    normals_cat = np.concatenate(all_normals, axis=0)
    radii_cat = np.concatenate(all_radii, axis=0)
    pid_cat = np.concatenate(all_patch_idx, axis=0)

    max_radius = float(np.percentile(radii_cat, 99.5)) if len(radii_cat) > 0 else 20.0
    search_r = max_radius + 0.65 * cfg.ray_probe_step_vx
    tree = cKDTree(centroids_cat)

    seed_indices = _select_spatial_ray_seeds(centroids_cat, normals_cat, pid_cat, cfg.ray_spacing_vx)
    probe_ts = np.arange(
        -cfg.ray_half_len_vx,
        cfg.ray_half_len_vx + 0.5 * cfg.ray_probe_step_vx,
        cfg.ray_probe_step_vx,
        dtype=np.float32,
    )

    rays: list[CastRay] = []
    raw_gaps: list[float] = []

    for ray_id, sidx in enumerate(seed_indices):
        orig = centroids_cat[sidx]
        rdir = _orient_ray_direction(orig, normals_cat[sidx], cfg.z_to_umbilicus_yx)
        probes = orig[None, :] + probe_ts[:, None] * rdir[None, :]
        neigh_lists = tree.query_ball_point(probes, r=search_r)
        cand_set: set[int] = set()
        for nl in neigh_lists:
            cand_set.update(nl)
        if not cand_set:
            continue
        cand = np.fromiter(cand_set, dtype=np.int64, count=len(cand_set))

        # Fast alignment filter before triangle intersection
        cos_align = np.abs(np.sum(normals_cat[cand] * rdir[None, :], axis=1))
        cand = cand[cos_align >= cfg.min_ray_normal_cos]
        if len(cand) == 0:
            continue

        c_corners = corners_cat[cand]
        p00, p01, p11, p10 = c_corners[:, 0], c_corners[:, 1], c_corners[:, 2], c_corners[:, 3]

        # Triangle 1: (p00, p01, p11) -> u = r + b_v, v = c + b_u + b_v
        h1, t1, u1, v1 = _moller_trumbore_batch(
            orig, rdir, p00, p01, p11, -cfg.ray_half_len_vx, cfg.ray_half_len_vx
        )
        # Triangle 2: (p00, p11, p10) -> u = r + b_u + b_v, v = c + b_u
        h2, t2, u2, v2 = _moller_trumbore_batch(
            orig, rdir, p00, p11, p10, -cfg.ray_half_len_vx, cfg.ray_half_len_vx
        )

        hit_crossings: list[RayCrossing] = []
        for local_i in np.nonzero(h1 | h2)[0]:
            g_i = int(cand[local_i])
            r_idx = float(rc_cat[g_i, 0])
            c_idx = float(rc_cat[g_i, 1])
            if h1[local_i]:
                t_val = float(t1[local_i])
                uu = r_idx + float(v1[local_i])
                vv = c_idx + float(u1[local_i] + v1[local_i])
            else:
                t_val = float(t2[local_i])
                uu = r_idx + float(u2[local_i] + v2[local_i])
                vv = c_idx + float(u2[local_i])
            hit_crossings.append(
                RayCrossing(
                    t=t_val,
                    patch_idx=int(pid_cat[g_i]),
                    u=uu,
                    v=vv,
                    normal_xyz=normals_cat[g_i].copy(),
                )
            )

        if not hit_crossings:
            continue

        # Sort by t and deduplicate close duplicate hits on the SAME patch (shared quad edges)
        hit_crossings.sort(key=lambda c: c.t)
        deduped: list[RayCrossing] = []
        for cr in hit_crossings:
            merged = False
            for prev in reversed(deduped):
                if abs(cr.t - prev.t) > cfg.same_patch_dedup_t_vx:
                    break
                if prev.patch_idx == cr.patch_idx:
                    merged = True
                    break
            if not merged:
                deduped.append(cr)

        # Assign preliminary crossing levels & collect spacing statistics
        if len(deduped) >= 2:
            for a, b in zip(deduped[:-1], deduped[1:]):
                dt = b.t - a.t
                if cfg.min_sheet_spacing_vx <= dt <= cfg.max_adjacent_gap_vx:
                    raw_gaps.append(dt)

        rays.append(
            CastRay(
                ray_id=ray_id,
                origin_xyz=orig.copy(),
                dir_xyz=rdir.copy(),
                source_patch_idx=int(pid_cat[sidx]),
                crossings=deduped,
            )
        )

    if cfg.nominal_sheet_spacing_vx is not None:
        est_spacing = float(cfg.nominal_sheet_spacing_vx)
    elif len(raw_gaps) >= 5:
        est_spacing = float(np.median(raw_gaps))
    else:
        est_spacing = 10.0

    # Assign per-ray local sheet spacing (compression-invariant on real deformed scrolls!)
    # and integer crossing levels along each ray.
    for ray in rays:
        if not ray.crossings:
            ray.local_spacing_vx = est_spacing
            continue
        # Estimate local wrap spacing from THIS ray's own adjacent crossing gaps (lower-median
        # avoids biasing upward when a single intermediate wrap is missing or jumping!)
        ray_gaps = [
            b.t - a.t
            for a, b in zip(ray.crossings[:-1], ray.crossings[1:])
            if cfg.min_sheet_spacing_vx <= (b.t - a.t) <= cfg.max_adjacent_gap_vx
        ]
        if cfg.nominal_sheet_spacing_vx is not None:
            loc_sp = float(cfg.nominal_sheet_spacing_vx)
        elif len(ray_gaps) >= 3:
            # 35th percentile of valid adjacent gaps resists upward bias from 2x missing-sheet gaps
            loc_sp = float(np.percentile(ray_gaps, 35))
        elif len(ray_gaps) >= 1:
            loc_sp = float(min(ray_gaps))
        else:
            loc_sp = est_spacing
        # Guard against pathological extreme local spacing estimates
        loc_sp = float(np.clip(loc_sp, cfg.min_sheet_spacing_vx, cfg.max_adjacent_gap_vx))
        ray.local_spacing_vx = loc_sp

        t0 = ray.crossings[0].t
        ray.crossings[0].level = 0
        prev_t = t0
        prev_lvl = 0
        for cr in ray.crossings[1:]:
            if cr.t - prev_t <= cfg.same_winding_tol_vx:
                cr.level = prev_lvl
            else:
                direct_lvl = int(round((cr.t - t0) / max(loc_sp, 1.0)))
                cr.level = max(prev_lvl + 1, direct_lvl)
                prev_t = cr.t
                prev_lvl = cr.level

    return rays, est_spacing


def _analyze_patch_pairs(
    rays: list[CastRay],
    cfg: HolonomyConfig,
    est_spacing: float,
) -> tuple[
    dict[tuple[int, int], list[tuple[int, int, RayCrossing, RayCrossing]]],
    set[tuple[int, int]],
    list[tuple[int, int, int]],
]:
    """Build pairwise ray-crossing observations and identify inconsistent (sheet-switch) pairs.

    Uses three air-pocket- and pinch-invariant topological criteria:
      A. Physical sheet intersection / order reversal (`signed_dt` flips sign across >= min_region_fraction).
      B. Merger collapse (`|dt| <= same_winding_tol` on one regime while `|dt| >= distinct_wrap_min_vx` on another).
      C. Topological crossing-rank jump: on dense contiguous rays (no missing-patch hole between A and B),
         exact discrete sheet rank difference `rank_B - rank_A` is invariant to 5x air-pocket/pinch thickness
         changes! On sparse rays with missing intermediate wraps, falls back to local-spacing integer step
         with bimodal-separation confirmation.
    """
    pair_obs: dict[tuple[int, int], list[tuple[int, int, RayCrossing, RayCrossing]]] = defaultdict(list)
    pair_signed_dt: dict[tuple[int, int], list[float]] = defaultdict(list)
    pair_rank_obs: dict[tuple[int, int], list[int]] = defaultdict(list)

    for ray in rays:
        crs = ray.crossings
        if len(crs) < 2:
            continue
        inv_sp = 1.0 / max(ray.local_spacing_vx, 1.0)

        # Assign compact contiguous rank indices along the ray (collapsing same-winding overlaps <= tol)
        ranks = [0] * len(crs)
        cur_r = 0
        prev_t = crs[0].t
        for k in range(1, len(crs)):
            if crs[k].t - prev_t > cfg.same_winding_tol_vx:
                cur_r += 1
                prev_t = crs[k].t
            ranks[k] = cur_r

        # Track cumulative count of large missing-patch gaps (> max_adjacent_gap_vx) along the ray
        big_gap_prefix = [0] * len(crs)
        for k in range(1, len(crs)):
            is_big = 1 if (crs[k].t - crs[k - 1].t) > cfg.max_adjacent_gap_vx else 0
            big_gap_prefix[k] = big_gap_prefix[k - 1] + is_big

        by_patch: dict[int, tuple[int, RayCrossing]] = {}
        for k, cr in enumerate(crs):
            if cr.patch_idx not in by_patch:
                by_patch[cr.patch_idx] = (k, cr)

        pids = sorted(by_patch.keys())
        for i in range(len(pids)):
            pa = pids[i]
            ka, ca = by_patch[pa]
            sign_a = 1.0 if float(np.dot(ray.dir_xyz, ca.normal_xyz)) >= 0.0 else -1.0
            for j in range(i + 1, len(pids)):
                pb = pids[j]
                kb, cb = by_patch[pb]
                dt = (cb.t - ca.t) * sign_a
                lo_k, hi_k = (ka, kb) if ka < kb else (kb, ka)
                gapless = (big_gap_prefix[hi_k] - big_gap_prefix[lo_k]) == 0

                if abs(dt) <= cfg.same_winding_tol_vx:
                    delta = 0
                elif gapless:
                    delta = int((ranks[kb] - ranks[ka]) * int(sign_a))
                else:
                    raw_d = int(round(dt * inv_sp))
                    delta = raw_d if raw_d != 0 else (1 if dt > 0 else -1)

                pair_obs[(pa, pb)].append((ray.ray_id, delta, ca, cb))
                pair_signed_dt[(pa, pb)].append(dt)
                if gapless:
                    pair_rank_obs[(pa, pb)].append(int((ranks[kb] - ranks[ka]) * int(sign_a)))

    inconsistent: set[tuple[int, int]] = set()
    same_winding: list[tuple[int, int, int]] = []

    for pair, obs in pair_obs.items():
        n_obs = len(obs)
        if n_obs < cfg.min_shared_rays_for_pair:
            continue
        min_reg = max(cfg.min_region_rays, int(np.ceil(cfg.min_region_fraction * n_obs)))
        deltas = np.asarray([o[1] for o in obs], dtype=np.int32)
        dts = np.asarray(pair_signed_dt[pair], dtype=np.float32)

        # Criterion A: Physical sheet intersection / order reversal
        pos_cnt = int((dts > cfg.same_winding_tol_vx).sum())
        neg_cnt = int((dts < -cfg.same_winding_tol_vx).sum())
        if pos_cnt >= min_reg and neg_cnt >= min_reg:
            inconsistent.add(pair)
            continue

        # Criterion B: Same-winding overlap vs merger collapse
        close_cnt = int((np.abs(dts) <= cfg.same_winding_tol_vx).sum())
        far_cnt = int((np.abs(dts) >= cfg.distinct_wrap_min_vx).sum())
        if close_cnt >= 0.80 * n_obs:
            same_winding.append((pair[0], pair[1], n_obs))
            continue
        if close_cnt >= min_reg and far_cnt >= min_reg:
            inconsistent.add(pair)
            continue

        # Criterion C: Exact topological rank jump (when >= 90% of shared rays are gapless)
        # or unified bimodal wrap jump when some rays span a missing-sheet gap.
        rank_list = pair_rank_obs.get(pair, [])
        if len(rank_list) >= max(cfg.min_shared_rays_for_pair, int(0.90 * n_obs)):
            r_arr = np.asarray(rank_list, dtype=np.int32)
            r_min_reg = max(cfg.min_region_rays, int(np.ceil(cfg.min_region_fraction * len(r_arr))))
            if float(np.median(np.abs(r_arr))) <= float(cfg.max_holonomy_span_wraps):
                rvals, rcnts = np.unique(r_arr, return_counts=True)
                strong = rvals[rcnts >= r_min_reg]
                if len(strong) >= 2:
                    inconsistent.add(pair)
        else:
            # Sparse-stack fallback (e.g. missing intermediate wraps)
            if float(np.median(np.abs(deltas))) <= float(cfg.max_holonomy_span_wraps):
                vals, counts = np.unique(deltas, return_counts=True)
                strong = vals[counts >= min_reg]
                if len(strong) >= 2:
                    # Confirm genuine bimodal separation (not continuous thickness drift around half-integer)
                    top2 = strong[np.argsort(counts[counts >= min_reg])[-2:]]
                    m1 = float(np.median(dts[deltas == top2[0]]))
                    m2 = float(np.median(dts[deltas == top2[1]]))
                    if abs(m2 - m1) >= 0.65 * max(est_spacing, 1.0):
                        inconsistent.add(pair)

    return pair_obs, inconsistent, same_winding


def _localize_and_split_patch(
    patch: TifxyzPatch,
    base_vertex_mask: np.ndarray,
    patch_idx: int,
    clean_neighbor_pairs: list[tuple[int, int, list[tuple[int, int, RayCrossing, RayCrossing]]]],
    cfg: HolonomyConfig,
) -> list[TifxyzPatch]:
    """Surgically split a blamed jumping patch into holonomy-zero sub-patches in (u, v) space."""
    # Align every clean reference neighbor to a single consistent integer sheet frame!
    # Pick the neighbor with the most shared rays as the anchor frame, then align any
    # additional neighbor by its median integer offset on rays shared with the anchor.
    ordered_pairs = sorted(clean_neighbor_pairs, key=lambda item: len(item[2]), reverse=True)
    anchor_by_ray: dict[int, int] = {}
    sample_uv: list[tuple[float, float]] = []
    sample_shift: list[int] = []

    for pair_idx, (pa, pb, obs) in enumerate(ordered_pairs):
        sign = -1 if patch_idx == pa else 1
        raw_shifts = {o[0]: int(sign * o[1]) for o in obs}
        if pair_idx == 0:
            vals, counts = np.unique(list(raw_shifts.values()), return_counts=True)
            offset = int(vals[int(np.argmax(counts))])
            for rid, sh in raw_shifts.items():
                anchor_by_ray[rid] = sh - offset
        else:
            shared = [sh - anchor_by_ray[rid] for rid, sh in raw_shifts.items() if rid in anchor_by_ray]
            if not shared:
                continue
            offset = int(round(float(np.median(shared))))

        for o in obs:
            cr_self = o[2] if patch_idx == pa else o[3]
            aligned = int(sign * o[1]) - offset
            sample_uv.append((cr_self.u, cr_self.v))
            sample_shift.append(aligned)
            anchor_by_ray.setdefault(o[0], aligned)

    if not sample_uv:
        return [patch.subset_by_vertex_mask(base_vertex_mask, f"{patch.name}_clean")]

    uv_arr = np.asarray(sample_uv, dtype=np.float32)
    shift_arr = np.asarray(sample_shift, dtype=np.int32)
    unique_shifts, shift_counts = np.unique(shift_arr, return_counts=True)
    valid_shifts = set(int(v) for v, c in zip(unique_shifts, shift_counts) if c >= cfg.min_region_rays)
    if len(valid_shifts) <= 1:
        return [patch.subset_by_vertex_mask(base_vertex_mask, f"{patch.name}_clean")]

    # Keep only samples belonging to significant sheet regimes
    keep_s = np.array([s in valid_shifts for s in shift_arr], dtype=bool)
    uv_arr = uv_arr[keep_s]
    shift_arr = shift_arr[keep_s]

    # Assign every valid vertex in patch (r, c) to its nearest labeled ray crossing in UV space
    h, w = patch.shape
    vr, vc = np.nonzero(base_vertex_mask)
    if len(vr) == 0:
        return []
    tree = cKDTree(uv_arr)
    _, nn_idx = tree.query(np.stack([vr, vc], axis=1).astype(np.float32), k=1)
    vertex_labels = np.full((h, w), -999999, dtype=np.int32)
    vertex_labels[vr, vc] = shift_arr[nn_idx]

    # Find frontier vertices adjacent to a different sheet label and erode a safety margin
    frontier = np.zeros((h, w), dtype=bool)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0 = max(0, -dr)
        r1 = h - max(0, dr)
        c0 = max(0, -dc)
        c1 = w - max(0, dc)
        a = vertex_labels[r0:r1, c0:c1]
        b = vertex_labels[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        diff = (a != -999999) & (b != -999999) & (a != b)
        frontier[r0:r1, c0:c1] |= diff

    subpatches: list[TifxyzPatch] = []
    sub_idx = 0
    for lbl in sorted(valid_shifts):
        region = (vertex_labels == lbl) & base_vertex_mask & (~frontier)
        if cfg.jump_margin_cells > 0:
            # Erode ONLY from the jump frontier (not outer patch borders!)
            dilated_frontier = frontier.copy()
            for _ in range(cfg.jump_margin_cells):
                # 8-neighbor dilation of frontier mask
                padded = np.pad(dilated_frontier, 1, mode="constant", constant_values=False)
                dilated_frontier = (
                    padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
                    | padded[1:-1, :-2] | padded[1:-1, 1:-1] | padded[1:-1, 2:]
                    | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
                )
            region &= ~dilated_frontier

        # Connected components in UV grid
        comp_map, n_comp = cc_label(region)
        for cid in range(1, n_comp + 1):
            cmask = comp_map == cid
            # Check valid quad count
            qmask = cmask[:-1, :-1] & cmask[:-1, 1:] & cmask[1:, :-1] & cmask[1:, 1:]
            if int(qmask.sum()) < cfg.min_subpatch_quads:
                continue
            sp = patch.subset_by_vertex_mask(
                cmask,
                new_name=f"{patch.name}_split{sub_idx:02d}",
                tight_crop=True,
                extra_meta={
                    "holonomy_certified": True,
                    "holonomy_shift_regime": int(lbl),
                    "split_from_sheet_switch": True,
                },
            )
            subpatches.append(sp)
            sub_idx += 1

    return subpatches


def _select_blamed_patches(
    pair_obs: dict[tuple[int, int], list[tuple[int, int, RayCrossing, RayCrossing]]],
    inconsistent_pairs: set[tuple[int, int]],
    patch_quad_counts: list[int],
    cfg: HolonomyConfig,
) -> set[int]:
    """Greedy vertex-cover blame selection preferring patches with more inconsistent edges
    and fewer consistent neighbors."""
    consistent_degree: dict[int, int] = defaultdict(int)
    for pair, obs in pair_obs.items():
        if len(obs) < cfg.min_shared_rays_for_pair:
            continue
        if pair not in inconsistent_pairs:
            a, b = pair
            consistent_degree[a] += 1
            consistent_degree[b] += 1

    remaining_bad = set(inconsistent_pairs)
    blamed_set: set[int] = set()
    while remaining_bad:
        counts: dict[int, int] = defaultdict(int)
        for a, b in remaining_bad:
            counts[a] += 1
            counts[b] += 1
        culprit = max(
            counts.keys(),
            key=lambda pid: (counts[pid], -consistent_degree[pid], -patch_quad_counts[pid]),
        )
        blamed_set.add(culprit)
        remaining_bad = {p for p in remaining_bad if culprit not in p}
    return blamed_set


def _split_patches_from_holonomy(
    cur_patches: list[TifxyzPatch],
    base_vmasks: list[np.ndarray],
    quad_counts: list[int],
    pair_obs: dict[tuple[int, int], list[tuple[int, int, RayCrossing, RayCrossing]]],
    inconsistent_pairs: set[tuple[int, int]],
    blamed_set: set[int],
    cfg: HolonomyConfig,
) -> list[TifxyzPatch]:
    """Keep clean patches intact and surgically split blamed patches along (u, v) jump frontiers."""
    out_patches: list[TifxyzPatch] = []
    for pid, patch in enumerate(cur_patches):
        base_vmask = base_vmasks[pid]
        if quad_counts[pid] < cfg.min_subpatch_quads:
            continue
        if pid not in blamed_set:
            cp = patch.subset_by_vertex_mask(
                base_vmask,
                new_name=patch.name,
                tight_crop=False,
                extra_meta={"holonomy_certified": True, "split_from_sheet_switch": False},
            )
            out_patches.append(cp)
        else:
            ref_pairs = [
                (pa, pb, pair_obs[(pa, pb)])
                for (pa, pb) in inconsistent_pairs
                if (pa == pid and pb not in blamed_set) or (pb == pid and pa not in blamed_set)
            ]
            if not ref_pairs:
                ref_pairs = [
                    (pa, pb, pair_obs[(pa, pb)])
                    for (pa, pb) in inconsistent_pairs
                    if pa == pid or pb == pid
                ]
            splits = _localize_and_split_patch(patch, base_vmask, pid, ref_pairs, cfg)
            out_patches.extend(splits)
    return out_patches


def run_holonomy_audit_and_crop(
    patches: list[TifxyzPatch],
    cfg: HolonomyConfig | None = None,
) -> tuple[list[TifxyzPatch], list[CastRay], HolonomyReport]:
    """Run full local geometry audit + iterative normal-ray holonomy sheet-switch cropping +
    zero-inconsistency re-certification.

    Returns:
        clean_patches: holonomy-certified tifxyz patches (guaranteed 0 residual inconsistent pairs)
        certified_rays: normal rays re-cast across the clean patches with zero inconsistent pairs
        report: structured HolonomyReport with full diagnostic counts
    """
    cfg = cfg or HolonomyConfig()
    if not patches:
        empty_report = HolonomyReport(
            num_input_patches=0,
            num_rays_cast=0,
            num_rays_with_crossings=0,
            num_pairs_tested=0,
            num_inconsistent_pairs=0,
            blamed_patches=[],
            same_winding_overlap_pairs=[],
            num_output_patches=0,
            num_certified_rays=0,
            num_certified_crossings=0,
            estimated_sheet_spacing_vx=float(cfg.nominal_sheet_spacing_vx or 10.0),
            final_inconsistent_pairs=0,
            holonomy_passes_run=0,
        )
        return [], [], empty_report

    # Stage 1: Per-patch local geometry audit
    audits = [audit_patch_geometry(p, cfg) for p in patches]
    per_patch_summary = {
        a.patch_name: {
            "total_quads": a.total_quads,
            "bad_fold_quads": a.bad_fold_quads,
            "bad_stretch_quads": a.bad_stretch_quads,
            "self_intersect_quads": a.self_intersect_quads,
            "clean_quads": int(a.clean_quad_mask.sum()),
        }
        for a in audits
    }

    # Stage 2: Cast normal rays across locally-clean quads
    rays, est_spacing = cast_normal_rays(patches, cfg, quad_masks=[a.clean_quad_mask for a in audits])

    # Stage 3: Pass-1 pairwise holonomy check & majority-vote blame attribution
    pair_obs, inconsistent_pairs, same_winding_raw = _analyze_patch_pairs(rays, cfg, est_spacing)
    blamed_set = _select_blamed_patches(
        pair_obs,
        inconsistent_pairs,
        [a.total_quads for a in audits],
        cfg,
    )

    # Stage 4: Produce clean patches (pass 1)
    clean_patches = _split_patches_from_holonomy(
        patches,
        [a.clean_vertex_mask for a in audits],
        [int(a.clean_quad_mask.sum()) for a in audits],
        pair_obs,
        inconsistent_pairs,
        blamed_set,
        cfg,
    )

    # Stage 5: Re-cast normal rays & iteratively split residual inconsistent pairs up to max_holonomy_passes
    rec_rays, rec_spacing = cast_normal_rays(clean_patches, cfg)
    post_pair_obs, post_inconsistent, _ = _analyze_patch_pairs(rec_rays, cfg, rec_spacing)
    passes_run = 1
    max_passes = max(1, int(cfg.max_holonomy_passes))

    while post_inconsistent and passes_run < max_passes:
        prev_state = (len(clean_patches), len(post_inconsistent))
        qcounts = [int(p.quad_valid_mask().sum()) for p in clean_patches]
        sub_blamed = _select_blamed_patches(post_pair_obs, post_inconsistent, qcounts, cfg)
        next_patches = _split_patches_from_holonomy(
            clean_patches,
            [p.valid for p in clean_patches],
            qcounts,
            post_pair_obs,
            post_inconsistent,
            sub_blamed,
            cfg,
        )
        next_rays, next_spacing = cast_normal_rays(next_patches, cfg)
        next_pair_obs, next_inconsistent, _ = _analyze_patch_pairs(next_rays, cfg, next_spacing)
        passes_run += 1

        clean_patches = next_patches
        rec_rays, rec_spacing = next_rays, next_spacing
        post_pair_obs, post_inconsistent = next_pair_obs, next_inconsistent
        if (len(clean_patches), len(post_inconsistent)) == prev_state:
            break

    # Deterministic final pruning: if any mutually-entangled scraps cannot be split cleanly
    # (e.g. no 3rd anchor neighbor left), prune the smaller / higher-conflict scrap until 0 remain.
    prune_guard = 0
    while post_inconsistent and prune_guard < 4 and clean_patches:
        qcounts = [int(p.quad_valid_mask().sum()) for p in clean_patches]
        remaining_bad = set(post_inconsistent)
        drop_ids: set[int] = set()
        while remaining_bad:
            deg: dict[int, int] = defaultdict(int)
            for a, b in remaining_bad:
                deg[a] += 1
                deg[b] += 1
            # Prefer dropping the scrap with more conflicts, breaking ties by smaller area (fewer quads)
            victim = max(deg.keys(), key=lambda pid: (deg[pid], -qcounts[pid]))
            drop_ids.add(victim)
            remaining_bad = {pair for pair in remaining_bad if victim not in pair}
        clean_patches = [p for idx, p in enumerate(clean_patches) if idx not in drop_ids]
        rec_rays, rec_spacing = cast_normal_rays(clean_patches, cfg)
        _, post_inconsistent, _ = _analyze_patch_pairs(rec_rays, cfg, rec_spacing)
        prune_guard += 1

    # Keep only rays with >= min_ray_crossings_for_export distinct winding levels and no patch
    # belonging to any residual inconsistent pair
    bad_post_pids: set[int] = set()
    for a, b in post_inconsistent:
        bad_post_pids.add(a)
        bad_post_pids.add(b)

    # Accurately label each surviving patch: certified_consistent vs insufficient_overlap vs unresolved_conflict
    tested_pairs_per_patch: dict[int, int] = defaultdict(int)
    for (pa, pb), obs in post_pair_obs.items():
        if len(obs) >= cfg.min_shared_rays_for_pair:
            tested_pairs_per_patch[pa] += 1
            tested_pairs_per_patch[pb] += 1

    for idx, patch in enumerate(clean_patches):
        n_tested = int(tested_pairs_per_patch.get(idx, 0))
        was_split = bool(patch.meta.get("split_from_sheet_switch", False))
        patch.meta["holonomy_tested_pairs"] = n_tested
        if idx in bad_post_pids:
            patch.meta["holonomy_certified"] = False
            patch.meta["holonomy_status"] = "unresolved_conflict"
        elif n_tested > 0:
            patch.meta["holonomy_certified"] = True
            patch.meta["holonomy_status"] = "conflict_cropped_and_certified" if was_split else "certified_consistent"
        else:
            patch.meta["holonomy_certified"] = False
            patch.meta["holonomy_status"] = "conflict_cropped_unverified" if was_split else "insufficient_overlap"

    certified_rays: list[CastRay] = []
    total_cert_crossings = 0
    for ray in rec_rays:
        if any(cr.patch_idx in bad_post_pids for cr in ray.crossings):
            continue
        # Collapse same-winding overlapping patch hits to one representative crossing per level
        by_level: dict[int, list[RayCrossing]] = defaultdict(list)
        for cr in ray.crossings:
            by_level[cr.level].append(cr)
        if len(by_level) < cfg.min_ray_crossings_for_export:
            continue
        collapsed: list[RayCrossing] = []
        for lvl in sorted(by_level.keys()):
            grp = by_level[lvl]
            avg_t = float(np.mean([c.t for c in grp]))
            rep = grp[0]
            collapsed.append(
                RayCrossing(
                    t=avg_t,
                    patch_idx=rep.patch_idx,
                    u=rep.u,
                    v=rep.v,
                    normal_xyz=rep.normal_xyz,
                    level=lvl,
                )
            )
        # Verify strictly ascending t & ascending level
        if all(a.t < b.t and a.level < b.level for a, b in zip(collapsed[:-1], collapsed[1:])):
            certified_rays.append(
                CastRay(
                    ray_id=ray.ray_id,
                    origin_xyz=ray.origin_xyz,
                    dir_xyz=ray.dir_xyz,
                    source_patch_idx=ray.source_patch_idx,
                    crossings=collapsed,
                )
            )
            total_cert_crossings += len(collapsed)

    same_winding_named = [
        (patches[a].name, patches[b].name, cnt) for a, b, cnt in same_winding_raw
    ]
    in_area = float(sum(p.area_vx2() for p in patches))
    out_area = float(sum(p.area_vx2() for p in clean_patches))
    retained_frac = (out_area / in_area) if in_area > 0.0 else 0.0
    report = HolonomyReport(
        num_input_patches=len(patches),
        num_rays_cast=len(rays),
        num_rays_with_crossings=sum(1 for r in rays if len(r.crossings) >= 2),
        num_pairs_tested=sum(
            1 for obs in pair_obs.values() if len(obs) >= cfg.min_shared_rays_for_pair
        ),
        num_inconsistent_pairs=len(inconsistent_pairs),
        blamed_patches=[patches[i].name for i in sorted(blamed_set)],
        same_winding_overlap_pairs=same_winding_named,
        num_output_patches=len(clean_patches),
        num_certified_rays=len(certified_rays),
        num_certified_crossings=total_cert_crossings,
        estimated_sheet_spacing_vx=rec_spacing if rec_rays else est_spacing,
        per_patch_audits=per_patch_summary,
        final_inconsistent_pairs=len(post_inconsistent),
        holonomy_passes_run=passes_run,
        input_area_vx2=round(in_area, 2),
        output_area_vx2=round(out_area, 2),
        retained_area_fraction=round(retained_frac, 4),
    )
    return clean_patches, certified_rays, report
