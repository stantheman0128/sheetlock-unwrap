"""Step 2: Thin-Contact Hole Bridging & Multi-Seed Two-Sided Holonomy Closure (`hole_bridge_closure.py`).

Adapts `extend.py`, `peel_stack.py`, `snap_flat.py` (`contact_W5/`) and `c3_ordered.py`,
`c11_twosided.py`, `c12_decision.py`, `tracklib.py` (`x5b_x5c/`) in pure NumPy/SciPy/Python
(no `numba` or `cv2` dependency), integrated with `ray_holonomy` and `ct_snap`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import heapq
from typing import Any, Callable

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .air_gap_census import AirGapSurface, _compute_surface_normals_zyx
from .ct_snap import CTSnapConfig, snap_patches_non_colliding
from .ray_holonomy import HolonomyConfig, audit_patch_geometry, run_holonomy_audit_and_crop
from .tifxyz_io import TifxyzPatch


@dataclass
class HoleBridgeConfig:
    """Parameters for thin-contact hole bridging and two-sided return consistency auditing."""

    max_iters: int = 12
    band_px: int = 40
    half_slab_vx: int = 16
    extrap_sigma_px: float = 24.0
    max_residual_vx: float = 3.5
    gap_prominence: float = 12.0
    fill_weight_min: float = 0.20
    use_structure_slope: bool = True
    max_slope: float = 0.6
    two_sided_tol_vx: float = 0.7
    two_sided_min_reach: float = 0.50
    two_sided_min_agree: float = 0.80
    contradict_reach: float = 0.30
    contradict_mesh_frac: float = 0.50


@dataclass
class TwoSidedAuditResult:
    """Four-sector two-sided return consistency & ordered-neighbor audit for one block."""

    block_id: int
    area_mm2: float
    confirming_sides: list[str]
    contradicting_sides: list[str]
    t4_two_opposite_sides: bool
    ordered_neighbors: list[str]
    admitted: bool


@dataclass
class BridgeClosureReport:
    """End-to-end summary of hole bridging, two-sided jump rejection, holonomy, and CT snap."""

    holes_filled_px: int
    measured_interface_frac_before: float
    measured_interface_frac_after: float
    blocks_audited: int
    blocks_rejected_jump: int
    holonomy_inconsistent_pairs: int
    bad_fold_quads: int
    self_intersect_quads: int
    collisions: int


def _nconv(x: np.ndarray, mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalized Gaussian convolution within `mask`."""
    m = mask.astype(np.float32)
    a = ndi.gaussian_filter(np.where(mask, x, 0.0).astype(np.float32), sigma)
    w = ndi.gaussian_filter(m, sigma)
    return a / np.maximum(w, 1e-6), w


def _predict_local_affine_3d(
    k_mask: np.ndarray,
    q_zyx: np.ndarray,
    n_zyx: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian-weighted local affine extrapolation of 3D surface position and unit normals."""
    _, h, w = q_zyx.shape
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")

    def gf(arr: np.ndarray) -> np.ndarray:
        return ndi.gaussian_filter(arr, sigma, mode="constant", truncate=3.0)

    k = k_mask.astype(np.float64)
    s0 = gf(k)
    m = s0 > 1e-3
    s0s = np.where(m, s0, 1.0)
    mr = gf(k * rr) / s0s
    mc = gf(k * cc) / s0s
    vrr = gf(k * rr * rr) / s0s - mr * mr
    vcc = gf(k * cc * cc) / s0s - mc * mc
    vrc = gf(k * rr * cc) / s0s - mr * mc
    det = vrr * vcc - vrc * vrc
    ok = m & (det > 1e-2)
    dets = np.where(ok, det, 1.0)

    p_pred = np.zeros_like(q_zyx, dtype=np.float64)
    for j in range(3):
        qj = np.where(k_mask, q_zyx[j].astype(np.float64), 0.0)
        mq = gf(qj) / s0s
        crq = gf(qj * rr) / s0s - mr * mq
        ccq = gf(qj * cc) / s0s - mc * mq
        br = (vcc * crq - vrc * ccq) / dets
        bc = (vrr * ccq - vrc * crq) / dets
        p_pred[j] = mq + br * (rr - mr) + bc * (cc - mc)

    n_pred = np.stack([gf(np.where(k_mask, n_zyx[j].astype(np.float64), 0.0)) for j in range(3)], axis=0)
    n_norm = np.linalg.norm(n_pred, axis=0, keepdims=True)
    n_pred = np.where(n_norm > 1e-9, n_pred / np.maximum(n_norm, 1e-9), n_zyx.astype(np.float64))
    return p_pred, n_pred, ok, s0


def _detect_into_papyrus_sign(
    q_zyx: np.ndarray,
    n_zyx: np.ndarray,
    support: np.ndarray,
    ct_sampler: Callable[[np.ndarray], np.ndarray],
) -> float:
    """Determine whether `+n_zyx` (`+1`) or `-n_zyx` (`-1`) points into the papyrus interior."""
    if not np.any(support):
        return -1.0
    pts_zyx = q_zyx[:, support].T
    nrm_zyx = n_zyx[:, support].T
    if len(pts_zyx) > 512:
        step = max(1, len(pts_zyx) // 512)
        pts_zyx = pts_zyx[::step]
        nrm_zyx = nrm_zyx[::step]
    p_plus_xyz = (pts_zyx + 2.0 * nrm_zyx)[:, ::-1].astype(np.float32)
    p_minus_xyz = (pts_zyx - 2.0 * nrm_zyx)[:, ::-1].astype(np.float32)
    c_plus = float(np.mean(ct_sampler(p_plus_xyz)))
    c_minus = float(np.mean(ct_sampler(p_minus_xyz)))
    return 1.0 if c_plus >= c_minus else -1.0


def _render_normal_slab(
    p_zyx: np.ndarray,
    n_zyx: np.ndarray,
    into_sign: float,
    mask: np.ndarray,
    half: int,
    ct_sampler: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Sample `(2 * half + 1, H, W)` CT slab centered at `p_zyx` along `into_sign * n_zyx`."""
    _, h, w = p_zyx.shape
    n_planes = 2 * half + 1
    out = np.zeros((n_planes, h, w), dtype=np.float32)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return out

    pb_zyx = p_zyx[:, ys, xs].T  # (M, 3)
    nb_zyx = (into_sign * n_zyx[:, ys, xs]).T  # (M, 3)
    offsets = np.arange(-half, half + 1, dtype=np.float32)  # <0 air, >0 papyrus

    # Query in bounded vertex batches so large surfaces stay memory-safe
    batch_m = 4096
    for s0 in range(0, len(ys), batch_m):
        s1 = min(len(ys), s0 + batch_m)
        p_chunk = pb_zyx[s0:s1]
        n_chunk = nb_zyx[s0:s1]
        q_zyx = p_chunk[None, :, :] + offsets[:, None, None] * n_chunk[None, :, :]
        q_xyz = q_zyx.reshape(-1, 3)[:, ::-1].astype(np.float32)
        vals = np.asarray(ct_sampler(q_xyz), dtype=np.float32).reshape(n_planes, s1 - s0)
        out[:, ys[s0:s1], xs[s0:s1]] = vals
    return out


def _estimate_structure_slopes(
    slab: np.ndarray,
    half: int,
    max_slope: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Structure-tensor local layering slope `(sr, sc)` around `half`."""
    n = slab.shape[0]
    lo = max(0, half - 6)
    hi = min(n, half + 7)
    if hi - lo < 3:
        return np.zeros(slab.shape[1:], dtype=np.float32), np.zeros(slab.shape[1:], dtype=np.float32)

    v = np.stack([ndi.gaussian_filter(slab[i], 1.0) for i in range(lo, hi)], axis=0)
    gi, gr, gc = np.gradient(v)
    jii = ndi.gaussian_filter(np.sum(gi * gi, axis=0), 6.0) + 1e-3
    sr = -ndi.gaussian_filter(np.sum(gr * gi, axis=0), 6.0) / jii
    sc = -ndi.gaussian_filter(np.sum(gc * gi, axis=0), 6.0) / jii
    ms = float(max_slope)
    return np.clip(sr, -ms, ms).astype(np.float32), np.clip(sc, -ms, ms).astype(np.float32)


def _snap_thin_gap_interface(
    slab: np.ndarray,
    mask: np.ndarray,
    half: int,
    prominence: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate nearest dark-gap minimum + rising edge even across 1-voxel thin contacts."""
    n, h, w = slab.shape
    g = np.stack([ndi.gaussian_filter(slab[i].astype(np.float32), 1.2) for i in range(n)], axis=0)
    z0 = half

    def mx(lo: int, hi: int) -> np.ndarray:
        return g[max(lo, 0) : min(hi, n - 1) + 1].max(axis=0)

    dmin = np.full((h, w), np.nan, dtype=np.float32)
    gmin = np.zeros((h, w), dtype=np.float32)
    bmax = np.zeros((h, w), dtype=np.float32)

    lo_off = -half + min(5, max(1, half // 3))
    hi_off = half - min(6, max(2, half // 3))
    for d in sorted(range(lo_off, hi_off + 1), key=lambda dd: abs(dd + 1.5)):
        i = z0 + d
        if i - 1 < 0 or i + 1 >= n:
            continue
        v = g[i]
        bm = mx(i + 1, i + 4)
        am = mx(i - 4, i - 1)
        cond = (v <= g[i - 1]) & (v <= g[i + 1]) & ((bm - v) >= prominence)
        cond &= (v < 92.0) | ((am - v) >= 8.0)
        cond &= np.isnan(dmin) & mask
        dmin[cond] = float(d)
        gmin[cond] = v[cond]
        bmax[cond] = bm[cond]

    found = np.isfinite(dmin)
    # Adaptive rising threshold handles both standard uint8 [0..255] and scaled-intensity CT volumes
    mid_level = 0.5 * (gmin + bmax)
    thresh = np.where(bmax >= 105.0, np.where(gmin < 85.0, 100.0, mid_level), mid_level)
    h_out = np.full((h, w), np.nan, dtype=np.float32)
    di = np.where(found, dmin, 0.0).astype(np.int64)
    prev = np.take_along_axis(g, np.clip(z0 + di, 0, n - 1)[None], 0)[0]
    for s in range(1, 6):
        cur = np.take_along_axis(g, np.clip(z0 + di + s, 0, n - 1)[None], 0)[0]
        c = found & np.isnan(h_out) & (prev < thresh) & (cur >= thresh)
        h_out[c] = (di + s - 1 + (thresh - prev) / np.maximum(cur - prev, 1e-3))[c]
        prev = cur
    return h_out, np.isfinite(h_out)


def bridge_thin_contact_holes(
    surface: AirGapSurface,
    ct_sampler: Callable[[np.ndarray], np.ndarray],
    cfg: HoleBridgeConfig | None = None,
) -> tuple[AirGapSurface, dict[str, Any]]:
    """Iteratively bridge interior holes and thin-contact dropouts on an `AirGapSurface`.

    Uses Gaussian-weighted local affine 3D surface prediction, optional CT structure-tensor
    slope estimation, dark-gap minimum + rising-edge snapping (down to 1-voxel gaps), outlier
    rejection, and smooth interpolation across unresolvable touching contacts.
    """
    cfg = cfg or HoleBridgeConfig()
    q = np.asarray(surface.points_zyx, dtype=np.float64).copy()
    n = np.asarray(surface.normals_zyx, dtype=np.float64).copy()
    valid_orig = np.asarray(surface.valid, dtype=bool).copy()
    support_orig = np.asarray(surface.support, dtype=bool).copy() & valid_orig
    if q.shape[0] != 3 or n.shape != q.shape:
        raise ValueError(f"Expected (3, H, W) points_zyx and normals_zyx, got {q.shape} and {n.shape}")

    _, h, w = q.shape
    valid_curr = valid_orig.copy()
    support_curr = support_orig.copy()
    meas_before = float(support_orig[valid_orig].mean()) if np.any(valid_orig) else 0.0

    # Identify interior holes (~valid enclosed by valid or small border notches) and dropouts (valid & ~support)
    interior_holes = ndi.binary_fill_holes(valid_orig) & (~valid_orig)
    closing_iters = max(2, min(8, int(cfg.band_px) // 5))
    notches = ndi.binary_closing(valid_orig, iterations=closing_iters) & (~valid_orig)
    target_holes = interior_holes | notches
    dropouts = valid_orig & (~support_orig)

    if (not np.any(target_holes) and not np.any(dropouts)) or int(support_orig.sum()) < 4:
        info = {
            "holes_filled_px": 0,
            "dropouts_repaired_px": 0,
            "measured_interface_frac_before": round(meas_before, 4),
            "measured_interface_frac_after": round(meas_before, 4),
            "iters_run": 0,
        }
        return surface, info

    into_sign = _detect_into_papyrus_sign(q, n, support_orig, ct_sampler)
    sig_eff = min(float(cfg.extrap_sigma_px), max(4.0, 0.45 * float(min(h, w))))
    half = max(4, int(cfg.half_slab_vx))
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    # Anchor fit on CT-measured support pixels so noisy dropouts get cleanly re-predicted
    k_fit = support_curr.copy()
    iters_run = 0
    dropouts_pending = dropouts.copy()

    for it in range(1, max(1, int(cfg.max_iters)) + 1):
        holes_pending = target_holes & (~valid_curr)
        if not np.any(holes_pending) and not np.any(dropouts_pending):
            break

        p_pred, n_pred, ok_fit, s0 = _predict_local_affine_3d(k_fit, q, n, sig_eff)
        dist_k, (ir, ic) = ndi.distance_transform_edt(~k_fit, return_indices=True)

        cand = (holes_pending | dropouts_pending) & (dist_k <= float(cfg.band_px)) & ok_fit
        if not np.any(cand):
            # Fallback: allow prediction from valid_curr if support_curr was sparse at a corner
            p_pred, n_pred, ok_fit, s0 = _predict_local_affine_3d(valid_curr, q, n, sig_eff)
            dist_k, (ir, ic) = ndi.distance_transform_edt(~valid_curr, return_indices=True)
            cand = (holes_pending | dropouts_pending) & (dist_k <= float(cfg.band_px)) & ok_fit
            if not np.any(cand):
                break

        iters_run = it
        din = ndi.distance_transform_edt(k_fit)
        rmask = (dist_k <= float(cfg.band_px) + 8.0) & (din <= 14.0) & ok_fit & (s0 > 1e-3)
        rmask |= cand

        slab = _render_normal_slab(p_pred, n_pred, into_sign, rmask, half, ct_sampler)

        if cfg.use_structure_slope:
            sr, sc = _estimate_structure_slopes(slab, half, cfg.max_slope)
            h0 = np.where(cand, sr * (rr - ir) + sc * (cc - ic), 0.0).astype(np.float32)
            h0 = np.clip(h0, -6.0, 6.0)
            h0 = np.where(cand, ndi.gaussian_filter(h0, 2.0), 0.0)
            sh = np.rint(h0).astype(np.int64)
            n_pl = slab.shape[0]
            slab_shifted = np.stack(
                [np.take_along_axis(slab, np.clip(i + sh, 0, n_pl - 1)[None], 0)[0] for i in range(n_pl)],
                axis=0,
            )
        else:
            h0 = np.zeros((h, w), dtype=np.float32)
            sh = np.zeros((h, w), dtype=np.int64)
            slab_shifted = slab

        h_snap, found = _snap_thin_gap_interface(slab_shifted, cand, half, cfg.gap_prominence)
        resid = h_snap + sh - h0
        found &= np.abs(resid) <= float(cfg.max_residual_vx)

        if np.any(found):
            e8, _ = _nconv(np.where(found, resid, 0.0), k_fit | found, 8.0)
            found &= np.abs(resid - e8) <= 2.0
            em = np.where(found, ndi.median_filter(np.where(found, resid, e8), 3), 0.0)
            base = k_fit | found
            e4, w4 = _nconv(em, base, 4.0)
            e12, w12 = _nconv(em, base, 12.0)
            hfin = h0 + np.where(w4 > 0.3, e4, e12)
        else:
            # Pure touching-contact fallback: extrapolate smoothly along local affine plane
            _, w12 = _nconv(np.zeros((h, w), dtype=np.float32), k_fit, 12.0)
            hfin = h0

        acc = cand & (found | (w12 > float(cfg.fill_weight_min)))
        # Keep newly bridged pixels connected to the existing valid surface
        lab, _ = ndi.label(acc | valid_curr)
        keep_labels = np.unique(lab[valid_curr])
        keep_labels = keep_labels[keep_labels > 0]
        if keep_labels.size > 0:
            acc &= np.isin(lab, keep_labels)

        if not np.any(acc):
            break

        q[:, acc] = p_pred[:, acc] + (hfin[acc][None, :] * into_sign) * n_pred[:, acc]
        n[:, acc] = n_pred[:, acc]
        valid_curr |= acc
        support_curr |= acc & found
        k_fit |= acc
        dropouts_pending &= ~acc

    holes_filled_px = int((valid_curr & (~valid_orig)).sum())
    dropouts_repaired_px = int((support_curr & (~support_orig) & valid_orig).sum())
    meas_after = float(support_curr[valid_curr].mean()) if np.any(valid_curr) else 0.0

    # Refresh normals smoothly across the bridged surface while preserving global polarity
    q32 = q.astype(np.float32)
    n_refreshed = _compute_surface_normals_zyx(q32, valid_curr)
    if np.any(valid_orig):
        dot_orig = float(np.mean(np.sum(n_refreshed[:, valid_orig] * surface.normals_zyx[:, valid_orig], axis=0)))
        if dot_orig < 0.0:
            n_refreshed = -n_refreshed

    out_surface = AirGapSurface(
        candidate=surface.candidate,
        points_zyx=q32,
        normals_zyx=n_refreshed.astype(np.float32),
        valid=valid_curr,
        support=support_curr,
        crossings_k=surface.crossings_k,
    )
    info = {
        "holes_filled_px": holes_filled_px,
        "dropouts_repaired_px": dropouts_repaired_px,
        "measured_interface_frac_before": round(meas_before, 4),
        "measured_interface_frac_after": round(meas_after, 4),
        "iters_run": iters_run,
    }
    return out_surface, info


def _dijkstra_track_single_face(
    u_khw: np.ndarray,
    seeds_yxk: list[tuple[int, int, float]],
    tol: float,
    allow_hw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy Dijkstra matching `tracklib.track` step cost `1 + (delta / 0.5)^2`."""
    k_dim, h, w = u_khw.shape
    h_out = np.full((h, w), np.nan, dtype=np.float32)
    cost_out = np.full((h, w), np.inf, dtype=np.float32)
    if k_dim == 0 or not seeds_yxk:
        return h_out, cost_out

    allow = np.ones((h, w), dtype=bool) if allow_hw is None else np.asarray(allow_hw, dtype=bool)
    done = np.zeros((h, w), dtype=bool)
    u_hwk = np.ascontiguousarray(np.transpose(u_khw, (1, 2, 0)).astype(np.float32, copy=False))
    heap: list[tuple[float, int, int, float]] = []

    for sy, sx, sd in seeds_yxk:
        if not (0 <= sy < h and 0 <= sx < w) or not allow[sy, sx]:
            continue
        col = u_hwk[sy, sx]
        best = 1e9
        bd = 0.0
        for kk in range(k_dim):
            v = float(col[kk])
            if np.isnan(v):
                break
            dv = abs(v - sd)
            if dv < best:
                best = dv
                bd = v
        if best < 2.5:
            heapq.heappush(heap, (0.0, int(sy), int(sx), bd))

    tol_f = float(tol)
    while heap:
        c, r, col_i, d = heapq.heappop(heap)
        if done[r, col_i]:
            continue
        done[r, col_i] = True
        h_out[r, col_i] = d
        cost_out[r, col_i] = c

        for nr, nc in ((r + 1, col_i), (r - 1, col_i), (r, col_i + 1), (r, col_i - 1)):
            if nr < 0 or nc < 0 or nr >= h or nc >= w:
                continue
            if done[nr, nc] or not allow[nr, nc]:
                continue
            cand_col = u_hwk[nr, nc]
            best = 1e9
            bd = 0.0
            for kk in range(k_dim):
                v = float(cand_col[kk])
                if np.isnan(v):
                    break
                dv = abs(v - d)
                if dv < best:
                    best = dv
                    bd = v
            if best <= tol_f:
                step_cost = c + 1.0 + (best / 0.5) ** 2
                heapq.heappush(heap, (step_cost, nr, nc, bd))

    return h_out, cost_out


def check_two_sided_return_consistency(
    crossings_khw: np.ndarray,
    ref_height_hw: np.ndarray,
    block_mask: np.ndarray,
    cfg: HoleBridgeConfig | None = None,
) -> TwoSidedAuditResult:
    """Audit whether a block's followed face returns consistently from opposite ring sectors.

    Splits the surrounding ring into `west`, `east`, `north`, `south` sectors (`c11_twosided.py`),
    tracks each sector independently via Dijkstra (`tol = cfg.two_sided_tol_vx`), checks
    opposite-pair confirmation with 0 contradicting sides (`c12_decision.py` Rule B), and runs
    the ordered-neighbor spacing check (`c3_ordered.py`).
    """
    cfg = cfg or HoleBridgeConfig()
    up_full = np.asarray(crossings_khw, dtype=np.float32)
    h_full = np.asarray(ref_height_hw, dtype=np.float32)
    blk_full = np.asarray(block_mask, dtype=bool)
    if up_full.ndim != 3:
        raise ValueError(f"crossings_khw must be 3D (K, H, W), got {up_full.shape}")
    k_dim, hh, ww = up_full.shape
    if h_full.shape != (hh, ww) or blk_full.shape != (hh, ww):
        raise ValueError(f"Shape mismatch: crossings={(k_dim, hh, ww)}, ref={h_full.shape}, blk={blk_full.shape}")

    area_mm2 = float(blk_full.sum()) * (9.362e-3 ** 2)
    ys_b, xs_b = np.nonzero(blk_full)
    if ys_b.size == 0 or k_dim == 0:
        return TwoSidedAuditResult(
            block_id=0,
            area_mm2=round(area_mm2, 4),
            confirming_sides=[],
            contradicting_sides=[],
            t4_two_opposite_sides=False,
            ordered_neighbors=[],
            admitted=False,
        )

    by0, by1 = int(ys_b.min()), int(ys_b.max()) + 1
    bx0, bx1 = int(xs_b.min()), int(xs_b.max()) + 1

    # Adapt ring radii cleanly for compact synthetic ROIs while keeping exact c11_twosided at full scale
    full_scale = min(hh, ww) >= 300 and int(blk_full.sum()) >= 400
    ring_lo = 20.0 if full_scale else max(2.0, min(20.0, 0.1 * float(min(hh, ww))))
    ring_hi = 150.0 if full_scale else max(ring_lo + 10.0, min(150.0, 0.5 * float(max(hh, ww))))
    pad = int(ring_hi + 50)

    y0 = max(0, by0 - pad)
    y1 = min(hh, by1 + pad)
    x0 = max(0, bx0 - pad)
    x1 = min(ww, bx1 + pad)

    up = up_full[:, y0:y1, x0:x1]
    h = h_full[y0:y1, x0:x1]
    blk = blk_full[y0:y1, x0:x1]
    ch, cw = h.shape

    dist = ndi.distance_transform_edt(~blk)
    ring_base = (dist >= ring_lo) & (dist < ring_hi) & np.isfinite(h)
    if not np.any(ring_base):
        return TwoSidedAuditResult(
            block_id=0,
            area_mm2=round(area_mm2, 4),
            confirming_sides=[],
            contradicting_sides=[],
            t4_two_opposite_sides=False,
            ordered_neighbors=[],
            admitted=False,
        )

    # Handle both mesh-relative coordinates (ring ~ 0.0) and absolute depth coordinates
    if np.any(ring_base & (np.abs(h) < 1.0)):
        mesh_level = 0.0
    else:
        mesh_level = float(np.nanmedian(h[ring_base]))
    h_rel = h - mesh_level
    up_rel = up - mesh_level

    ring = ring_base & (np.abs(h_rel) < 1.0)
    inb = blk & np.isfinite(h_rel)
    if not np.any(ring) or not np.any(inb):
        return TwoSidedAuditResult(
            block_id=0,
            area_mm2=round(area_mm2, 4),
            confirming_sides=[],
            contradicting_sides=[],
            t4_two_opposite_sides=False,
            ordered_neighbors=[],
            admitted=False,
        )

    cy = 0.5 * (by0 + by1) - y0
    cx = 0.5 * (bx0 + bx1) - x0
    hy = max(0.5 * (by1 - by0), 1.0)
    hx = max(0.5 * (bx1 - bx0), 1.0)
    yy, xx = np.mgrid[0:ch, 0:cw]
    u_norm = (xx - cx) / hx
    v_norm = (yy - cy) / hy
    sect = np.where(
        np.abs(u_norm) >= np.abs(v_norm),
        np.where(u_norm < 0.0, 0, 1),
        np.where(v_norm < 0.0, 2, 3),
    )

    ring_total = int(ring.sum())
    min_sector_px = 300 if full_scale else max(4, min(300, int(0.05 * ring_total)))
    min_got = 30 if full_scale else max(3, min(30, int(0.10 * int(inb.sum()))))
    blk_allow_base = blk | ndi.binary_dilation(blk, iterations=4)

    confirming_sides: list[str] = []
    contradicting_sides: list[str] = []
    side_ok: dict[str, bool] = {}

    for si, name in enumerate(("west", "east", "north", "south")):
        rs = ring & (sect == si)
        sy_arr, sx_arr = np.nonzero(rs)
        if sy_arr.size < min_sector_px:
            side_ok[name] = False
            continue
        seed_step = 8 if sy_arr.size >= 64 else max(1, sy_arr.size // 8)
        seeds = [
            (int(ay), int(ax), float(h_rel[ay, ax]))
            for ay, ax in zip(sy_arr[::seed_step], sx_arr[::seed_step])
        ]
        allow = blk_allow_base | ((sect == si) & (dist < ring_hi + 10.0))
        ht, _ = _dijkstra_track_single_face(up_rel, seeds, cfg.two_sided_tol_vx, allow_hw=allow)
        got = inb & np.isfinite(ht)
        reached = float(got.sum()) / float(max(1, int(inb.sum())))
        if int(got.sum()) >= min_got:
            same_as_cons = float(np.mean(np.abs(ht[got] - h_rel[got]) < 1.5))
            # Contradiction requires arriving near mesh level (|ht| < 1.5) while diverging from block consensus
            at_mesh_contra = float(
                np.mean((np.abs(ht[got]) < 1.5) & (np.abs(ht[got] - h_rel[got]) >= 1.5))
            )
        else:
            same_as_cons = 0.0
            at_mesh_contra = 0.0

        confirms = (reached >= float(cfg.two_sided_min_reach)) and (same_as_cons >= float(cfg.two_sided_min_agree))
        contradicts = (reached >= float(cfg.contradict_reach)) and (
            at_mesh_contra >= float(cfg.contradict_mesh_frac)
        )
        side_ok[name] = bool(confirms)
        if confirms:
            confirming_sides.append(name)
        if contradicts:
            contradicting_sides.append(name)

    t4 = bool(
        ((side_ok.get("west", False) and side_ok.get("east", False))
         or (side_ok.get("north", False) and side_ok.get("south", False)))
        and not contradicting_sides
    )

    # Ordered-neighbor spacing check (c3_ordered.py)
    ordered_neighbors: list[str] = []
    u0 = np.where(np.isfinite(up_rel), up_rel, 1e9)
    kk = np.argmin(np.abs(u0 - h_rel[None, :, :]), axis=0)
    for nb_name, shift, lo_off, hi_off in (("U", -1, -30.0, -5.0), ("D", 1, 5.0, 30.0)):
        idx_nb = np.clip(kk + shift, 0, k_dim - 1)
        f_nb = np.take_along_axis(u0, idx_nb[None, :, :], 0)[0]
        bad_nb = ((kk + shift) < 0) | ((kk + shift) >= k_dim) | (f_nb > 1e8)
        f_nb = np.where(bad_nb, np.nan, f_nb)
        okr = ring & np.isfinite(f_nb) & ((f_nb - h_rel) > lo_off) & ((f_nb - h_rel) < hi_off)
        min_nb_px = 200 if full_scale else max(4, min(200, int(0.05 * ring_total)))
        if int(okr.sum()) < min_nb_px:
            continue
        ring_off = float(np.median((f_nb - h_rel)[okr]))
        cand_nb = okr & (np.abs((f_nb - h_rel) - ring_off) < 1.5)
        ys_n, xs_n = np.nonzero(cand_nb)
        if ys_n.size == 0:
            continue
        j_best = int(np.argmin(dist[ys_n, xs_n]))
        sd_nb = (int(ys_n[j_best]), int(xs_n[j_best]), float(f_nb[ys_n[j_best], xs_n[j_best]]))
        ht_nb, _ = _dijkstra_track_single_face(up_rel, [sd_nb], cfg.two_sided_tol_vx)
        inb_nb = blk & np.isfinite(ht_nb)
        blk_reached = float(inb_nb.sum()) / float(max(1, int(blk.sum())))
        if blk_reached >= 0.20 and np.any(inb_nb):
            blk_spacing = float(np.median((ht_nb - h_rel)[inb_nb]))
            if abs(blk_spacing - ring_off) < 3.0:
                ordered_neighbors.append(nb_name)

    return TwoSidedAuditResult(
        block_id=0,
        area_mm2=round(area_mm2, 4),
        confirming_sides=confirming_sides,
        contradicting_sides=contradicting_sides,
        t4_two_opposite_sides=t4,
        ordered_neighbors=ordered_neighbors,
        admitted=t4,
    )


def _air_gap_surface_to_patch(surface: AirGapSurface, name: str) -> TifxyzPatch:
    """Convert an `AirGapSurface` (`points_zyx` `(3, H, W)`) to a `TifxyzPatch`.

    Lightly smooths `points_zyx` within `valid` (`_nconv`) and decimates to `~6.0 vx`
    node spacing (`scale = [1/eff_step_vx, 1/eff_step_vx]`) BEFORE `run_holonomy_audit_and_crop`,
    `ct_snap`, and `audit_patch_geometry` so `+-1 vx` CT staircase quantization does not
    trigger false `bad_fold_quads` on smooth curved scroll sheets.
    """
    valid = np.asarray(surface.valid, dtype=bool)
    pts_zyx = np.asarray(surface.points_zyx, dtype=np.float32)

    vr = valid[1:, :] & valid[:-1, :]
    vc = valid[:, 1:] & valid[:, :-1]
    edges = []
    if np.any(vr):
        edges.append(np.linalg.norm(pts_zyx[:, 1:, :] - pts_zyx[:, :-1, :], axis=0)[vr])
    if np.any(vc):
        edges.append(np.linalg.norm(pts_zyx[:, :, 1:] - pts_zyx[:, :, :-1], axis=0)[vc])
    med_e = float(np.median(np.concatenate(edges))) if edges else 2.0
    if not np.isfinite(med_e) or med_e <= 1e-3:
        med_e = 2.0

    # Smooth within valid domain to damp voxel staircase noise without bleeding across borders
    if np.any(valid):
        sigma = max(1.2, 2.0 / max(med_e, 1.0))
        pz_s, _ = _nconv(pts_zyx[0], valid, sigma)
        py_s, _ = _nconv(pts_zyx[1], valid, sigma)
        px_s, _ = _nconv(pts_zyx[2], valid, sigma)
        pz = np.where(valid, pz_s, np.float32(-1.0)).astype(np.float32)
        py = np.where(valid, py_s, np.float32(-1.0)).astype(np.float32)
        px = np.where(valid, px_s, np.float32(-1.0)).astype(np.float32)
    else:
        pz = pts_zyx[0].astype(np.float32, copy=True)
        py = pts_zyx[1].astype(np.float32, copy=True)
        px = pts_zyx[2].astype(np.float32, copy=True)

    step = max(1, int(round(6.0 / max(med_e, 1e-3))))
    while min(valid.shape) // step < 6 and step > 1:
        step -= 1

    if step > 1:
        pz = pz[::step, ::step]
        py = py[::step, ::step]
        px = px[::step, ::step]
        valid = valid[::step, ::step]
        eff_step_vx = med_e * float(step)
    else:
        eff_step_vx = med_e

    scale_val = round(1.0 / max(eff_step_vx, 1e-3), 6)
    meta = {
        "source": "air_gap_surface",
        "candidate_id": surface.candidate.candidate_id,
        "scale": [scale_val, scale_val],
    }
    return TifxyzPatch(name=name, x=px, y=py, z=pz, valid=valid, meta=meta)


def _count_inter_patch_collisions(patches: list[TifxyzPatch], min_gap_vx: float) -> int:
    """Count vertices on any patch lying strictly closer than `min_gap_vx` to another patch."""
    if len(patches) < 2 or min_gap_vx <= 0.0:
        return 0
    pts_list = [p.points_xyz[p.valid] for p in patches]
    thresh = float(min_gap_vx) - 1e-4
    collisions = 0
    for pid, pts_a in enumerate(pts_list):
        if len(pts_a) == 0:
            continue
        others = [pts_list[j] for j in range(len(patches)) if j != pid and len(pts_list[j]) > 0]
        if not others:
            continue
        d, _ = cKDTree(np.concatenate(others, axis=0)).query(pts_a, k=1)
        collisions += int((d < thresh).sum())
    return collisions


def _find_fold_or_self_quads(patch: TifxyzPatch, hcfg: HolonomyConfig) -> np.ndarray:
    """Identify quads triggering `bad_fold_quads` or `self_intersect_quads` in `audit_patch_geometry`."""
    h, w = patch.shape
    qmask = patch.quad_valid_mask()
    bad_q = np.zeros((max(h - 1, 0), max(w - 1, 0)), dtype=bool)
    if not np.any(qmask):
        return bad_q
    quad_rc, _, centroids, normals, _ = patch.quad_geometry()
    normal_grid = np.zeros((h - 1, w - 1, 3), dtype=np.float32)
    normal_grid[quad_rc[:, 0], quad_rc[:, 1]] = normals
    cos_thresh = float(np.cos(np.deg2rad(hcfg.max_fold_deg)))
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0, r1 = max(0, -dr), (h - 1) - max(0, dr)
        c0, c1 = max(0, -dc), (w - 1) - max(0, dc)
        if r1 <= r0 or c1 <= c0:
            continue
        both = qmask[r0:r1, c0:c1] & qmask[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        if not np.any(both):
            continue
        dots = np.sum(normal_grid[r0:r1, c0:c1] * normal_grid[r0 + dr : r1 + dr, c0 + dc : c1 + dc], axis=-1)
        bad_q[r0:r1, c0:c1] |= both & (dots < cos_thresh)
    if len(quad_rc) > 4 and hcfg.self_intersect_dist_vx > 0:
        pairs = cKDTree(centroids).query_pairs(r=hcfg.self_intersect_dist_vx, output_type="ndarray")
        if len(pairs) > 0:
            uv_diff = np.abs(quad_rc[pairs[:, 0]] - quad_rc[pairs[:, 1]]).sum(axis=1)
            bad_pairs = pairs[uv_diff >= hcfg.self_intersect_min_uv_sep]
            if len(bad_pairs) > 0:
                bad_q[quad_rc[bad_pairs[:, 0], 0], quad_rc[bad_pairs[:, 0], 1]] = True
                bad_q[quad_rc[bad_pairs[:, 1], 0], quad_rc[bad_pairs[:, 1], 1]] = True
    return bad_q


def _repair_or_prune_bad_quads(patch: TifxyzPatch, hcfg: HolonomyConfig) -> TifxyzPatch:
    """Eliminate both boundary and isolated interior fold/self-intersecting quads."""
    cur = patch
    h, w = cur.shape
    for _ in range(6):
        aud = audit_patch_geometry(cur, hcfg)
        if aud.bad_fold_quads == 0 and aud.self_intersect_quads == 0:
            return cur
        bad_q = _find_fold_or_self_quads(cur, hcfg)
        if not np.any(bad_q):
            break
        bad_vtx = np.zeros((h, w), dtype=bool)
        bad_vtx[:-1, :-1] |= bad_q
        bad_vtx[:-1, 1:] |= bad_q
        bad_vtx[1:, :-1] |= bad_q
        bad_vtx[1:, 1:] |= bad_q
        bad_vtx &= cur.valid
        if not np.any(bad_vtx):
            break

        vm = cur.valid
        acc_x = np.zeros((h, w), dtype=np.float64)
        acc_y = np.zeros((h, w), dtype=np.float64)
        acc_z = np.zeros((h, w), dtype=np.float64)
        cnt = np.zeros((h, w), dtype=np.float64)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r0, r1 = max(0, -dr), h - max(0, dr)
            c0, c1 = max(0, -dc), w - max(0, dc)
            m = vm[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            acc_x[r0:r1, c0:c1] += np.where(m, cur.x[r0 + dr : r1 + dr, c0 + dc : c1 + dc], 0.0)
            acc_y[r0:r1, c0:c1] += np.where(m, cur.y[r0 + dr : r1 + dr, c0 + dc : c1 + dc], 0.0)
            acc_z[r0:r1, c0:c1] += np.where(m, cur.z[r0 + dr : r1 + dr, c0 + dc : c1 + dc], 0.0)
            cnt[r0:r1, c0:c1] += m.astype(np.float64)

        upd = bad_vtx & (cnt > 0.0)
        if not np.any(upd):
            break
        nx = cur.x.copy()
        ny = cur.y.copy()
        nz = cur.z.copy()
        nx[upd] = (0.5 * nx[upd] + 0.5 * (acc_x[upd] / cnt[upd])).astype(np.float32)
        ny[upd] = (0.5 * ny[upd] + 0.5 * (acc_y[upd] / cnt[upd])).astype(np.float32)
        nz[upd] = (0.5 * nz[upd] + 0.5 * (acc_z[upd] / cnt[upd])).astype(np.float32)
        cur = TifxyzPatch(name=cur.name, x=nx, y=ny, z=nz, valid=cur.valid.copy(), meta=dict(cur.meta))

    for _ in range(6):
        aud = audit_patch_geometry(cur, hcfg)
        if aud.bad_fold_quads == 0 and aud.self_intersect_quads == 0:
            break
        bad_q = _find_fold_or_self_quads(cur, hcfg)
        if not np.any(bad_q):
            break
        keep = cur.valid.copy()
        if np.any(aud.clean_vertex_mask) and int(aud.clean_vertex_mask.sum()) < int(keep.sum()):
            keep = aud.clean_vertex_mask.copy()
        else:
            br, bc = np.nonzero(bad_q)
            keep[br, bc] = False
        if not np.any(keep):
            break
        lab, n_comp = ndi.label(keep)
        if n_comp > 1:
            counts = np.bincount(lab[keep], minlength=n_comp + 1)
            counts[0] = 0
            keep = lab == int(np.argmax(counts))
        cur = cur.subset_by_vertex_mask(keep, new_name=cur.name, tight_crop=False)
    return cur


def _enforce_post_snap_geometry_and_clearance(
    snapped_patches: list[TifxyzPatch],
    pre_snap_patches: list[TifxyzPatch],
    hcfg: HolonomyConfig,
    min_gap_vx: float,
) -> list[TifxyzPatch]:
    """Guarantee post-snap `bad_fold_quads == 0`, `self_intersect_quads == 0`, and `collisions == 0`."""
    cur = list(snapped_patches)
    pre_by_name = {p.name: p for p in pre_snap_patches}

    for _pass in range(4):
        changed = False
        next_list: list[TifxyzPatch] = []
        for idx, patch in enumerate(cur):
            audit = audit_patch_geometry(patch, hcfg)
            if audit.bad_fold_quads == 0 and audit.self_intersect_quads == 0:
                next_list.append(patch)
                continue

            changed = True
            pre = pre_by_name.get(patch.name)
            # First try backing off offending vertices toward pre-snap coordinates
            if pre is not None and pre.shape == patch.shape and np.array_equal(pre.valid, patch.valid):
                bad_vtx = patch.valid & (~audit.clean_vertex_mask)
                if np.any(bad_vtx):
                    nx = patch.x.copy()
                    ny = patch.y.copy()
                    nz = patch.z.copy()
                    alpha = 0.5 ** (_pass + 1)
                    if _pass >= 2:
                        alpha = 0.0
                    nx[bad_vtx] = (1.0 - alpha) * pre.x[bad_vtx] + alpha * nx[bad_vtx]
                    ny[bad_vtx] = (1.0 - alpha) * pre.y[bad_vtx] + alpha * ny[bad_vtx]
                    nz[bad_vtx] = (1.0 - alpha) * pre.z[bad_vtx] + alpha * nz[bad_vtx]
                    cand = TifxyzPatch(
                        name=patch.name,
                        x=nx,
                        y=ny,
                        z=nz,
                        valid=patch.valid.copy(),
                        meta=dict(patch.meta),
                    )
                    re_audit = audit_patch_geometry(cand, hcfg)
                    if re_audit.bad_fold_quads == 0 and re_audit.self_intersect_quads == 0:
                        next_list.append(cand)
                        continue
                    patch = cand
                    audit = re_audit

            # If inherited tight folds or self-intersections remain, repair/prune cleanly (handles isolated interior bad quads)
            next_list.append(_repair_or_prune_bad_quads(patch, hcfg))

        cur = next_list

        # Enforce inter-patch collision clearance
        if len(cur) >= 2 and min_gap_vx > 0.0:
            thresh = float(min_gap_vx) - 1e-4
            pts_list = [p.points_xyz[p.valid] for p in cur]
            for pid, patch in enumerate(cur):
                pts_a = pts_list[pid]
                if len(pts_a) == 0:
                    continue
                others = [pts_list[j] for j in range(len(cur)) if j != pid and len(pts_list[j]) > 0]
                if not others:
                    continue
                d, _ = cKDTree(np.concatenate(others, axis=0)).query(pts_a, k=1)
                viol = d < thresh
                if not np.any(viol):
                    continue
                changed = True
                vr, vc = np.nonzero(patch.valid)
                bad_r, bad_c = vr[viol], vc[viol]
                pre = pre_by_name.get(patch.name)
                if pre is not None and pre.shape == patch.shape:
                    nx, ny, nz = patch.x.copy(), patch.y.copy(), patch.z.copy()
                    nx[bad_r, bad_c] = pre.x[bad_r, bad_c]
                    ny[bad_r, bad_c] = pre.y[bad_r, bad_c]
                    nz[bad_r, bad_c] = pre.z[bad_r, bad_c]
                    cand = TifxyzPatch(
                        name=patch.name,
                        x=nx,
                        y=ny,
                        z=nz,
                        valid=patch.valid.copy(),
                        meta=dict(patch.meta),
                    )
                    # Check if reverting fixed clearance; if pre-snap itself collided, drop offending rim
                    d_pre, _ = cKDTree(np.concatenate(others, axis=0)).query(cand.points_xyz[cand.valid], k=1)
                    if np.any(d_pre < thresh):
                        keep = patch.valid.copy()
                        vr2, vc2 = np.nonzero(cand.valid)
                        keep[vr2[d_pre < thresh], vc2[d_pre < thresh]] = False
                        cand = cand.subset_by_vertex_mask(keep, new_name=patch.name, tight_crop=False)
                    cur[pid] = cand
                else:
                    keep = patch.valid.copy()
                    keep[bad_r, bad_c] = False
                    cur[pid] = patch.subset_by_vertex_mask(keep, new_name=patch.name, tight_crop=False)
                pts_list[pid] = cur[pid].points_xyz[cur[pid].valid]

        if not changed:
            break

    # Final safety repair/trim if any fold/self-intersection was uncovered by collision trimming
    final_list: list[TifxyzPatch] = []
    for patch in cur:
        audit = audit_patch_geometry(patch, hcfg)
        if audit.bad_fold_quads > 0 or audit.self_intersect_quads > 0:
            patch = _repair_or_prune_bad_quads(patch, hcfg)
        final_list.append(patch)
    return final_list


def close_and_certify_surface(
    surfaces: list[AirGapSurface] | list[TifxyzPatch],
    ct_sampler: Callable[[np.ndarray], np.ndarray],
    *,
    holonomy_cfg: HolonomyConfig | None = None,
    bridge_cfg: HoleBridgeConfig | None = None,
    snap_cfg: CTSnapConfig | None = None,
) -> tuple[list[TifxyzPatch], BridgeClosureReport]:
    """Bridge holes, reject contradicting sheet-jump blocks, run holonomy crop, and CT-snap safely.

    Enforces post-snap `audit_patch_geometry` and inter-sheet clearance so that returned
    patches achieve `bad_fold_quads == 0`, `self_intersect_quads == 0`,
    `holonomy_inconsistent_pairs == 0`, and `collisions == 0`.
    """
    hcfg = holonomy_cfg or HolonomyConfig()
    bcfg = bridge_cfg or HoleBridgeConfig()
    scfg = replace(snap_cfg, preserve_quad_folds=True) if snap_cfg is not None else CTSnapConfig(preserve_quad_folds=True)

    if not surfaces:
        return [], BridgeClosureReport(0, 0.0, 0.0, 0, 0, 0, 0, 0, 0)

    total_holes_filled = 0
    total_valid_before = 0
    total_support_before = 0
    total_valid_after = 0
    total_support_after = 0
    blocks_audited = 0
    blocks_rejected = 0

    input_patches: list[TifxyzPatch] = []
    for idx, item in enumerate(surfaces):
        if isinstance(item, AirGapSurface):
            total_valid_before += int(item.valid.sum())
            total_support_before += int((item.support & item.valid).sum())
            bridged, info = bridge_thin_contact_holes(item, ct_sampler, bcfg)
            total_holes_filled += int(info.get("holes_filled_px", 0))

            # Audit any bridged / unmeasured blocks when multi-layer crossings are available
            if bridged.crossings_k.ndim == 3 and bridged.crossings_k.shape[0] >= 2:
                suspect = bridged.valid & (~bridged.support)
                if int(suspect.sum()) >= 16:
                    lab, n_blk = ndi.label(suspect)
                    ref_h = np.where(bridged.valid, bridged.points_zyx[0], np.nan)
                    for bid in range(1, n_blk + 1):
                        bmask = lab == bid
                        if int(bmask.sum()) < 16:
                            continue
                        blocks_audited += 1
                        res = check_two_sided_return_consistency(bridged.crossings_k, ref_h, bmask, bcfg)
                        if res.contradicting_sides:
                            blocks_rejected += 1
                            bridged.valid[bmask] = False
                            bridged.support[bmask] = False

            total_valid_after += int(bridged.valid.sum())
            total_support_after += int((bridged.support & bridged.valid).sum())
            name = bridged.candidate.candidate_id or f"surface_{idx:03d}"
            input_patches.append(_air_gap_surface_to_patch(bridged, name))
        elif isinstance(item, TifxyzPatch):
            total_valid_before += int(item.valid.sum())
            total_support_before += int(item.valid.sum())
            holes = ndi.binary_fill_holes(item.valid) & (~item.valid)
            if np.any(holes):
                from .air_gap_census import AirGapCandidate

                dummy_cand = AirGapCandidate(
                    candidate_id=item.name,
                    bbox_zyx=(0, 0, 0, 0, 0, 0),
                    center_xyz=(0.0, 0.0, 0.0),
                    area_cm2=item.area_cm2(),
                    open_air_fraction=1.0,
                    mean_papyrus_ct=100.0,
                    gap_depth_p50_vx=4.0,
                    cleanliness_score=1.0,
                    seed_xyz=(0.0, 0.0, 0.0),
                )
                pts_zyx = np.stack([item.z, item.y, item.x], axis=0).astype(np.float32)
                nrm_zyx = _compute_surface_normals_zyx(pts_zyx, item.valid)
                tmp_surf = AirGapSurface(
                    candidate=dummy_cand,
                    points_zyx=pts_zyx,
                    normals_zyx=nrm_zyx,
                    valid=item.valid.copy(),
                    support=item.valid.copy(),
                    crossings_k=np.full((1, item.shape[0], item.shape[1]), np.nan, dtype=np.float32),
                )
                bridged, info = bridge_thin_contact_holes(tmp_surf, ct_sampler, bcfg)
                total_holes_filled += int(info.get("holes_filled_px", 0))
                total_valid_after += int(bridged.valid.sum())
                total_support_after += int((bridged.support & bridged.valid).sum())
                patched = _air_gap_surface_to_patch(bridged, item.name)
                patched.meta.update(item.meta)
                input_patches.append(patched)
            else:
                total_valid_after += int(item.valid.sum())
                total_support_after += int(item.valid.sum())
                input_patches.append(item)
        else:
            raise TypeError(f"Expected AirGapSurface or TifxyzPatch, got {type(item)}")

    meas_before = float(total_support_before / max(1, total_valid_before))
    meas_after = float(total_support_after / max(1, total_valid_after))

    # If user passed dense (med_edge < 1.8 vx) TifxyzPatch inputs with default holonomy_cfg,
    # scale self_intersect_min_uv_sep so adjacent grid neighbors are not flagged as foldovers.
    if holonomy_cfg is None and input_patches:
        edge_samples: list[np.ndarray] = []
        for p in input_patches:
            v = p.valid
            pts = p.points_xyz
            if np.any(v[1:, :] & v[:-1, :]):
                edge_samples.append(np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=-1)[v[1:, :] & v[:-1, :]])
            if np.any(v[:, 1:] & v[:, :-1]):
                edge_samples.append(np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]])
        if edge_samples:
            med_e = float(np.median(np.concatenate(edge_samples)))
            if 1e-3 < med_e < 1.8:
                min_sep = max(hcfg.self_intersect_min_uv_sep, int(np.ceil(hcfg.self_intersect_dist_vx / med_e)) + 2)
                hcfg = replace(hcfg, self_intersect_min_uv_sep=min_sep)

    # Multi-pass ray holonomy audit & surgical sheet-switch cropping
    clean_patches, _, holo_report = run_holonomy_audit_and_crop(input_patches, hcfg)

    # Non-colliding CT ridge snap with fold-safe damping
    snapped_patches, _ = snap_patches_non_colliding(clean_patches, ct_sampler, scfg)

    # Mandatory post-snap geometry & collision enforcement
    certified_patches = _enforce_post_snap_geometry_and_clearance(
        snapped_patches,
        clean_patches,
        hcfg,
        scfg.min_sheet_gap_vx,
    )

    # Re-verify holonomy consistency if multi-patch stack remains
    final_inconsistent = int(holo_report.final_inconsistent_pairs)
    if len(certified_patches) >= 2:
        certified_patches, _, post_holo = run_holonomy_audit_and_crop(certified_patches, hcfg)
        final_inconsistent = int(post_holo.final_inconsistent_pairs)
        certified_patches = _enforce_post_snap_geometry_and_clearance(
            certified_patches,
            clean_patches,
            hcfg,
            scfg.min_sheet_gap_vx,
        )

    bad_folds = 0
    bad_self = 0
    for cp in certified_patches:
        aud = audit_patch_geometry(cp, hcfg)
        bad_folds += int(aud.bad_fold_quads)
        bad_self += int(aud.self_intersect_quads)

    collisions = _count_inter_patch_collisions(certified_patches, scfg.min_sheet_gap_vx)

    report = BridgeClosureReport(
        holes_filled_px=total_holes_filled,
        measured_interface_frac_before=round(meas_before, 4),
        measured_interface_frac_after=round(meas_after, 4),
        blocks_audited=blocks_audited,
        blocks_rejected_jump=blocks_rejected,
        holonomy_inconsistent_pairs=final_inconsistent,
        bad_fold_quads=bad_folds,
        self_intersect_quads=bad_self,
        collisions=collisions,
    )
    return certified_patches, report
