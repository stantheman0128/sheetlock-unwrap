"""Step 3: Fiber-Conditioned ARAP / SLIM Flattening & 1:1 `tifxyz` Export (`fiber_arap.py`).

Adapts `f1b_fibproj.py`, `f2_fibflat.py` / `f2x_fibflat.py`, `f3_rechart.py`, and
`x_export_mesh.py` (`fibres_X3/`, `final_X5/`, MIT) in pure Python + NumPy + SciPy +
`tifffile` (no `cv2`, no external `flatboi`/`vc_render_tifxyz` binaries), enforcing
strict `PR #2686` / `PR #2940` odd+even `scale` 1:1 compliance and zero quad folds.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi, sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

from .ray_holonomy import HolonomyConfig, audit_patch_geometry
from .tifxyz_io import TifxyzPatch, write_tifxyz


@dataclass
class FiberFieldConfig:
    """Configuration for projection-based local papyrus fiber angle estimation."""

    block_px: int = 320
    step_px: int = 80
    angles_deg: tuple[float, float, float] = (-25.0, 25.0, 0.5)
    ink_exclude_thresh: float = 0.42
    ink_dilate_px: int = 6
    outlier_deg: float = 6.0
    smooth_sigma_blocks: float = 2.0
    min_block_weight: float = 0.15


@dataclass
class FiberArapConfig:
    """Configuration for fiber-conditioned ARAP/SLIM flattening and compliant export."""

    grid_step_px: int = 8
    lam_fiber: float = 30.0
    iters: int = 120
    wmin: float = 0.05
    export_step: int = 4
    voxel_size_um: float = 9.362
    despike_thresh_vx: float = 12.0
    scale_tol_vx: float = 1.5


@dataclass
class ScaleAuditResult:
    """Audit of `tifxyz` `meta['scale']` 1:1 odd+even grid spacing and quad geometry."""

    passed: bool
    scale: list[float]
    expected_step_vx: float
    du_even: float
    du_odd: float
    dv_even: float
    dv_odd: float
    max_step_err_vx: float
    bad_fold_quads: int
    self_intersect_quads: int
    frac_stretch_gt_10pct: float
    frac_stretch_gt_20pct: float


def _bandpass_valid(img: np.ndarray, valid: np.ndarray, lo: float = 1.5, hi: float = 10.0) -> np.ndarray:
    """Normalized difference-of-Gaussians bandpass filter restricted to `valid`."""
    v = valid.astype(np.float32)
    a = np.where(valid, img, 0.0).astype(np.float32)
    lo_num = ndi.gaussian_filter(a, lo)
    lo_den = np.maximum(ndi.gaussian_filter(v, lo), 1e-3)
    hi_num = ndi.gaussian_filter(a, hi)
    hi_den = np.maximum(ndi.gaussian_filter(v, hi), 1e-3)
    return np.where(valid, lo_num / lo_den - hi_num / hi_den, 0.0).astype(np.float32)


def _block_angle_projection(
    hs: list[np.ndarray],
    mask_bb: np.ndarray,
    block_px: int,
    angles_deg: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
) -> tuple[float, float]:
    """Compute isotropic Gaussian-windowed transverse projection variance peak for one block."""
    yy, xx = np.mgrid[0:block_px, 0:block_px].astype(np.float32)
    half = 0.5 * (block_px - 1)
    yy -= half
    xx -= half
    g_win = np.exp(-(yy * yy + xx * xx) / (2.0 * (block_px / 4.0) ** 2))
    w = g_win * mask_bb
    cov = float(w.sum() / np.maximum(g_win.sum(), 1e-9))
    if cov < 0.25:
        return np.nan, 0.0

    sel = w > 1e-3
    if int(sel.sum()) < 16:
        return np.nan, 0.0
    ys = yy[sel]
    xs = xx[sel]
    ws = w[sel]
    nb = int(math.ceil(block_px * 1.5)) + 2
    scores = np.zeros(len(angles_deg), dtype=np.float64)

    for h_img in hs:
        hv = h_img[sel] * ws
        for i in range(len(angles_deg)):
            k = np.clip(np.round(ys * cos_t[i] - xs * sin_t[i] + 0.5 * nb).astype(np.int64), 0, nb - 1)
            sw = np.bincount(k, weights=ws, minlength=nb)
            sh = np.bincount(k, weights=hv, minlength=nb)
            sw_max = float(sw.max())
            if sw_max <= 0.0:
                continue
            ok = sw > 0.02 * sw_max
            if not np.any(ok):
                continue
            prof = sh[ok] / sw[ok]
            scores[i] += float((sw[ok] * (prof * prof)).sum() / np.maximum(sw[ok].sum(), 1e-9))

    i_best = int(np.argmax(scores))
    base = float(np.median(scores))
    spread = float(np.median(np.abs(scores - base))) + 1e-9
    step_deg = float(angles_deg[1] - angles_deg[0]) if len(angles_deg) > 1 else 0.5

    if i_best == 0 or i_best == len(angles_deg) - 1:
        peak_ang = float(angles_deg[i_best])
        wt = float(min((scores[i_best] - base) / (8.0 * spread), 1.0) * cov) if scores[i_best] > base else 0.0
        return peak_ang, max(0.0, wt)

    denom = scores[i_best - 1] - 2.0 * scores[i_best] + scores[i_best + 1]
    if abs(denom) > 1e-12:
        delta = 0.5 * (scores[i_best - 1] - scores[i_best + 1]) / denom
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    peak_ang = float(angles_deg[i_best] + step_deg * delta)
    wt = float(min((scores[i_best] - base) / (8.0 * spread), 1.0) * cov)
    return peak_ang, max(0.0, wt)


def estimate_fiber_field_projection(
    stack_dhw: np.ndarray,
    valid_mask: np.ndarray,
    *,
    ink_map: np.ndarray | None = None,
    exclusion_mask: np.ndarray | None = None,
    cfg: FiberFieldConfig | None = None,
) -> dict[str, np.ndarray]:
    """Estimate smooth local papyrus fiber orientation field via transverse variance projection.

    Uses subsurface layers 1-4 voxels below the surface (`D // 2 + 1 .. D // 2 + 4`),
    bandpass-filtered and masked away from borders and ink (`ink_map > ink_exclude_thresh`
    dilated by `ink_dilate_px`), followed by `5x5` median outlier rejection and `2*theta`
    vector-field smoothing. Returns `{"angle", "weight", "ys", "xs"}`.
    """
    cfg = cfg or FiberFieldConfig()
    st = np.asarray(stack_dhw, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if st.ndim != 3:
        raise ValueError(f"stack_dhw must be 3D (D, H, W), got {st.shape}")
    d, h, w = st.shape
    if valid.shape != (h, w):
        raise ValueError(f"valid_mask shape {valid.shape} != {(h, w)}")

    # Build exclusion mask (border erosion + dilated ink + explicit exclusions)
    erode_n = 6 if min(h, w) > 24 else max(1, min(h, w) // 10)
    m_trust = ndi.binary_erosion(valid, iterations=erode_n)
    if not np.any(m_trust):
        m_trust = valid.copy()

    if ink_map is not None:
        ink = np.nan_to_num(np.asarray(ink_map, dtype=np.float32))[:h, :w]
        ink_bin = ink > float(cfg.ink_exclude_thresh)
        if np.any(ink_bin):
            dil = max(0, int(cfg.ink_dilate_px))
            if dil > 0:
                ink_bin = ndi.binary_dilation(ink_bin, iterations=dil)
            m_trust &= ~ink_bin

    if exclusion_mask is not None:
        excl = np.asarray(exclusion_mask, dtype=bool)[:h, :w]
        if np.any(excl):
            m_trust &= ~ndi.binary_dilation(excl, iterations=8)

    mid = d // 2
    p1_lo = min(d - 1, mid + 1)
    p1_hi = min(d, mid + 3)
    p2_lo = min(d - 1, mid + 3)
    p2_hi = min(d, mid + 5)
    if p1_hi <= p1_lo:
        p1_lo, p1_hi = max(0, d - 1), d
    if p2_hi <= p2_lo:
        p2_lo, p2_hi = p1_lo, p1_hi

    img1 = np.mean(st[p1_lo:p1_hi], axis=0)
    img2 = np.mean(st[p2_lo:p2_hi], axis=0)
    hs = [_bandpass_valid(img1, valid), _bandpass_valid(img2, valid)]

    a0, a1, da = cfg.angles_deg
    angles = np.arange(float(a0), float(a1) + 0.5 * float(da), float(da), dtype=np.float32)
    cos_t = np.cos(np.radians(angles)).astype(np.float32)
    sin_t = np.sin(np.radians(angles)).astype(np.float32)

    b_eff = min(int(cfg.block_px), h, w)
    b_eff = max(8, b_eff)
    s_eff = min(int(cfg.step_px), max(4, (min(h, w) - b_eff) // 2) if min(h, w) > b_eff else 4)
    s_eff = max(4, s_eff)

    ys = np.arange(0, max(1, h - b_eff + 1), s_eff, dtype=np.int64)
    xs = np.arange(0, max(1, w - b_eff + 1), s_eff, dtype=np.int64)
    if ys.size == 0:
        ys = np.array([0], dtype=np.int64)
    if xs.size == 0:
        xs = np.array([0], dtype=np.int64)

    raw_ang = np.full((ys.size, xs.size), np.nan, dtype=np.float32)
    raw_wt = np.zeros((ys.size, xs.size), dtype=np.float32)

    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            ang_b, wt_b = _block_angle_projection(
                [h_i[y0 : y0 + b_eff, x0 : x0 + b_eff] for h_i in hs],
                m_trust[y0 : y0 + b_eff, x0 : x0 + b_eff],
                b_eff,
                angles,
                cos_t,
                sin_t,
            )
            raw_ang[iy, ix] = ang_b
            raw_wt[iy, ix] = wt_b

    # 5x5 median outlier rejection (> outlier_deg) + 2*theta vector smoothing
    okf = np.isfinite(raw_ang) & (raw_wt > float(cfg.min_block_weight))
    if not np.any(okf):
        okf = np.isfinite(raw_ang) & (raw_wt > 0.0)

    if np.any(okf):
        a0_grid = np.where(okf, raw_ang, np.nan)
        if min(a0_grid.shape) >= 3:
            med = ndi.generic_filter(a0_grid, np.nanmedian, size=min(5, min(a0_grid.shape)), mode="nearest")
            bad = okf & np.isfinite(med) & (np.abs(a0_grid - med) > float(cfg.outlier_deg))
            if np.any(okf & ~bad):
                okf &= ~bad

        wn = np.where(okf, raw_wt, 0.0).astype(np.float32)
        sig_blk = float(cfg.smooth_sigma_blocks)
        ang_rad = np.radians(np.nan_to_num(raw_ang, nan=0.0))
        c2 = ndi.gaussian_filter(wn * np.cos(2.0 * ang_rad), sig_blk, mode="nearest")
        s2 = ndi.gaussian_filter(wn * np.sin(2.0 * ang_rad), sig_blk, mode="nearest")
        wsm = ndi.gaussian_filter(wn, sig_blk, mode="nearest")
        angs_smooth = (0.5 * np.degrees(np.arctan2(s2, c2))).astype(np.float32)
        cohs = np.hypot(c2, s2) / np.maximum(wsm, 1e-9)
        wt_smooth = (wsm * cohs).astype(np.float32)
        angs_smooth = np.where(wsm > 1e-6, angs_smooth, 0.0).astype(np.float32)
    else:
        angs_smooth = np.zeros_like(raw_ang, dtype=np.float32)
        wt_smooth = np.zeros_like(raw_wt, dtype=np.float32)

    return {
        "angle": angs_smooth,
        "weight": wt_smooth,
        "ys": (ys + b_eff // 2).astype(np.float32),
        "xs": (xs + b_eff // 2).astype(np.float32),
    }


def _normalize_points_zyx(points_zyx: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Normalize input points_zyx to `(3, H, W)` float32."""
    pts = np.asarray(points_zyx, dtype=np.float32)
    h, w = valid_mask.shape
    if pts.ndim != 3:
        raise ValueError(f"Expected 3D points_zyx array, got {pts.shape}")
    if pts.shape == (3, h, w):
        return pts
    if pts.shape == (h, w, 3):
        return np.transpose(pts, (2, 0, 1)).copy()
    raise ValueError(f"points_zyx shape {pts.shape} incompatible with valid_mask {(h, w)}")


def _main_component(t_sel: np.ndarray, n_nodes: int) -> np.ndarray:
    if len(t_sel) == 0:
        return np.zeros(n_nodes, dtype=bool)
    r = np.r_[t_sel[:, 0], t_sel[:, 1], t_sel[:, 2]]
    c = np.r_[t_sel[:, 1], t_sel[:, 2], t_sel[:, 0]]
    adj = sp.coo_matrix((np.ones(len(r), dtype=np.float64), (r, c)), shape=(n_nodes, n_nodes))
    nc, lab = connected_components(adj, directed=False)
    used = np.zeros(n_nodes, dtype=bool)
    used[t_sel.ravel()] = True
    cnt = np.bincount(lab[used], minlength=nc)
    return (lab == int(np.argmax(cnt))) & used


def _tutte_harmonic_embedding(
    tris: np.ndarray,
    n_nodes: int,
    active_nodes: np.ndarray,
    init_u: np.ndarray,
    init_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a fold-free Tutte convex-boundary harmonic embedding on active triangles."""
    if len(tris) == 0:
        return init_u.copy(), init_v.copy()

    # Directed half-edges: boundary half-edges appear once without opposite twin
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    undirected = np.sort(edges, axis=1)
    _, idx_first, counts = np.unique(undirected, axis=0, return_index=True, return_counts=True)
    bnd_edges = edges[idx_first[counts == 1]]

    adj_bnd: dict[int, list[int]] = defaultdict(list)
    for a, b in bnd_edges:
        ia, ib = int(a), int(b)
        adj_bnd[ia].append(ib)
        adj_bnd[ib].append(ia)

    # Extract boundary loops and pick the longest as outer loop
    visited_v: set[int] = set()
    loops: list[list[int]] = []
    for start in sorted(adj_bnd.keys()):
        if start in visited_v:
            continue
        loop = [start]
        visited_v.add(start)
        cur = start
        while True:
            nxt = [v for v in adj_bnd[cur] if v not in visited_v]
            if not nxt:
                break
            cur = nxt[0]
            visited_v.add(cur)
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(loop)

    if not loops:
        return init_u.copy(), init_v.copy()

    outer = max(loops, key=len)
    # Orient boundary loop to match mean orientation of initial coordinates
    ou = init_u[outer]
    ov = init_v[outer]
    cu, cv = float(ou.mean()), float(ov.mean())
    angs = np.arctan2(ov - cv, ou - cu)
    # Ensure consistent angular winding matching source chart
    rad_scale = max(float(np.hypot(ou - cu, ov - cv).mean()), 10.0)
    signed_area_init = 0.5 * float(np.sum(ou * np.roll(ov, -1) - np.roll(ou, -1) * ov))
    sign_w = 1.0 if signed_area_init >= 0.0 else -1.0

    m_bnd = len(outer)
    theta_bnd = sign_w * np.linspace(0.0, 2.0 * math.pi, m_bnd, endpoint=False)
    # Preserve initial angular phase so chart doesn't spin wildly
    phase0 = float(angs[0])
    theta_bnd = theta_bnd + phase0

    u_out = init_u.copy()
    v_out = init_v.copy()
    is_bnd = np.zeros(n_nodes, dtype=bool)
    for k_i, vid in enumerate(outer):
        u_out[vid] = cu + rad_scale * math.cos(float(theta_bnd[k_i]))
        v_out[vid] = cv + rad_scale * math.sin(float(theta_bnd[k_i]))
        is_bnd[vid] = True

    interior = active_nodes & (~is_bnd)
    if not np.any(interior):
        return u_out, v_out

    # Uniform graph Laplacian over active triangles -> guaranteed convex combination (Tutte theorem)
    r_all = np.r_[edges[:, 0], edges[:, 1]]
    c_all = np.r_[edges[:, 1], edges[:, 0]]
    w_adj = sp.coo_matrix((np.ones(len(r_all), dtype=np.float64), (r_all, c_all)), shape=(n_nodes, n_nodes)).tocsr()
    w_adj.data[:] = 1.0
    deg = np.asarray(w_adj.sum(axis=1)).ravel()
    lap = sp.diags(deg) - w_adj

    l_ii = lap[interior][:, interior].tocsc()
    l_ib = lap[interior][:, is_bnd]
    solve_i = factorized(l_ii)
    u_out[interior] = solve_i(-(l_ib @ u_out[is_bnd]))
    v_out[interior] = solve_i(-(l_ib @ v_out[is_bnd]))
    return u_out, v_out


def _slim_symmetric_dirichlet_repair(
    tris: np.ndarray,
    active_nodes: np.ndarray,
    area: np.ndarray,
    dx: sp.csr_matrix,
    dy: sp.csr_matrix,
    u_init: np.ndarray,
    v_init: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    iters: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-free pure-Python Symmetric-Dirichlet / SLIM solver with det(J) > 0 line search."""
    n_nodes = len(cx)
    u = u_init.copy()
    v = v_init.copy()

    j11 = dx @ u
    j12 = dy @ u
    j21 = dx @ v
    j22 = dy @ v
    det_j = j11 * j22 - j12 * j21

    if float(det_j.min()) <= 1e-6:
        u, v = _tutte_harmonic_embedding(tris, n_nodes, active_nodes, cx, cy)
        j11 = dx @ u
        j12 = dy @ u
        j21 = dx @ v
        j22 = dy @ v
        det_j = j11 * j22 - j12 * j21
        if float(det_j.min()) <= 1e-6:
            # Flip orientation if Tutte boundary happened to be opposite
            u = -u
            j11 = dx @ u
            j12 = dy @ u
            det_j = j11 * j22 - j12 * j21
            if float(det_j.min()) <= 1e-6:
                return u_init, v_init

    def _sd_energy(uu: np.ndarray, vv: np.ndarray) -> tuple[float, np.ndarray]:
        a11 = dx @ uu
        a12 = dy @ uu
        a21 = dx @ vv
        a22 = dy @ vv
        dt = a11 * a22 - a12 * a21
        fro2 = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22
        if float(dt.min()) <= 1e-8:
            return float("inf"), dt
        e = float(np.sum(area * (fro2 * (1.0 + 1.0 / (dt * dt)))))
        return e, dt

    eps = 1e-6 * float(area.mean())
    dx_f = dx[:, active_nodes]
    dy_f = dy[:, active_nodes]
    tu = cx[active_nodes]
    tv = cy[active_nodes]
    cur_e, cur_dt = _sd_energy(u, v)

    for _ in range(max(1, iters)):
        j11 = dx @ u
        j12 = dy @ u
        j21 = dx @ v
        j22 = dy @ v
        rt = np.arctan2(j21 - j12, j11 + j22)
        c_ = np.cos(rt)
        s_ = np.sin(rt)

        # Symmetric-Dirichlet isotropic SLIM reweighting (penalizes compression near det -> 0)
        w_sd = area * np.clip(1.0 + 1.0 / np.maximum(cur_dt * cur_dt, 1e-4), 1.0, 1e4)
        s_w = sp.diags(w_sd)
        l_mat = (dx_f.T @ s_w @ dx_f + dy_f.T @ s_w @ dy_f + sp.diags(np.full(int(active_nodes.sum()), eps))).tocsc()
        solve_l = factorized(l_mat)
        rhs_u = dx_f.T @ (w_sd * c_) + dy_f.T @ (w_sd * (-s_)) + eps * tu
        rhs_v = dx_f.T @ (w_sd * s_) + dy_f.T @ (w_sd * c_) + eps * tv
        u_cand = u.copy()
        v_cand = v.copy()
        u_cand[active_nodes] = solve_l(rhs_u)
        v_cand[active_nodes] = solve_l(rhs_v)

        du = u_cand - u
        dv = v_cand - v
        step = 1.0
        accepted = False
        while step >= 1e-3:
            ut = u + step * du
            vt = v + step * dv
            e_try, dt_try = _sd_energy(ut, vt)
            if float(dt_try.min()) > 1e-6 and e_try <= cur_e * (1.0 + 1e-5):
                u, v = ut, vt
                cur_e, cur_dt = e_try, dt_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    return u, v


def _rechart_surface(
    points_zyx: np.ndarray,
    valid_mask: np.ndarray,
    ny: np.ndarray,
    nx: np.ndarray,
    keep: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grid_step: int,
    s_in_y: float,
    s_in_x: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rechart `(u, v)` back to a `1 px = 1 voxel` surface grid (`f3_rechart.py`)."""
    _, h, w = points_zyx.shape
    hn = (h - 1) // grid_step + 1
    wn = (w - 1) // grid_step + 1

    du_grid = np.full((hn, wn), np.nan, dtype=np.float32)
    dv_grid = np.full((hn, wn), np.nan, dtype=np.float32)
    cx_k = nx[keep].astype(np.float32) * float(grid_step) * float(s_in_x)
    cy_k = ny[keep].astype(np.float32) * float(grid_step) * float(s_in_y)
    du_grid[ny[keep], nx[keep]] = u[keep].astype(np.float32) - cx_k
    dv_grid[ny[keep], nx[keep]] = v[keep].astype(np.float32) - cy_k

    kn = np.isfinite(du_grid)
    if not np.any(kn):
        return points_zyx.copy(), valid_mask.copy(), np.full((h, w), np.nan, np.float32), np.full((h, w), np.nan, np.float32)

    ii = ndi.distance_transform_edt(~kn, return_distances=False, return_indices=True)
    du_ext = du_grid[ii[0], ii[1]]
    dv_ext = dv_grid[ii[0], ii[1]]
    dist_ext = ndi.distance_transform_edt(~kn)

    # Sub-pixel sampling rate guarantees dense 1 px = 1 voxel coverage even when peel_stride > 1
    s_max = max(float(s_in_y), float(s_in_x), 1.0)
    sub_step = max(0.125, min(0.5, 0.45 / s_max))
    ys_sub = np.arange(0.0, float(h) - 1.0 + 0.5 * sub_step, sub_step, dtype=np.float32)
    xs_sub = np.arange(0.0, float(w) - 1.0 + 0.5 * sub_step, sub_step, dtype=np.float32)

    u_vals = u[keep]
    v_vals = v[keep]
    off_x = -float(math.floor(float(u_vals.min()))) + 8.0
    off_y = -float(math.floor(float(v_vals.min()))) + 8.0
    w_new = max(16, int(math.ceil(float(u_vals.max()) + off_x)) + 8)
    h_new = max(16, int(math.ceil(float(v_vals.max()) + off_y)) + 8)

    sx = np.zeros((h_new, w_new), dtype=np.float32)
    sy = np.zeros((h_new, w_new), dtype=np.float32)
    cnt = np.zeros((h_new, w_new), dtype=np.float32)

    chunk_r = max(32, int(round(128.0 / sub_step)))
    for r0 in range(0, ys_sub.size, chunk_r):
        y_chunk = ys_sub[r0 : r0 + chunk_r]
        yy, xx = np.meshgrid(y_chunk, xs_sub, indexing="ij")
        iy = np.clip(np.rint(yy).astype(np.int64), 0, h - 1)
        ix = np.clip(np.rint(xx).astype(np.int64), 0, w - 1)
        sel = valid_mask[iy, ix]
        if not np.any(sel):
            continue
        yy_s = yy[sel]
        xx_s = xx[sel]
        gy = yy_s / float(grid_step)
        gx = xx_s / float(grid_step)
        near = ndi.map_coordinates(dist_ext, [gy, gx], order=1, mode="nearest") <= 2.5
        if not np.any(near):
            continue
        yy_s, xx_s, gy, gx = yy_s[near], xx_s[near], gy[near], gx[near]
        uu = xx_s * float(s_in_x) + ndi.map_coordinates(du_ext, [gy, gx], order=3, mode="nearest") + off_x
        vv = yy_s * float(s_in_y) + ndi.map_coordinates(dv_ext, [gy, gx], order=3, mode="nearest") + off_y
        xi = np.rint(uu).astype(np.int64)
        yi = np.rint(vv).astype(np.int64)
        inb = (xi >= 0) & (xi < w_new) & (yi >= 0) & (yi < h_new)
        if not np.any(inb):
            continue
        np.add.at(sx, (yi[inb], xi[inb]), xx_s[inb])
        np.add.at(sy, (yi[inb], xi[inb]), yy_s[inb])
        np.add.at(cnt, (yi[inb], xi[inb]), 1.0)

    m = cnt > 0.0
    if not np.any(m):
        return points_zyx.copy(), valid_mask.copy(), np.full((h, w), np.nan, np.float32), np.full((h, w), np.nan, np.float32)

    sx[m] /= cnt[m]
    sy[m] /= cnt[m]

    hole = ndi.binary_closing(m, iterations=1) & (~m)
    if np.any(hole):
        wsum = ndi.uniform_filter(m.astype(np.float32), 3)
        fx = ndi.uniform_filter(sx * m, 3) / np.maximum(wsum, 1e-6)
        fy = ndi.uniform_filter(sy * m, 3) / np.maximum(wsum, 1e-6)
        sx[hole] = fx[hole]
        sy[hole] = fy[hole]
        m |= hole

    v_new = m & (ndi.map_coordinates(valid_mask.astype(np.float32), [sy, sx], order=1, mode="constant", cval=0.0) > 0.99)
    # Trim empty outer padding around valid chart
    vr, vc = np.nonzero(v_new)
    if vr.size == 0:
        return points_zyx.copy(), valid_mask.copy(), np.full((h, w), np.nan, np.float32), np.full((h, w), np.nan, np.float32)
    r_lo, r_hi = max(0, int(vr.min()) - 2), min(h_new, int(vr.max()) + 3)
    c_lo, c_hi = max(0, int(vc.min()) - 2), min(w_new, int(vc.max()) + 3)
    v_new = v_new[r_lo:r_hi, c_lo:c_hi]
    sx = sx[r_lo:r_hi, c_lo:c_hi]
    sy = sy[r_lo:r_hi, c_lo:c_hi]

    # Normalized interpolation on valid source pixels avoids zero bleeding near edges
    w_src = ndi.map_coordinates(valid_mask.astype(np.float32), [sy, sx], order=1, mode="nearest")
    q_new = np.zeros((3, v_new.shape[0], v_new.shape[1]), dtype=np.float32)
    for ch in range(3):
        src_c = np.where(valid_mask, points_zyx[ch], 0.0).astype(np.float32)
        num = ndi.map_coordinates(src_c, [sy, sx], order=1, mode="nearest")
        q_new[ch] = np.where(v_new, num / np.maximum(w_src, 1e-4), 0.0)

    return q_new.astype(np.float32), v_new, np.where(v_new, sy, np.nan).astype(np.float32), np.where(v_new, sx, np.nan).astype(np.float32)


def solve_fiber_conditioned_arap(
    points_zyx: np.ndarray,
    valid_mask: np.ndarray,
    fiber_field: dict[str, np.ndarray],
    *,
    exclusion_mask: np.ndarray | None = None,
    cfg: FiberArapConfig | None = None,
) -> dict[str, Any]:
    """Solve fiber-conditioned ARAP flattening with automatic backoff and fold-free SLIM repair.

    Minimizes `sum_t A_t |J_t - R_t|^2 + lam * sum_t A_t w_t (f_t . grad v)^2` on the
    isometric 3D triangle lattice, falls back to full-mesh ARAP if Stage 1 trusted nodes are
    empty/fragmented, backs off `lam_fiber` on any flipped triangle, runs Symmetric-Dirichlet /
    SLIM repair if needed so `det(J) > 0`, and recharts `(u, v)` to `1 px = 1 voxel`.
    """
    cfg = cfg or FiberArapConfig()
    valid = np.asarray(valid_mask, dtype=bool)
    q = _normalize_points_zyx(points_zyx, valid)
    _, h, w = q.shape

    # Measure input voxel spacing per grid step so both stride-1 and stride-2 inputs rechart to 1 px = 1 vx
    vr_ok = valid[1:, :] & valid[:-1, :]
    vc_ok = valid[:, 1:] & valid[:, :-1]
    s_in_y = float(np.median(np.linalg.norm(q[:, 1:, :] - q[:, :-1, :], axis=0)[vr_ok])) if np.any(vr_ok) else 1.0
    s_in_x = float(np.median(np.linalg.norm(q[:, :, 1:] - q[:, :, :-1], axis=0)[vc_ok])) if np.any(vc_ok) else 1.0
    if not np.isfinite(s_in_y) or s_in_y <= 1e-3:
        s_in_y = 1.0
    if not np.isfinite(s_in_x) or s_in_x <= 1e-3:
        s_in_x = 1.0

    # Smooth 3D positions within valid_mask (~3.0 vx physical smoothing)
    s_in_avg = max(0.5 * (s_in_y + s_in_x), 1.0)
    sigma_sm = max(0.8, 3.0 / s_in_avg)
    w_sm = ndi.gaussian_filter(valid.astype(np.float32), sigma_sm)
    qs = np.stack(
        [ndi.gaussian_filter(np.where(valid, q[i], 0.0), sigma_sm) / np.maximum(w_sm, 1e-4) for i in range(3)],
        axis=0,
    )

    st = max(2, int(round(float(cfg.grid_step_px) / s_in_avg)))
    while min(h, w) // st < 3 and st > 2:
        st = max(2, st // 2)

    erode_iters = 1 if (s_in_avg >= 3.0 or min(h, w) <= 32) else 2
    eroded = ndi.binary_erosion(valid, iterations=erode_iters)
    v_nodes = eroded[::st, ::st].copy()
    if int(v_nodes.sum()) < 9:
        v_nodes = valid[::st, ::st].copy()
    g_nodes = qs[:, ::st, ::st]

    excl_nodes = np.zeros(v_nodes.shape, dtype=bool)
    if exclusion_mask is not None:
        excl_full = np.asarray(exclusion_mask, dtype=bool)[:h, :w]
        excl_nodes = excl_full[::st, ::st] & v_nodes

    idx = -np.ones(v_nodes.shape, dtype=np.int64)
    n_nodes = int(v_nodes.sum())
    idx[v_nodes] = np.arange(n_nodes, dtype=np.int64)
    ny, nx = np.nonzero(v_nodes)
    pts_n = g_nodes[:, ny, nx].T.astype(np.float64)
    cx = nx.astype(np.float64) * float(st) * s_in_x
    cy = ny.astype(np.float64) * float(st) * s_in_y
    exn = excl_nodes[ny, nx]

    a_id, b_id, c_id, d_id = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    q_ok = (a_id >= 0) & (b_id >= 0) & (c_id >= 0) & (d_id >= 0)
    tris = np.concatenate(
        [
            np.stack([a_id[q_ok], b_id[q_ok], c_id[q_ok]], axis=1),
            np.stack([b_id[q_ok], d_id[q_ok], c_id[q_ok]], axis=1),
        ],
        axis=0,
    )
    if len(tris) == 0:
        raise ValueError("Surface too small or disconnected to form valid ARAP triangles")

    p1, p2, p3 = pts_n[tris[:, 0]], pts_n[tris[:, 1]], pts_n[tris[:, 2]]
    e12 = p2 - p1
    e13 = p3 - p1
    l_edge = np.linalg.norm(e12, axis=1)
    ex_dir = e12 / np.maximum(l_edge, 1e-9)[:, None]
    x3 = np.sum(e13 * ex_dir, axis=1)
    y3 = np.linalg.norm(e13 - x3[:, None] * ex_dir, axis=1)
    area = 0.5 * l_edge * y3
    good = (area > 1e-3) & np.isfinite(area)

    tris = tris[good]
    l_edge = l_edge[good]
    x3 = x3[good]
    y3 = y3[good]
    area = area[good]
    nt = len(tris)
    if nt == 0:
        raise ValueError("All mesh triangles are degenerate (zero 3D area)")

    xs_l = np.stack([np.zeros(nt), l_edge, x3], axis=1)
    ys_l = np.stack([np.zeros(nt), np.zeros(nt), y3], axis=1)
    wc = np.stack(
        [ys_l[:, 1] - ys_l[:, 2], ys_l[:, 2] - ys_l[:, 0], ys_l[:, 0] - ys_l[:, 1]],
        axis=1,
    ) / (2.0 * area[:, None])
    zc = np.stack(
        [xs_l[:, 2] - xs_l[:, 1], xs_l[:, 0] - xs_l[:, 2], xs_l[:, 1] - xs_l[:, 0]],
        axis=1,
    ) / (2.0 * area[:, None])
    ri = np.repeat(np.arange(nt, dtype=np.int64), 3)
    dx = sp.csr_matrix((wc.ravel(), (ri, tris.ravel())), shape=(nt, n_nodes))
    dy = sp.csr_matrix((zc.ravel(), (ri, tris.ravel())), shape=(nt, n_nodes))

    k2 = _main_component(tris, n_nodes)
    t2 = k2[tris].all(axis=1)

    t1 = ~exn[tris].any(axis=1)
    k1 = _main_component(tris[t1], n_nodes) if np.any(t1) else np.zeros(n_nodes, dtype=bool)
    t1 &= k1[tris].all(axis=1)

    # Empty or fragmented Stage 1 fallback: solve directly on full mesh without exclusion
    if not np.any(t1) or int(k1.sum()) < max(4, int(0.10 * int(k2.sum()))):
        k1 = k2.copy()
        t1 = t2.copy()

    # Map fiber field onto triangles
    ang_f = np.asarray(fiber_field["angle"], dtype=np.float32)
    wt_f = np.asarray(fiber_field["weight"], dtype=np.float32)
    fy = np.asarray(fiber_field["ys"], dtype=np.float64)
    fx = np.asarray(fiber_field["xs"], dtype=np.float64)

    ok_f = np.isfinite(ang_f) & (wt_f > 0.0)
    wn = np.where(ok_f, wt_f, 0.0)
    c2 = ndi.gaussian_filter(wn * np.cos(2.0 * np.radians(np.nan_to_num(ang_f))), 1.0, mode="nearest")
    s2 = ndi.gaussian_filter(wn * np.sin(2.0 * np.radians(np.nan_to_num(ang_f))), 1.0, mode="nearest")
    wsm = ndi.gaussian_filter(wn, 1.0, mode="nearest")
    angs_s = 0.5 * np.degrees(np.arctan2(s2, c2))
    cohs_s = np.hypot(c2, s2) / np.maximum(wsm, 1e-9)

    tcx_px = nx[tris].mean(axis=1) * float(st)
    tcy_px = ny[tris].mean(axis=1) * float(st)
    gi = np.zeros(nt, dtype=np.float64) if fy.size < 2 else (tcy_px - fy[0]) / max(fy[1] - fy[0], 1e-6)
    gj = np.zeros(nt, dtype=np.float64) if fx.size < 2 else (tcx_px - fx[0]) / max(fx[1] - fx[0], 1e-6)
    gi = np.clip(gi, 0.0, max(0.0, float(ang_f.shape[0] - 1)))
    gj = np.clip(gj, 0.0, max(0.0, float(ang_f.shape[1] - 1)))

    # Interpolate 2*theta to avoid +/-90 wrap artifacts
    th_c2 = ndi.map_coordinates(np.cos(2.0 * np.radians(angs_s)), [gi, gj], order=1, mode="nearest")
    th_s2 = ndi.map_coordinates(np.sin(2.0 * np.radians(angs_s)), [gi, gj], order=1, mode="nearest")
    th = 0.5 * np.arctan2(th_s2, th_c2)
    wq = ndi.map_coordinates(wsm * cohs_s, [gi, gj], order=1, mode="nearest")

    if np.any(wq > 0.0):
        wref = float(np.percentile(wq[wq > 0.0], 60.0))
        wtri = np.clip(wq / max(wref, 1e-9), 0.0, 1.0)
        wtri[wtri < float(cfg.wmin)] = 0.0
    else:
        wtri = np.zeros(nt, dtype=np.float64)
    wtri[~t1] = 0.0

    # Transform chart fiber direction (cos th, sin th) into each triangle's isometric frame
    c12 = np.stack([cx[tris[:, 1]] - cx[tris[:, 0]], cy[tris[:, 1]] - cy[tris[:, 0]]], axis=1)
    c13 = np.stack([cx[tris[:, 2]] - cx[tris[:, 0]], cy[tris[:, 2]] - cy[tris[:, 0]]], axis=1)
    det_c = c12[:, 0] * c13[:, 1] - c12[:, 1] * c13[:, 0]
    safe_det = np.where(np.abs(det_c) > 1e-9, det_c, 1.0)
    i11 = c13[:, 1] / safe_det
    i12 = -c13[:, 0] / safe_det
    i21 = -c12[:, 1] / safe_det
    i22 = c12[:, 0] / safe_det

    m11 = l_edge * i11 + x3 * i21
    m12 = l_edge * i12 + x3 * i22
    m21 = y3 * i21
    m22 = y3 * i22

    fxl = m11 * np.cos(th) + m12 * np.sin(th)
    fyl = m21 * np.cos(th) + m22 * np.sin(th)
    fnorm = np.hypot(fxl, fyl)
    fxl = np.where(fnorm > 1e-9, fxl / np.maximum(fnorm, 1e-9), 1.0)
    fyl = np.where(fnorm > 1e-9, fyl / np.maximum(fnorm, 1e-9), 0.0)
    ff = sp.diags(fxl) @ dx + sp.diags(fyl) @ dy

    eps = 1e-7 * float(area.mean())

    def _run_arap_pass(lam_val: float) -> tuple[np.ndarray, np.ndarray]:
        u_cur = cx.copy()
        v_cur = cy.copy()

        def _solve_stage(tsel: np.ndarray, free: np.ndarray, hold: np.ndarray, lam_s: float, n_it: int) -> None:
            at = np.where(tsel, area, 0.0)
            sa = sp.diags(at)
            pin = np.zeros(n_nodes, dtype=np.float64)
            pin[hold] = 1e4
            tu = np.where(hold, u_cur, cx)
            tv = np.where(hold, v_cur, cy)
            lu = (dx.T @ sa @ dx + dy.T @ sa @ dy + sp.diags(eps + pin)).tocsc()
            lv = (lu + lam_s * (ff.T @ sp.diags(at * wtri) @ ff)).tocsc()
            su = factorized(lu[free][:, free])
            sv = factorized(lv[free][:, free])
            dxk = dx[:, free]
            dyk = dy[:, free]
            for _ in range(max(1, n_it)):
                j11 = dx @ u_cur
                j12 = dy @ u_cur
                j21 = dx @ v_cur
                j22 = dy @ v_cur
                rt = np.arctan2(j21 - j12, j11 + j22)
                c_ = np.cos(rt)
                s_ = np.sin(rt)
                u_cur[free] = su((dxk.T @ (at * c_) + dyk.T @ (at * (-s_))) + ((eps + pin) * tu)[free])
                v_cur[free] = sv((dxk.T @ (at * s_) + dyk.T @ (at * c_)) + ((eps + pin) * tv)[free])

        _solve_stage(t1, k1, np.zeros(n_nodes, dtype=bool), lam_val, int(cfg.iters))
        if np.any(k2 & (~k1)):
            _solve_stage(t2, k2, k1, 0.0, max(30, int(cfg.iters) // 2))
        return u_cur, v_cur

    def _tri_metrics(u_arr: np.ndarray, v_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        j11 = dx @ u_arr
        j12 = dy @ u_arr
        j21 = dx @ v_arr
        j22 = dy @ v_arr
        dt = j11 * j22 - j12 * j21
        fro2 = j11 * j11 + j12 * j12 + j21 * j21 + j22 * j22
        disc = np.sqrt(np.maximum(fro2 * fro2 - 4.0 * dt * dt, 0.0))
        s1 = np.sqrt(np.maximum(0.5 * (fro2 + disc), 0.0))
        s2_ = np.abs(dt) / np.maximum(s1, 1e-9)
        fa = np.degrees(np.arctan2(j21 * fxl + j22 * fyl, j11 * fxl + j12 * fyl))
        return dt, s1, s2_, fa

    # Solve with automatic lam_fiber backoff on any flipped triangle
    lam_schedule = [float(cfg.lam_fiber)]
    if float(cfg.lam_fiber) > 0.0:
        cur_l = float(cfg.lam_fiber)
        for _ in range(5):
            cur_l *= 0.5
            if cur_l < 0.5:
                break
            lam_schedule.append(cur_l)
        lam_schedule.append(0.0)

    u_sol = cx.copy()
    v_sol = cy.copy()
    lam_used = float(cfg.lam_fiber)
    slim_used = False

    for lam_try in lam_schedule:
        u_try, v_try = _run_arap_pass(lam_try)
        dt_try, _, _, _ = _tri_metrics(u_try, v_try)
        u_sol, v_sol = u_try, v_try
        lam_used = lam_try
        if float(dt_try[t2].min()) > 1e-6:
            break

    dt_chk, _, _, _ = _tri_metrics(u_sol, v_sol)
    if float(dt_chk[t2].min()) <= 1e-6:
        slim_used = True
        u_sol, v_sol = _slim_symmetric_dirichlet_repair(
            tris[t2],
            k2,
            area[t2],
            dx[t2],
            dy[t2],
            u_sol,
            v_sol,
            cx,
            cy,
            iters=40,
        )

    dt_fin, s1_fin, s2_fin, fa_fin = _tri_metrics(u_sol, v_sol)
    m_fib = (wtri > 0.0) & t2
    med_fib_ang = float(np.median(np.abs(fa_fin[m_fib]))) if np.any(m_fib) else 0.0

    recharted_zyx, recharted_valid, src_y, src_x = _rechart_surface(
        q,
        valid,
        ny,
        nx,
        k2,
        u_sol,
        v_sol,
        st,
        s_in_y,
        s_in_x,
    )

    return {
        "recharted_points_zyx": recharted_zyx,
        "valid_mask": recharted_valid,
        "src_y": src_y,
        "src_x": src_x,
        "u": u_sol.astype(np.float32),
        "v": v_sol.astype(np.float32),
        "ny": ny.astype(np.int32),
        "nx": nx.astype(np.int32),
        "keep": k2,
        "trusted": k1,
        "grid_step_px": st,
        "lam_used": round(lam_used, 4),
        "slim_fallback_used": slim_used,
        "min_det_j": float(dt_fin[t2].min()),
        "flipped_tris": int((dt_fin[t2] <= 0.0).sum()),
        "s1": s1_fin[t2].astype(np.float32),
        "s2": s2_fin[t2].astype(np.float32),
        "median_fiber_angle_deg": round(med_fib_ang, 3),
        "frac_stretch_gt_10pct": round(float(((s1_fin[t2] > 1.1) | (s2_fin[t2] < 0.9)).mean()), 5),
        "frac_stretch_gt_20pct": round(float(((s1_fin[t2] > 1.2) | (s2_fin[t2] < 0.8)).mean()), 5),
    }


def validate_tifxyz_scale_1to1(
    patch: TifxyzPatch,
    *,
    tol_vx: float = 1.5,
) -> ScaleAuditResult:
    """Enforce PR #2686 / #2940 odd+even `scale` 1:1 grid compliance and fold-free geometry."""
    scale_raw = patch.meta.get("scale")
    scale_ok = (
        isinstance(scale_raw, (list, tuple))
        and len(scale_raw) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v)) and float(v) > 0.0 for v in scale_raw)
        and abs(float(scale_raw[0]) - float(scale_raw[1])) < 1e-6
    )
    scale_list = [float(scale_raw[0]), float(scale_raw[1])] if scale_ok else [0.0, 0.0]
    expected_step = (1.0 / scale_list[0]) if scale_ok else float("nan")

    # Exclude -1.0 sentinels as well as invalid mask entries
    valid = (
        patch.valid
        & np.isfinite(patch.x) & np.isfinite(patch.y) & np.isfinite(patch.z)
        & (patch.x != -1.0) & (patch.y != -1.0) & (patch.z != -1.0)
        & (patch.x > 0.0) & (patch.y > 0.0) & (patch.z > 0.0)
    )
    pts = patch.points_xyz

    du_valid = valid[1:, :] & valid[:-1, :]
    du_len = np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=-1)
    dv_valid = valid[:, 1:] & valid[:, :-1]
    dv_len = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)

    du_even_mask = du_valid[:, 0::2]
    du_odd_mask = du_valid[:, 1::2]
    dv_even_mask = dv_valid[0::2, :]
    dv_odd_mask = dv_valid[1::2, :]

    du_even = float(np.median(du_len[:, 0::2][du_even_mask])) if np.any(du_even_mask) else float("nan")
    du_odd = float(np.median(du_len[:, 1::2][du_odd_mask])) if np.any(du_odd_mask) else float("nan")
    dv_even = float(np.median(dv_len[0::2, :][dv_even_mask])) if np.any(dv_even_mask) else float("nan")
    dv_odd = float(np.median(dv_len[1::2, :][dv_odd_mask])) if np.any(dv_odd_mask) else float("nan")

    step_vals = [du_even, du_odd, dv_even, dv_odd]
    if scale_ok and all(np.isfinite(v) for v in step_vals):
        max_err = max(abs(v - expected_step) for v in step_vals)
        all_edges = np.concatenate([du_len[du_valid], dv_len[dv_valid]])
        rel_err = np.abs(all_edges / expected_step - 1.0)
        frac10 = float(np.mean(rel_err > 0.10)) if all_edges.size > 0 else 1.0
        frac20 = float(np.mean(rel_err > 0.20)) if all_edges.size > 0 else 1.0
    else:
        max_err = float("inf")
        frac10 = 1.0
        frac20 = 1.0

    geom_audit = audit_patch_geometry(patch, HolonomyConfig())
    passed = bool(
        scale_ok
        and np.isfinite(max_err)
        and (max_err < float(tol_vx))
        and (geom_audit.bad_fold_quads == 0)
        and (geom_audit.self_intersect_quads == 0)
    )

    return ScaleAuditResult(
        passed=passed,
        scale=scale_list,
        expected_step_vx=round(expected_step, 4) if np.isfinite(expected_step) else 0.0,
        du_even=round(du_even, 4) if np.isfinite(du_even) else 0.0,
        du_odd=round(du_odd, 4) if np.isfinite(du_odd) else 0.0,
        dv_even=round(dv_even, 4) if np.isfinite(dv_even) else 0.0,
        dv_odd=round(dv_odd, 4) if np.isfinite(dv_odd) else 0.0,
        max_step_err_vx=round(max_err, 4) if np.isfinite(max_err) else float("inf"),
        bad_fold_quads=int(geom_audit.bad_fold_quads),
        self_intersect_quads=int(geom_audit.self_intersect_quads),
        frac_stretch_gt_10pct=round(frac10, 5),
        frac_stretch_gt_20pct=round(frac20, 5),
    )


def _despike_and_clean_decimated(
    g_zyx: np.ndarray,
    v_mask: np.ndarray,
    thresh_vx: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace local flattening fold spikes via harmonic neighbor fill and trim stubborn folds."""
    g = g_zyx.copy()
    v = v_mask.copy()
    _, hn, wn = g.shape
    if hn < 3 or wn < 3 or not np.any(v):
        return g, v

    if thresh_vx > 0.0 and min(hn, wn) >= 9:
        _, idx_nn = ndi.distance_transform_edt(~v, return_distances=True, return_indices=True)
        gf = g[:, idx_nn[0], idx_nn[1]]
        med = np.stack([ndi.median_filter(gf[i], size=9) for i in range(3)], axis=0)
        dev = np.linalg.norm(gf - med, axis=0)
        cand = (dev > float(thresh_vx)) & ndi.binary_erosion(v, iterations=2)
        if np.any(cand):
            lab, n_comp = ndi.label(ndi.binary_dilation(cand, iterations=1) & v)
            k4 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            for cid in range(1, n_comp + 1):
                hole = lab == cid
                if int(hole.sum()) > 900:
                    continue
                ok = v & (~hole) & (lab == 0)
                if not np.any(ok):
                    continue
                w_k = (ok | hole).astype(np.float64)
                den = np.maximum(ndi.convolve(w_k, k4, mode="nearest"), 1e-6)
                for ch in range(3):
                    arr = g[ch].astype(np.float64)
                    arr[hole] = float(arr[ok].mean())
                    for _ in range(300):
                        arr[hole] = (ndi.convolve(arr * w_k, k4, mode="nearest") / den)[hole]
                    g[ch] = arr.astype(np.float32)

    return g, v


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


def _repair_fold_and_self_intersections(patch: TifxyzPatch, hcfg: HolonomyConfig, name: str) -> TifxyzPatch:
    """Eliminate both boundary and isolated interior fold/self-intersecting quads.

    Runs up to 6 passes of local masked 4-neighbor Laplacian smoothing ONLY on vertices
    touching bad quads, followed by up to 6 passes of vertex pruning (dropping `~clean_vertex_mask`
    or clearing the top-left corner `(r, c)` of any remaining isolated bad quad) while
    retaining the largest connected component.
    """
    cur = patch
    h, w = cur.shape

    # Phase A: local masked Laplacian smoothing on vertices touching bad quads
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
        cur = TifxyzPatch(name=name, x=nx, y=ny, z=nz, valid=cur.valid.copy(), meta=dict(cur.meta))

    # Phase B: explicit pruning for any surviving bad quads (handles isolated interior quads!)
    for _ in range(6):
        aud = audit_patch_geometry(cur, hcfg)
        if aud.bad_fold_quads == 0 and aud.self_intersect_quads == 0:
            break
        bad_q = _find_fold_or_self_quads(cur, hcfg)
        if not np.any(bad_q):
            break

        keep = cur.valid.copy()
        # Try clean_vertex_mask first if it actually removes boundary vertices
        if np.any(aud.clean_vertex_mask) and int(aud.clean_vertex_mask.sum()) < int(keep.sum()):
            keep = aud.clean_vertex_mask.copy()
        else:
            # Isolated interior bad quad: all 4 corners are in clean_vertex_mask -> punch top-left corner (r, c)
            br, bc = np.nonzero(bad_q)
            keep[br, bc] = False

        if not np.any(keep):
            break
        lab, n_comp = ndi.label(keep)
        if n_comp > 1:
            counts = np.bincount(lab[keep], minlength=n_comp + 1)
            counts[0] = 0
            keep = lab == int(np.argmax(counts))
        cur = cur.subset_by_vertex_mask(keep, new_name=name, tight_crop=False)

    return cur


def export_compliant_tifxyz(
    recharted_pts_zyx: np.ndarray,
    valid_mask: np.ndarray,
    out_dir: str | Path,
    name: str,
    *,
    cfg: FiberArapConfig | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[TifxyzPatch, ScaleAuditResult]:
    """Smooth, decimate at `export_step`, despike, write `tifxyz`, and enforce 1:1 scale audit."""
    cfg = cfg or FiberArapConfig()
    valid0 = np.asarray(valid_mask, dtype=bool)
    q = _normalize_points_zyx(recharted_pts_zyx, valid0)
    _, h, w = q.shape

    valid = ndi.binary_erosion(valid0, iterations=2) if min(h, w) > 16 else valid0.copy()
    if not np.any(valid):
        valid = valid0.copy()

    w_sm = ndi.gaussian_filter(valid0.astype(np.float32), 1.5)
    qs = np.stack(
        [ndi.gaussian_filter(np.where(valid0, q[i], 0.0), 1.5) / np.maximum(w_sm, 1e-4) for i in range(3)],
        axis=0,
    ).astype(np.float32)

    step = max(1, int(cfg.export_step))
    while min(h, w) // step < 3 and step > 1:
        step = max(1, step // 2)

    g_dec = qs[:, ::step, ::step].copy()
    v_dec = valid[::step, ::step].copy()
    lab, n_comp = ndi.label(v_dec)
    if n_comp > 1:
        counts = np.bincount(lab[v_dec], minlength=n_comp + 1)
        counts[0] = 0
        v_dec = lab == int(np.argmax(counts))

    g_dec, v_dec = _despike_and_clean_decimated(g_dec, v_dec, cfg.despike_thresh_vx)

    meta: dict[str, Any] = {}
    if extra_meta:
        meta.update(extra_meta)
    meta["scale"] = [1.0 / float(step), 1.0 / float(step)]
    meta["voxel_size_um"] = float(cfg.voxel_size_um)
    meta["voxelsize"] = float(cfg.voxel_size_um)

    patch = TifxyzPatch(
        name=name,
        x=g_dec[2].astype(np.float32),
        y=g_dec[1].astype(np.float32),
        z=g_dec[0].astype(np.float32),
        valid=v_dec,
        meta=meta,
    )

    # Ensure zero folds/self-intersections on the decimated export grid
    patch = _repair_fold_and_self_intersections(patch, HolonomyConfig(), name)

    write_tifxyz(patch, Path(out_dir))
    audit_res = validate_tifxyz_scale_1to1(patch, tol_vx=cfg.scale_tol_vx)
    assert audit_res.passed, f"Compliant tifxyz export failed 1:1 scale/geometry audit: {audit_res}"
    return patch, audit_res
