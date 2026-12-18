"""Step 1: Automated Air-Gap Face Census (`air_gap_census.py`).

Adapts `crossings.py` and `peel.py` (MIT, PHerc0358-first-letters) into a modular,
chunk-bounded scanner requiring zero hand-drawn masks:
  1. Smooths each depth plane laterally (`sigma_lat`) and detects sub-voxel `air -> papyrus`
     transitions preceded by at least `n_air` air voxels (`< t_air` before `>= t_sheet`).
  2. Peels single continuous recto faces via 8-connected height-continuous BFS front growth
     (`peel_single_face`) without ink supervision.
  3. Scans bounded slabs across numpy volumes, Zarr arrays (lazy `import zarr`), or custom
     chunked readers, filters by physical 3D area (`>= min_area_cm2`), scores air-gap
     cleanliness, deduplicates spatially, and returns ranked `AirGapCandidate` regions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .ct_snap import CTCalibrationConfig, calibrate_ct_gap_thresholds


@dataclass
class AirGapConfig:
    """Configuration for air-gap crossing detection, single-face peeling, and volume census."""

    t_sheet: float = 100.0
    t_air: float = 92.0
    n_air: int = 2
    auto_calibrate_ct: bool = True
    sigma_lat: float = 1.5
    peel_stride: int = 2
    peel_tol_vx: float = 2.0
    min_area_cm2: float = 4.0
    voxel_size_um: float = 9.362
    radial_inner_frac: tuple[float, float] = (0.20, 0.85)
    max_cached_chunks: int = 64
    slab_depth_vx: int = 64
    lateral_scan: bool | None = None
    full_depth_axes: bool = False
    lateral_slab_depth_vx: int = 112
    lateral_span_vx: int = 2200
    grid_seed_stride_px: int = 40
    dedup_dist_vx: float = 16.0
    max_surfaces_per_slab: int = 128


@dataclass
class AirGapCandidate:
    """Ranked candidate air-gap papyrus surface region discovered without masks."""

    candidate_id: str
    bbox_zyx: tuple[int, int, int, int, int, int]
    center_xyz: tuple[float, float, float]
    area_cm2: float
    open_air_fraction: float
    mean_papyrus_ct: float
    gap_depth_p50_vx: float
    cleanliness_score: float
    seed_xyz: tuple[float, float, float]


@dataclass
class AirGapSurface:
    """Extracted single-face surface grid with normals, support mask, and crossing stack."""

    candidate: AirGapCandidate
    points_zyx: np.ndarray  # (3, H, W) float32
    normals_zyx: np.ndarray  # (3, H, W) float32
    valid: np.ndarray  # (H, W) bool
    support: np.ndarray  # (H, W) bool
    crossings_k: np.ndarray  # (K, H, W) float32, NaN-padded


def _pack_plane_crossings(
    rows_list: list[np.ndarray],
    cols_list: list[np.ndarray],
    subs_list: list[np.ndarray],
    height: int,
    width: int,
) -> np.ndarray:
    """Pack per-plane (y, x, sub_k) crossing detections into sorted (K, H, W) float32."""
    if not rows_list:
        return np.full((1, height, width), np.nan, dtype=np.float32)

    ys = np.concatenate(rows_list).astype(np.int64, copy=False)
    xs = np.concatenate(cols_list).astype(np.int64, copy=False)
    subs = np.concatenate(subs_list).astype(np.float32, copy=False)
    if ys.size == 0:
        return np.full((1, height, width), np.nan, dtype=np.float32)

    pix = ys * int(width) + xs
    order = np.lexsort((subs, pix))
    pix = pix[order]
    subs = subs[order]

    first = np.empty(pix.shape[0], dtype=bool)
    first[0] = True
    first[1:] = pix[1:] != pix[:-1]
    start = np.nonzero(first)[0]
    counts = np.diff(np.r_[start, pix.shape[0]])
    rank = np.arange(pix.shape[0], dtype=np.int64) - np.repeat(start, counts)
    k_max = max(1, int(rank.max()) + 1)

    packed = np.full((k_max, height * width), np.nan, dtype=np.float32)
    packed[rank, pix] = subs
    return packed.reshape(k_max, height, width)


def detect_air_papyrus_crossings(
    slab_dhw: np.ndarray,
    *,
    t_sheet: float = 100.0,
    t_air: float = 92.0,
    n_air: int = 2,
    sigma_lat: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect sub-voxel `air -> papyrus` and `papyrus -> air` crossings in a `(D, H, W)` slab.

    Smooths each depth plane with a 2D Gaussian of width `sigma_lat`, then flags plane `k`
    where `G[k - 1] < t_sheet <= G[k]` and all `j in 1..n_air` satisfy `G[k - j] < t_air`.
    Returns `(up_crossings_khw, dn_crossings_khw)` sorted ascending in depth and NaN-padded.
    """
    slab = np.asarray(slab_dhw)
    if slab.ndim != 3:
        raise ValueError(f"slab_dhw must be 3D (D, H, W), got shape {slab.shape}")

    d, h, w = slab.shape
    if d < 2 or h == 0 or w == 0:
        empty = np.full((1, h, w), np.nan, dtype=np.float32)
        return empty, empty.copy()

    n_air_i = max(0, int(n_air))
    min_k = max(1, n_air_i)
    sig = float(sigma_lat)

    # Rolling buffer of at most (n_air_i + 2) smoothed 2D planes keeps RAM bounded on tall lateral slabs
    buf: dict[int, np.ndarray] = {}
    up_ys: list[np.ndarray] = []
    up_xs: list[np.ndarray] = []
    up_ss: list[np.ndarray] = []

    dn_ys: list[np.ndarray] = []
    dn_xs: list[np.ndarray] = []
    dn_ss: list[np.ndarray] = []

    for k in range(d):
        plane = np.asarray(slab[k], dtype=np.float32)
        buf[k] = ndi.gaussian_filter(plane, sig, mode="nearest") if sig > 0.0 else plane

        if k >= 1:
            a = buf[k - 1]
            b = buf[k]

            if k >= min_k:
                c_up = (a < t_sheet) & (b >= t_sheet)
                for j in range(1, n_air_i + 1):
                    c_up &= buf[k - j] < t_air
                if np.any(c_up):
                    yy, xx = np.nonzero(c_up)
                    frac = np.clip((t_sheet - a[yy, xx]) / np.maximum(b[yy, xx] - a[yy, xx], 1e-3), 0.0, 1.0)
                    up_ys.append(yy)
                    up_xs.append(xx)
                    up_ss.append(((k - 1) + frac).astype(np.float32))

            c_dn = (a >= t_sheet) & (b < t_sheet)
            if np.any(c_dn):
                yy, xx = np.nonzero(c_dn)
                frac = np.clip((a[yy, xx] - t_sheet) / np.maximum(a[yy, xx] - b[yy, xx], 1e-3), 0.0, 1.0)
                dn_ys.append(yy)
                dn_xs.append(xx)
                dn_ss.append(((k - 1) + frac).astype(np.float32))

        stale_k = k - n_air_i - 1
        if stale_k in buf:
            del buf[stale_k]

    up_khw = _pack_plane_crossings(up_ys, up_xs, up_ss, h, w)
    dn_khw = _pack_plane_crossings(dn_ys, dn_xs, dn_ss, h, w)
    return up_khw, dn_khw


_NEIGHBORS_8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _peel_single_face_with_slots(
    crossings_khw: np.ndarray,
    seed_yxk: tuple[int, int, float],
    *,
    tol: float = 2.0,
    allow_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Internal helper returning `(height_hw, reached_mask, slot_hw)`."""
    arr = np.asarray(crossings_khw, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"crossings_khw must be 3D (K, H, W), got shape {arr.shape}")

    k_dim, h, w = arr.shape
    sy, sx, sk = int(seed_yxk[0]), int(seed_yxk[1]), float(seed_yxk[2])
    if not (0 <= sy < h and 0 <= sx < w):
        raise ValueError(f"seed_yxk ({sy}, {sx}) out of bounds for grid ({h}, {w})")

    height_flat = np.full(h * w, np.nan, dtype=np.float32)
    reached_flat = np.zeros(h * w, dtype=bool)
    slot_flat = np.full(h * w, -1, dtype=np.int16)

    if k_dim == 0 or not np.isfinite(sk):
        return height_flat.reshape(h, w), reached_flat.reshape(h, w), slot_flat.reshape(h, w)

    if allow_mask is not None:
        allow_arr = np.asarray(allow_mask, dtype=bool)
        if allow_arr.shape != (h, w):
            raise ValueError(f"allow_mask shape {allow_arr.shape} != {(h, w)}")
        allow_flat = allow_arr.ravel()
    else:
        allow_flat = np.ones(h * w, dtype=bool)

    seed_p = sy * w + sx
    if not allow_flat[seed_p]:
        return height_flat.reshape(h, w), reached_flat.reshape(h, w), slot_flat.reshape(h, w)

    x_flat = arr.reshape(k_dim, h * w).T  # (H*W, K)
    seed_col = x_flat[seed_p]
    finite_seed = np.isfinite(seed_col)
    if not np.any(finite_seed):
        return height_flat.reshape(h, w), reached_flat.reshape(h, w), slot_flat.reshape(h, w)

    diffs_seed = np.where(finite_seed, np.abs(seed_col - sk), np.inf)
    j0 = int(np.argmin(diffs_seed))
    if float(diffs_seed[j0]) > max(float(tol), 2.5):
        return height_flat.reshape(h, w), reached_flat.reshape(h, w), slot_flat.reshape(h, w)

    height_flat[seed_p] = x_flat[seed_p, j0]
    reached_flat[seed_p] = True
    slot_flat[seed_p] = j0
    front = np.array([seed_p], dtype=np.int64)
    tol_f = float(tol)

    while front.size > 0:
        fy, fx = np.divmod(front, w)
        cand_chunks: list[np.ndarray] = []
        for dy, dx in _NEIGHBORS_8:
            yy = fy + dy
            xx = fx + dx
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            if np.any(ok):
                cand_chunks.append(yy[ok] * w + xx[ok])
        if not cand_chunks:
            break
        cand = np.unique(np.concatenate(cand_chunks))
        cand = cand[(~reached_flat[cand]) & allow_flat[cand]]
        if cand.size == 0:
            break

        cy, cx = np.divmod(cand, w)
        acc = np.zeros(cand.size, dtype=np.float32)
        cnt = np.zeros(cand.size, dtype=np.float32)
        for dy, dx in _NEIGHBORS_8:
            yy = cy + dy
            xx = cx + dx
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            if not np.any(ok):
                continue
            nbr_p = yy[ok] * w + xx[ok]
            nbr_r = reached_flat[nbr_p]
            if not np.any(nbr_r):
                continue
            ok_idx = np.nonzero(ok)[0][nbr_r]
            acc[ok_idx] += height_flat[nbr_p[nbr_r]]
            cnt[ok_idx] += 1.0

        has_pred = cnt > 0.0
        if not np.any(has_pred):
            break
        cand = cand[has_pred]
        pred = acc[has_pred] / cnt[has_pred]

        c_vals = x_flat[cand]
        d = np.abs(c_vals - pred[:, None])
        d = np.where(np.isfinite(c_vals), d, np.inf)
        best_j = np.argmin(d, axis=1)
        best_d = d[np.arange(cand.size), best_j]
        accept = best_d <= tol_f
        if not np.any(accept):
            break

        new_p = cand[accept]
        new_j = best_j[accept]
        height_flat[new_p] = x_flat[new_p, new_j]
        reached_flat[new_p] = True
        slot_flat[new_p] = new_j.astype(np.int16)
        front = new_p

    return height_flat.reshape(h, w), reached_flat.reshape(h, w), slot_flat.reshape(h, w)


def peel_single_face(
    crossings_khw: np.ndarray,
    seed_yxk: tuple[int, int, float],
    *,
    tol: float = 2.0,
    allow_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Peel one continuous `air -> papyrus` recto face via 8-connected BFS matching.

    Returns `(height_hw, reached_mask)` where unreached pixels in `height_hw` are `NaN`.
    """
    height_hw, reached_mask, _ = _peel_single_face_with_slots(
        crossings_khw,
        seed_yxk,
        tol=tol,
        allow_mask=allow_mask,
    )
    return height_hw, reached_mask


class _FetchBoxAdapter:
    """Wrap a duck-typed reader exposing `.shape` and `.fetch_box(z0, z1, y0, y1, x0, x1)`."""

    def __init__(self, reader: Any) -> None:
        self.reader = reader
        self.shape = tuple(int(s) for s in reader.shape)

    def __getitem__(self, key: tuple[slice, slice, slice]) -> np.ndarray:
        if not isinstance(key, tuple) or len(key) != 3:
            raise TypeError(f"Expected 3D slice tuple, got {key!r}")
        sz, sy, sx = key
        z0, z1, zs = sz.indices(self.shape[0])
        y0, y1, ys = sy.indices(self.shape[1])
        x0, x1, xs = sx.indices(self.shape[2])
        box = np.asarray(self.reader.fetch_box(int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)))
        if zs != 1 or ys != 1 or xs != 1:
            return box[::zs, ::ys, ::xs]
        return box


def _resolve_ct_volume(ct_source: Any) -> tuple[Any, tuple[int, int, int]]:
    """Resolve `ct_source` into a sliceable 3D ZYX volume object without eager Zarr import."""
    if isinstance(ct_source, np.ndarray):
        if ct_source.ndim != 3:
            raise ValueError(f"Expected 3D ZYX array, got shape {ct_source.shape}")
        return ct_source, tuple(int(s) for s in ct_source.shape)

    if isinstance(ct_source, (str, Path)):
        import zarr

        arr = zarr.open(str(ct_source), mode="r")
        if hasattr(arr, "shape") and len(arr.shape) == 3:
            return arr, tuple(int(s) for s in arr.shape)
        if "0" in arr:
            arr0 = arr["0"]
            return arr0, tuple(int(s) for s in arr0.shape)
        raise ValueError(f"Could not resolve 3D Zarr array from {ct_source}")

    if hasattr(ct_source, "shape") and callable(getattr(ct_source, "fetch_box", None)):
        shape = tuple(int(s) for s in ct_source.shape)
        if len(shape) != 3:
            raise ValueError(f"Expected 3D ZYX source, got shape {shape}")
        return _FetchBoxAdapter(ct_source), shape

    if hasattr(ct_source, "shape") and hasattr(ct_source, "__getitem__"):
        shape = tuple(int(s) for s in ct_source.shape)
        if len(shape) != 3:
            raise ValueError(f"Expected 3D ZYX source, got shape {shape}")
        return ct_source, shape

    raise TypeError(
        "ct_source must be a 3D numpy.ndarray, zarr.Array, path to Zarr store, "
        "or sliceable 3D reader with .shape and __getitem__/fetch_box"
    )


def _calibrate_thresholds_for_slab(slab: np.ndarray, cfg: AirGapConfig) -> tuple[float, float]:
    """Derive positive-affine-invariant `(t_sheet, t_air)` when `cfg.auto_calibrate_ct` is enabled."""
    if not cfg.auto_calibrate_ct:
        return float(cfg.t_sheet), float(cfg.t_air)

    if slab.size > 2_000_000:
        d, h, w = slab.shape
        sd = max(1, d // 16)
        sh = max(1, h // 128)
        sw = max(1, w // 128)
        sample_src = slab[::sd, ::sh, ::sw]
    else:
        sample_src = slab

    cal = calibrate_ct_gap_thresholds(
        sample_src,
        CTCalibrationConfig(),
        fallback_sheet_min=cfg.t_sheet,
        fallback_gap_drop=max(cfg.t_sheet - cfg.t_air, 1.0),
    )
    if not cal.calibrated or cal.span <= 1e-6:
        return float(cfg.t_sheet), float(cfg.t_air)

    # Anchor transitions cleanly between calibrated low-air (p10) and high-papyrus (p90) percentiles.
    t_air = float(cal.p_low + 0.45 * cal.span)
    t_sheet = float(cal.p_low + 0.55 * cal.span)
    if t_sheet <= t_air:
        t_sheet = t_air + max(1e-3, 0.05 * cal.span)
    return t_sheet, t_air


def _compute_radial_ring_mask(
    mid_plane: np.ndarray,
    radial_inner_frac: tuple[float, float] | None,
) -> np.ndarray | None:
    """Estimate optional scroll-ring allow mask only when a true exterior zero margin exists."""
    if radial_inner_frac is None:
        return None
    frac_lo, frac_hi = float(radial_inner_frac[0]), float(radial_inner_frac[1])
    if frac_lo <= 0.0 and frac_hi >= 1.0:
        return None

    h, w = mid_plane.shape
    if min(h, w) < 64:
        return None

    fg = np.isfinite(mid_plane) & (mid_plane > 0.0)
    fg_frac = float(fg.mean())
    # Only apply scroll-casing ring filter when there is a real dark/zero exterior around the scroll.
    if fg_frac < 0.05 or fg_frac > 0.90:
        return None

    border_fg = (
        float(fg[0, :].mean()) + float(fg[-1, :].mean()) + float(fg[:, 0].mean()) + float(fg[:, -1].mean())
    ) * 0.25
    if border_fg > 0.25:
        return None

    ys, xs = np.nonzero(fg)
    cy = float(ys.mean())
    cx = float(xs.mean())
    rad = np.hypot(ys - cy, xs - cx)
    r_outer = float(np.percentile(rad, 98.0))
    if r_outer < 16.0:
        return None

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r_norm = np.hypot(yy - cy, xx - cx) / r_outer
    ring = (r_norm >= frac_lo) & (r_norm <= frac_hi)
    return ring if np.any(ring) else None


def _compute_surface_normals_zyx(points_zyx: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute smooth `(3, H, W)` unit normals oriented toward decreasing depth (`air` side)."""
    _, h, w = points_zyx.shape
    normals = np.zeros((3, h, w), dtype=np.float32)
    if h < 2 or w < 2 or not np.any(valid):
        normals[0] = -1.0
        return normals

    pts = np.transpose(points_zyx, (1, 2, 0))  # (H, W, 3) ZYX
    qmask = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    rows, cols = np.nonzero(qmask)
    if rows.size == 0:
        normals[0] = -1.0
        return normals

    d1 = pts[rows + 1, cols + 1] - pts[rows, cols]
    d2 = pts[rows + 1, cols] - pts[rows, cols + 1]
    raw_n = np.cross(d1, d2)
    norms = np.linalg.norm(raw_n, axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-6
    q_n = np.zeros_like(raw_n, dtype=np.float32)
    q_n[ok] = (raw_n[ok] / norms[ok]).astype(np.float32)

    accum = np.zeros((h, w, 3), dtype=np.float32)
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        np.add.at(accum, (rows + dr, cols + dc), q_n)

    vnorm = np.linalg.norm(accum, axis=-1, keepdims=True)
    has_n = vnorm[..., 0] > 1e-6
    unit = np.zeros_like(accum, dtype=np.float32)
    unit[has_n] = accum[has_n] / vnorm[has_n]
    unit[~has_n] = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    return np.transpose(unit, (2, 0, 1)).astype(np.float32)


def _surface_area_cm2(points_zyx: np.ndarray, valid: np.ndarray, voxel_size_um: float) -> float:
    """Compute physical 3D surface area in cm^2 over valid quads of `(3, H, W)` points."""
    if points_zyx.shape[1] < 2 or points_zyx.shape[2] < 2:
        return 0.0
    qmask = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    if not np.any(qmask):
        return 0.0
    pts = np.transpose(points_zyx, (1, 2, 0))
    rows, cols = np.nonzero(qmask)
    p00 = pts[rows, cols]
    p01 = pts[rows, cols + 1]
    p11 = pts[rows + 1, cols + 1]
    p10 = pts[rows + 1, cols]
    a1 = 0.5 * np.linalg.norm(np.cross(p01 - p00, p11 - p00), axis=1)
    a2 = 0.5 * np.linalg.norm(np.cross(p11 - p00, p10 - p00), axis=1)
    area_vx2 = float(a1.sum() + a2.sum())
    vx_cm = float(voxel_size_um) * 1e-4
    return area_vx2 * (vx_cm * vx_cm)


def _evaluate_slab_surfaces(
    slab_zyx: np.ndarray,
    *,
    origin_zyx: tuple[int, int, int],
    axis: int,
    flip_depth: bool,
    cfg: AirGapConfig,
    slab_tag: str,
) -> list[tuple[AirGapCandidate, AirGapSurface]]:
    """Extract, score, and package peeled surfaces from one axis-oriented slab."""
    # Reorient slab so axis 0 is the crossing depth axis.
    if axis == 0:
        slab_dhw = slab_zyx
    elif axis == 1:
        slab_dhw = np.transpose(slab_zyx, (1, 0, 2))  # (Y, Z, X)
    else:
        slab_dhw = np.transpose(slab_zyx, (2, 0, 1))  # (X, Z, Y)

    if flip_depth:
        slab_dhw = slab_dhw[::-1]

    d, h_full, w_full = slab_dhw.shape
    stride = max(1, int(cfg.peel_stride))
    if d < max(4, cfg.n_air + 2) or (h_full // stride) < 2 or (w_full // stride) < 2:
        return []

    # Downsample laterally BEFORE Gaussian smoothing & crossing detection when stride >= 2
    # (keeps depth axis 1:1 so n_air >= 2 remains exact while avoiding stride^2 CPU cost).
    if stride > 1:
        slab_sub = slab_dhw[:, ::stride, ::stride]
        sigma_lat_eff = (float(cfg.sigma_lat) / float(stride)) if cfg.sigma_lat > 0.0 else 0.0
        peel_tol_eff = float(cfg.peel_tol_vx) * max(1.0, 0.75 * float(stride))
    else:
        slab_sub = slab_dhw
        sigma_lat_eff = float(cfg.sigma_lat)
        peel_tol_eff = float(cfg.peel_tol_vx)

    t_sheet, t_air = _calibrate_thresholds_for_slab(slab_sub, cfg)
    up_sub, _ = detect_air_papyrus_crossings(
        slab_sub,
        t_sheet=t_sheet,
        t_air=t_air,
        n_air=cfg.n_air,
        sigma_lat=sigma_lat_eff,
    )
    if not np.any(np.isfinite(up_sub)):
        return []

    allow_sub = _compute_radial_ring_mask(slab_sub[d // 2], cfg.radial_inner_frac) if axis == 0 else None
    _, hs, ws = up_sub.shape
    if hs < 2 or ws < 2:
        return []

    g_step = max(2, int(round(cfg.grid_seed_stride_px / stride)))
    gy, gx = np.meshgrid(
        np.arange(min(hs - 1, g_step // 2), hs, g_step),
        np.arange(min(ws - 1, g_step // 2), ws, g_step),
        indexing="ij",
    )
    seed_coords = list(zip(gy.ravel().tolist(), gx.ravel().tolist()))
    if not seed_coords:
        seed_coords = [(hs // 2, ws // 2)]

    results: list[tuple[AirGapCandidate, AirGapSurface]] = []
    oz, oy, ox = origin_zyx
    px_area_cm2 = max((stride * cfg.voxel_size_um * 1e-4) ** 2, 1e-12)
    min_px = max(9, int(round(cfg.min_area_cm2 / px_area_cm2 * 0.5)))
    min_px_fast = max(4, int(round(cfg.min_area_cm2 / px_area_cm2 * 0.2))) if cfg.min_area_cm2 > 0 else 4
    ys_s, xs_s = np.mgrid[0:hs, 0:ws].astype(np.float32)

    surf_idx = 0
    for sy, sx in seed_coords:
        while np.any(np.isfinite(up_sub[:, sy, sx])) and len(results) < cfg.max_surfaces_per_slab:
            finite_k = up_sub[:, sy, sx]
            k_seed = float(finite_k[np.isfinite(finite_k)][0])
            hm, reached, slot = _peel_single_face_with_slots(
                up_sub,
                (sy, sx, k_seed),
                tol=peel_tol_eff,
                allow_mask=allow_sub,
            )
            # Consume used crossings so subsequent seeds discover other lamellae
            r_ys, r_xs = np.nonzero(reached)
            if r_ys.size > 0:
                up_sub[slot[r_ys, r_xs], r_ys, r_xs] = np.nan

            n_reached = int(reached.sum())
            if n_reached < min_px_fast:
                continue

            # Map local (k_d, y_s, x_s) back to global ZYX coordinates
            k_local = np.where(reached, hm, np.nan)
            k_orig = (d - 1.0 - k_local) if flip_depth else k_local

            if axis == 0:
                pz = oz + k_orig
                py = oy + ys_s * stride
                px = ox + xs_s * stride
            elif axis == 1:
                pz = oz + ys_s * stride
                py = oy + k_orig
                px = ox + xs_s * stride
            else:
                pz = oz + ys_s * stride
                py = oy + xs_s * stride
                px = ox + k_orig

            points_zyx = np.stack([pz, py, px], axis=0).astype(np.float32)
            area_cm2 = _surface_area_cm2(points_zyx, reached, cfg.voxel_size_um)
            if area_cm2 < float(cfg.min_area_cm2):
                continue

            # Vectorized gap depth above face & papyrus intensity 1-3 voxels below face
            rk = np.rint(hm[r_ys, r_xs]).astype(np.int64)
            gap_depths = np.zeros(n_reached, dtype=np.float32)
            still_air = np.ones(n_reached, dtype=bool)
            max_probe = min(16, d)
            for step_up in range(1, max_probe + 1):
                ku = rk - step_up
                in_b = still_air & (ku >= 0)
                if not np.any(in_b):
                    break
                is_air = np.zeros(n_reached, dtype=bool)
                is_air[in_b] = slab_sub[ku[in_b], r_ys[in_b], r_xs[in_b]] < t_air
                gap_depths[is_air] += 1.0
                still_air &= is_air

            pap_acc = np.zeros(n_reached, dtype=np.float32)
            for step_dn in range(1, 4):
                kd = np.minimum(d - 1, rk + step_dn)
                pap_acc += slab_sub[kd, r_ys, r_xs]
            pap_vals = pap_acc * (1.0 / 3.0)

            gap_p50 = float(np.median(gap_depths))
            open_air_frac = float(np.mean(gap_depths >= max(int(cfg.n_air) + 1, 3)))
            if int(cfg.n_air) <= 2 and open_air_frac == 0.0:
                open_air_frac = float(np.mean(gap_depths >= max(int(cfg.n_air), 1)))
            mean_pap = float(np.mean(pap_vals))

            # Roughness from local depth variance
            med_h = ndi.median_filter(np.where(reached, hm, float(np.nanmedian(hm))), size=3)
            roughness = float(np.std(hm[reached] - med_h[reached])) if n_reached > 4 else 0.0

            cleanliness = float(
                (0.45 * open_air_frac + 0.35 * np.exp(-roughness) + 0.20 * min(mean_pap / max(t_sheet, 1.0), 2.0) * 0.5)
                * np.log1p(area_cm2 * 10.0)
            )

            vz = pz[reached]
            vy = py[reached]
            vx = px[reached]
            bbox_zyx = (
                int(np.floor(vz.min())),
                int(np.ceil(vz.max())) + 1,
                int(np.floor(vy.min())),
                int(np.ceil(vy.max())) + 1,
                int(np.floor(vx.min())),
                int(np.ceil(vx.max())) + 1,
            )
            center_xyz = (float(vx.mean()), float(vy.mean()), float(vz.mean()))
            seed_z = float(oz + ((d - 1.0 - hm[sy, sx]) if flip_depth else hm[sy, sx])) if axis == 0 else float(oz + sy * stride)
            seed_y = float(oy + sy * stride) if axis == 0 else (float(oy + ((d - 1.0 - hm[sy, sx]) if flip_depth else hm[sy, sx])) if axis == 1 else float(oy + sy * stride))
            seed_x = float(ox + sx * stride) if axis in (0, 1) else float(ox + ((d - 1.0 - hm[sy, sx]) if flip_depth else hm[sy, sx]))

            cand = AirGapCandidate(
                candidate_id=f"{slab_tag}_ax{axis}_{'rev' if flip_depth else 'fwd'}_{surf_idx:03d}",
                bbox_zyx=bbox_zyx,
                center_xyz=center_xyz,
                area_cm2=round(area_cm2, 6),
                open_air_fraction=round(open_air_frac, 4),
                mean_papyrus_ct=round(mean_pap, 3),
                gap_depth_p50_vx=round(gap_p50, 2),
                cleanliness_score=round(cleanliness, 4),
                seed_xyz=(round(seed_x, 2), round(seed_y, 2), round(seed_z, 2)),
            )

            normals_zyx = _compute_surface_normals_zyx(points_zyx, reached)
            if axis == 0:
                sign_dir = 1.0 if flip_depth else -1.0
                if float(np.mean(normals_zyx[0, reached]) * sign_dir) < 0.0:
                    normals_zyx = -normals_zyx
            elif axis == 1:
                sign_dir = 1.0 if flip_depth else -1.0
                if float(np.mean(normals_zyx[1, reached]) * sign_dir) < 0.0:
                    normals_zyx = -normals_zyx
            else:
                sign_dir = 1.0 if flip_depth else -1.0
                if float(np.mean(normals_zyx[2, reached]) * sign_dir) < 0.0:
                    normals_zyx = -normals_zyx

            surf = AirGapSurface(
                candidate=cand,
                points_zyx=points_zyx,
                normals_zyx=normals_zyx,
                valid=reached.copy(),
                support=reached.copy(),
                crossings_k=up_sub.copy(),
            )
            results.append((cand, surf))
            surf_idx += 1

    return results


def _deduplicate_candidates(
    candidates_with_normals: list[tuple[AirGapCandidate, np.ndarray]] | list[AirGapCandidate],
    dedup_dist_vx: float,
) -> list[AirGapCandidate]:
    """Spatially deduplicate overlapping detections of the SAME sheet face.

    Two detections are merged only if they lie on the same physical lamella
    (normal separation `<= 3.5 vx` and center/box overlap), never merging
    distinct adjacent wraps separated along the normal (e.g. 6-14 vx apart).
    """
    if not candidates_with_normals:
        return []
    items: list[tuple[AirGapCandidate, np.ndarray | None]] = []
    for entry in candidates_with_normals:
        if isinstance(entry, tuple):
            items.append((entry[0], entry[1]))
        else:
            items.append((entry, None))

    ordered = sorted(items, key=lambda pair: (pair[0].cleanliness_score, pair[0].area_cm2), reverse=True)
    kept: list[tuple[AirGapCandidate, np.ndarray | None]] = []
    dist2 = float(dedup_dist_vx) ** 2
    for cand, nrm in ordered:
        c_xyz = np.asarray(cand.center_xyz, dtype=np.float64)
        duplicate = False
        for prev, prev_nrm in kept:
            p_xyz = np.asarray(prev.center_xyz, dtype=np.float64)
            diff = c_xyz - p_xyz
            d2 = float(np.dot(diff, diff))
            if nrm is not None and prev_nrm is not None and abs(float(np.dot(nrm, prev_nrm))) > 0.7:
                dn = abs(float(np.dot(diff, prev_nrm)))
                lat = math.sqrt(max(0.0, d2 - dn * dn))
                # Same sheet only if normal gap <= 3.5 vx and centers/boxes overlap laterally
                pb = prev.bbox_zyx
                cb = cand.bbox_zyx
                box_ovl = (
                    min(pb[1], cb[1]) > max(pb[0], cb[0])
                    and min(pb[3], cb[3]) > max(pb[2], cb[2])
                    and min(pb[5], cb[5]) > max(pb[4], cb[4])
                )
                if dn <= 3.5 and (lat <= float(dedup_dist_vx) or box_ovl):
                    duplicate = True
                    break
            elif d2 <= min(dist2, 16.0):
                duplicate = True
                break
        if not duplicate:
            kept.append((cand, nrm))
    return [c for c, _ in kept]


def _tile_spans(total: int, span: int, overlap: int) -> list[tuple[int, int]]:
    """Build bounded `[lo, hi)` windows covering `0..total` with overlap."""
    if total <= span:
        return [(0, total)]
    step = max(1, span - overlap)
    ranges: list[tuple[int, int]] = []
    pos = 0
    while pos < total:
        hi = min(total, pos + span)
        lo = max(0, hi - span)
        if (lo, hi) not in ranges:
            ranges.append((lo, hi))
        if hi >= total:
            break
        pos += step
    return ranges


def scan_air_gap_census(
    ct_source: Any,
    *,
    cfg: AirGapConfig | None = None,
    z_slices: list[int] | None = None,
) -> list[AirGapCandidate]:
    """Scan bounded slabs of a 3D CT source for clean `air -> papyrus` faces without masks.

    Scans `axis=0` (Z-depth) slabs for thin/horizontal geometries and, when `dz >= 512`
    (or `cfg.lateral_scan=True`), also scans tall lateral slabs along `axis=1` (Y-depth)
    and `axis=2` (X-depth) so vertical cylindrical scroll faces exceeding `min_area_cm2`
    (e.g. `4.0 cm²`) are captured with 1-voxel depth resolution. Lazy-imports `zarr` only
    if a Zarr path/store is passed. Returns candidates sorted descending by `cleanliness_score`.
    """
    cfg = cfg or AirGapConfig()
    vol, shape = _resolve_ct_volume(ct_source)
    dz, dy, dx = shape
    slab_d = max(8, min(int(cfg.slab_depth_vx), dz))

    if z_slices is None:
        if dz <= slab_d * 2:
            z_ranges = [(0, dz)]
        else:
            step_z = max(slab_d // 2, (dz - slab_d) // 5)
            starts = list(range(0, max(1, dz - slab_d + 1), step_z))
            if starts[-1] != dz - slab_d:
                starts.append(dz - slab_d)
            z_ranges = [(z0, z0 + slab_d) for z0 in starts]
    else:
        half_z = slab_d // 2
        z_ranges = []
        for zc in z_slices:
            z0 = max(0, min(dz - 1, int(zc)) - half_z)
            z1 = min(dz, z0 + slab_d)
            z0 = max(0, z1 - slab_d)
            if (z0, z1) not in z_ranges:
                z_ranges.append((z0, z1))

    do_lateral = bool(cfg.lateral_scan) if cfg.lateral_scan is not None else (dz >= 512)
    lat_span = max(128, int(cfg.lateral_span_vx))
    tile_hw = max(1024, lat_span) if cfg.min_area_cm2 >= 1.0 else 1024
    all_candidates: list[tuple[AirGapCandidate, np.ndarray]] = []

    def _mean_norm_xyz(surf: AirGapSurface) -> np.ndarray:
        n_zyx = surf.normals_zyx[:, surf.valid].mean(axis=1)
        n_xyz = n_zyx[::-1].astype(np.float64)
        nm = float(np.linalg.norm(n_xyz))
        return (n_xyz / nm) if nm > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # 0. Full-depth lateral scanning for bounded ROI volumes (avoids 112-vx clipping of curved wraps)
    if cfg.full_depth_axes and max(dz, dy, dx) <= 1850 and (dz * dy * dx) <= 4_000_000_000:
        full_box = np.asarray(vol[0:dz, 0:dy, 0:dx])
        if full_box.size > 0 and float(np.max(full_box)) > 0.0:
            for ax, tag_pref in ((1, "full_y"), (2, "full_x")):
                for flp in (False, True):
                    found_full = _evaluate_slab_surfaces(
                        full_box,
                        origin_zyx=(0, 0, 0),
                        axis=ax,
                        flip_depth=flp,
                        cfg=cfg,
                        slab_tag=tag_pref,
                    )
                    all_candidates.extend((c, _mean_norm_xyz(s)) for c, s in found_full)
            if dz <= 256 or cfg.min_area_cm2 < 1.0 or z_slices is not None:
                for idx_z, (z0, z1) in enumerate(z_ranges):
                    slab_z = full_box[z0:z1, 0:dy, 0:dx]
                    if slab_z.size == 0 or float(np.max(slab_z)) <= 0.0:
                        continue
                    found_z = _evaluate_slab_surfaces(
                        slab_z,
                        origin_zyx=(int(z0), 0, 0),
                        axis=0,
                        flip_depth=False,
                        cfg=cfg,
                        slab_tag=f"full_z{z0}_{z1}_{idx_z}",
                    )
                    all_candidates.extend((c, _mean_norm_xyz(s)) for c, s in found_z)
        del full_box
        return _deduplicate_candidates(all_candidates, cfg.dedup_dist_vx)

    # 1. Z-normal scanning (always active for thin/flat volumes and local boxes)
    if dz <= 256 or not do_lateral or cfg.min_area_cm2 < 1.0 or z_slices is not None:
        y_ranges_z = _tile_spans(dy, tile_hw, 64)
        x_ranges_z = _tile_spans(dx, tile_hw, 64)
        for idx_z, (z0, z1) in enumerate(z_ranges):
            for y0, y1 in y_ranges_z:
                for x0, x1 in x_ranges_z:
                    slab = np.asarray(vol[z0:z1, y0:y1, x0:x1])
                    if slab.size == 0 or float(np.max(slab)) <= 0.0:
                        continue
                    tag = f"z{z0}_{z1}_y{y0}_x{x0}_{idx_z}"
                    origin = (int(z0), int(y0), int(x0))

                    found_z = _evaluate_slab_surfaces(
                        slab,
                        origin_zyx=origin,
                        axis=0,
                        flip_depth=False,
                        cfg=cfg,
                        slab_tag=tag,
                    )
                    all_candidates.extend((c, _mean_norm_xyz(s)) for c, s in found_z)

                    # On compact volumes (< 512 in Z), fall back to Y/X normals if Z had no faces
                    if not found_z and not do_lateral:
                        for ax in (1, 2):
                            for flp in (False, True):
                                found_ax = _evaluate_slab_surfaces(
                                    slab,
                                    origin_zyx=origin,
                                    axis=ax,
                                    flip_depth=flp,
                                    cfg=cfg,
                                    slab_tag=tag,
                                )
                                all_candidates.extend((c, _mean_norm_xyz(s)) for c, s in found_ax)

    # 2. Tall lateral slab scanning along Y (axis=1) and X (axis=2) for cylindrical Z-axis scrolls
    if do_lateral:
        if z_slices is None:
            tall_z_ranges = _tile_spans(dz, lat_span, min(128, lat_span // 4))
        else:
            half_tall = lat_span // 2
            tall_z_ranges = []
            for zc in z_slices:
                z0 = max(0, min(dz - 1, int(zc)) - half_tall)
                z1 = min(dz, z0 + lat_span)
                z0 = max(0, z1 - lat_span)
                if (z0, z1) not in tall_z_ranges:
                    tall_z_ranges.append((z0, z1))

        lat_d_y = max(16, min(int(cfg.lateral_slab_depth_vx), dy))
        lat_d_x = max(16, min(int(cfg.lateral_slab_depth_vx), dx))
        y_depth_ranges = _tile_spans(dy, lat_d_y, max(8, lat_d_y // 8))
        x_depth_ranges = _tile_spans(dx, lat_d_x, max(8, lat_d_x // 8))
        x_wide_ranges = _tile_spans(dx, lat_span, min(128, lat_span // 4))
        y_wide_ranges = _tile_spans(dy, lat_span, min(128, lat_span // 4))

        for idx_z, (z0, z1) in enumerate(tall_z_ranges):
            # Axis 1: Y-depth slabs (Y x Z x X)
            for y0, y1 in y_depth_ranges:
                for x0, x1 in x_wide_ranges:
                    slab = np.asarray(vol[z0:z1, y0:y1, x0:x1])
                    if slab.size == 0 or float(np.max(slab)) <= 0.0:
                        continue
                    tag = f"laty_z{z0}_{z1}_y{y0}_{y1}_x{x0}_{idx_z}"
                    origin = (int(z0), int(y0), int(x0))
                    for flp in (False, True):
                        found_y = _evaluate_slab_surfaces(
                            slab,
                            origin_zyx=origin,
                            axis=1,
                            flip_depth=flp,
                            cfg=cfg,
                            slab_tag=tag,
                        )
                        all_candidates.extend((c, _mean_norm_xyz(s)) for c, s in found_y)

            # Axis 2: X-depth slabs (X x Z x Y)
            for x0, x1 in x_depth_ranges:
                for y0, y1 in y_wide_ranges:
                    slab = np.asarray(vol[z0:z1, y0:y1, x0:x1])
                    if slab.size == 0 or float(np.max(slab)) <= 0.0:
                        continue
                    tag = f"latx_z{z0}_{z1}_y{y0}_x{x0}_{x1}_{idx_z}"
                    origin = (int(z0), int(y0), int(x0))
                    for flp in (False, True):
                        found_x = _evaluate_slab_surfaces(
                            slab,
                            origin_zyx=origin,
                            axis=2,
                            flip_depth=flp,
                            cfg=cfg,
                            slab_tag=tag,
                        )
                        all_candidates.extend((c, _mean_norm_xyz(s)) for c, s in found_x)

    return _deduplicate_candidates(all_candidates, cfg.dedup_dist_vx)


def extract_air_gap_surface(
    ct_source: Any,
    candidate: AirGapCandidate,
    *,
    cfg: AirGapConfig | None = None,
    pad_vx: int = 8,
) -> AirGapSurface:
    """Materialize the `AirGapSurface` for a specific `AirGapCandidate` bounding box."""
    cfg = cfg or AirGapConfig()
    vol, (dz, dy, dx) = _resolve_ct_volume(ct_source)
    z0, z1, y0, y1, x0, x1 = candidate.bbox_zyx
    bz0 = max(0, int(z0) - pad_vx)
    bz1 = min(dz, int(z1) + pad_vx)
    by0 = max(0, int(y0) - pad_vx)
    by1 = min(dy, int(y1) + pad_vx)
    bx0 = max(0, int(x0) - pad_vx)
    bx1 = min(dx, int(x1) + pad_vx)

    slab = np.asarray(vol[bz0:bz1, by0:by1, bx0:bx1])
    local_cfg = AirGapConfig(
        t_sheet=cfg.t_sheet,
        t_air=cfg.t_air,
        n_air=cfg.n_air,
        auto_calibrate_ct=cfg.auto_calibrate_ct,
        sigma_lat=cfg.sigma_lat,
        peel_stride=cfg.peel_stride,
        peel_tol_vx=cfg.peel_tol_vx,
        min_area_cm2=0.0,
        voxel_size_um=cfg.voxel_size_um,
        radial_inner_frac=(0.0, 1.0),
        max_cached_chunks=cfg.max_cached_chunks,
    )

    orient_order: list[tuple[int, bool]] = [(0, False), (0, True), (1, False), (1, True), (2, False), (2, True)]
    m_id = re.search(r"_ax([012])_(fwd|rev)_", candidate.candidate_id)
    if m_id is not None:
        hint = (int(m_id.group(1)), m_id.group(2) == "rev")
        orient_order = [hint] + [o for o in orient_order if o != hint]

    best_pair: tuple[AirGapCandidate, AirGapSurface] | None = None
    cx, cy, cz = candidate.center_xyz
    best_d2 = float("inf")
    for idx_o, (ax, flp) in enumerate(orient_order):
        pairs = _evaluate_slab_surfaces(
            slab,
            origin_zyx=(bz0, by0, bx0),
            axis=ax,
            flip_depth=flp,
            cfg=local_cfg,
            slab_tag=candidate.candidate_id,
        )
        for c_i, s_i in pairs:
            d2 = (
                (c_i.center_xyz[0] - cx) ** 2
                + (c_i.center_xyz[1] - cy) ** 2
                + (c_i.center_xyz[2] - cz) ** 2
            )
            if d2 < best_d2:
                best_d2 = d2
                best_pair = (c_i, s_i)
        if best_pair is not None and (idx_o == 0 or (ax == 0 and not flp)):
            break

    if best_pair is None:
        raise ValueError(f"Failed to materialize surface for candidate {candidate.candidate_id}")
    return best_pair[1]
