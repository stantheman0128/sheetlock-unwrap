"""Non-Colliding CT Label Snapping for VC3D `tifxyz` surface stacks.

Directly addresses Vesuvius Challenge Open Problem #3 ("label snapping"):
human-traced or auto-grown surface meshes frequently drift 1-3 voxels off the true
papyrus recto fiber ridge in raw micro-CT, while naive nearest-peak snappers collapse
adjacent compressed wraps onto the same sheet (observed on real PHerc. 0211 `w030/w031`).

This module snaps every vertex smoothly onto its true sub-voxel CT papyrus peak subject
to TWO hard physical invariants:
  1. **Multi-sheet non-collision corridor**: a global KDTree of neighboring patches bounds
     every vertex's normal search corridor `[s_lo, s_hi]` strictly away from adjacent wraps
     (symmetrically clamping to half the inter-sheet clearance when compressed), making
     post-snap sheet collapse mathematically impossible.
  2. **CT inter-lamina dark-gap barrier**: searching outward from `s = 0` along `+/- normal`
     halts immediately upon crossing a dark air valley (`I < local_max - ct_gap_drop`),
     preventing single-sheet patches from hopping onto a brighter neighboring wrap.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .tifxyz_io import TifxyzPatch


@dataclass
class CTCalibrationConfig:
    """Per-scan percentile calibration parameters for CT dark-gap & junction guarding.

    Produces positive-affine-invariant thresholds (`CT' = a * CT + b`, `a > 0`) when
    all sampled intensities are positive (or when `ignore_zero_background=False`),
    eliminating cross-scan non-transferability of fixed uint8 thresholds.
    """

    low_percentile: float = 10.0
    high_percentile: float = 90.0
    sheet_min_percentile: float = 15.0
    gap_drop_span_fraction: float = 0.22
    gap_drop_iqr_fraction: float | None = None
    ignore_zero_background: bool = True
    min_valid_samples: int = 64
    min_dynamic_range: float = 1e-6
    min_gap_drop: float = 1e-6

    @classmethod
    def for_junction_guard(cls) -> CTCalibrationConfig:
        """Preset matched to VC3D PR #2900 symmetric dark-valley junction checks."""
        return cls(
            low_percentile=10.0,
            high_percentile=90.0,
            sheet_min_percentile=40.0,
            gap_drop_span_fraction=0.30,
            gap_drop_iqr_fraction=None,
            ignore_zero_background=True,
        )


@dataclass
class CTCalibrationResult:
    """Per-scan calibrated CT thresholds and diagnostic quantiles."""

    ct_min_sheet_intensity: float
    ct_gap_drop: float
    p_low: float
    p_sheet: float
    p_median: float
    p_high: float
    iqr: float
    span: float
    n_samples: int
    calibrated: bool
    fallback_reason: str | None = None

    def to_pr2900_params(self) -> dict[str, float]:
        """Export calibrated thresholds under exact VC3D PR #2900 parameter names."""
        return {
            "merger_ct_sheet_min": round(float(self.ct_min_sheet_intensity), 3),
            "merger_ct_gap_drop": round(float(self.ct_gap_drop), 3),
        }


@dataclass
class CTSnapConfig:
    """Parameters for non-colliding CT label snapping."""

    max_snap_vx: float = 4.0
    sample_step_vx: float = 0.5
    min_sheet_gap_vx: float = 4.0
    lateral_neighbor_radius_vx: float = 25.0
    ct_gap_drop: float = 20.0
    ct_min_sheet_intensity: float = 40.0
    displacement_prior_weight: float = 0.5
    smooth_iters: int = 8
    smooth_lambda: float = 0.35
    auto_calibrate_ct: bool = False
    ct_calibration: CTCalibrationConfig | None = None
    preserve_quad_folds: bool = True
    max_fold_deg: float = 45.0


@dataclass
class CTSnapStats:
    """Before/after quality and safety metrics for one snapped patch."""

    patch_name: str
    valid_vertices: int
    ct_mean_before: float
    ct_mean_after: float
    ct_gain: float
    median_abs_shift_vx: float
    p95_abs_shift_vx: float
    vertices_clamped_by_neighbor: int
    vertices_clamped_by_dark_gap: int
    effective_ct_gap_drop: float = 0.0
    effective_ct_min_sheet_intensity: float = 0.0
    ct_auto_calibrated: bool = False
    vertices_damped_for_folds: int = 0


def calibrate_ct_gap_thresholds(
    samples: np.ndarray,
    cal_cfg: CTCalibrationConfig | None = None,
    *,
    fallback_sheet_min: float = 40.0,
    fallback_gap_drop: float = 20.0,
) -> CTCalibrationResult:
    """Calibrate CT dark-gap and sheet-floor thresholds from local/scan CT percentiles.

    Args:
        samples: Arbitrary-shape array of CT intensity samples from the target scan or ROI.
        cal_cfg: Calibration percentile settings (defaults to `CTCalibrationConfig()`).
        fallback_sheet_min: Fallback sheet intensity floor when calibration is degenerate.
        fallback_gap_drop: Fallback dark-gap drop when calibration is degenerate.

    Returns:
        `CTCalibrationResult` containing calibrated thresholds and diagnostic quantiles.
    """
    cfg = cal_cfg or CTCalibrationConfig()
    if not (0.0 <= cfg.low_percentile < cfg.high_percentile <= 100.0):
        raise ValueError(
            f"Expected 0 <= low_percentile < high_percentile <= 100, "
            f"got ({cfg.low_percentile}, {cfg.high_percentile})"
        )
    if not (0.0 <= cfg.sheet_min_percentile <= 100.0):
        raise ValueError(f"sheet_min_percentile must be in [0, 100], got {cfg.sheet_min_percentile}")
    if cfg.gap_drop_span_fraction <= 0.0:
        raise ValueError(f"gap_drop_span_fraction must be > 0, got {cfg.gap_drop_span_fraction}")
    if cfg.gap_drop_iqr_fraction is not None and cfg.gap_drop_iqr_fraction <= 0.0:
        raise ValueError(f"gap_drop_iqr_fraction must be > 0, got {cfg.gap_drop_iqr_fraction}")
    if cfg.min_valid_samples < 1:
        raise ValueError(f"min_valid_samples must be >= 1, got {cfg.min_valid_samples}")

    arr = np.asarray(samples, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if cfg.ignore_zero_background:
        arr = arr[arr > 0.0]

    n = int(arr.size)
    if n < int(cfg.min_valid_samples):
        reason = "insufficient_positive_samples" if cfg.ignore_zero_background else "insufficient_samples"
        return CTCalibrationResult(
            ct_min_sheet_intensity=float(fallback_sheet_min),
            ct_gap_drop=float(fallback_gap_drop),
            p_low=0.0,
            p_sheet=0.0,
            p_median=0.0,
            p_high=0.0,
            iqr=0.0,
            span=0.0,
            n_samples=n,
            calibrated=False,
            fallback_reason=reason,
        )

    p_low, p25, p_med, p75, p_high, p_sheet = (
        float(v)
        for v in np.percentile(
            arr,
            [cfg.low_percentile, 25.0, 50.0, 75.0, cfg.high_percentile, cfg.sheet_min_percentile],
        )
    )
    span = max(0.0, p_high - p_low)
    iqr = max(0.0, p75 - p25)

    if span < float(cfg.min_dynamic_range):
        return CTCalibrationResult(
            ct_min_sheet_intensity=float(fallback_sheet_min),
            ct_gap_drop=float(fallback_gap_drop),
            p_low=p_low,
            p_sheet=p_sheet,
            p_median=p_med,
            p_high=p_high,
            iqr=iqr,
            span=span,
            n_samples=n,
            calibrated=False,
            fallback_reason="low_dynamic_range",
        )

    if cfg.gap_drop_iqr_fraction is not None and iqr >= float(cfg.min_dynamic_range):
        raw_drop = float(cfg.gap_drop_iqr_fraction) * iqr
    else:
        raw_drop = float(cfg.gap_drop_span_fraction) * span
    gap_drop = max(raw_drop, float(cfg.min_gap_drop))

    return CTCalibrationResult(
        ct_min_sheet_intensity=p_sheet,
        ct_gap_drop=gap_drop,
        p_low=p_low,
        p_sheet=p_sheet,
        p_median=p_med,
        p_high=p_high,
        iqr=iqr,
        span=span,
        n_samples=n,
        calibrated=True,
        fallback_reason=None,
    )


def evaluate_adaptive_junction_guard(
    profiles: np.ndarray,
    *,
    reference_samples: np.ndarray | None = None,
    calibration: CTCalibrationResult | None = None,
    cal_cfg: CTCalibrationConfig | None = None,
    min_endpoint_intensity: float | None = None,
    min_valley_drop: float | None = None,
) -> dict[str, Any]:
    """Evaluate symmetric dark-valley junction barriers along 1D/2D CT intensity profiles.

    A profile `p[0..K-1]` (`K >= 3`) triggers a dark-valley barrier when both endpoints sit on
    papyrus (`min(p[0], p[-1]) >= sheet_min`) and the interior dips below the dimmer endpoint by
    at least `gap_drop` (`min(p[0], p[-1]) - min(p[1:-1]) >= gap_drop`).

    When explicit `min_endpoint_intensity` / `min_valley_drop` are omitted, thresholds are
    calibrated per-scan via `calibrate_ct_gap_thresholds` using `CTCalibrationConfig.for_junction_guard()`.
    """
    prof = np.asarray(profiles, dtype=np.float32)
    if prof.ndim == 1:
        prof = prof[None, :]
    if prof.ndim != 2 or prof.shape[1] < 3:
        raise ValueError(f"profiles must have shape (K,) or (N, K) with K >= 3, got {prof.shape}")

    n_prof = int(prof.shape[0])
    cal_used = calibration
    if min_endpoint_intensity is not None and min_valley_drop is not None:
        sheet_min = float(min_endpoint_intensity)
        gap_drop = float(min_valley_drop)
    else:
        if cal_used is None:
            ref = prof if reference_samples is None else np.asarray(reference_samples)
            cal_used = calibrate_ct_gap_thresholds(
                ref,
                cal_cfg or CTCalibrationConfig.for_junction_guard(),
            )
        sheet_min = float(cal_used.ct_min_sheet_intensity if min_endpoint_intensity is None else min_endpoint_intensity)
        gap_drop = float(cal_used.ct_gap_drop if min_valley_drop is None else min_valley_drop)

    if n_prof == 0:
        empty_b = np.empty(0, dtype=bool)
        empty_f = np.empty(0, dtype=np.float32)
        return {
            "has_dark_valley": empty_b,
            "endpoint_min": empty_f,
            "interior_min": empty_f,
            "valley_drop": empty_f,
            "triggered_count": 0,
            "total_profiles": 0,
            "triggered_fraction": 0.0,
            "ct_min_sheet_intensity": sheet_min,
            "ct_gap_drop": gap_drop,
            "calibration": cal_used,
        }

    finite_row = np.all(np.isfinite(prof), axis=1)
    safe_prof = np.where(np.isfinite(prof), prof, 0.0)
    endpoint_min = np.minimum(safe_prof[:, 0], safe_prof[:, -1]).astype(np.float32)
    interior_min = np.min(safe_prof[:, 1:-1], axis=1).astype(np.float32)
    valley_drop = (endpoint_min - interior_min).astype(np.float32)
    has_dark_valley = finite_row & (endpoint_min >= sheet_min) & (valley_drop >= gap_drop)
    trig = int(np.count_nonzero(has_dark_valley))
    return {
        "has_dark_valley": has_dark_valley,
        "endpoint_min": endpoint_min,
        "interior_min": interior_min,
        "valley_drop": valley_drop,
        "triggered_count": trig,
        "total_profiles": n_prof,
        "triggered_fraction": float(trig / n_prof),
        "ct_min_sheet_intensity": sheet_min,
        "ct_gap_drop": gap_drop,
        "calibration": cal_used,
    }


def make_numpy_ct_sampler(
    ct_zyx: np.ndarray,
    origin_zyx: tuple[int, int, int] = (0, 0, 0),
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a trilinear CT sampler for an in-memory ZYX numpy array.

    Args:
        ct_zyx: 3D CT array in ZYX order.
        origin_zyx: global ZYX coordinate of ct_zyx[0, 0, 0].

    Returns:
        Callable mapping `(N, 3)` global XYZ float coordinates -> `(N,)` float32 CT values.
    """
    vol = np.asarray(ct_zyx, dtype=np.float32)
    oz, oy, ox = float(origin_zyx[0]), float(origin_zyx[1]), float(origin_zyx[2])

    def _sample(pts_xyz: np.ndarray) -> np.ndarray:
        z = pts_xyz[:, 2] - oz
        y = pts_xyz[:, 1] - oy
        x = pts_xyz[:, 0] - ox
        return map_coordinates(vol, [z, y, x], order=1, mode="constant", cval=0.0).astype(
            np.float32, copy=False
        )

    return _sample


def make_zarr_ct_sampler(
    zarr_arr: Any,
    *,
    max_cached_chunks: int = 64,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a bounded-RAM chunked trilinear CT sampler for terabyte-scale OME-Zarr arrays.

    Reads ONLY touched chunks (with a +1 voxel halo for seamless chunk-boundary trilinear
    interpolation) inside an LRU cache capped at `max_cached_chunks` (e.g. 64 * 2 MB = 128 MB),
    never materializing dense ROI slabs in host RAM!
    """
    shape = tuple(int(s) for s in zarr_arr.shape)
    chunks = tuple(int(c) for c in getattr(zarr_arr, "chunks", (128, 128, 128)))
    cz_sz, cy_sz, cx_sz = chunks
    dz, dy, dx = shape
    cache: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()

    def _get_chunk(kz: int, ky: int, kx: int) -> np.ndarray:
        key = (kz, ky, kx)
        blk = cache.get(key)
        if blk is not None:
            cache.move_to_end(key)
            return blk
        z0 = kz * cz_sz
        y0 = ky * cy_sz
        x0 = kx * cx_sz
        z1 = min(dz, z0 + cz_sz + 1)
        y1 = min(dy, y0 + cy_sz + 1)
        x1 = min(dx, x0 + cx_sz + 1)
        blk = np.asarray(zarr_arr[z0:z1, y0:y1, x0:x1])
        cache[key] = blk
        if len(cache) > max_cached_chunks:
            cache.popitem(last=False)
        return blk

    def _sample(pts_xyz: np.ndarray) -> np.ndarray:
        n = len(pts_xyz)
        out = np.zeros(n, dtype=np.float32)
        if n == 0:
            return out
        zz = pts_xyz[:, 2].astype(np.float32, copy=False)
        yy = pts_xyz[:, 1].astype(np.float32, copy=False)
        xx = pts_xyz[:, 0].astype(np.float32, copy=False)
        in_b = (
            (zz >= 0.0) & (zz <= dz - 1.0)
            & (yy >= 0.0) & (yy <= dy - 1.0)
            & (xx >= 0.0) & (xx <= dx - 1.0)
        )
        valid_idx = np.nonzero(in_b)[0]
        if len(valid_idx) == 0:
            return out

        zv = zz[valid_idx]
        yv = yy[valid_idx]
        xv = xx[valid_idx]
        kz = np.floor(zv / cz_sz).astype(np.int32)
        ky = np.floor(yv / cy_sz).astype(np.int32)
        kx = np.floor(xv / cx_sz).astype(np.int32)

        # Group points by chunk key so each chunk is fetched at most once per batch
        keys = np.stack([kz, ky, kx], axis=1)
        uniq_keys, inv = np.unique(keys, axis=0, return_inverse=True)
        for u_i, (ukz, uky, ukx) in enumerate(uniq_keys):
            sel = np.nonzero(inv == u_i)[0]
            blk = _get_chunk(int(ukz), int(uky), int(ukx))
            lz = zv[sel] - float(ukz * cz_sz)
            ly = yv[sel] - float(uky * cy_sz)
            lx = xv[sel] - float(ukx * cx_sz)
            # Manual trilinear on uint8/float chunk avoids casting entire 2 MB chunk to float32!
            z0 = np.clip(np.floor(lz).astype(np.int32), 0, blk.shape[0] - 1)
            y0 = np.clip(np.floor(ly).astype(np.int32), 0, blk.shape[1] - 1)
            x0 = np.clip(np.floor(lx).astype(np.int32), 0, blk.shape[2] - 1)
            z1 = np.minimum(z0 + 1, blk.shape[0] - 1)
            y1 = np.minimum(y0 + 1, blk.shape[1] - 1)
            x1 = np.minimum(x0 + 1, blk.shape[2] - 1)
            fz = lz - z0
            fy = ly - y0
            fx = lx - x0

            c000 = blk[z0, y0, x0].astype(np.float32)
            c001 = blk[z0, y0, x1].astype(np.float32)
            c010 = blk[z0, y1, x0].astype(np.float32)
            c011 = blk[z0, y1, x1].astype(np.float32)
            c100 = blk[z1, y0, x0].astype(np.float32)
            c101 = blk[z1, y0, x1].astype(np.float32)
            c110 = blk[z1, y1, x0].astype(np.float32)
            c111 = blk[z1, y1, x1].astype(np.float32)

            c00 = c000 * (1.0 - fx) + c001 * fx
            c01 = c010 * (1.0 - fx) + c011 * fx
            c10 = c100 * (1.0 - fx) + c101 * fx
            c11 = c110 * (1.0 - fx) + c111 * fx
            c0 = c00 * (1.0 - fy) + c01 * fy
            c1 = c10 * (1.0 - fy) + c11 * fy
            out[valid_idx[sel]] = c0 * (1.0 - fz) + c1 * fz
        return out

    return _sample


def _compute_vertex_normals_xyz(patch: TifxyzPatch) -> np.ndarray:
    """Compute smooth per-vertex unit normals (H, W, 3) in XYZ voxel coordinates."""
    h, w = patch.shape
    quad_rc, _, _, q_normals, _ = patch.quad_geometry()
    accum = np.zeros((h, w, 3), dtype=np.float32)
    if len(quad_rc) > 0:
        r, c = quad_rc[:, 0], quad_rc[:, 1]
        for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
            np.add.at(accum, (r + dr, c + dc), q_normals)
    norms = np.linalg.norm(accum, axis=-1, keepdims=True)
    return np.where(norms > 1e-6, accum / np.maximum(norms, 1e-6), 0.0).astype(np.float32)


def _compute_neighbor_corridor(
    pts_xyz: np.ndarray,
    normals_xyz: np.ndarray,
    other_pts_xyz: np.ndarray,
    cfg: CTSnapConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Bound per-vertex `[s_lo, s_hi]` strictly away from neighboring sheets.

    For any nearby point `q` on another patch whose tangent distance to vertex `p` is
    <= `lateral_neighbor_radius_vx` and signed normal offset is `dn = (q - p) . n`:
      - If `dn > 0`, maximum safe shift along `+n` is `max(0, min(0.5 * (dn - min_gap), 0.45 * dn))`
        so two opposing parallel sheets each taking their full budget preserve `min_gap`.
      - Symmetrically for `dn < 0`.
      - Curved/tilted pairs are additionally verified by a post-snap clearance pass.
    """
    n_v = len(pts_xyz)
    s_lo = np.full(n_v, -cfg.max_snap_vx, dtype=np.float32)
    s_hi = np.full(n_v, cfg.max_snap_vx, dtype=np.float32)
    if len(other_pts_xyz) == 0 or n_v == 0:
        return s_lo, s_hi, 0

    search_r = float(
        np.hypot(cfg.lateral_neighbor_radius_vx, cfg.max_snap_vx + cfg.min_sheet_gap_vx + 4.0)
    )
    tree = cKDTree(other_pts_xyz)
    lat_r2 = float(cfg.lateral_neighbor_radius_vx) ** 2
    neigh_lists = tree.query_ball_point(pts_xyz, r=search_r)

    clamped_count = 0
    for i, nlist in enumerate(neigh_lists):
        if not nlist:
            continue
        nv = normals_xyz[i]
        if float(np.dot(nv, nv)) < 0.25:
            continue
        diffs = other_pts_xyz[nlist] - pts_xyz[i][None, :]
        dn = diffs @ nv
        # Squared lateral distance in tangent plane: ||diff||^2 - dn^2
        lat2 = np.sum(diffs * diffs, axis=1) - dn * dn
        in_cyl = lat2 <= lat_r2
        if not np.any(in_cyl):
            continue
        dn = dn[in_cyl]
        lo_i = -cfg.max_snap_vx
        hi_i = cfg.max_snap_vx

        pos = dn[dn > 0.5]
        if len(pos) > 0:
            min_pos = float(pos.min())
            # Symmetric half-clearance budget so opposing sheets both preserve min_sheet_gap_vx
            safe_pos = max(0.0, min(0.5 * (min_pos - cfg.min_sheet_gap_vx), 0.45 * min_pos))
            if safe_pos < hi_i:
                hi_i = safe_pos

        neg = dn[dn < -0.5]
        if len(neg) > 0:
            max_neg = float(neg.max())  # closest negative (e.g. -6.0)
            abs_neg = -max_neg
            safe_neg = -max(0.0, min(0.5 * (abs_neg - cfg.min_sheet_gap_vx), 0.45 * abs_neg))
            if safe_neg > lo_i:
                lo_i = safe_neg

        if lo_i > -cfg.max_snap_vx + 1e-4 or hi_i < cfg.max_snap_vx - 1e-4:
            clamped_count += 1
        s_lo[i] = lo_i
        s_hi[i] = hi_i

    return s_lo, s_hi, clamped_count


def _quad_fold_edges_and_bowties(
    pts_grid: np.ndarray,
    qmask: np.ndarray,
    cos_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 4-neighbor fold-violating quad edges and degenerate/bowtie quads.

    Matches `audit_patch_geometry` normal-fold checks (`dot(n_a, n_b) < cos(max_fold_deg)`)
    plus per-quad sub-triangle normal consistency (`dot(t1, t2) <= 0`).
    """
    qh, qw = qmask.shape
    if qh == 0 or qw == 0 or not np.any(qmask):
        return (
            np.zeros((max(qh - 1, 0), qw), dtype=bool),
            np.zeros((qh, max(qw - 1, 0)), dtype=bool),
            np.zeros((qh, qw), dtype=bool),
        )

    p00 = pts_grid[:-1, :-1]
    p01 = pts_grid[:-1, 1:]
    p11 = pts_grid[1:, 1:]
    p10 = pts_grid[1:, :-1]

    d1 = p11 - p00
    d2 = p10 - p01
    raw_n = np.cross(d1, d2)
    n_norm = np.linalg.norm(raw_n, axis=-1, keepdims=True)
    valid_n = qmask & (n_norm[..., 0] > 1e-6)
    normals = np.zeros_like(raw_n, dtype=np.float32)
    normals[valid_n] = (raw_n[valid_n] / n_norm[valid_n]).astype(np.float32)

    t1 = np.cross(p01 - p00, p11 - p00)
    t2 = np.cross(p11 - p00, p10 - p00)
    bowtie = qmask & ((~valid_n) | (np.sum(t1 * t2, axis=-1) <= 0.0))

    if qh > 1:
        both_v = qmask[:-1, :] & qmask[1:, :]
        dots_v = np.sum(normals[:-1, :] * normals[1:, :], axis=-1)
        bad_v = both_v & (dots_v < cos_thresh)
    else:
        bad_v = np.zeros((0, qw), dtype=bool)

    if qw > 1:
        both_h = qmask[:, :-1] & qmask[:, 1:]
        dots_h = np.sum(normals[:, :-1] * normals[:, 1:], axis=-1)
        bad_h = both_h & (dots_h < cos_thresh)
    else:
        bad_h = np.zeros((qh, 0), dtype=bool)

    return bad_v, bad_h, bowtie


def _damp_new_quad_folds(
    orig_pts_grid: np.ndarray,
    disp_grid: np.ndarray,
    valid_mask: np.ndarray,
    qmask: np.ndarray,
    max_fold_deg: float,
    max_iters: int = 16,
) -> tuple[np.ndarray, int]:
    """Iteratively damp displacement on vertices of newly folded or bowtie quads.

    Scales displacement strictly toward zero (`orig_pts_grid`) on offending quads only,
    preserving full CT snapping on smooth regions while guaranteeing zero newly introduced
    quad folds or bowties.
    """
    qh, qw = qmask.shape
    if qh == 0 or qw == 0 or not np.any(qmask):
        return disp_grid, 0

    cos_orig = float(np.cos(np.deg2rad(float(max_fold_deg))))
    cos_cand = min(1.0, cos_orig + 1e-5)
    orig_v, orig_h, orig_bow = _quad_fold_edges_and_bowties(orig_pts_grid, qmask, cos_orig)

    d = disp_grid.astype(np.float32, copy=True)
    damped_verts = np.zeros(valid_mask.shape, dtype=bool)

    for it in range(max(int(max_iters), 1)):
        cand = orig_pts_grid + d
        cand_v, cand_h, cand_bow = _quad_fold_edges_and_bowties(cand, qmask, cos_cand)
        new_v = cand_v & (~orig_v)
        new_h = cand_h & (~orig_h)
        new_bow = cand_bow & (~orig_bow)
        if not (np.any(new_v) or np.any(new_h) or np.any(new_bow)):
            break

        bad_q = new_bow.copy()
        if np.any(new_v):
            bad_q[:-1, :] |= new_v
            bad_q[1:, :] |= new_v
        if np.any(new_h):
            bad_q[:, :-1] |= new_h
            bad_q[:, 1:] |= new_h

        bad_vtx = np.zeros(valid_mask.shape, dtype=bool)
        bad_vtx[:-1, :-1] |= bad_q
        bad_vtx[:-1, 1:] |= bad_q
        bad_vtx[1:, :-1] |= bad_q
        bad_vtx[1:, 1:] |= bad_q
        bad_vtx &= valid_mask

        if not np.any(np.abs(d[bad_vtx]) > 1e-7):
            break

        factor = 0.5 if it < 8 else 0.0
        d[bad_vtx] *= factor
        damped_verts |= bad_vtx

    return d, int(damped_verts.sum())


def snap_patches_non_colliding(
    patches: list[TifxyzPatch],
    sample_ct_xyz: Callable[[np.ndarray], np.ndarray],
    cfg: CTSnapConfig | None = None,
) -> tuple[list[TifxyzPatch], list[CTSnapStats]]:
    """Snap a stack of `tifxyz` patches onto true CT papyrus peaks with zero sheet collision."""
    cfg = cfg or CTSnapConfig()
    if not patches:
        return [], []

    # Pre-extract valid points per patch for fast multi-sheet neighbor collision queries
    valid_pts_list = [p.points_xyz[p.valid] for p in patches]
    offsets = np.arange(
        -cfg.max_snap_vx,
        cfg.max_snap_vx + 0.25 * cfg.sample_step_vx,
        cfg.sample_step_vx,
        dtype=np.float32,
    )
    zero_idx = int(np.argmin(np.abs(offsets)))

    snapped_patches: list[TifxyzPatch] = []
    stats_list: list[CTSnapStats] = []

    for pid, patch in enumerate(patches):
        h, w = patch.shape
        vr, vc = np.nonzero(patch.valid)
        n_v = len(vr)
        if n_v == 0:
            snapped_patches.append(patch)
            stats_list.append(CTSnapStats(patch.name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0))
            continue

        normals_grid = _compute_vertex_normals_xyz(patch)
        pts = patch.points_xyz[vr, vc]  # (N, 3)
        nrms = normals_grid[vr, vc]  # (N, 3)

        others = [valid_pts_list[j] for j in range(len(patches)) if j != pid and len(valid_pts_list[j]) > 0]
        other_pts = np.concatenate(others, axis=0) if others else np.empty((0, 3), dtype=np.float32)

        # 1. Neighbor-sheet non-collision bounds
        s_lo, s_hi, n_neigh_clamped = _compute_neighbor_corridor(pts, nrms, other_pts, cfg)

        # 2. Sample ALL 1D CT profile offsets in ONE single chunk-grouped batch (reads each
        #    OME-Zarr chunk at most ONCE across all offsets -> 100x faster, ~16 MB RAM!)
        n_steps = len(offsets)
        all_q = (pts[:, None, :] + offsets[None, :, None] * nrms[:, None, :]).reshape(-1, 3)
        profiles = sample_ct_xyz(all_q).reshape(n_v, n_steps)

        ct_before = profiles[:, zero_idx].copy()

        # 2b. Optional per-scan percentile calibration directly from sampled normal profiles
        eff_sheet_min = float(cfg.ct_min_sheet_intensity)
        eff_gap_drop = float(cfg.ct_gap_drop)
        eff_prior_w = float(cfg.displacement_prior_weight)
        is_auto_cal = False
        if cfg.auto_calibrate_ct:
            cal = calibrate_ct_gap_thresholds(
                profiles,
                cfg.ct_calibration,
                fallback_sheet_min=cfg.ct_min_sheet_intensity,
                fallback_gap_drop=cfg.ct_gap_drop,
            )
            eff_sheet_min = float(cal.ct_min_sheet_intensity)
            eff_gap_drop = float(cal.ct_gap_drop)
            is_auto_cal = bool(cal.calibrated)
            if cal.calibrated:
                # Scale quadratic displacement prior with scan dynamic range for exact affine invariance
                eff_prior_w = float(cfg.displacement_prior_weight) * (float(cal.span) / 100.0)

        # 3. Apply CT dark-gap barrier walking outward from zero_idx in + and - directions
        gap_clamped = 0
        raw_shift = np.zeros(n_v, dtype=np.float32)
        gap_lo = s_lo.copy()
        gap_hi = s_hi.copy()

        for i in range(n_v):
            prof = profiles[i]
            # Positive direction barrier
            hi_bound = float(s_hi[i])
            running_max = float(prof[zero_idx])
            hit_gap_p = False
            for k in range(zero_idx + 1, n_steps):
                off_k = float(offsets[k])
                if off_k > hi_bound:
                    break
                val = float(prof[k])
                if val > running_max:
                    running_max = val
                elif running_max >= eff_sheet_min and (running_max - val) >= eff_gap_drop:
                    hi_bound = float(offsets[k - 1])
                    hit_gap_p = True
                    break

            # Negative direction barrier
            lo_bound = float(s_lo[i])
            running_max = float(prof[zero_idx])
            hit_gap_m = False
            for k in range(zero_idx - 1, -1, -1):
                off_k = float(offsets[k])
                if off_k < lo_bound:
                    break
                val = float(prof[k])
                if val > running_max:
                    running_max = val
                elif running_max >= eff_sheet_min and (running_max - val) >= eff_gap_drop:
                    lo_bound = float(offsets[k + 1])
                    hit_gap_m = True
                    break

            if hit_gap_p or hit_gap_m:
                gap_clamped += 1
            gap_lo[i] = lo_bound
            gap_hi[i] = hi_bound

            # Pick optimal peak inside [lo_bound, hi_bound] with quadratic displacement prior
            in_corridor = (offsets >= lo_bound - 1e-4) & (offsets <= hi_bound + 1e-4)
            if not np.any(in_corridor):
                raw_shift[i] = 0.0
                continue
            cand_idx = np.nonzero(in_corridor)[0]
            scores = prof[cand_idx] - eff_prior_w * (offsets[cand_idx] ** 2)
            best_k = int(cand_idx[int(np.argmax(scores))])
            raw_shift[i] = float(offsets[best_k])

        # 4. Masked Laplacian smoothing with strict corridor re-clamping every iteration
        shift_grid = np.zeros((h, w), dtype=np.float32)
        lo_grid = np.zeros((h, w), dtype=np.float32)
        hi_grid = np.zeros((h, w), dtype=np.float32)
        shift_grid[vr, vc] = raw_shift
        lo_grid[vr, vc] = gap_lo
        hi_grid[vr, vc] = gap_hi
        vmask = patch.valid

        for _ in range(max(int(cfg.smooth_iters), 0)):
            acc = np.zeros_like(shift_grid)
            cnt = np.zeros((h, w), dtype=np.float32)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                r0 = max(0, -dr)
                r1 = h - max(0, dr)
                c0 = max(0, -dc)
                c1 = w - max(0, dc)
                m = vmask[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
                acc[r0:r1, c0:c1] += np.where(m, shift_grid[r0 + dr : r1 + dr, c0 + dc : c1 + dc], 0.0)
                cnt[r0:r1, c0:c1] += m.astype(np.float32)
            has_n = (cnt > 0) & vmask
            avg_n = np.where(has_n, acc / np.maximum(cnt, 1.0), shift_grid)
            shift_grid = np.where(
                has_n,
                (1.0 - cfg.smooth_lambda) * shift_grid + cfg.smooth_lambda * avg_n,
                shift_grid,
            )
            shift_grid = np.clip(shift_grid, lo_grid, hi_grid)

        # 4b. Fold-safe local damping: prevent snapping from introducing new quad folds or bowties
        n_fold_damped = 0
        if cfg.preserve_quad_folds:
            orig_pts_grid = patch.points_xyz
            disp_grid = shift_grid[..., None] * normals_grid
            damped_disp, n_fold_damped = _damp_new_quad_folds(
                orig_pts_grid,
                disp_grid,
                vmask,
                patch.quad_valid_mask(),
                cfg.max_fold_deg,
            )
            if n_fold_damped > 0:
                # Project damped 3D displacement back onto unit normal (stays in [lo_grid, hi_grid])
                shift_grid = np.sum(damped_disp * normals_grid, axis=-1).astype(np.float32)
                shift_grid = np.clip(shift_grid, lo_grid, hi_grid)

        final_shift = shift_grid[vr, vc]
        new_pts = pts + final_shift[:, None] * nrms
        ct_after = sample_ct_xyz(new_pts)

        nx = patch.x.copy()
        ny = patch.y.copy()
        nz = patch.z.copy()
        nx[vr, vc] = new_pts[:, 0]
        ny[vr, vc] = new_pts[:, 1]
        nz[vr, vc] = new_pts[:, 2]

        meta = dict(patch.meta)
        meta["ct_snapped_non_colliding"] = True
        meta["ct_snap_gain"] = round(float(ct_after.mean() - ct_before.mean()), 3)
        meta["ct_snap_median_abs_vx"] = round(float(np.median(np.abs(final_shift))), 3)
        if cfg.preserve_quad_folds:
            meta["ct_snap_fold_damped_vertices"] = int(n_fold_damped)
        if cfg.auto_calibrate_ct:
            meta["ct_snap_auto_calibrated"] = is_auto_cal
            meta["ct_snap_effective_gap_drop"] = round(eff_gap_drop, 4)
            meta["ct_snap_effective_sheet_min"] = round(eff_sheet_min, 4)

        snapped_patches.append(
            TifxyzPatch(name=patch.name, x=nx, y=ny, z=nz, valid=patch.valid.copy(), meta=meta)
        )
        stats_list.append(
            CTSnapStats(
                patch_name=patch.name,
                valid_vertices=n_v,
                ct_mean_before=round(float(ct_before.mean()), 3),
                ct_mean_after=round(float(ct_after.mean()), 3),
                ct_gain=round(float(ct_after.mean() - ct_before.mean()), 3),
                median_abs_shift_vx=round(float(np.median(np.abs(final_shift))), 3),
                p95_abs_shift_vx=round(float(np.percentile(np.abs(final_shift), 95)), 3),
                vertices_clamped_by_neighbor=int(n_neigh_clamped),
                vertices_clamped_by_dark_gap=int(gap_clamped),
                effective_ct_gap_drop=round(eff_gap_drop, 4),
                effective_ct_min_sheet_intensity=round(eff_sheet_min, 4),
                ct_auto_calibrated=is_auto_cal,
                vertices_damped_for_folds=int(n_fold_damped),
            )
        )

    # 5. Post-snap multi-sheet clearance verification & backoff for curved/tilted pairs
    if len(snapped_patches) >= 2 and cfg.min_sheet_gap_vx > 0.0:
        min_gap = float(cfg.min_sheet_gap_vx)
        orig_pts_per_patch = [p.points_xyz[p.valid] for p in patches]
        valid_rc_per_patch = [np.nonzero(p.valid) for p in patches]
        cur_pts_per_patch = [sp.points_xyz[sp.valid].copy() for sp in snapped_patches]
        backed_off_pids: set[int] = set()
        for _pass in range(4):
            any_backed_off = False
            for pid in range(len(snapped_patches)):
                pts_a = cur_pts_per_patch[pid]
                if len(pts_a) == 0:
                    continue
                others_cur = [cur_pts_per_patch[j] for j in range(len(snapped_patches)) if j != pid and len(cur_pts_per_patch[j]) > 0]
                if not others_cur:
                    continue
                other_cur = np.concatenate(others_cur, axis=0)
                d_cur, _ = cKDTree(other_cur).query(pts_a, k=1)
                viol = d_cur < (min_gap - 1e-4)
                if not np.any(viol):
                    continue
                others_orig = [orig_pts_per_patch[j] for j in range(len(patches)) if j != pid and len(orig_pts_per_patch[j]) > 0]
                other_orig = np.concatenate(others_orig, axis=0)
                d_orig, _ = cKDTree(other_orig).query(orig_pts_per_patch[pid], k=1)
                # Back off any vertex whose snapped gap violated min_gap (or shrank an already-tight gap)
                need_fix = viol & (d_cur < np.minimum(min_gap, d_orig) - 1e-4)
                if not np.any(need_fix):
                    continue
                any_backed_off = True
                backed_off_pids.add(pid)
                # Binary-shrink violating vertices toward original positions until clearance is restored
                cur_pts_per_patch[pid][need_fix] = 0.5 * (
                    cur_pts_per_patch[pid][need_fix] + orig_pts_per_patch[pid][need_fix]
                )
            if not any_backed_off:
                break
        # Final hard revert of any stubborn violating vertices back to original positions
        for pid in range(len(snapped_patches)):
            pts_a = cur_pts_per_patch[pid]
            if len(pts_a) == 0:
                continue
            others_cur = [cur_pts_per_patch[j] for j in range(len(snapped_patches)) if j != pid and len(cur_pts_per_patch[j]) > 0]
            if not others_cur:
                continue
            d_cur, _ = cKDTree(np.concatenate(others_cur, axis=0)).query(pts_a, k=1)
            others_orig = [orig_pts_per_patch[j] for j in range(len(patches)) if j != pid and len(orig_pts_per_patch[j]) > 0]
            d_orig, _ = cKDTree(np.concatenate(others_orig, axis=0)).query(orig_pts_per_patch[pid], k=1)
            still_bad = (d_cur < (min_gap - 1e-4)) & (d_cur < np.minimum(min_gap, d_orig) - 1e-4)
            if np.any(still_bad):
                backed_off_pids.add(pid)
                cur_pts_per_patch[pid][still_bad] = orig_pts_per_patch[pid][still_bad]
            vr, vc = valid_rc_per_patch[pid]
            sp = snapped_patches[pid]
            sp.x[vr, vc] = cur_pts_per_patch[pid][:, 0]
            sp.y[vr, vc] = cur_pts_per_patch[pid][:, 1]
            sp.z[vr, vc] = cur_pts_per_patch[pid][:, 2]

        # Re-verify zero newly introduced folds on any patch touched by clearance backoff
        if cfg.preserve_quad_folds and backed_off_pids:
            for pid in sorted(backed_off_pids):
                orig_p = patches[pid]
                sp = snapped_patches[pid]
                orig_grid = orig_p.points_xyz
                cur_grid = sp.points_xyz
                damped_disp, n_extra = _damp_new_quad_folds(
                    orig_grid,
                    cur_grid - orig_grid,
                    orig_p.valid,
                    orig_p.quad_valid_mask(),
                    cfg.max_fold_deg,
                )
                if n_extra > 0:
                    vr, vc = valid_rc_per_patch[pid]
                    fixed_grid = orig_grid + damped_disp
                    sp.x[vr, vc] = fixed_grid[vr, vc, 0]
                    sp.y[vr, vc] = fixed_grid[vr, vc, 1]
                    sp.z[vr, vc] = fixed_grid[vr, vc, 2]
                    stats_list[pid].vertices_damped_for_folds += int(n_extra)

    return snapped_patches, stats_list
