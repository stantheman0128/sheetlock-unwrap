"""Extract 3D same-winding hard constraints for `fit_spiral.py` from 2D ink maps:
  1. High-confidence horizontal Greek text lines ("Ink as same-winding evidence")
  2. Vertical intercolumnar blank corridors flanked by active text columns ("Intercolumnar gaps")

Directly implements two unaddressed open problems from ScrollPrize/villa's
`scrollprize.org/docs/39_winding_annotations.md` ("Things we have not tried").

Both extractors reject amorphous white-fog blobs and empty outer margins by enforcing
letter-scale component geometry and dual-flank multi-line confirmation, then project
verified 2D trajectories back through the patch's `tifxyz` mapping into 3D XYZ voxel
coordinates ready for VC3D / `vc_object_ingest` / `fit_spiral.py`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d, label as cc_label, map_coordinates

from .tifxyz_io import TifxyzPatch


@dataclass
class InkConstraintConfig:
    """Thresholds for filtering letter-scale strokes, text lines, and intercolumnar gaps."""

    ink_threshold: float = 0.55
    min_stroke_area_px: int = 8
    max_stroke_area_px: int = 1200  # rejects amorphous white-fog blobs
    min_strokes_per_line: int = 4
    line_row_merge_px: float = 12.0
    min_line_span_px: float = 40.0

    # Intercolumnar gap corridor parameters (in ink_map pixels)
    gap_min_width_px: int = 18
    gap_max_ink_density: float = 0.04
    flank_width_px: int = 36
    flank_min_ink_density: float = 0.08
    min_flank_active_rows: int = 4
    min_gap_height_px: int = 60
    sample_stride_px: float = 16.0


@dataclass
class SameWindingConstraintLine:
    """One verified 3D same-winding polyline constraint (VC3D XYZ voxel coordinates)."""

    kind: str  # "ink_text_line" or "intercolumnar_gap"
    patch_name: str
    points_xyz: list[list[float]]
    points_uv_px: list[list[float]]
    confidence: float
    metadata: dict[str, Any]


def _map_img_rc_to_xyz(
    patch: TifxyzPatch,
    img_shape: tuple[int, int],
    rows_px: np.ndarray,
    cols_px: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly project 2D ink-image pixel coordinates (row, col) back to 3D XYZ voxels."""
    h_img, w_img = img_shape
    h_p, w_p = patch.shape
    u_grid = rows_px * ((h_p - 1) / max(float(h_img - 1), 1.0))
    v_grid = cols_px * ((w_p - 1) / max(float(w_img - 1), 1.0))

    # Nearest validity check on patch grid
    u_nn = np.clip(np.rint(u_grid).astype(np.int32), 0, h_p - 1)
    v_nn = np.clip(np.rint(v_grid).astype(np.int32), 0, w_p - 1)
    ok = patch.valid[u_nn, v_nn]

    # Bilinear interpolation on valid coordinates
    x_val = map_coordinates(patch.x, [u_grid, v_grid], order=1, mode="nearest")
    y_val = map_coordinates(patch.y, [u_grid, v_grid], order=1, mode="nearest")
    z_val = map_coordinates(patch.z, [u_grid, v_grid], order=1, mode="nearest")
    ok &= np.isfinite(x_val) & np.isfinite(y_val) & np.isfinite(z_val) & (x_val > 0) & (y_val > 0) & (z_val > 0)
    pts_xyz = np.stack([x_val, y_val, z_val], axis=1).astype(np.float32)
    return pts_xyz, ok


def _filter_letter_scale_strokes(
    ink_map: np.ndarray,
    valid_img_mask: np.ndarray,
    cfg: InkConstraintConfig,
) -> tuple[np.ndarray, list[tuple[float, float, int]]]:
    """Extract letter-scale stroke connected components, rejecting speckles and fog blobs.

    Returns:
        clean_mask: bool (H, W) containing only letter-scale strokes
        centroids: list of (row_center, col_center, area_px)
    """
    binary = (ink_map >= cfg.ink_threshold) & valid_img_mask
    comp, n_comp = cc_label(binary)
    if n_comp == 0:
        return np.zeros_like(binary), []

    areas = np.bincount(comp.ravel(), minlength=n_comp + 1)
    keep_ids = np.nonzero(
        (areas[1:] >= cfg.min_stroke_area_px) & (areas[1:] <= cfg.max_stroke_area_px)
    )[0] + 1
    if len(keep_ids) == 0:
        return np.zeros_like(binary), []

    keep_lut = np.zeros(n_comp + 1, dtype=bool)
    keep_lut[keep_ids] = True
    clean_mask = keep_lut[comp]

    # Compute centroids fast via bincount
    rs, cs = np.nonzero(clean_mask)
    lbls = comp[rs, cs]
    r_sum = np.bincount(lbls, weights=rs, minlength=n_comp + 1)
    c_sum = np.bincount(lbls, weights=cs, minlength=n_comp + 1)
    cnts = np.bincount(lbls, minlength=n_comp + 1)

    centroids: list[tuple[float, float, int]] = []
    for cid in keep_ids:
        c_n = int(cnts[cid])
        if c_n > 0:
            centroids.append((float(r_sum[cid] / c_n), float(c_sum[cid] / c_n), c_n))
    return clean_mask, centroids


def extract_ink_line_constraints(
    patch: TifxyzPatch,
    ink_map: np.ndarray,
    cfg: InkConstraintConfig | None = None,
) -> list[SameWindingConstraintLine]:
    """Extract 3D same-winding text-line polylines from aligned letter-scale ink strokes."""
    cfg = cfg or InkConstraintConfig()
    ink = np.asarray(ink_map, dtype=np.float32)
    if ink.max() > 1.5:
        ink = ink / 255.0
    h_img, w_img = ink.shape

    # Map patch validity mask onto ink_map shape
    h_p, w_p = patch.shape
    ru = np.clip(np.rint(np.linspace(0, h_p - 1, h_img)).astype(np.int32), 0, h_p - 1)
    cv = np.clip(np.rint(np.linspace(0, w_p - 1, w_img)).astype(np.int32), 0, w_p - 1)
    valid_img = patch.valid[np.ix_(ru, cv)]

    _, centroids = _filter_letter_scale_strokes(ink, valid_img, cfg)
    if len(centroids) < cfg.min_strokes_per_line:
        return []

    # Cluster stroke centroids into horizontal text lines by row coordinate
    centroids.sort(key=lambda item: item[0])
    clusters: list[list[tuple[float, float, int]]] = []
    for item in centroids:
        if not clusters or (item[0] - float(np.mean([x[0] for x in clusters[-1]]))) > cfg.line_row_merge_px:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    results: list[SameWindingConstraintLine] = []
    for cl in clusters:
        if len(cl) < cfg.min_strokes_per_line:
            continue
        cl.sort(key=lambda item: item[1])
        rows = np.asarray([x[0] for x in cl], dtype=np.float32)
        cols = np.asarray([x[1] for x in cl], dtype=np.float32)
        span = float(cols[-1] - cols[0])
        if span < cfg.min_line_span_px:
            continue

        pts_xyz, ok = _map_img_rc_to_xyz(patch, (h_img, w_img), rows, cols)
        if int(ok.sum()) < cfg.min_strokes_per_line:
            continue

        pts_ok = pts_xyz[ok]
        uv_ok = np.stack([rows[ok], cols[ok]], axis=1)
        row_std = float(np.std(rows[ok]))
        # Higher confidence for tighter horizontal alignment and more letter strokes
        conf = float(np.clip((len(pts_ok) / 10.0) * np.exp(-row_std / max(cfg.line_row_merge_px, 1.0)), 0.0, 1.0))

        results.append(
            SameWindingConstraintLine(
                kind="ink_text_line",
                patch_name=patch.name,
                points_xyz=[[round(float(v), 2) for v in p] for p in pts_ok],
                points_uv_px=[[round(float(v), 2) for v in p] for p in uv_ok],
                confidence=round(conf, 4),
                metadata={
                    "num_strokes": int(len(pts_ok)),
                    "span_px": round(span, 1),
                    "row_std_px": round(row_std, 2),
                },
            )
        )
    return results


def extract_intercolumnar_gap_constraints(
    patch: TifxyzPatch,
    ink_map: np.ndarray,
    cfg: InkConstraintConfig | None = None,
) -> list[SameWindingConstraintLine]:
    """Detect vertical intercolumnar blank corridors strictly flanked by multi-line text columns
    on BOTH left and right sides, and project their spines back to 3D XYZ same-winding polylines.
    """
    cfg = cfg or InkConstraintConfig()
    ink = np.asarray(ink_map, dtype=np.float32)
    if ink.max() > 1.5:
        ink = ink / 255.0
    h_img, w_img = ink.shape
    if h_img < cfg.min_gap_height_px or w_img < (cfg.gap_min_width_px + 2 * cfg.flank_width_px):
        return []

    h_p, w_p = patch.shape
    ru = np.clip(np.rint(np.linspace(0, h_p - 1, h_img)).astype(np.int32), 0, h_p - 1)
    cv = np.clip(np.rint(np.linspace(0, w_p - 1, w_img)).astype(np.int32), 0, w_p - 1)
    valid_img = patch.valid[np.ix_(ru, cv)]

    stroke_mask, _ = _filter_letter_scale_strokes(ink, valid_img, cfg)
    if not np.any(stroke_mask):
        return []

    # Find vertical text band [r_lo, r_hi] where ink strokes exist
    row_counts = stroke_mask.sum(axis=1)
    active_rows = np.nonzero(row_counts > 0)[0]
    if len(active_rows) == 0:
        return []
    r_lo, r_hi = int(active_rows[0]), int(active_rows[-1]) + 1
    band_h = r_hi - r_lo
    if band_h < cfg.min_gap_height_px:
        return []

    band_valid = valid_img[r_lo:r_hi, :]
    band_strokes = stroke_mask[r_lo:r_hi, :].astype(np.float32)

    # Column-wise valid coverage & ink density inside the text band
    col_valid_frac = band_valid.mean(axis=0)
    col_ink_dens = np.where(
        band_valid.sum(axis=0) > 0,
        band_strokes.sum(axis=0) / np.maximum(band_valid.sum(axis=0), 1),
        1.0,
    )
    col_ink_smooth = gaussian_filter1d(col_ink_dens, sigma=2.0)

    # Candidate blank corridor columns (valid papyrus, NOT a mesh hole, and very low ink!)
    is_blank = (col_valid_frac >= 0.70) & (col_ink_smooth <= cfg.gap_max_ink_density)

    # Find contiguous runs of blank columns of width >= gap_min_width_px
    padded = np.concatenate([[False], is_blank, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]

    results: list[SameWindingConstraintLine] = []
    fw = int(cfg.flank_width_px)

    for c0, c1 in zip(starts, ends):
        width = int(c1 - c0)
        if width < cfg.gap_min_width_px:
            continue
        # Require active text columns on BOTH left flank [c0-fw, c0] AND right flank [c1, c1+fw]
        if c0 < fw or (c1 + fw) > w_img:
            continue

        left_slice = band_strokes[:, c0 - fw : c0]
        right_slice = band_strokes[:, c1 : c1 + fw]
        left_dens = float(left_slice.mean())
        right_dens = float(right_slice.mean())
        if left_dens < cfg.flank_min_ink_density or right_dens < cfg.flank_min_ink_density:
            continue

        # Count distinct horizontal text rows active on BOTH left and right flanks
        # (prevents a single big blob on one side from mimicking a multi-line column!)
        left_row_act = (left_slice.sum(axis=1) > 0).astype(np.int32)
        right_row_act = (right_slice.sum(axis=1) > 0).astype(np.int32)
        # Count contiguous active row bands (lines)
        _, n_left_lines = cc_label(left_row_act > 0)
        _, n_right_lines = cc_label(right_row_act > 0)
        if n_left_lines < cfg.min_flank_active_rows or n_right_lines < cfg.min_flank_active_rows:
            continue

        c_mid = 0.5 * (c0 + c1 - 1)
        n_samples = max(4, int(round(band_h / max(cfg.sample_stride_px, 4.0))))
        rows = np.linspace(float(r_lo), float(r_hi - 1), n_samples, dtype=np.float32)
        cols = np.full_like(rows, float(c_mid))

        pts_xyz, ok = _map_img_rc_to_xyz(patch, (h_img, w_img), rows, cols)
        if int(ok.sum()) < 4:
            continue

        pts_ok = pts_xyz[ok]
        uv_ok = np.stack([rows[ok], cols[ok]], axis=1)
        conf = float(
            np.clip(min(left_dens, right_dens) / max(cfg.flank_min_ink_density, 1e-4) * 0.5, 0.0, 1.0)
        )
        results.append(
            SameWindingConstraintLine(
                kind="intercolumnar_gap",
                patch_name=patch.name,
                points_xyz=[[round(float(v), 2) for v in p] for p in pts_ok],
                points_uv_px=[[round(float(v), 2) for v in p] for p in uv_ok],
                confidence=round(conf, 4),
                metadata={
                    "corridor_col_range": [int(c0), int(c1)],
                    "corridor_width_px": width,
                    "height_px": band_h,
                    "left_lines": int(n_left_lines),
                    "right_lines": int(n_right_lines),
                    "left_ink_density": round(left_dens, 4),
                    "right_ink_density": round(right_dens, 4),
                },
            )
        )
    return results


def export_same_winding_constraints_json(
    lines: list[SameWindingConstraintLine],
    out_json: str | Path,
) -> Path:
    """Write extracted ink-line & intercolumnar-gap same-winding constraints to JSON."""
    payload = {
        "format": "sheetlock_same_winding_ink_constraints_v1",
        "num_constraints": len(lines),
        "constraints": [asdict(ln) for ln in lines],
    }
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
