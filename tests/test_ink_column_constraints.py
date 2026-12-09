"""Tests for Ink-Line and Intercolumnar-Gap 3D Same-Winding Constraint Extraction."""

from __future__ import annotations

import json
import numpy as np

from sheetlock_unwrap.ink_column_constraints import (
    InkConstraintConfig,
    export_same_winding_constraints_json,
    extract_ink_line_constraints,
    extract_intercolumnar_gap_constraints,
)
from sheetlock_unwrap.tifxyz_io import TifxyzPatch


def _make_curved_sheet(n_u: int = 30, n_v: int = 40) -> TifxyzPatch:
    zs = np.linspace(100.0, 400.0, n_u, dtype=np.float32)
    thetas = np.linspace(-0.4, 0.4, n_v, dtype=np.float32)
    zg, tg = np.meshgrid(zs, thetas, indexing="ij")
    r = 250.0
    xg = 500.0 + r * np.cos(tg)
    yg = 500.0 + r * np.sin(tg)
    return TifxyzPatch(name="scroll_col_patch", x=xg, y=yg, z=zg, valid=np.ones_like(xg, dtype=bool))


def test_extracts_greek_text_lines_and_intercolumnar_gap_while_rejecting_fog(tmp_path):
    patch = _make_curved_sheet()
    # Build synthetic 240x320 ink map with TWO multi-line Greek text columns separated by a
    # crisp 30-px intercolumnar gap at cols [145..175], PLUS a huge false-positive white-fog blob!
    h, w = 240, 320
    ink = np.zeros((h, w), dtype=np.float32)

    # 6 crisp text lines (rows 30, 60, 90, 120, 150, 180)
    line_rows = [30, 60, 90, 120, 150, 180]
    for r in line_rows:
        # Left column letters (cols 30..135)
        for c in range(30, 135, 16):
            ink[r - 4 : r + 4, c : c + 8] = 0.90
        # Right column letters (cols 180..285)
        for c in range(180, 285, 16):
            ink[r - 4 : r + 4, c : c + 8] = 0.88

    # Inject a huge amorphous false-positive white fog blob at bottom-left (40x50 = 2000 px > max_stroke_area)
    ink[195:235, 10:60] = 0.95

    cfg = InkConstraintConfig(
        ink_threshold=0.55,
        min_stroke_area_px=12,
        max_stroke_area_px=800,
        min_strokes_per_line=5,
        gap_min_width_px=20,
        flank_width_px=35,
        flank_min_ink_density=0.05,
        min_flank_active_rows=4,
    )

    text_lines = extract_ink_line_constraints(patch, ink, cfg)
    assert len(text_lines) == 6, f"Expected 6 clean text lines (fog rejected!), got {len(text_lines)}"
    for tl in text_lines:
        assert tl.kind == "ink_text_line"
        assert len(tl.points_xyz) >= 10
        # Verify projected 3D points lie strictly on the true radius r=250.0 cylinder!
        pts = np.asarray(tl.points_xyz, dtype=np.float32)
        radii = np.hypot(pts[:, 0] - 500.0, pts[:, 1] - 500.0)
        assert float(np.max(np.abs(radii - 250.0))) < 1.5

    gaps = extract_intercolumnar_gap_constraints(patch, ink, cfg)
    assert len(gaps) == 1, f"Expected exactly 1 intercolumnar gap, got {len(gaps)}"
    gap = gaps[0]
    c0, c1 = gap.metadata["corridor_col_range"]
    assert 135 <= c0 <= 148 and 172 <= c1 <= 185, f"Unexpected gap column range {[c0, c1]}"
    assert gap.metadata["left_lines"] >= 5 and gap.metadata["right_lines"] >= 5
    pts_g = np.asarray(gap.points_xyz, dtype=np.float32)
    radii_g = np.hypot(pts_g[:, 0] - 500.0, pts_g[:, 1] - 500.0)
    assert float(np.max(np.abs(radii_g - 250.0))) < 1.5

    out_json = export_same_winding_constraints_json(text_lines + gaps, tmp_path / "ink_pcls.json")
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["num_constraints"] == 7
