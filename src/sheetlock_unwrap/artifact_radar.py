"""Step 4: 8.64 um 17-plane resampling, verified model registry, and
4-model forward-vs-reversed artifact radar (pure CPU NumPy/SciPy, MIT).

Implements the public `inkfond_held0841_A` / `reader-v3` / `argus-v3` / `studio`
resampling, depth-polarity control, and forward-minus-reversed artifact rejection
without bundling any `CC BY-NC 4.0` checkpoint weights or requiring PyTorch / OpenCV.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
import shutil
from typing import Any
from urllib.parse import urlparse
import urllib.request

import numpy as np
from scipy.ndimage import gaussian_filter1d, label as cc_label, map_coordinates

from .ink_column_constraints import InkConstraintConfig, _filter_letter_scale_strokes


@dataclass(frozen=True)
class ModelSpec:
    """Verified public checkpoint metadata for runtime caching and preprocessing."""

    name: str
    url: str
    sha256: str
    license: str
    default_depth: int
    normalization: str
    tile_size: int
    crop_size: int
    architecture: str
    target_um: float | None = None
    strict_missing_key_rule: str | None = None


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "studio": ModelSpec(
        name="studio",
        url="https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors",
        sha256="96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90",
        license="CC BY-NC 4.0",
        default_depth=16,
        normalization="studio_clamp200",
        tile_size=128,
        crop_size=96,
        architecture="DeepResidualUNet",
        target_um=None,
    ),
    "argus_v3": ModelSpec(
        name="argus_v3",
        url="https://huggingface.co/ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth",
        sha256="2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
        license="MIT (ScrollPrize/villa merge-ink-pipelines)",
        default_depth=17,
        normalization="tifxyz_robust",
        tile_size=384,
        crop_size=384,
        architecture="koine_machines",
        target_um=8.64,
    ),
    "reader_v3": ModelSpec(
        name="reader_v3",
        url="https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth",
        sha256="ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
        license="MIT",
        default_depth=17,
        normalization="tifxyz_robust",
        tile_size=384,
        crop_size=384,
        architecture="ScrollPrize/villa ccb4318 vesuvius/src",
        target_um=8.64,
    ),
    "inkfond_held0841_A": ModelSpec(
        name="inkfond_held0841_A",
        url="https://github.com/l-pommeret/PHerc0358-first-letters/releases/download/review-assets-v1/inkfond_held0841_A.safetensors",
        sha256="0d595490692be9b3d0f3a512e5d96f3784e8ce43e5b0ed91ba1020315f07dc6f",
        license="CC BY-NC 4.0",
        default_depth=17,
        normalization="tifxyz_robust",
        tile_size=384,
        crop_size=384,
        architecture="reader-v3 + review-assets-v1",
        target_um=8.64,
        strict_missing_key_rule="'.all_modules.' in k",
    ),
}


def compute_file_sha256(path: str | Path, *, chunk_bytes: int = 1048576) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def download_and_verify_weights(
    model_key: str,
    cache_dir: str | Path,
    *,
    timeout_s: float = 120.0,
    force: bool = False,
) -> Path:
    """Download and SHA-256-verify a public model checkpoint at runtime.

    Non-MIT (`CC BY-NC 4.0`) checkpoints are NEVER bundled inside `sheetlock-unwrap`;
    callers explicitly fetch them into `cache_dir` at runtime.
    """
    if model_key not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model_key {model_key!r}; expected one of {sorted(MODEL_REGISTRY.keys())}"
        )
    spec = MODEL_REGISTRY[model_key]
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    filename = Path(urlparse(spec.url).path).name or f"{model_key}.bin"
    dest = cache_root / filename

    if dest.is_file() and not force:
        digest = compute_file_sha256(dest)
        if digest != spec.sha256.lower():
            raise ValueError(
                f"Cached checkpoint {dest} failed SHA-256 check: "
                f"got {digest}, expected {spec.sha256.lower()}"
            )
        return dest

    tmp_dest = cache_root / f".{filename}.part"
    try:
        req = urllib.request.Request(
            spec.url,
            headers={"User-Agent": "sheetlock-unwrap/0.2.0"},
        )
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp, tmp_dest.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1048576)
        digest = compute_file_sha256(tmp_dest)
        if digest != spec.sha256.lower():
            raise ValueError(
                f"Downloaded checkpoint for {model_key!r} failed SHA-256 check: "
                f"got {digest}, expected {spec.sha256.lower()}"
            )
        tmp_dest.replace(dest)
    finally:
        if tmp_dest.exists():
            tmp_dest.unlink()

    return dest


def normalize_ct_for_model(stack_dhw: np.ndarray, mode: str) -> np.ndarray:
    """Apply checkpoint-matched intensity normalization (`studio_clamp200` or `tifxyz_robust`)."""
    arr = np.asarray(stack_dhw, dtype=np.float32)
    if mode == "studio_clamp200":
        return (np.clip(arr, 0.0, 200.0) / 255.0).astype(np.float32, copy=False)
    if mode == "tifxyz_robust":
        if arr.size == 0:
            return arr.copy()
        p_lo, p_hi = np.percentile(arr, [1.0, 99.0])
        clipped = np.clip(arr, float(p_lo), float(p_hi))
        med = float(np.median(clipped))
        mad = float(np.median(np.abs(clipped - med))) * 1.4826
        scale = mad if mad > 1e-6 else float(np.std(clipped))
        if scale < 1e-6:
            scale = max(float(p_hi - p_lo), 1.0)
        return ((clipped - med) / scale).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported normalization mode {mode!r}")


def resample_stack_864um(
    stack_dhw: np.ndarray,
    *,
    native_um: float = 9.362,
    target_um: float = 8.64,
    depth: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a surface-aligned `(D, H, W)` CT stack to isotropic `8.64 um` (`17` planes).

    Matches `infer_inkfond_held0841_A.py` math using pure `scipy.ndimage` (no `cv2`):
      1. Depth positions `z = (arange(depth) - depth // 2) * (target_um / native_um) + D // 2`
         with linear interpolation across adjacent planes.
      2. Bilinear in-plane resize to `(round(H * native_um / target_um), round(W * native_um / target_um))`
         using half-pixel-center coordinates matching `INTER_LINEAR`.

    Returns:
        `(win_uint8, z_offsets)` where `win_uint8` has shape `(depth, out_h, out_w)`.
    """
    arr = np.asarray(stack_dhw, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) stack, got shape {arr.shape}")
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    if native_um <= 0.0 or target_um <= 0.0:
        raise ValueError(f"Voxel sizes must be > 0, got native_um={native_um}, target_um={target_um}")

    d_in, h_in, w_in = arr.shape
    if d_in == 0 or h_in == 0 or w_in == 0:
        raise ValueError(f"Input stack must be non-empty, got shape {arr.shape}")

    ratio = float(target_um) / float(native_um)
    z_offsets = (np.arange(depth, dtype=np.float64) - (depth // 2)) * ratio + (d_in // 2)
    z_clipped = np.clip(z_offsets, 0.0, max(float(d_in - 1), 0.0))

    z0 = np.floor(z_clipped).astype(np.int64)
    z1 = np.minimum(z0 + 1, d_in - 1)
    w1 = (z_clipped - z0).astype(np.float32)[:, None, None]
    w0 = np.float32(1.0) - w1
    z_interp = w0 * arr[z0] + w1 * arr[z1]

    inv_ratio = float(native_um) / float(target_um)
    out_h = max(1, int(round(h_in * inv_ratio)))
    out_w = max(1, int(round(w_in * inv_ratio)))

    if out_h == h_in and out_w == w_in:
        resized = z_interp
    else:
        ys = np.clip((np.arange(out_h, dtype=np.float64) + 0.5) * (h_in / out_h) - 0.5, 0.0, max(h_in - 1, 0))
        xs = np.clip((np.arange(out_w, dtype=np.float64) + 0.5) * (w_in / out_w) - 0.5, 0.0, max(w_in - 1, 0))
        yg, xg = np.meshgrid(ys, xs, indexing="ij")
        resized = np.empty((depth, out_h, out_w), dtype=np.float32)
        coords = np.stack([yg, xg], axis=0)
        for k in range(depth):
            resized[k] = map_coordinates(z_interp[k], coords, order=1, mode="nearest")

    win_uint8 = np.clip(np.rint(resized), 0.0, 255.0).astype(np.uint8)
    return win_uint8, z_offsets.astype(np.float32)


def slice_stack_for_model(
    stack_dhw: np.ndarray,
    *,
    model_name: str,
    in_depth: int | None = None,
    native_um: float = 9.362,
    reverse: bool = False,
) -> np.ndarray:
    """Adapt a central surface-aligned `(D, H, W)` stack for one of the 4 ensemble models.

    All four models (`studio`, `argus_v3`, `reader_v3`, `inkfond_held0841_A`) feed
    deepest-to-surface (`pap2air`, `[::-1]` from air-to-papyrus input) when `reverse=False`;
    setting `reverse=True` flips plane order (`air2pap`) as the mandatory hard negative control.
    """
    if model_name not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model_name {model_name!r}; expected one of {sorted(MODEL_REGISTRY.keys())}"
        )
    arr = np.asarray(stack_dhw)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) stack, got shape {arr.shape}")

    spec = MODEL_REGISTRY[model_name]
    d_req = int(spec.default_depth if in_depth is None else in_depth)
    if d_req < 1:
        raise ValueError(f"in_depth must be >= 1, got {d_req}")

    if model_name == "inkfond_held0841_A" or (
        model_name in {"argus_v3", "reader_v3"} and d_req == 17 and spec.target_um is not None
    ):
        win, _ = resample_stack_864um(
            arr,
            native_um=float(native_um),
            target_um=float(spec.target_um or 8.64),
            depth=d_req,
        )
        # Forward feeds deepest-to-surface (`win[::-1]`) per infer_inkfond_held0841_A.py
        out = win[::-1].copy()
    else:
        d_in = arr.shape[0]
        mid = d_in // 2
        half = d_req // 2
        start = mid - half
        end = start + d_req
        idx = np.clip(np.arange(start, end, dtype=np.int64), 0, max(d_in - 1, 0))
        out = np.ascontiguousarray(arr[idx])
        if model_name in {"studio", "argus_v3", "reader_v3"}:
            out = out[::-1].copy()

    if reverse:
        out = np.ascontiguousarray(out[::-1])
    return out


@dataclass
class RadarConfig:
    """Configuration for pure-CPU 4-model forward-vs-reversed artifact radar."""

    rev_penalty: float = 0.85
    max_rev_activation: float = 0.55
    min_pixel_osr: float = 1.25
    model_active_thresh: float = 0.15
    min_agree_models: int = 2
    min_stroke_area_px: int = 6
    max_stroke_area_px: int = 1200
    ink_threshold: float = 0.18
    expected_models: tuple[str, ...] = (
        "studio",
        "argus_v3",
        "reader_v3",
        "inkfond_held0841_A",
    )


@dataclass
class RadarResult:
    """Outputs of 4-model forward-vs-reversed artifact suppression and row scoring."""

    consensus_map: np.ndarray
    suppressed_per_model: dict[str, np.ndarray]
    per_model_osr: dict[str, float]
    n_agree_models: np.ndarray
    row_score: float
    candidate_rows: list[dict[str, Any]] = field(default_factory=list)
    artifact_rejected_frac: float = 0.0

    def summary_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.consensus_map.shape),
            "per_model_osr": dict(self.per_model_osr),
            "row_score": round(float(self.row_score), 4),
            "num_candidate_rows": len(self.candidate_rows),
            "candidate_rows": list(self.candidate_rows),
            "artifact_rejected_frac": round(float(self.artifact_rejected_frac), 4),
            "max_consensus": round(float(self.consensus_map.max()), 4) if self.consensus_map.size else 0.0,
        }


def _to_unit_prob(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.shape != shape:
        raise ValueError(f"Expected map shape {shape}, got {a.shape}")
    if a.size > 0 and float(np.nanmax(a)) > 1.5:
        a = a / 255.0
    a = np.where(np.isfinite(a), a, 0.0)
    return np.clip(a, 0.0, 1.0).astype(np.float32, copy=False)


def compute_forward_reverse_radar(
    fwd_maps: dict[str, np.ndarray],
    rev_maps: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    *,
    cfg: RadarConfig | None = None,
) -> RadarResult:
    """Suppress depth-invariant CT artifacts using forward-vs-reversed model controls.

    Pure NumPy/SciPy CPU computation: requires zero GPU/PyTorch.
    """
    cfg = cfg or RadarConfig()
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.ndim != 2:
        raise ValueError(f"valid_mask must be 2D (H, W), got shape {valid.shape}")
    hw = (int(valid.shape[0]), int(valid.shape[1]))

    expected = tuple(cfg.expected_models)
    missing_fwd = [m for m in expected if m not in fwd_maps]
    missing_rev = [m for m in expected if m not in rev_maps]
    if missing_fwd or missing_rev:
        raise ValueError(
            f"Missing model maps: fwd={missing_fwd}, rev={missing_rev}; expected {expected}"
        )

    suppressed_per_model: dict[str, np.ndarray] = {}
    per_model_osr: dict[str, float] = {}
    n_agree = np.zeros(hw, dtype=np.int32)
    sum_suppressed = np.zeros(hw, dtype=np.float32)
    any_raw_fwd_active = np.zeros(hw, dtype=bool)

    has_valid = bool(np.any(valid))
    for m in expected:
        fwd_m = _to_unit_prob(fwd_maps[m], hw)
        rev_m = _to_unit_prob(rev_maps[m], hw)
        any_raw_fwd_active |= valid & (fwd_m >= cfg.model_active_thresh)

        if has_valid:
            p99_f = float(np.percentile(fwd_m[valid], 99.0))
            p99_r = float(np.percentile(rev_m[valid], 99.0))
            osr_m = float(p99_f / max(p99_r, 1e-4))
        else:
            osr_m = 1.0
        per_model_osr[m] = round(osr_m, 4)

        diff_m = np.clip(fwd_m - float(cfg.rev_penalty) * rev_m, 0.0, 1.0)
        pixel_ok = (
            valid
            & (rev_m <= float(cfg.max_rev_activation))
            & ((fwd_m / np.maximum(rev_m, 1e-3)) >= float(cfg.min_pixel_osr))
        )

        # Component-level reverse-activation rejection over directional foreground candidates only
        active_comp = pixel_ok & (diff_m >= float(cfg.model_active_thresh))
        comp_lbl, n_comp = cc_label(active_comp)
        comp_ok = np.ones(hw, dtype=bool)
        if n_comp > 0:
            flat_lbl = comp_lbl.ravel()
            cnts = np.bincount(flat_lbl, minlength=n_comp + 1)
            f_sum = np.bincount(flat_lbl, weights=fwd_m.ravel(), minlength=n_comp + 1)
            r_sum = np.bincount(flat_lbl, weights=rev_m.ravel(), minlength=n_comp + 1)
            bad_ids = np.zeros(n_comp + 1, dtype=bool)
            for cid in range(1, n_comp + 1):
                if cnts[cid] <= 0:
                    continue
                mf = float(f_sum[cid] / cnts[cid])
                mr = float(r_sum[cid] / cnts[cid])
                if mr > float(cfg.max_rev_activation) or (mf / max(mr, 1e-3)) < float(cfg.min_pixel_osr):
                    bad_ids[cid] = True
            comp_ok = ~bad_ids[comp_lbl]

        supp_m = np.where(pixel_ok & comp_ok, diff_m, 0.0).astype(np.float32)
        suppressed_per_model[m] = supp_m
        active_m = supp_m >= float(cfg.model_active_thresh)
        n_agree += active_m.astype(np.int32)
        sum_suppressed += np.where(active_m, supp_m, 0.0).astype(np.float32)

    req_agree = min(max(int(cfg.min_agree_models), 1), len(expected))
    mean_suppressed = sum_suppressed / np.maximum(n_agree.astype(np.float32), 1.0)
    consensus_map = np.where(valid & (n_agree >= req_agree), mean_suppressed, 0.0).astype(np.float32)

    n_raw_active = int(np.count_nonzero(any_raw_fwd_active))
    if n_raw_active > 0:
        kept_active = int(np.count_nonzero(any_raw_fwd_active & (consensus_map > 0.0)))
        artifact_rejected_frac = float(1.0 - (kept_active / n_raw_active))
    else:
        artifact_rejected_frac = 0.0

    # Score letter-scale stroke geometry & horizontal row periodicity using ink_column_constraints
    ik_cfg = InkConstraintConfig(
        ink_threshold=float(cfg.ink_threshold),
        min_stroke_area_px=int(cfg.min_stroke_area_px),
        max_stroke_area_px=int(cfg.max_stroke_area_px),
    )
    letter_mask, centroids = _filter_letter_scale_strokes(consensus_map, valid, ik_cfg)

    candidate_rows: list[dict[str, Any]] = []
    if centroids:
        centroids_sorted = sorted(centroids, key=lambda item: item[0])
        clusters: list[list[tuple[float, float, int]]] = []
        for item in centroids_sorted:
            if not clusters or (item[0] - float(np.mean([x[0] for x in clusters[-1]]))) > ik_cfg.line_row_merge_px:
                clusters.append([item])
            else:
                clusters[-1].append(item)

        for cl in clusters:
            if len(cl) < 2:
                continue
            ys = [x[0] for x in cl]
            xs = [x[1] for x in cl]
            y_mean = float(np.mean(ys))
            y_min = max(0, int(np.floor(min(ys))) - 4)
            y_max = min(hw[0], int(np.ceil(max(ys))) + 5)
            span_px = float(max(xs) - min(xs))
            row_band = consensus_map[y_min:y_max, :]
            band_mask = letter_mask[y_min:y_max, :]
            mean_int = float(row_band[band_mask].mean()) if np.any(band_mask) else 0.0
            candidate_rows.append(
                {
                    "row_y": round(y_mean, 2),
                    "y_min": y_min,
                    "y_max": y_max,
                    "n_strokes": len(cl),
                    "span_px": round(span_px, 1),
                    "mean_intensity": round(mean_int, 4),
                }
            )

    raw_ink_px = int(np.count_nonzero((consensus_map >= float(cfg.ink_threshold)) & valid))
    letter_px = int(np.count_nonzero(letter_mask))
    letter_purity = float(letter_px / raw_ink_px) if raw_ink_px > 0 else 0.0

    # Horizontal row periodicity from smoothed row-energy profile
    row_profile = np.sum(consensus_map * letter_mask.astype(np.float32), axis=1)
    row_smooth = gaussian_filter1d(row_profile, sigma=2.0) if hw[0] >= 5 else row_profile
    row_energy_frac = float(len(candidate_rows) / max(len(candidate_rows) + 1.5, 1.0))
    if len(candidate_rows) >= 2:
        row_ys = np.array([r["row_y"] for r in candidate_rows], dtype=np.float32)
        spacings = np.diff(row_ys)
        med_sp = float(np.median(spacings))
        if med_sp > 1.0 and len(spacings) >= 2:
            cv_sp = float(np.std(spacings) / med_sp)
            reg_score = float(np.exp(-2.0 * cv_sp))
        else:
            reg_score = 0.75
    elif len(candidate_rows) == 1:
        reg_score = 0.45
    else:
        reg_score = 0.0

    # Small peak-to-mean contrast bonus on row_smooth
    row_contrast = (
        float(np.max(row_smooth) / max(np.mean(row_smooth) + 1e-6, 1e-6))
        if np.any(row_smooth > 0)
        else 0.0
    )
    contrast_term = min(1.0, row_contrast / 6.0)
    row_score = float(np.clip(0.45 * letter_purity + 0.35 * (row_energy_frac * reg_score) + 0.20 * contrast_term, 0.0, 1.0))

    return RadarResult(
        consensus_map=consensus_map,
        suppressed_per_model=suppressed_per_model,
        per_model_osr=per_model_osr,
        n_agree_models=n_agree,
        row_score=round(row_score, 4),
        candidate_rows=candidate_rows,
        artifact_rejected_frac=round(artifact_rejected_frac, 4),
    )


__all__ = [
    "MODEL_REGISTRY",
    "ModelSpec",
    "RadarConfig",
    "RadarResult",
    "compute_file_sha256",
    "compute_forward_reverse_radar",
    "download_and_verify_weights",
    "normalize_ct_for_model",
    "resample_stack_864um",
    "slice_stack_for_model",
]
