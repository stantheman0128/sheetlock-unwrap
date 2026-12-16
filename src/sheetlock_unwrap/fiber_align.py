"""Pure-CPU scroll-axis canonicalization and papyrus fiber orientation alignment.

Addresses two documented orientation sensitivities in Vesuvius Challenge ink readers:
  1. Scroll-axis / outward-normal `.tifxyz` orientation sensitivity (ScrollPrize/villa PR #2664):
     lossless 90-degree / flip permutation of a `TifxyzPatch` so axial +Z runs consistently
     along grid rows and outward normals match the right-hand convention.
  2. In-plane papyrus fiber alignment before 2.5D ink inference: 2D gradient structure-tensor
     estimation of the dominant recto fiber angle and reversible `(D, H, W)` stack rotation so
     fibers align horizontally prior to running 2.5D readers, followed by exact inverse mapping
     back onto the original `(H, W)` surface grid.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, rotate

from .tifxyz_io import TifxyzPatch


@dataclass
class OrientationReport:
    """Summary of lossless `.tifxyz` scroll-axis canonicalization."""

    k_rot90: int
    flipped_lr: bool
    dz_drow_before: float
    dz_dcol_before: float
    dz_drow_after: float
    dz_dcol_after: float
    outward_normal_dot_before: float | None
    outward_normal_dot_after: float | None
    area_cm2_before: float
    area_cm2_after: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _patch_z_gradients(z: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    vr = valid[1:, :] & valid[:-1, :]
    vc = valid[:, 1:] & valid[:, :-1]
    dz_r = float(np.median(z[1:, :][vr] - z[:-1, :][vr])) if np.any(vr) else 0.0
    dz_c = float(np.median(z[:, 1:][vc] - z[:, :-1][vc])) if np.any(vc) else 0.0
    return dz_r, dz_c


def _patch_outward_normal_dot(
    patch: TifxyzPatch,
    z_to_umbilicus_yx: Callable[[np.ndarray], np.ndarray] | None,
) -> float | None:
    if z_to_umbilicus_yx is None:
        return None
    _, _, centroids, normals, _ = patch.quad_geometry()
    if len(centroids) == 0:
        return None
    umb_yx = np.asarray(z_to_umbilicus_yx(centroids[:, 2]), dtype=np.float64)
    rad_xy = np.column_stack([centroids[:, 0] - umb_yx[:, 1], centroids[:, 1] - umb_yx[:, 0]])
    rad_norm = np.linalg.norm(rad_xy, axis=1, keepdims=True)
    ok = rad_norm[:, 0] > 1e-6
    if not np.any(ok):
        return None
    rad_unit = rad_xy[ok] / rad_norm[ok]
    n_xy = normals[ok, :2]
    return float(np.median(np.sum(n_xy * rad_unit, axis=1)))


def _transform_patch_grid(patch: TifxyzPatch, k_rot90: int, flip_lr: bool) -> TifxyzPatch:
    def _xform(arr: np.ndarray) -> np.ndarray:
        out = np.rot90(arr, k=k_rot90)
        if flip_lr:
            out = np.fliplr(out)
        return np.ascontiguousarray(out)

    meta = dict(patch.meta)
    scale = meta.get("scale")
    if isinstance(scale, (list, tuple)) and len(scale) == 2 and (k_rot90 % 2 == 1):
        meta["scale"] = [scale[1], scale[0]]

    return TifxyzPatch(
        name=patch.name,
        x=_xform(patch.x),
        y=_xform(patch.y),
        z=_xform(patch.z),
        valid=_xform(patch.valid),
        meta=meta,
        source_path=patch.source_path,
    )


def canonicalize_tifxyz_scroll_orientation(
    patch: TifxyzPatch,
    *,
    z_to_umbilicus_yx: Callable[[np.ndarray], np.ndarray] | None = None,
    voxel_size_um: float = 9.362,
) -> tuple[TifxyzPatch, OrientationReport]:
    """Losslessly reorient a `.tifxyz` grid so axial +Z runs along increasing rows.

    Uses exact index permutations (`np.rot90` and optional `np.fliplr` when `z_to_umbilicus_yx`
    indicates an inward-facing right-hand normal) so vertex coordinates and surface area are
    preserved without interpolation.
    """
    dz_r0, dz_c0 = _patch_z_gradients(patch.z, patch.valid)
    dot0 = _patch_outward_normal_dot(patch, z_to_umbilicus_yx)
    area0 = patch.area_cm2(voxel_size_um=voxel_size_um)

    best_k = 0
    best_dz_r = -float("inf")
    for k in range(4):
        cand_z = np.rot90(patch.z, k=k)
        cand_v = np.rot90(patch.valid, k=k)
        dz_r, _ = _patch_z_gradients(cand_z, cand_v)
        if dz_r > best_dz_r:
            best_dz_r = dz_r
            best_k = k

    aligned = _transform_patch_grid(patch, k_rot90=best_k, flip_lr=False)
    flipped_lr = False
    dot1 = _patch_outward_normal_dot(aligned, z_to_umbilicus_yx)
    if dot1 is not None and dot1 < 0.0:
        aligned = _transform_patch_grid(patch, k_rot90=best_k, flip_lr=True)
        flipped_lr = True
        dot1 = _patch_outward_normal_dot(aligned, z_to_umbilicus_yx)

    dz_r1, dz_c1 = _patch_z_gradients(aligned.z, aligned.valid)
    area1 = aligned.area_cm2(voxel_size_um=voxel_size_um)
    report = OrientationReport(
        k_rot90=int(best_k),
        flipped_lr=bool(flipped_lr),
        dz_drow_before=round(dz_r0, 4),
        dz_dcol_before=round(dz_c0, 4),
        dz_drow_after=round(dz_r1, 4),
        dz_dcol_after=round(dz_c1, 4),
        outward_normal_dot_before=None if dot0 is None else round(dot0, 4),
        outward_normal_dot_after=None if dot1 is None else round(dot1, 4),
        area_cm2_before=round(area0, 6),
        area_cm2_after=round(area1, 6),
    )
    return aligned, report


def _wrap_angle_deg_90(angle_deg: float) -> float:
    wrapped = ((float(angle_deg) + 90.0) % 180.0) - 90.0
    if wrapped <= -90.0:
        wrapped += 180.0
    return wrapped


def estimate_papyrus_fiber_angle_deg(
    slab_or_img: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    sigma_grad: float = 1.0,
    sigma_tensor: float = 4.0,
    erode_border_px: int = 2,
) -> dict[str, float]:
    """Estimate dominant 2D papyrus fiber orientation in degrees within (-90, 90].

    Angle convention: `0.0` deg = horizontal fibers along image columns (`+x`),
    positive angles rotate from `+x` toward `+y` (image rows downward).
    If a 3D `(D, H, W)` surface slab is provided, the central up to 3 recto slices are averaged.
    """
    arr = np.asarray(slab_or_img, dtype=np.float32)
    if arr.ndim == 3:
        mid = arr.shape[0] // 2
        lo = max(0, mid - 1)
        hi = min(arr.shape[0], mid + 2)
        img = np.mean(arr[lo:hi], axis=0, dtype=np.float32)
    elif arr.ndim == 2:
        img = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (D, H, W) array, got shape {arr.shape}")

    if valid_mask is None:
        mask = np.isfinite(img) & (img > 0.0)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(img)
        if mask.shape != img.shape:
            raise ValueError(f"valid_mask shape {mask.shape} != image shape {img.shape}")

    if erode_border_px > 0 and min(mask.shape) > 2 * erode_border_px + 2:
        eroded = binary_erosion(mask, iterations=int(erode_border_px))
        if np.any(eroded):
            mask = eroded

    if int(mask.sum()) < 16:
        return {"angle_deg": 0.0, "coherence": 0.0, "valid_pixels": int(mask.sum())}

    fill_val = float(np.median(img[mask]))
    clean = np.where(np.isfinite(img) & (img > 0.0), img, fill_val).astype(np.float32)

    gy = gaussian_filter(clean, sigma=float(sigma_grad), order=(1, 0), mode="nearest")
    gx = gaussian_filter(clean, sigma=float(sigma_grad), order=(0, 1), mode="nearest")
    jxx = gaussian_filter(gx * gx, sigma=float(sigma_tensor), mode="nearest")
    jxy = gaussian_filter(gx * gy, sigma=float(sigma_tensor), mode="nearest")
    jyy = gaussian_filter(gy * gy, sigma=float(sigma_tensor), mode="nearest")

    s_xx = float(jxx[mask].sum(dtype=np.float64))
    s_xy = float(jxy[mask].sum(dtype=np.float64))
    s_yy = float(jyy[mask].sum(dtype=np.float64))
    denom = s_xx + s_yy + 1e-12
    diff = s_xx - s_yy
    coherence = float(math.hypot(diff, 2.0 * s_xy) / denom)

    # Principal eigenvector of J points along maximum gradient (perpendicular to fibers);
    # fiber tangent is rotated by 90 degrees from the principal gradient axis.
    grad_angle_deg = 0.5 * math.degrees(math.atan2(2.0 * s_xy, diff))
    fiber_angle_deg = _wrap_angle_deg_90(grad_angle_deg + 90.0)
    return {
        "angle_deg": round(fiber_angle_deg, 3),
        "coherence": round(coherence, 4),
        "valid_pixels": int(mask.sum()),
    }


def align_surface_stack_to_horizontal_fibers(
    stack_dhw: np.ndarray,
    *,
    angle_deg: float | None = None,
    valid_mask: np.ndarray | None = None,
    min_coherence: float = 0.05,
    order: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rotate a `(D, H, W)` or `(H, W)` surface array so dominant papyrus fibers run horizontally.

    Returns `(rotated_array, meta)` where `meta` can be passed directly to
    `invert_surface_map_alignment` to rotate 2D predictions back onto the original `(H, W)` grid.
    """
    arr = np.asarray(stack_dhw)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (H, W) or 3D (D, H, W) array, got shape {arr.shape}")

    orig_hw = (int(arr.shape[-2]), int(arr.shape[-1]))
    if angle_deg is None:
        est = estimate_papyrus_fiber_angle_deg(arr, valid_mask=valid_mask)
        detected_deg = float(est["angle_deg"])
        coherence = float(est["coherence"])
        effective_deg = detected_deg if coherence >= float(min_coherence) else 0.0
    else:
        detected_deg = _wrap_angle_deg_90(float(angle_deg))
        coherence = 1.0
        effective_deg = detected_deg

    # In scipy.ndimage.rotate(axes=(1, 0)) on (y, x), positive angle rotates +x toward +y,
    # so rotating by +effective_deg brings a fiber at +effective_deg back onto the +x axis.
    # Verify convention consistently: axes=(0, 1) rotates +y toward +x by +theta, so to move
    # (cos(theta), sin(theta)) -> (1, 0) we rotate by +theta with axes=(0, 1) (equiv. -theta with axes=(1, 0)).
    applied_rotate_deg = float(effective_deg)
    if abs(applied_rotate_deg) < 0.25:
        meta = {
            "orig_hw": list(orig_hw),
            "rot_hw": list(orig_hw),
            "detected_angle_deg": round(detected_deg, 3),
            "coherence": round(coherence, 4),
            "applied_rotate_deg": 0.0,
            "skipped": True,
        }
        return arr.copy(), meta

    if arr.ndim == 2:
        rot = rotate(
            arr.astype(np.float32, copy=False),
            angle=applied_rotate_deg,
            axes=(0, 1),
            reshape=True,
            order=int(order),
            mode="constant",
            cval=0.0,
        )
    else:
        planes = [
            rotate(
                arr[i].astype(np.float32, copy=False),
                angle=applied_rotate_deg,
                axes=(0, 1),
                reshape=True,
                order=int(order),
                mode="constant",
                cval=0.0,
            )
            for i in range(arr.shape[0])
        ]
        rot = np.stack(planes, axis=0)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        rot = np.clip(np.rint(rot), info.min, info.max).astype(arr.dtype)
    else:
        rot = rot.astype(arr.dtype, copy=False)

    meta = {
        "orig_hw": list(orig_hw),
        "rot_hw": [int(rot.shape[-2]), int(rot.shape[-1])],
        "detected_angle_deg": round(detected_deg, 3),
        "coherence": round(coherence, 4),
        "applied_rotate_deg": round(applied_rotate_deg, 3),
        "skipped": False,
    }
    return rot, meta


def invert_surface_map_alignment(
    pred_rot_hw: np.ndarray,
    meta: dict[str, Any],
    *,
    order: int = 1,
) -> np.ndarray:
    """Invert `align_surface_stack_to_horizontal_fibers` on a 2D `(H_rot, W_rot)` prediction map."""
    arr = np.asarray(pred_rot_hw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) prediction map, got shape {arr.shape}")

    orig_h, orig_w = int(meta["orig_hw"][0]), int(meta["orig_hw"][1])
    applied = float(meta.get("applied_rotate_deg", 0.0))
    if meta.get("skipped", False) or abs(applied) < 0.25:
        return arr[:orig_h, :orig_w].copy()

    unrot = rotate(
        arr,
        angle=-applied,
        axes=(0, 1),
        reshape=True,
        order=int(order),
        mode="constant",
        cval=0.0,
    )
    uh, uw = unrot.shape
    r0 = max(0, (uh - orig_h) // 2)
    c0 = max(0, (uw - orig_w) // 2)
    out = unrot[r0 : r0 + orig_h, c0 : c0 + orig_w]
    if out.shape != (orig_h, orig_w):
        pad_h = max(0, orig_h - out.shape[0])
        pad_w = max(0, orig_w - out.shape[1])
        out = np.pad(out, ((0, pad_h), (0, pad_w)), mode="edge")[:orig_h, :orig_w]
    return np.ascontiguousarray(out, dtype=np.float32)
