# `sheetlock-unwrap`

**Merger-safe multi-seed papyrus unwrapping, normal-ray holonomy sheet-switch auto-cropping, non-colliding CT ridge snapping, native `fit_spiral.py` winding-ray export, and 2D-ink same-winding 3D constraints for Vesuvius Challenge scrolls.**

Built to plug directly into [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (`vc_grow_seg_from_seed` PR [#2900](https://github.com/ScrollPrize/villa/pull/2900) Merger-Safe Sheet Lock and `spiral-fitting/fit_spiral.py`'s native `winding_inference_crossings` v1 store). Works with **0% GPU** and equally well on **split scrolls that lack both an umbilicus and lasagna fields** (such as `PHerc. 0846B`).

---

## Why this exists

Unwrapping carbonized Herculaneum scrolls at scale repeatedly hits three bottlenecks:

1. **Silent sheet switches at compressed Y-junction mergers**: automatic single-seed growers jump across adjacent wraps when inter-sheet gaps pinch shut, corrupting downstream renders unless manually inspected and cropped in VC3D.
2. **Missing open-source geometric winding-ray producer for `fit_spiral.py`**: upstream `fit_spiral.py` defaults to `dense_spacing_mode = "winding_model"` consuming `winding_inference_crossings` (`format_version = 1`), yet no standalone geometry tool automatically audits `tifxyz` stacks, splits rays across untracked gaps, and exports verified crossing-ray stores.
3. **Unused 2D ink geometry for 3D same-winding constraints**: aligned Greek text lines and dual-flank intercolumnar blank corridors carry high-confidence same-winding evidence that can stabilize tangential spiral fitting.

`sheetlock-unwrap` solves all three in one lightweight, CPU-only MIT-licensed Python package.

---

## Real-Scroll Results

### 1. Merger-Safe Sheet Lock + Holonomy Auto-Cropping (`PHerc. 0846B`, 0% GPU)

On matched single-point seeds inside compressed Y-junction regions of `PHerc. 0846B` (no umbilicus, no lasagna), Merger-Safe Sheet Lock (`PR #2900`, cyan) stays locked onto the true wrap across 10–16 vx junction splits where unmodified `main` (red) jumps wraps, expanding single-seed clean coverage from **1.15 cm² to 4.35 cm²**:

![PHerc. 0846B CT Y-Junction Lock Comparison](docs/figures/pherc0846b_ct_junction_lock_comparison.png)

In downstream 2D ink rendering on `PHerc. 0846B`, locking the surface back onto the physical papyrus ridge reduces surface drift median from **2.00 vx to 1.21 vx (-39.5%)**, sharpening Greek character strokes without manual cleanup:

![PHerc. 0846B Ink Before and After](docs/figures/pherc0846b_ink_before_after.png)

### 2. Native `fit_spiral.py` Gapless Winding-Ray Export & Ink-Line Constraints (`PHerc. 0211`)

Exported rays pass upstream `WindingInferenceStore(..., verify=True)` SHA-256 and canonical fingerprint verification directly. On spatially held-out `PHerc. 0211` (`z = [8625, 8750]`), feeding `sheetlock-unwrap`'s 6,860 gapless outward rays into upstream `fit_spiral.py` cuts held-out relative-winding Huber loss by **-24.4%** and lowers held-out radial MAE from **1.34 to 1.06 wraps** (0% GPU). Combining gapless rays with 27 real 3D Greek ink-line same-winding constraints stabilizes tangential text-line variance (**0.63 -> 0.36 wraps**) while improving radial accuracy:

![PHerc. 0211 fit_spiral Before and After](docs/figures/pherc0211_fit_spiral_before_after.png)

---

## Package Modules

| Module | What it does |
| --- | --- |
| `sheetlock_unwrap.auto_seed_grow` | Coverage-aware multi-seed orchestrator wrapping `vc_grow_seg_from_seed` with PR #2900 Merger-Safe Sheet Lock and `SpatialOccupancyGrid` covered-sheet skipping. |
| `sheetlock_unwrap.ray_holonomy` | Local quad geometry audit (folds, stretch, self-intersection) + global normal-ray stack casting + pairwise loop-closure holonomy sheet-switch detection + surgical `(u, v)` frontier auto-cropping into holonomy-zero `tifxyz` sub-patches. |
| `sheetlock_unwrap.ct_snap` | Bounded-RAM chunked OME-Zarr Non-Colliding CT Label Snapping: snaps drifted vertices back onto true physical papyrus CT ridges while enforcing multi-sheet collision corridors and inter-lamina dark-gap barriers. |
| `sheetlock_unwrap.winding_ray_export` | Splits rays cleanly across missing-sheet voids and exports holonomy-certified rays to `ScrollPrize/villa`'s native `winding_inference_crossings` v1 store + inspectable relative-winding PCL JSON. |
| `sheetlock_unwrap.ink_column_constraints` | Extracts 3D same-winding hard constraints directly from aligned 2D ink text lines and dual-flank intercolumnar blank corridors (rejecting amorphous white-fog blobs and empty outer margins). |
| `sheetlock_unwrap.tifxyz_io` | Clean VC3D `tifxyz` reader/writer with isometric area calculation. |

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

*(Install optional Zarr support via `pip install -e ".[zarr]"` for CT snapping on OME-Zarr volumes.)*

### 1. Audit `tifxyz` patches, auto-crop sheet switches, and export `fit_spiral.py` rays

```bash
sheetlock-unwrap audit \
  --input-dir /path/to/raw_tifxyz_patches \
  --out-dir /path/to/certified_out \
  --umbilicus-json /path/to/umbilicus.json \
  --export-rays
```

Outputs:
- `certified_out/clean_patches/` — holonomy-certified, sheet-switch-cropped VC3D `tifxyz` patches
- `certified_out/winding_inference/` — native `fit_spiral.py --winding-inference` crossing-ray store
- `certified_out/relative_winding_pcls.json` — inspectable multi-winding point collections
- `certified_out/holonomy_report.json` — full audit statistics

### 2. Non-colliding CT ridge snapping

```bash
sheetlock-unwrap snap \
  --input-dir /path/to/clean_patches \
  --ct-zarr /path/to/volume.zarr/0 \
  --out-dir /path/to/snapped_out
```

### 3. Extract 3D same-winding constraints from 2D ink text lines & intercolumnar gaps

```bash
sheetlock-unwrap ink-anchors \
  --patch-dir /path/to/segment.tifxyz \
  --ink-tif /path/to/ink_prediction.tif \
  --out-json /path/to/same_winding_anchors.json
```

---

## License

MIT — see [LICENSE](LICENSE).
