# `sheetlock-unwrap`

**Merger-safe multi-seed papyrus unwrapping, normal-ray holonomy sheet-switch auto-cropping, non-colliding CT ridge snapping, per-scan CT threshold calibration, native `fit_spiral.py` winding-ray export, and 2D-ink same-winding 3D constraints for Vesuvius Challenge scrolls.**

Built to plug directly into [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (`vc_grow_seg_from_seed` PR [#2900](https://github.com/ScrollPrize/villa/pull/2900) Merger-Safe Sheet Lock and `spiral-fitting/fit_spiral.py`'s native `winding_inference_crossings` v1 store). Works with **0% GPU** and equally well on **split scrolls that lack both an umbilicus and lasagna fields** (such as `PHerc. 0846B`).

---

## Why this exists

Unwrapping carbonized Herculaneum scrolls at scale repeatedly hits four practical bottlenecks:

1. **Early termination or sheet switches at compressed Y-junction mergers**: automatic single-seed growers stop short at pinched junctions or jump onto adjacent wraps unless guarded geometrically and against inter-sheet dark air valleys.
2. **Non-transferable fixed uint8 CT thresholds across scans**: fixed CT dark-gap thresholds tuned on one scan can be too strict or too loose on another scan with a different energy or dynamic range.
3. **Missing open-source geometric winding-ray producer for `fit_spiral.py`**: upstream `fit_spiral.py` defaults to `dense_spacing_mode = "winding_model"` consuming `winding_inference_crossings` (`format_version = 1`), yet no standalone geometry tool automatically audits `tifxyz` stacks, flags contradictions vs. insufficient overlap, splits rays across untracked gaps, and exports verified crossing-ray stores.
4. **Unused 2D ink geometry for 3D same-winding constraints**: aligned Greek text lines and dual-flank intercolumnar blank corridors carry same-winding evidence that can help stabilize tangential spiral fitting.

`sheetlock-unwrap` addresses all four in one lightweight, CPU-only MIT-licensed Python package (`22/22` unit tests passing).

---

## Real-Scroll Results

### 1. End-to-End C++ Merger-Safe Sheet Lock + CT & 2.5D Polarity Verification (`PHerc. 0846B`, `PR #2900`)

Evaluated on public `PHerc. 0846B` (`20250804142305-9.362um-1.2m-113keV-masked.zarr`, split scroll with no umbilicus or lasagna) comparing `ScrollPrize/villa` PR [#2900](https://github.com/ScrollPrize/villa/pull/2900) (`4fed630dfd0c`, all 3 C++ unit test targets passing) against `main` (`f182f60bde29`; full reproduction log in [PR #2900 comment](https://github.com/ScrollPrize/villa/pull/2900#issuecomment-7685059034)):

![PHerc. 0846B PR #2900 End-to-End Case Study](docs/figures/pherc0846b_pr2900_end_to_end_case_study.png)

- **Seed B (`(2950, 3687, 4580)`, matched 1-thread deterministic)**: `main` stops at **`0.478 cm²`**, truncating a strong forward-polarity feature at the junction boundary. `PR #2900` with CT gap gating (`S3`) extends the trace to **`1.505 cm²` (`3.15×`)** with **`0.000%` folded quads** and **`0.9966` UV aspect ratio** (`step_v/u = 20.01/20.08 vx` at `scale = 0.05`). Orthogonal 3D CT inspection at `Z = 4960, X = 3173–3201` shows `S3` (CT-on) stays locked on the bright papyrus sheet (`mean CT = 116.6`, Band 2 `CT = 146.1`) whereas `S2` (CT-off) dips into an inter-sheet air pocket (`mean CT = 36.4`, Band 2 `CT = 31.0`). Under unmodified MIT `reader-v3 + reader-v4`, `S3` preserves spatial continuity across the junction with forward (`+n`) `p99 = 0.794` (`2.85% >= 0.7`) vs. reverse (`-n`) negative control `p99 = 0.408` (`0.00% >= 0.7`, polarity ratio **`1.95×`**, vs. `1.77×` for CT-off `S2`). *(Reported strictly as model polarity response and surface continuity, not as independently verified papyrological transcription.)*
- **Seed A (`(2561.8, 3551.6, 4589.7)`, in-scroll blank-wrap negative control)**: `main` stops at `0.256 cm²` (`gen = 15`), while `PR #2900` CT-on extends **`5.82×`** to **`1.488 cm²`** (`gen = 77`, `0.000%` folded quads, `0.9996` UV aspect ratio) across continuous papyrus fibers (`mean CT = 116.6`, `78.8% >= 95`). On this blank wrap, `reader-v3 + reader-v4` stays flat in both orientations (`+n` `p99 = 0.457` vs. `-n` `0.453`, ratio **`1.01×`**, `0.00% >= 0.7`), confirming the pipeline does not fabricate strokes on uninked papyrus.
- **Per-scan CT calibration parity**: running `calibrate_merger_ct_thresholds` (`p40` / `0.30 * (p90 - p10)`) directly on `PHerc. 0846B` CT data produces **`95.0 / 28.5`** on the `Z = 4940–4980` slab (`3.72M` non-zero voxels) and **`102.0 / 29.4`** on the full `99.15M`-voxel S3 box, closely matching the manually tuned `95.0 / 28.0` thresholds while scaling automatically under contrast/affine shifts.

### 2. Held-Out 32-Trace C++ Tail-Recovery Benchmark (`PHerc. 0211` & `PHerc. 0841`)

Across **32 held-out C++ traces** scored with triangle ray-hit metrics (`near_4` within 4 vx of the true continuation, `far_4` on wrong sheets, and `no_hit`), opt-in Merger Lock improves true-sheet recovery specifically at junctions and tight rolls while confirming why `merger_lock_enable = false` should remain opt-in on clean, smooth sheets:

| Held-out test case | Region type | `main` (`near_4` / `far_4`) | `PR #2900` (`near_4` / `far_4`) | Delta (`near_4` / `far_4`) |
| --- | --- | --- | --- | --- |
| `PHerc. 0211 r03-c110` | Compressed junction | `37.18%` / `36.38%` (`p50 = 3.96 vx`) | `48.81%` / `24.59%` (`p50 = 2.72 vx`, CT-off demo; defaults `42.48%` / `30.93%`) | **`+11.64 pp`** / **`-11.78 pp`** |
| `PHerc. 0841 896-r025-c085` | `92.7°` tight roll (untouched) | `30.56%` / `66.99%` (`p50 = 7.15 vx`) | `41.25%` / `45.95%` (`p50 = 4.45 vx`, defaults-on) | **`+10.69 pp`** / **`-21.04 pp`** |
| `PHerc. 0841 w00-r085-c035` | Clean smooth sheet | **`81.02%`** / `18.39%` | `71.28%` / `19.25%` (defaults-on) | `-9.74 pp` (use default growth) |
| `PHerc. 0841 w00-neg-shift12` | `+12 vx` wrong-sheet negative control | `4.9%–10.3%` `near_4` (`77.4%–94.7%` `far_4`) across all settings | — | Passes negative control |

### 3. CT Ridge Snapping & Multi-Seed Holonomy Auditing (`PHerc. 0846B`)

- **Non-colliding CT snapping** (`sheetlock_unwrap.ct_snap`): snaps drifted vertices back onto local CT papyrus ridges subject to symmetric half-clearance multi-sheet corridors (`0` gap violations across parallel and curved synthetic tests) and inter-lamina dark-gap barriers. On an earlier `PHerc. 0846B` multi-patch test (`B0` vs. `M1b`), snapping reduced full-patch median absolute surface offset from **`1.464 -> 0.984 vx`** and right merged-zone median offset from **`2.000 -> 1.209 vx` (-39.5%)** (with the `>= 8 vx` tail essentially unchanged at `10.05% -> 10.25%`).
- **Normal-ray holonomy sheet-switch cropping** (`sheetlock_unwrap.ray_holonomy`): explicitly classifies each output patch as `certified_consistent`, `insufficient_overlap` (isolated patches with 0 tested neighbor pairs), or `has_contradiction`, and reports both residual contradictions and retained area fraction. On earlier multi-seed `PHerc. 0846B` stacks with inter-seed disagreements (`3/3` contradicting pairs on a 3-seed stack; `3/6` on a 4-seed stack), iterative cropping eliminated all relative contradictions (`0` residual contradictions, exporting `440` and `862` certified crossing rays) while retaining **`63.1%`** and **`52.0%`** of raw input area respectively (explicitly surfacing the cropping area trade-off rather than claiming zero absolute sheet errors).

![PHerc. 0846B CT Y-Junction Lock Comparison](docs/figures/pherc0846b_ct_junction_lock_comparison.png)

![PHerc. 0846B CT-Snap Surface Alignment Comparison](docs/figures/pherc0846b_ink_before_after.png)

### 4. Native `fit_spiral.py` Gapless Winding-Ray Export & Ink-Line Constraints (`PHerc. 0211`)

Exported rays pass upstream `WindingInferenceStore(..., verify=True)` SHA-256 and canonical fingerprint verification directly. On spatially held-out `PHerc. 0211` (`z = [8625, 8750]`), feeding `sheetlock-unwrap`'s 6,860 gapless outward rays into upstream `fit_spiral.py` (0% GPU) cuts held-out relative-winding Huber loss by **`-24.4%`** and lowers held-out radial MAE from **`1.34` to `1.06` wraps** (with tangential drift `0.629` wraps vs. `0.193` for the bare baseline). Adding 27 3D Greek ink-line same-winding constraints to the ray-enabled fit reduces tangential text-line drift from **`0.629` to `0.362` wraps** (net held-out Huber **`-9.1%`** vs. bare baseline):

![PHerc. 0211 fit_spiral Before and After](docs/figures/pherc0211_fit_spiral_before_after.png)

---

## Package Modules

| Module | What it does |
| --- | --- |
| `sheetlock_unwrap.auto_seed_grow` | Coverage-aware multi-seed orchestrator wrapping `vc_grow_seg_from_seed` with PR #2900 Merger-Safe Sheet Lock, normal-aware `SpatialOccupancyGrid` (skipping same-sheet seeds without blocking adjacent parallel wraps), and `calibrate_merger_ct_thresholds` per-scan CT calibration. |
| `sheetlock_unwrap.ray_holonomy` | Local quad geometry audit (folds, stretch, self-intersection) + global normal-ray stack casting + pairwise loop-closure holonomy sheet-switch detection + surgical `(u, v)` frontier auto-cropping with explicit `holonomy_status` and retained-area reporting. |
| `sheetlock_unwrap.ct_snap` | Bounded-RAM chunked OME-Zarr Non-Colliding CT Label Snapping with symmetric half-clearance multi-sheet corridors, inter-lamina dark-gap barriers, and positive-affine-invariant `--auto-calibrate-ct` per-scan percentile calibration. |
| `sheetlock_unwrap.winding_ray_export` | Splits rays cleanly across missing-sheet voids and exports holonomy-certified rays to `ScrollPrize/villa`'s native `winding_inference_crossings` v1 store + inspectable relative-winding PCL JSON. |
| `sheetlock_unwrap.ink_column_constraints` | Extracts 3D same-winding hard constraints directly from aligned 2D ink text lines and dual-flank intercolumnar blank corridors (rejecting amorphous white-fog blobs and empty outer margins). |
| `sheetlock_unwrap.tifxyz_io` | Clean VC3D `tifxyz` reader/writer with isometric area calculation and automatic `bbox` / `area_cm2` recomputation on cropped sub-patches. |

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

*(Install optional Zarr support via `pip install -e ".[zarr]"` for CT snapping and CT threshold calibration directly on OME-Zarr volumes.)*

### 1. Audit `tifxyz` patches, auto-crop sheet switches, and export `fit_spiral.py` rays

```bash
sheetlock-unwrap audit \
  --input-dir /path/to/raw_tifxyz_patches \
  --out-dir /path/to/certified_out \
  --umbilicus-json /path/to/umbilicus.json \
  --export-rays
```

Outputs:
- `certified_out/clean_patches/` — holonomy-audited, sheet-switch-cropped VC3D `tifxyz` patches
- `certified_out/winding_inference/` — native `fit_spiral.py --winding-inference` crossing-ray store
- `certified_out/relative_winding_pcls.json` — inspectable multi-winding point collections
- `certified_out/holonomy_report.json` — full audit statistics (including retained area fraction and `holonomy_status`)

### 2. Non-colliding CT ridge snapping (with optional per-scan calibration)

```bash
sheetlock-unwrap snap \
  --input-dir /path/to/clean_patches \
  --ct-zarr /path/to/volume.zarr/0 \
  --out-dir /path/to/snapped_out \
  --auto-calibrate-ct
```

### 3. Extract 3D same-winding constraints from 2D ink text lines & intercolumnar gaps

```bash
sheetlock-unwrap ink-anchors \
  --patch-dir /path/to/segment.tifxyz \
  --ink-tif /path/to/ink_prediction.tif \
  --out-json /path/to/same_winding_anchors.json
```

### 4. Calibrate per-scan PR #2900 CT dark-gap thresholds

Derive positive-affine-invariant `merger_ct_sheet_min` and `merger_ct_gap_drop` thresholds from a target scan's CT distribution and emit a ready-to-run `vc_grow_seg_from_seed -p` JSON file:

```bash
sheetlock-unwrap calibrate-ct \
  --ct-zarr /path/to/volume.zarr/0 \
  --crop 4940:4980,3400:3600,2800:3300 \
  --out-params-json /path/to/merger_lock_params.json
```

*(Also accepts `--input-npz /path/to/ct_crop.npz` for offline subvolume arrays.)*

---

## License

MIT — see [LICENSE](LICENSE).
