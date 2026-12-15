# `sheetlock-unwrap`

**`GrowPatch` virtual unwrapping (`vc_grow_seg_from_seed` PR [#2900](https://github.com/ScrollPrize/villa/pull/2900) Merger-Safe Sheet Lock), multi-seed orchestration, and optional CPU-only post-processing utilities for Vesuvius Challenge scrolls.**

Built to plug directly into [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (`vc_grow_seg_from_seed` and `spiral-fitting/fit_spiral.py`). Works with **0% GPU** and on **split scrolls that lack both an umbilicus and lasagna fields** (such as `PHerc. 0846B`).

---

## `GrowPatch` Virtual Unwrapping: Merger-Safe Sheet Lock (`PR #2900`)

Carbonized Herculaneum scrolls frequently contain compressed Y-junction mergers and tight, high-curvature rolls where standard single-seed surface growth (`vc_grow_seg_from_seed` on `main`) either stops short at pinched boundaries or jumps across neighboring papyrus layers.

[`ScrollPrize/villa` PR #2900](https://github.com/ScrollPrize/villa/pull/2900) (`4fed630dfd0c`, opt-in via `merger_lock_enable = true`) modifies `GrowPatch.cpp` and `CostFunctions.hpp` with four geometric and intensity guards:

1. **Junction behavior**: when standard step-prediction stalls at a pinched junction, local tangent-plane extrapolation initializes candidate continuation vertices across the constriction while enforcing surface-normal continuity (`max_normal_jump_vx`), bend angle (`max_bend_deg`), and turning-angle (`max_seg_turn_deg`) limits.
2. **Cross-section behavior**: on held-out ground-truth continuation tests (`PHerc. 0211` and `PHerc. 0841`), `defaults-on` (`S1`) increases true-sheet recovery (`near_4`) and reduces wrong-sheet hits (`far_4`) at compressed junctions and tight rolls (`92.7°` roll). On `PHerc. 0846B`, `PR #2900` extends growth past `Z = 4960` (`3.21×` area under `defaults-on`); optional CT dark-gap gating (`ct_gap_enable`) rejects inter-sheet air pockets (`< 50` uint8), though CT intensity alone separates papyrus from air pockets rather than distinguishing two adjacent bright papyrus sheets.
3. **Opt-in trade-offs**: on clean, well-separated smooth sheets (`PHerc. 0841 w00-r085-c035`, `405-r055-c155`, and `PHerc. 0211 r03-c010/c210`), `PR #2900` lowers `near_4` coverage and increases trace time (~1.4×–1.5×), so `merger_lock_enable = false` remains the default on smooth surfaces.

---

## Real-Scroll `GrowPatch` Results (`defaults-on` Headline)

### 1. Held-Out 32-Trace C++ Benchmark (`PHerc. 0211`, `PHerc. 0841`, `PHerc. 0846B`)

All headline `PR #2900` comparisons below use **`S1_pr2900_defaults_on`** (`defaults-on`: `max_normal_jump_vx = 4.2`, `max_bend_deg = 12.0°`, `max_seg_turn_deg = 22.0°`, `max_snap_dist = 4.0`, `ct_gap_enable = false`) against `ScrollPrize/villa` `main` (`f182f60bde29`, `S0_main`). Comparison settings `S2_pr2900_demo_ct_off` (`max_normal_jump_vx = 3.5`, `max_bend_deg = 9.0°`, `max_seg_turn_deg = 16.0°`, `max_snap_dist = 3.0`, `ct_gap_enable = false`) and `S3_pr2900_demo_ct_on` (`ct_gap_enable = true`) are labeled explicitly as secondary comparison values.

#### Headline Summary (`S1 defaults-on` vs `S0 main`)

| Location | Region / Test Type | `S0 main` | `S1 defaults-on` (headline) & secondary settings | Delta (`S1` vs `S0`) |
| --- | --- | --- | --- | --- |
| `PHerc. 0211 r03-c110` | Compressed junction | `37.18% near_4 / 36.38% far_4` (`p50 = 3.96 vx`) | **`42.48% near_4 / 30.93% far_4`** (`p50 = 3.34 vx`; `S2 demo CT-off = 48.81% / 24.59%`, `S3 demo CT-on = 44.86% / 24.69%`) | **`+5.30 pp` / `-5.44 pp`** |
| `PHerc. 0841 896-r025-c085` | `92.7°` tight roll | `30.56% near_4 / 66.99% far_4` (`p50 = 7.15 vx`) | **`41.25% near_4 / 45.95% far_4`** (`p50 = 4.45 vx`; `S2 = 33.38% / 44.82%`, `S3 = 23.85% / 64.26%`) | **`+10.69 pp` / `-21.04 pp`** |
| `PHerc. 0841 w00-r085-c035` | Clean smooth sheet | **`81.02% near_4 / 18.61% far_4`** (`p50 = 1.48 vx`) | `71.28% near_4 / 22.79% far_4` (`p50 = 1.67 vx`; `S2 = 66.17% / 25.05%`, `S3 = 61.25% / 23.99%`) | `-9.75 pp` / `+4.17 pp` (keep default off) |
| `PHerc. 0841 w00-neg-shift12` | `+12 vx` wrong-sheet negative control | `4.90% near_4 / 94.72% far_4` | `10.28% near_4 / 85.35% far_4` (`S2 = 7.74% / 86.52%`, `S3 = 7.54% / 77.42%`) | Passes negative control (`77.4%–94.7%` `far_4`) |
| `PHerc. 0846B seed (2950, 3687, 4580)` | Split-scroll junction (`1T` deterministic) | `0.478 cm²` (`1.00×`) | **`1.533 cm²` (`3.21×`)** (`S2 = 1.528 cm² / 3.20×`, `S3 = 1.505 cm² / 3.15×`) | **`3.21×` area** (same-sheet past `Z = 4960` unverified) |

#### Pre-Specified XY Cross-Section Proof (`PHerc. 0211` & `PHerc. 0841`)

To inspect sheet-jumping directly in XY cross-sections alongside the `PHerc. 0846B` surface-fiber plate below, each held-out target continuation mesh was sliced uniformly at pre-specified `25%`, `50%`, and `75%` axial `Z` planes (`Z = 8009, 8381, 8753` on `PHerc. 0211 r03-c110` and `Z = 13125, 13482, 13840` on `PHerc. 0841 896-r025-c085`), projecting vertices within `±8 vx` of each plane over raw CT with adjacent wraps in frame (ground-truth meshes from Vesuvius Challenge open data / Priyank Aranke under `CC BY-NC 4.0`):

![PR #2900 Pre-Specified Z Cross-Section Proof on PHerc. 0211 and PHerc. 0841](docs/figures/pherc0211_0841_pr2900_cross_section_proof.png)

#### Complete 32-Trace C++ Evaluation Table (8 Locations × 4 Settings)

All values below match `ws3b_pr2900_local_evaluation.json` (`PHerc. 0211` and `PHerc. 0841` scored on `ref_vs_new_pct` triangle ray-hit metrics; `PHerc. 0846B` scored by geometric area and runtime):

| Group | Location | Setting | Full Area (`cm²`) | New Ext (`cm²`) | `near_4` (%) | `far_4` (%) | `no_hit` (%) | `p50` (vx) | Notes / Runtime |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tail-211` | `r03-c010` | `S0_main` | `3.976` | `2.523` | `89.83` | `9.74` | `0.43` | `1.27` | `167.9s` |
| `tail-211` | `r03-c010` | `S1_pr2900_defaults_on` | `3.946` | `2.474` | `87.17` | `11.23` | `1.60` | `1.27` | `-2.66 pp` `near_4`, `238.2s` |
| `tail-211` | `r03-c010` | `S2_pr2900_demo_ct_off` | `3.920` | `2.448` | `85.82` | `11.29` | `2.89` | `1.26` | `245.8s` |
| `tail-211` | `r03-c010` | `S3_pr2900_demo_ct_on` | `3.817` | `2.346` | `82.94` | `8.92` | `8.13` | `1.21` | `335.9s` |
| `tail-211` | `r03-c110` | `S0_main` | `4.071` | `2.683` | `37.18` | `36.38` | `26.13` | `3.96` | Junction baseline, `166.1s` |
| `tail-211` | `r03-c110` | `S1_pr2900_defaults_on` | `4.031` | `2.614` | **`42.48`** | **`30.93`** | `26.16` | `3.34` | **`+5.30 pp` / `-5.44 pp`**, `234.8s` |
| `tail-211` | `r03-c110` | `S2_pr2900_demo_ct_off` | `3.980` | `2.531` | `48.81` | `24.59` | `26.15` | `2.72` | `+11.64 pp` / `-11.78 pp`, `230.8s` |
| `tail-211` | `r03-c110` | `S3_pr2900_demo_ct_on` | `3.877` | `2.425` | `44.86` | `24.69` | `29.93` | `2.89` | `+7.68 pp` / `-11.69 pp`, `351.1s` |
| `tail-211` | `r03-c210` | `S0_main` | `4.121` | `2.590` | `98.51` | `1.49` | `0.00` | `0.70` | Smooth baseline, `164.5s` |
| `tail-211` | `r03-c210` | `S1_pr2900_defaults_on` | `4.070` | `2.529` | `97.15` | `2.85` | `0.00` | `0.69` | `-1.36 pp` `near_4`, `235.2s` |
| `tail-211` | `r03-c210` | `S2_pr2900_demo_ct_off` | `4.060` | `2.517` | `96.87` | `3.09` | `0.04` | `0.70` | `232.4s` |
| `tail-211` | `r03-c210` | `S3_pr2900_demo_ct_on` | `3.894` | `2.352` | `86.64` | `3.44` | `9.88` | `0.73` | `348.8s` |
| `heldout_0841` | `w00-r085-c035` | `S0_main` | `4.248` | `2.687` | **`81.02`** | `18.61` | `0.24` | `1.48` | Smooth baseline, `208.6s` |
| `heldout_0841` | `w00-r085-c035` | `S1_pr2900_defaults_on` | `3.885` | `2.332` | `71.28` | `22.79` | `5.69` | `1.67` | `-9.75 pp` `near_4`, `313.3s` |
| `heldout_0841` | `w00-r085-c035` | `S2_pr2900_demo_ct_off` | `3.853` | `2.309` | `66.17` | `25.05` | `8.65` | `1.93` | `334.4s` |
| `heldout_0841` | `w00-r085-c035` | `S3_pr2900_demo_ct_on` | `3.719` | `2.168` | `61.25` | `23.99` | `14.52` | `1.90` | `478.1s` |
| `heldout_0841` | `896-r025-c085` | `S0_main` | `4.093` | `2.562` | `30.56` | `66.99` | `2.21` | `7.15` | Tight-roll baseline, `204.4s` |
| `heldout_0841` | `896-r025-c085` | `S1_pr2900_defaults_on` | `3.977` | `2.479` | **`41.25`** | **`45.95`** | `12.42` | `4.45` | **`+10.69 pp` / `-21.04 pp`**, `293.5s` |
| `heldout_0841` | `896-r025-c085` | `S2_pr2900_demo_ct_off` | `3.880` | `2.373` | `33.38` | `44.82` | `21.40` | `5.70` | `+2.82 pp` / `-22.17 pp`, `329.0s` |
| `heldout_0841` | `896-r025-c085` | `S3_pr2900_demo_ct_on` | `3.851` | `2.341` | `23.85` | `64.26` | `11.14` | `9.12` | `444.6s` |
| `heldout_0841` | `405-r055-c155` | `S0_main` | `4.139` | `2.548` | `34.47` | `54.11` | `10.37` | `6.13` | `227.1s` |
| `heldout_0841` | `405-r055-c155` | `S1_pr2900_defaults_on` | `3.965` | `2.379` | `27.17` | `57.04` | `15.04` | `6.49` | `-7.30 pp` `near_4`, `320.1s` |
| `heldout_0841` | `405-r055-c155` | `S2_pr2900_demo_ct_off` | `3.922` | `2.342` | `24.37` | `59.06` | `15.68` | `7.34` | `341.2s` |
| `heldout_0841` | `405-r055-c155` | `S3_pr2900_demo_ct_on` | `3.799` | `2.225` | `20.20` | `50.80` | `28.35` | `7.43` | `504.5s` |
| `heldout_0841` | `w00-neg-shift12` | `S0_main` | `4.252` | `2.754` | `4.90` | `94.72` | `0.09` | `12.20` | `+12 vx` wrong-sheet ctrl, `209.7s` |
| `heldout_0841` | `w00-neg-shift12` | `S1_pr2900_defaults_on` | `3.925` | `2.416` | `10.28` | `85.35` | `4.22` | `10.53` | `331.8s` |
| `heldout_0841` | `w00-neg-shift12` | `S2_pr2900_demo_ct_off` | `3.844` | `2.344` | `7.74` | `86.52` | `5.53` | `11.19` | `276.7s` |
| `heldout_0841` | `w00-neg-shift12` | `S3_pr2900_demo_ct_on` | `3.678` | `2.172` | `7.54` | `77.42` | `14.99` | `10.82` | `333.9s` |
| `PHerc0846B` | `seed (2950, 3687, 4580)` | `S0_main` | `0.478` | — | — | — | — | — | `max_gen = 20`, `42×42`, `26.0s` |
| `PHerc0846B` | `seed (2950, 3687, 4580)` | `S1_pr2900_defaults_on` | **`1.533`** | — | — | — | — | — | **`3.21×`**, `max_gen = 62`, `59×125`, `118.5s` |
| `PHerc0846B` | `seed (2950, 3687, 4580)` | `S2_pr2900_demo_ct_off` | `1.528` | — | — | — | — | — | `3.20×`, `max_gen = 62`, `59×125`, `114.8s` |
| `PHerc0846B` | `seed (2950, 3687, 4580)` | `S3_pr2900_demo_ct_on` | `1.505` | — | — | — | — | — | `3.15×`, `max_gen = 63`, `59×126`, `178.8s` |

### 2. `PHerc. 0846B` End-to-End Case Study (`PR #2900` vs `main`)

Evaluated on public `PHerc. 0846B` (`20250804142305-9.362um-1.2m-113keV-masked.zarr`, split scroll with no umbilicus or lasagna) comparing `ScrollPrize/villa` PR [#2900](https://github.com/ScrollPrize/villa/pull/2900) (`4fed630dfd0c`, all 3 C++ unit test targets passing) against `main` (`f182f60bde29`; full reproduction log in [PR #2900 comment](https://github.com/ScrollPrize/villa/pull/2900#issuecomment-7685059034)):

![PHerc. 0846B PR #2900 End-to-End Case Study](docs/figures/pherc0846b_pr2900_end_to_end_case_study.png)

> **Figure plate note**: The 5-row plate above renders `S0_main` (`0.478 cm²`), `S2_pr2900_demo_ct_off` (`1.528 cm²`, `3.20×`), and `S3_pr2900_demo_ct_on` (`1.505 cm²`, `3.15×`) from `phase2_0846b_e2e_metrics.json`, while the **`S1 defaults-on = 1.533 cm² (3.21×)`** headline above comes from the 32-trace `ws3b_pr2900_local_evaluation.json` benchmark.

- **Seed B (`(2950, 3687, 4580)`, matched 1-thread deterministic)**: `main` stops at **`0.478 cm²`**, truncating a forward-polarity feature at the junction boundary. Under **`S1 defaults-on`**, the trace extends **`3.21×` to `1.533 cm²`** (`0.000%` folded quads; comparison runs `S2 demo CT-off = 1.528 cm²` / `3.20×`, `S3 demo CT-on = 1.505 cm²` / `3.15×` with `0.9966` UV aspect ratio and `step_v/u = 20.01/20.08 vx` at `scale = 0.05`).
- **Local `Z = 4960` CT dip vs. whole-patch CT**: whole-patch CT means (`114.9` on `S2` CT-off vs. `114.4` on `S3` CT-on) and air `< 50` fractions (`3.52%` on `S2` vs. `4.00%` on `S3`) are comparable across the full patch. At the local `Z = 4960, X = 3173–3201` junction region, `S2` (CT-off) shows a local dip (`mean CT = 36.4`, Band 2 `31.0`) compared with `116.6` on `S3` (Band 2 `146.1`), `114.3` on `S1` (Band 2 `136.7`), and `121.5` on `S0_main` (Band 2 `142.4`).
- **2.5D polarity response and ground-truth limitation**: under unmodified MIT `reader-v3 + reader-v4`, `S3` yields forward (`+n`) `p99 = 0.794` (`2.85% >= 0.7`) vs. reverse (`-n`) `p99 = 0.408` (`0.00% >= 0.7`, ratio `1.95×`; `S2` ratio `1.77×`), reported strictly as model polarity response and surface continuity rather than verified papyrological transcription. Because `PHerc. 0846B` has `0` official reference segments on public S3, **the area increase on `PHerc. 0846B` is reproducible, while same-sheet identity past `Z = 4960` remains unverified against an independent ground-truth mesh.**
- **Seed A (`(2561.8, 3551.6, 4589.7)`, uninked wrap locus)**: `main` stops at `0.256 cm²` (`gen = 15`), while `PR #2900` CT-on extends **`5.82×` to `1.488 cm²`** (`gen = 77`, `0.000%` folded quads, `0.9996` UV aspect ratio) across papyrus fibers (`mean CT = 116.6`, `78.8% >= 95`). On this uninked wrap locus, unmodified `reader-v3 + reader-v4` shows a low flat response in both orientations (`+n` `p99 = 0.457` vs. `-n` `p99 = 0.453`, ratio `1.01×`, `0.00% >= 0.7`); this tests one model pair at one locus and does not alone establish non-fabrication across all settings or models.

---

## Optional CPU-Only Post-Processing & `fit_spiral.py` Utilities

Beyond `GrowPatch` unwrapping, `sheetlock-unwrap` provides MIT-licensed, CPU-only Python utilities (`22/22` unit tests passing) for multi-seed orchestration, post-growth auditing/snapping, per-scan CT calibration, and `fit_spiral.py` ray export.

### 1. CT Ridge Snapping & Multi-Seed Holonomy Auditing (`PHerc. 0846B`)

- **Non-colliding CT snapping** (`sheetlock_unwrap.ct_snap`): snaps drifted vertices back onto local CT papyrus ridges subject to symmetric half-clearance multi-sheet corridors (`0` gap violations across parallel and curved synthetic tests) and inter-lamina dark-gap barriers. On an earlier `PHerc. 0846B` multi-patch test (`B0` vs. `M1b`), snapping reduced full-patch median absolute surface offset from **`1.464 -> 0.984 vx`** and right merged-zone median offset from **`2.000 -> 1.209 vx` (-39.5%)** (with the `>= 8 vx` tail essentially unchanged at `10.05% -> 10.25%`).
- **Normal-ray holonomy sheet-switch cropping** (`sheetlock_unwrap.ray_holonomy`): explicitly classifies each output patch as `certified_consistent`, `insufficient_overlap` (isolated patches with 0 tested neighbor pairs), or `has_contradiction`, and reports both residual contradictions and retained area fraction. On earlier multi-seed `PHerc. 0846B` stacks with inter-seed disagreements (`3/3` contradicting pairs on a 3-seed stack; `3/6` on a 4-seed stack), iterative cropping eliminated all relative contradictions (`0` residual contradictions, exporting `440` and `862` certified crossing rays) while retaining **`63.1%`** and **`52.0%`** of raw input area respectively (explicitly surfacing the cropping area trade-off rather than claiming zero absolute sheet errors).

![PHerc. 0846B CT Y-Junction Lock Comparison](docs/figures/pherc0846b_ct_junction_lock_comparison.png)

![PHerc. 0846B CT-Snap Surface Alignment Comparison](docs/figures/pherc0846b_ink_before_after.png)

### 2. Native `fit_spiral.py` Gapless Winding-Ray Export & Ink-Line Constraints (`PHerc. 0211`)

Exported rays pass upstream `WindingInferenceStore(..., verify=True)` SHA-256 and canonical fingerprint verification directly. On spatially held-out `PHerc. 0211` (`z = [8625, 8750]`), feeding `sheetlock-unwrap`'s 6,860 gapless outward rays into upstream `fit_spiral.py` (0% GPU) cuts held-out relative-winding Huber loss by **`-24.4%`** and lowers held-out radial MAE from **`1.34` to `1.06` wraps** (with tangential drift `0.629` wraps vs. `0.193` for the bare baseline). Adding 27 3D Greek ink-line same-winding constraints to the ray-enabled fit reduces tangential text-line drift from **`0.629` to `0.362` wraps** (net held-out Huber **`-9.1%`** vs. bare baseline):

![PHerc. 0211 fit_spiral Before and After](docs/figures/pherc0211_fit_spiral_before_after.png)

*(Note: this ablation compares `fit_spiral.py` with and without exported crossing rays/ink anchors; it has not yet been benchmarked head-to-head against upstream `fibers` or `scrollprize/winding_surface_model`.)*

### 3. Per-Scan CT Threshold Calibration Parity (`PHerc. 0846B`)

Running `calibrate_merger_ct_thresholds` (`p40` / `0.30 * (p90 - p10)`) directly on `PHerc. 0846B` CT data produces **`95.0 / 28.5`** on the `Z = 4940–4980` slab (`3.72M` non-zero voxels) and **`102.0 / 29.4`** on the full `99.15M`-voxel box, closely matching the `95.0 / 28.0` thresholds while scaling automatically under contrast/affine shifts.

---

## Package Modules & CLI Reference

### Package Modules

| Module | What it does |
| --- | --- |
| `sheetlock_unwrap.auto_seed_grow` | Coverage-aware multi-seed orchestrator wrapping `vc_grow_seg_from_seed` with PR #2900 Merger-Safe Sheet Lock, normal-aware `SpatialOccupancyGrid` (skipping same-sheet seeds without blocking adjacent parallel wraps), and `calibrate_merger_ct_thresholds` per-scan CT calibration. |
| `sheetlock_unwrap.ray_holonomy` | Local quad geometry audit (folds, stretch, self-intersection) + global normal-ray stack casting + pairwise loop-closure holonomy sheet-switch detection + surgical `(u, v)` frontier auto-cropping with explicit `holonomy_status` and retained-area reporting. |
| `sheetlock_unwrap.ct_snap` | Bounded-RAM chunked OME-Zarr Non-Colliding CT Label Snapping with symmetric half-clearance multi-sheet corridors, inter-lamina dark-gap barriers, and positive-affine-invariant `--auto-calibrate-ct` per-scan percentile calibration. |
| `sheetlock_unwrap.winding_ray_export` | Splits rays cleanly across missing-sheet voids and exports holonomy-certified rays to `ScrollPrize/villa`'s native `winding_inference_crossings` v1 store + inspectable relative-winding PCL JSON. |
| `sheetlock_unwrap.ink_column_constraints` | Extracts 3D same-winding hard constraints directly from aligned 2D ink text lines and dual-flank intercolumnar blank corridors (rejecting amorphous white-fog blobs and empty outer margins). |
| `sheetlock_unwrap.tifxyz_io` | Clean VC3D `tifxyz` reader/writer with isometric area calculation and automatic `bbox` / `area_cm2` recomputation on cropped sub-patches. |

### Installation & Quickstart

Try the self-contained 3-minute CPU-only quickstart notebook (`0%` GPU, synthetic 3-wrap audit + crossing-ray export + CT ridge snap + threshold calibration): [`examples/sheetlock_unwrap_quickstart_colab.ipynb`](examples/sheetlock_unwrap_quickstart_colab.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stantheman0128/sheetlock-unwrap/blob/main/examples/sheetlock_unwrap_quickstart_colab.ipynb)

```bash
pip install -e ".[dev]"
pytest -v
```

*(Install optional Zarr support via `pip install -e ".[zarr]"` for CT snapping and CT threshold calibration directly on OME-Zarr volumes.)*

#### 1. Audit `tifxyz` patches, auto-crop sheet switches, and export `fit_spiral.py` rays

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

#### 2. Non-colliding CT ridge snapping (with optional per-scan calibration)

```bash
sheetlock-unwrap snap \
  --input-dir /path/to/clean_patches \
  --ct-zarr /path/to/volume.zarr/0 \
  --out-dir /path/to/snapped_out \
  --auto-calibrate-ct
```

#### 3. Extract 3D same-winding constraints from 2D ink text lines & intercolumnar gaps

```bash
sheetlock-unwrap ink-anchors \
  --patch-dir /path/to/segment.tifxyz \
  --ink-tif /path/to/ink_prediction.tif \
  --out-json /path/to/same_winding_anchors.json
```

#### 4. Calibrate per-scan PR #2900 CT dark-gap thresholds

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
