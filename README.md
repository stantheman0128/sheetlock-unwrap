# `sheetlock-unwrap`

**`GrowPatch` virtual unwrapping (`vc_grow_seg_from_seed` Merger-Safe Sheet Lock, merged into `ScrollPrize/villa` `main` via PR [#2900](https://github.com/ScrollPrize/villa/pull/2900) / [`3f7e0de`](https://github.com/ScrollPrize/villa/commit/3f7e0de539003b2391d99851cb9a84391cb2dbb9)), multi-seed orchestration, and optional CPU-only post-processing utilities for Vesuvius Challenge scrolls.**

Built to plug directly into [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (`vc_grow_seg_from_seed` and `spiral-fitting/fit_spiral.py`). Works with **0% GPU** and on **split scrolls that lack both an umbilicus and lasagna fields** (such as `PHerc. 0846B`).

---

## `GrowPatch` Virtual Unwrapping: Merger-Safe Sheet Lock (Merged in `ScrollPrize/villa` `main`, `PR #2900`)

Carbonized Herculaneum scrolls frequently contain compressed Y-junction mergers and tight, high-curvature rolls where standard single-seed surface growth (`vc_grow_seg_from_seed` on `main`) either stops short at pinched boundaries or jumps across neighboring papyrus layers.

Merged into `ScrollPrize/villa` `main` via [PR #2900](https://github.com/ScrollPrize/villa/pull/2900) (commit [`3f7e0de53900`](https://github.com/ScrollPrize/villa/commit/3f7e0de539003b2391d99851cb9a84391cb2dbb9), PR head `4fed630dfd0c`; available directly in `vc_grow_seg_from_seed` on `main` via `merger_lock_enable = true`), this feature updates `GrowPatch.cpp` and `CostFunctions.hpp` with four geometric and intensity guards:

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

Evaluated on public `PHerc. 0846B` (`20250804142305-9.362um-1.2m-113keV-masked.zarr`, split scroll with no umbilicus or lasagna) comparing `ScrollPrize/villa` PR [#2900](https://github.com/ScrollPrize/villa/pull/2900) (`4fed630dfd0c`, merged into `main` as [`3f7e0de53900`](https://github.com/ScrollPrize/villa/commit/3f7e0de539003b2391d99851cb9a84391cb2dbb9), all 3 C++ unit test targets passing) against pre-merge `main` (`f182f60bde29`; full reproduction log in [PR #2900 comment](https://github.com/ScrollPrize/villa/pull/2900#issuecomment-7685059034)):

![PHerc. 0846B PR #2900 End-to-End Case Study](docs/figures/pherc0846b_pr2900_end_to_end_case_study.png)

> **Figure plate note**: The 5-row plate above renders `S0_main` (`0.478 cm²`), `S2_pr2900_demo_ct_off` (`1.528 cm²`, `3.20×`), and `S3_pr2900_demo_ct_on` (`1.505 cm²`, `3.15×`) from `phase2_0846b_e2e_metrics.json`, while the **`S1 defaults-on = 1.533 cm² (3.21×)`** headline above comes from the 32-trace `ws3b_pr2900_local_evaluation.json` benchmark.

- **Seed B (`(2950, 3687, 4580)`, matched 1-thread deterministic)**: `main` stops at **`0.478 cm²`**, truncating a forward-polarity feature at the junction boundary. Under **`S1 defaults-on`**, the trace extends **`3.21×` to `1.533 cm²`** (`0.000%` folded quads; comparison runs `S2 demo CT-off = 1.528 cm²` / `3.20×`, `S3 demo CT-on = 1.505 cm²` / `3.15×` with `0.9966` UV aspect ratio and `step_v/u = 20.01/20.08 vx` at `scale = 0.05`).
- **Local `Z = 4960` CT dip vs. whole-patch CT**: whole-patch CT means (`114.9` on `S2` CT-off vs. `114.4` on `S3` CT-on) and air `< 50` fractions (`3.52%` on `S2` vs. `4.00%` on `S3`) are comparable across the full patch. At the local `Z = 4960, X = 3173–3201` junction region, `S2` (CT-off) shows a local dip (`mean CT = 36.4`, Band 2 `31.0`) compared with `116.6` on `S3` (Band 2 `146.1`), `114.3` on `S1` (Band 2 `136.7`), and `121.5` on `S0_main` (Band 2 `142.4`).
- **2.5D polarity response and ground-truth limitation**: under unmodified MIT `reader-v3 + reader-v4`, `S3` yields forward (`+n`) `p99 = 0.794` (`2.85% >= 0.7`) vs. reverse (`-n`) `p99 = 0.408` (`0.00% >= 0.7`, ratio `1.95×`; `S2` ratio `1.77×`), reported strictly as model polarity response and surface continuity rather than verified papyrological transcription. Because `PHerc. 0846B` has `0` official reference segments on public S3, **the area increase on `PHerc. 0846B` is reproducible, while same-sheet identity past `Z = 4960` remains unverified against an independent ground-truth mesh.**
- **Seed A (`(2561.8, 3551.6, 4589.7)`, uninked wrap locus)**: `main` stops at `0.256 cm²` (`gen = 15`), while `PR #2900` CT-on extends **`5.82×` to `1.488 cm²`** (`gen = 77`, `0.000%` folded quads, `0.9996` UV aspect ratio) across papyrus fibers (`mean CT = 116.6`, `78.8% >= 95`). On this uninked wrap locus, unmodified `reader-v3 + reader-v4` shows a low flat response in both orientations (`+n` `p99 = 0.457` vs. `-n` `p99 = 0.453`, ratio `1.01×`, `0.00% >= 0.7`); this tests one model pair at one locus and does not alone establish non-fabrication across all settings or models.

---

## Optional CPU-Only Post-Processing & `fit_spiral.py` Utilities

Beyond `GrowPatch` unwrapping, `sheetlock-unwrap` provides MIT-licensed, CPU-only Python utilities (`34/34` unit & quickstart tests passing) for multi-seed orchestration, post-growth auditing/snapping, per-scan CT calibration, and `fit_spiral.py` ray export.

### 1. Five-Scroll Non-Colliding CT Ridge Snapping & Multi-Seed Holonomy Auditing (`42.82 cm²`)

- **5-scroll real-data `ct_snap --auto-calibrate-ct` benchmark**: evaluated across five diverse public scrolls (`PHerc. 0846B`, `PHerc. 0211`, `PHerc. 0841`, `PHerc. 0139` 3-wrap adjacent stack `w025/w026/w027`, and `PHerc. 1667` `/2` `9.60 µm` = `42.82 cm²` total). With default fold-safe local damping (`preserve_quad_folds = True`, `max_fold_deg = 45.0°`, damping only `0–201` vertices or `0.00%–0.71%` per patch on steep local dipoles), `ct_snap` centers the mean normal CT profile squarely onto `Δn = 0`, raises mean CT intensity (`+3.1` to `+14.2` uint8), increases on-papyrus fraction, cuts air-pocket `< 50` fraction (`-0.93` to `-12.04 pp`), and maintains **`0` post-snap quad folds, `0` self-intersections, and `0` inter-sheet collisions** across all 5 scrolls (including `8,504` neighbor-clamped vertices on the 3-wrap `PHerc. 0139` stack with minimum inter-sheet separation `4.949 vx`). Downstream unmodified 2.5D ink SNR improved on `4/5` scrolls under `argus-v3` and `3/5` under `reader-v3`.

| Scroll | Area (`cm²`) | Mean CT (`before -> after`) | Air `< 50` (`before -> after`) | Med Ridge `|Δn|` (vx) | Post-Snap Folds / Collisions | Unmodified `argus-v3` / `reader-v3` SNR |
| --- | ---: | --- | --- | --- | --- | --- |
| `PHerc. 0846B` (`9.362 µm`, split) | `5.64` | `112.2 -> 115.3` (`+3.1`) | `7.18% -> 6.25%` | `2.50 -> 2.50` | `0` / `0` (`0` damped) | `0.684 -> 0.685` / `0.402 -> 0.394` |
| `PHerc. 0211` (`9.362 µm`, junction) | `9.07` | `107.6 -> 113.8` (`+6.1`) | `11.00% -> 8.18%` | `2.50 -> 2.00` | `0` / `0` (`16` damped) | `0.478 -> 0.465` / `0.305 -> 0.312` |
| `PHerc. 0841` (`9.366 µm`, tight roll) | `8.09` | `96.0 -> 101.9` (`+5.9`) | `19.71% -> 15.75%` | `2.50 -> 2.00` | `0` / `0` (`58` damped) | `0.707 -> 0.711` / `0.506 -> 0.509` |
| `PHerc. 0139` (`9.362 µm`, 3-wrap stack) | `9.96` | `90.4 -> 101.4` (`+11.0`) | `24.40% -> 14.53%` | `2.00 -> 1.50` | `0` / `0` (`min gap 4.95 vx`, `6` damped) | `0.761 -> 0.767` / `0.570 -> 0.568` |
| `PHerc. 1667` (`/2` `9.60 µm`, `w013`) | `10.07` | `88.3 -> 102.5` (`+14.2`) | `28.99% -> 16.95%` | `2.00 -> 1.50` | `0` / `0` (`201` damped) | `0.718 -> 0.729` / `0.482 -> 0.496` |

![Five-Scroll Visible Papyrus Fibers, Pre-Specified Mid-Z XY Cross-Sections, and CT Ridge Alignment](docs/figures/pherc_5scroll_fiber_and_xy_cross_section.png)

- **Earlier `PHerc. 0846B` multi-patch CT snapping & holonomy cropping**: on an earlier `PHerc. 0846B` multi-patch test (`B0` vs. `M1b`), snapping reduced full-patch median absolute surface offset from **`1.464 -> 0.984 vx`** and right merged-zone median offset from **`2.000 -> 1.209 vx` (-39.5%)** (with the `>= 8 vx` tail essentially unchanged at `10.05% -> 10.25%`). On multi-seed `PHerc. 0846B` stacks with inter-seed disagreements (`3/3` contradicting pairs on a 3-seed stack; `3/6` on a 4-seed stack), `sheetlock_unwrap.ray_holonomy` explicitly reports `holonomy_status` (`certified_consistent`, `insufficient_overlap`, or `has_contradiction`) and eliminated all relative contradictions (`0` residual contradictions, exporting `440` and `862` certified crossing rays) while retaining **`63.1%`** and **`52.0%`** of raw input area respectively.

![PHerc. 0846B CT Y-Junction Lock Comparison](docs/figures/pherc0846b_ct_junction_lock_comparison.png)

![PHerc. 0846B CT-Snap Surface Alignment Comparison](docs/figures/pherc0846b_ink_before_after.png)

### 2. Native `fit_spiral.py` Gapless Winding-Ray Export & Ink-Line Constraints (`PHerc. 0211`)

Exported rays pass upstream `WindingInferenceStore(..., verify=True)` SHA-256 and canonical fingerprint verification directly. On spatially held-out `PHerc. 0211` (`z = [8625, 8750]`), feeding `sheetlock-unwrap`'s 6,860 gapless outward rays into upstream `fit_spiral.py` (0% GPU) cuts held-out relative-winding Huber loss by **`-24.4%`** and lowers held-out radial MAE from **`1.34` to `1.06` wraps** (with tangential drift `0.629` wraps vs. `0.193` for the bare baseline). Adding 27 3D Greek ink-line same-winding constraints to the ray-enabled fit reduces tangential text-line drift from **`0.629` to `0.362` wraps** (net held-out Huber **`-9.1%`** vs. bare baseline):

![PHerc. 0211 fit_spiral Before and After](docs/figures/pherc0211_fit_spiral_before_after.png)

*(Note on `PR #3012` spiral-input comparison on `PHerc. 0139 w025–w030`, spatially held-out `z = [5113, 5513]`: exporting `483` upstream-verified `WindingInferenceStore(..., verify=True)` rays / `976` crossings takes `6.01s` CPU / `0 MB` GPU with `75.6%` exact unit-step accuracy and a `24.4%` undercounting rate on wider wraps. In a 5-arm held-out cylindrical regression where dense boundary anchors already exist, adding those undercounting rays alone did not outperform the bare baseline (`1.535` vs. `1.487` wraps MAE; combining with 3D CT fiber tangents reduced error to `1.509` wraps). Upstream `scrollprize/winding_model_9um` (`146 MB`) and `scrollprize/winding_surface_model` (`1.95 GB`, joint 192-side surface+winding atlas model) checkpoints were verified on HuggingFace, while `infer_winding_volume.py --seed-source meshes` requires a compiled `vc_reader._catalog` extension unavailable in stock Colab Python; full `fit_spiral.py` head-to-head against compiled `winding_model_9um` and `fibers` remains open work.)*

![PHerc. 0139 Spatially Held-Out Spiral Input Comparison](docs/figures/pherc0139_pr3012_spiral_head2head.png)

### 3. Per-Scan CT Threshold Calibration Parity (`PHerc. 0846B`)

Running `calibrate_merger_ct_thresholds` (`p40` / `0.30 * (p90 - p10)`) directly on `PHerc. 0846B` CT data produces **`95.0 / 28.5`** on the `Z = 4940–4980` slab (`3.72M` non-zero voxels) and **`102.0 / 29.4`** on the full `99.15M`-voxel box, closely matching the `95.0 / 28.0` thresholds while scaling automatically under contrast/affine shifts.

---

## Package Modules & CLI Reference

### Package Modules

| Module | What it does |
| --- | --- |
| `sheetlock_unwrap.auto_seed_grow` | Coverage-aware multi-seed orchestrator wrapping `vc_grow_seg_from_seed` with PR #2900 Merger-Safe Sheet Lock, normal-aware `SpatialOccupancyGrid` (skipping same-sheet seeds without blocking adjacent parallel wraps), and `calibrate_merger_ct_thresholds` per-scan CT calibration. |
| `sheetlock_unwrap.ray_holonomy` | Local quad geometry audit (folds, stretch, self-intersection) + global normal-ray stack casting + pairwise loop-closure holonomy sheet-switch detection + surgical `(u, v)` frontier auto-cropping with explicit `holonomy_status` and retained-area reporting. |
| `sheetlock_unwrap.ct_snap` | Bounded-RAM chunked OME-Zarr Non-Colliding CT Label Snapping with symmetric half-clearance multi-sheet corridors, inter-lamina dark-gap barriers, fold-safe local damping (`preserve_quad_folds=True`), and positive-affine-invariant `--auto-calibrate-ct` per-scan percentile calibration. |
| `sheetlock_unwrap.winding_ray_export` | Splits rays cleanly across missing-sheet voids and exports holonomy-certified rays to `ScrollPrize/villa`'s native `winding_inference_crossings` v1 store + inspectable relative-winding PCL JSON. |
| `sheetlock_unwrap.ink_column_constraints` | Extracts 3D same-winding hard constraints directly from aligned 2D ink text lines and dual-flank intercolumnar blank corridors (rejecting amorphous white-fog blobs and empty outer margins). |
| `sheetlock_unwrap.tifxyz_io` | Clean VC3D `tifxyz` reader/writer with isometric area calculation and automatic `bbox` / `area_cm2` recomputation on cropped sub-patches. |
| `sheetlock_unwrap.fiber_align` | Pure-CPU lossless `.tifxyz` scroll-axis / outward-normal orientation canonicalization (`orient` CLI) and 2D structure-tensor papyrus fiber horizontal alignment with exact inverse mapping for 2.5D ink inference. |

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

#### 5. Canonicalize `.tifxyz` scroll-axis orientation & inspect papyrus fiber alignment (`0%` GPU)

```bash
sheetlock-unwrap orient \
  --patch-dir /path/to/segment.tifxyz \
  --out-dir /path/to/oriented_segment.tifxyz \
  --umbilicus-json /path/to/umbilicus.json
```

---

## License

MIT — see [LICENSE](LICENSE).
