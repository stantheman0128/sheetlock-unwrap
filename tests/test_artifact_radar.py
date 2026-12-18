"""Black-box tests for Step 4 8.64 um Resampling, Forward-vs-Reversed Radar & Greek Lexicon."""

from __future__ import annotations

import sys

import numpy as np

from sheetlock_unwrap.artifact_radar import (
    RadarConfig,
    RadarResult,
    compute_forward_reverse_radar,
    resample_stack_864um,
    slice_stack_for_model,
)
from sheetlock_unwrap.greek_lexicon import (
    PRE79_EPICUREAN_LEXICON,
    score_unspaced_greek_ngrams,
)


def test_resample_stack_864um_exact_geometry_dtype_and_no_cv2(monkeypatch) -> None:
    """Pure scipy/numpy 8.64 um resampler runs without cv2 and matches exact depth/in-plane geometry."""
    monkeypatch.setitem(sys.modules, "cv2", None)

    d, h, w = 33, 100, 120
    stack = np.zeros((d, h, w), dtype=np.float32)
    for k in range(d):
        stack[k] = float(k * 6)

    win_u8, z_offsets = resample_stack_864um(stack, native_um=9.362, target_um=8.64, depth=17)

    assert win_u8.dtype == np.uint8
    exp_h = round(h * 9.362 / 8.64)
    exp_w = round(w * 9.362 / 8.64)
    assert win_u8.shape == (17, exp_h, exp_w)
    exp_z = (np.arange(17) - 8) * 8.64 / 9.362 + (d // 2)
    assert np.allclose(z_offsets, exp_z, atol=1e-4)
    # Center slice (index 8) samples plane d//2 (=16 -> value 96)
    assert abs(float(win_u8[8].mean()) - 96.0) <= 1.5


def test_slice_stack_for_model_forward_vs_reversed_polarity() -> None:
    """Forward vs reversed slicing produces exact opposing depth polarity across model types."""
    d, h, w = 35, 48, 48
    stack = np.repeat(np.arange(d, dtype=np.float32)[:, None, None] * 5.0, h, axis=1)
    stack = np.repeat(stack, w, axis=2)

    for model_name, in_depth in (
        ("inkfond_held0841_A", 17),
        ("studio", 16),
        ("argus_v3", 32),
        ("reader_v3", 17),
    ):
        fwd = slice_stack_for_model(stack, model_name=model_name, in_depth=in_depth, reverse=False)
        rev = slice_stack_for_model(stack, model_name=model_name, in_depth=in_depth, reverse=True)
        assert fwd.shape[0] == in_depth
        assert rev.shape == fwd.shape
        assert np.allclose(fwd, rev[::-1], atol=1.0)
        assert float(fwd[0].mean()) > float(fwd[-1].mean()), f"{model_name} forward must feed deepest-to-surface"
        assert float(rev[0].mean()) < float(rev[-1].mean()), f"{model_name} reverse must feed surface-to-deepest"


def test_compute_forward_reverse_radar_kills_symmetric_cracks_keeps_ink() -> None:
    """Symmetric cracks/fibers lighting up in both directions are suppressed; 4-model forward ink survives."""
    h, w = 160, 200
    valid = np.ones((h, w), dtype=bool)
    keys = ("studio", "argus_v3", "reader_v3", "inkfond_held0841_A")
    fwd_maps: dict[str, np.ndarray] = {}
    rev_maps: dict[str, np.ndarray] = {}

    for k in keys:
        fwd = np.full((h, w), 0.04, dtype=np.float32)
        rev = np.full((h, w), 0.04, dtype=np.float32)
        # Forward-only ink strokes in two horizontal Greek text rows
        for c in range(25, 175, 16):
            fwd[36:44, c : c + 8] = 0.88
            fwd[76:84, c : c + 8] = 0.84
        # Symmetric thin crack/fiber artifact (<1% of area, high in both forward and reversed!)
        fwd[128:130, 40:100] = 0.82
        rev[128:130, 40:100] = 0.78
        fwd_maps[k] = fwd
        rev_maps[k] = rev

    res = compute_forward_reverse_radar(fwd_maps, rev_maps, valid, cfg=RadarConfig())
    assert isinstance(res, RadarResult)
    assert res.consensus_map.shape == (h, w)
    assert float(res.consensus_map[38:42, 27:31].mean()) > 0.5
    assert int(res.n_agree_models[38:42, 27:31].max()) >= 3
    # Symmetric crack region must be suppressed near zero
    assert float(res.consensus_map[128:130, 40:100].max()) < 0.1
    assert res.artifact_rejected_frac > 0.0
    assert all(res.per_model_osr[k] > 1.5 for k in keys)
    assert res.row_score > 0.0
    assert len(res.candidate_rows) >= 1


def test_compute_forward_reverse_radar_two_model_agreement_preserves_full_amplitude() -> None:
    """2 agreeing models preserve full mean_suppressed amplitude even when 2 other models have high rev baselines."""
    h, w = 120, 160
    valid = np.ones((h, w), dtype=bool)
    keys = ("studio", "argus_v3", "reader_v3", "inkfond_held0841_A")
    fwd_maps: dict[str, np.ndarray] = {}
    rev_maps: dict[str, np.ndarray] = {}

    for k in keys:
        fwd = np.full((h, w), 0.04, dtype=np.float32)
        rev = np.full((h, w), 0.04, dtype=np.float32)
        if k in ("studio", "argus_v3"):
            # Strong forward-only ink on 2 models (supp ~ 0.80 - 0.85*0.05 = 0.7575)
            for c in range(20, 140, 16):
                fwd[30:38, c : c + 8] = 0.80
                rev[30:38, c : c + 8] = 0.05
        else:
            # High reversed-baseline models (diff < 0.15 -> excluded from agreement sum)
            base_rev = 0.34 if k == "reader_v3" else 0.48
            for c in range(20, 140, 16):
                fwd[30:38, c : c + 8] = 0.38 if k == "reader_v3" else 0.50
                rev[30:38, c : c + 8] = base_rev

        # Symmetric crack artifact across ALL 4 models (fwd=0.82, rev=0.78 -> OSR=1.05 < 1.25)
        fwd[85:88, 30:110] = 0.82
        rev[85:88, 30:110] = 0.78

        # Pure reversed control region (rev high, fwd low)
        fwd[98:104, 30:110] = 0.12
        rev[98:104, 30:110] = 0.65

        fwd_maps[k] = fwd
        rev_maps[k] = rev

    res = compute_forward_reverse_radar(fwd_maps, rev_maps, valid, cfg=RadarConfig())
    # Real ink preserved at agreeing models' full mean_suppressed amplitude (> 0.35, ~0.7575)
    assert float(res.consensus_map[32:36, 22:26].mean()) > 0.35
    assert float(res.consensus_map[32:36, 22:26].mean()) > 0.70
    assert int(res.n_agree_models[32:36, 22:26].min()) == 2
    # Symmetric cracks & reversed controls suppressed to zero
    assert float(res.consensus_map[85:88, 30:110].max()) == 0.0
    assert float(res.consensus_map[98:104, 30:110].max()) == 0.0


def test_compute_forward_reverse_radar_elevated_background_does_not_merge_ink_components() -> None:
    """Real-CT background floor (fwd=0.26, rev=0.24 > 0.15) must not merge ink into one rejected component."""
    h, w = 256, 512
    valid = np.ones((h, w), dtype=bool)
    keys = ("studio", "argus_v3", "reader_v3", "inkfond_held0841_A")
    fwd_maps: dict[str, np.ndarray] = {}
    rev_maps: dict[str, np.ndarray] = {}

    for k in keys:
        # 92%+ of pixels sit at elevated real-CT background (~0.26 > model_active_thresh=0.15)
        fwd = np.full((h, w), 0.26, dtype=np.float32)
        rev = np.full((h, w), 0.24, dtype=np.float32)
        if k in ("studio", "argus_v3", "reader_v3"):
            # Crisp forward ink strokes (~3-5% of pixels) across multiple horizontal text rows
            for r in (48, 96, 144):
                for c in range(40, 460, 24):
                    fwd[r : r + 10, c : c + 12] = 0.82
                    rev[r : r + 10, c : c + 12] = 0.18
        else:
            # 4th model sees weaker/noisier baseline
            for r in (48, 96, 144):
                for c in range(40, 460, 24):
                    fwd[r : r + 10, c : c + 12] = 0.42
                    rev[r : r + 10, c : c + 12] = 0.36

        # Symmetric crack artifact across all models
        fwd[205:210, 80:380] = 0.80
        rev[205:210, 80:380] = 0.76
        fwd_maps[k] = fwd
        rev_maps[k] = rev

    res = compute_forward_reverse_radar(fwd_maps, rev_maps, valid, cfg=RadarConfig())
    # Real ink strokes preserved strongly (not wiped out by background component merger)
    assert float(res.consensus_map.max()) > 0.45
    assert float(res.consensus_map[50:56, 42:50].mean()) > 0.45
    assert res.row_score > 0.30
    assert len(res.candidate_rows) >= 3
    # Elevated background (0.26 vs 0.24) and symmetric crack (0.80 vs 0.76) are zeroed
    assert float(res.consensus_map[10, 10]) == 0.0
    assert float(res.consensus_map[205:210, 80:380].max()) == 0.0


def test_greek_lexicon_ranks_epicurean_pre79_above_gibberish() -> None:
    """Pre-79 CE Epicurean strings rank cleanly above unpronounceable consonant gibberish."""
    assert len(PRE79_EPICUREAN_LEXICON) >= 10
    epicurean = score_unspaced_greek_ngrams("ΔΙΚΑΙΑΛΟΓΟΝΠΕΡΙΦΥΣΕΩΣ")
    gibberish = score_unspaced_greek_ngrams("ΞΨΖΘΞΨΖΘΞΨΖΘΞΨΖΘΞΨΖΘ")

    assert epicurean["plausibility_score"] > gibberish["plausibility_score"]
    assert epicurean["ngram_log_prob"] > gibberish["ngram_log_prob"]
    assert "ΔΙΚΑΙΑ" in epicurean["top_words"]
    assert "ΛΟΓΟΝ" in epicurean["top_words"]
