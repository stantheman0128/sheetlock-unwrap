"""sheetlock-unwrap: Merger-safe papyrus unwrapping, automated air-gap face census,
thin-contact hole bridging & two-sided holonomy closure, fiber-conditioned ARAP/SLIM
flattening, 8.64 um 4-model forward-vs-reversed artifact radar, and pre-79 CE Greek
n-gram scoring.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from .artifact_radar import (
    MODEL_REGISTRY,
    ModelSpec,
    RadarConfig,
    RadarResult,
    compute_file_sha256,
    compute_forward_reverse_radar,
    download_and_verify_weights,
    normalize_ct_for_model,
    resample_stack_864um,
    slice_stack_for_model,
)
from .auto_seed_grow import DEFAULT_MERGER_LOCK_PARAMS, calibrate_merger_ct_thresholds
from .ct_snap import CTCalibrationConfig, CTCalibrationResult, calibrate_ct_gap_thresholds
from .fiber_align import (
    OrientationReport,
    align_surface_stack_to_horizontal_fibers,
    canonicalize_tifxyz_scroll_orientation,
    estimate_papyrus_fiber_angle_deg,
    invert_surface_map_alignment,
)
from .greek_lexicon import (
    GREEK_ALPHABET,
    GREEK_BIGRAM_LOG_PRIORS,
    GREEK_TRIGRAM_LOG_PRIORS,
    PRE79_EPICUREAN_LEXICON,
    normalize_unspaced_greek,
    score_unspaced_greek_ngrams,
)

__version__ = "0.2.0"

_M1A_LAZY_EXPORTS: dict[str, str] = {
    "AirGapCandidate": ".air_gap_census",
    "AirGapConfig": ".air_gap_census",
    "AirGapSurface": ".air_gap_census",
    "detect_air_papyrus_crossings": ".air_gap_census",
    "peel_single_face": ".air_gap_census",
    "scan_air_gap_census": ".air_gap_census",
    "BridgeClosureReport": ".hole_bridge_closure",
    "HoleBridgeConfig": ".hole_bridge_closure",
    "TwoSidedAuditResult": ".hole_bridge_closure",
    "bridge_thin_contact_holes": ".hole_bridge_closure",
    "check_two_sided_return_consistency": ".hole_bridge_closure",
    "close_and_certify_surface": ".hole_bridge_closure",
    "FiberArapConfig": ".fiber_arap",
    "FiberFieldConfig": ".fiber_arap",
    "ScaleAuditResult": ".fiber_arap",
    "estimate_fiber_field_projection": ".fiber_arap",
    "export_compliant_tifxyz": ".fiber_arap",
    "solve_fiber_conditioned_arap": ".fiber_arap",
    "validate_tifxyz_scale_1to1": ".fiber_arap",
}


def __getattr__(name: str) -> Any:
    mod_name = _M1A_LAZY_EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_BASE_ALL = [
    "__version__",
    # Preserved v1 exports
    "CTCalibrationConfig",
    "CTCalibrationResult",
    "DEFAULT_MERGER_LOCK_PARAMS",
    "OrientationReport",
    "align_surface_stack_to_horizontal_fibers",
    "calibrate_ct_gap_thresholds",
    "calibrate_merger_ct_thresholds",
    "canonicalize_tifxyz_scroll_orientation",
    "estimate_papyrus_fiber_angle_deg",
    "invert_surface_map_alignment",
    # Step 4 (artifact_radar + greek_lexicon)
    "GREEK_ALPHABET",
    "GREEK_BIGRAM_LOG_PRIORS",
    "GREEK_TRIGRAM_LOG_PRIORS",
    "MODEL_REGISTRY",
    "ModelSpec",
    "PRE79_EPICUREAN_LEXICON",
    "RadarConfig",
    "RadarResult",
    "compute_file_sha256",
    "compute_forward_reverse_radar",
    "download_and_verify_weights",
    "normalize_ct_for_model",
    "normalize_unspaced_greek",
    "resample_stack_864um",
    "score_unspaced_greek_ngrams",
    "slice_stack_for_model",
]

_available_m1a = [
    sym
    for sym, mod_rel in _M1A_LAZY_EXPORTS.items()
    if importlib.util.find_spec(f"{__name__}{mod_rel}") is not None
]

__all__ = _BASE_ALL + _available_m1a
