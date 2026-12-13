"""sheetlock-unwrap: Merger-safe papyrus unwrapping, normal-ray holonomy sheet-switch filtering,
non-colliding CT snapping, native fit_spiral.py winding-ray export, and ink-column constraints.
"""

from .auto_seed_grow import DEFAULT_MERGER_LOCK_PARAMS, calibrate_merger_ct_thresholds
from .ct_snap import CTCalibrationConfig, CTCalibrationResult, calibrate_ct_gap_thresholds

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CTCalibrationConfig",
    "CTCalibrationResult",
    "DEFAULT_MERGER_LOCK_PARAMS",
    "calibrate_ct_gap_thresholds",
    "calibrate_merger_ct_thresholds",
]
