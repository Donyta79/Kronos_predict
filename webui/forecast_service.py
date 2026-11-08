"""
Mirror module for forecast service under webui package
Re-exports all utilities and memory management functions from kronos.services.forecast_service
"""

import sys
import os

# Ensure project root is in sys.path
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from kronos.services.forecast_service import (
    release_memory,
    managed_inference_memory,
    manage_memory,
    run_timesfm_inference,
    compute_signal_metrics,
)

__all__ = [
    "release_memory",
    "managed_inference_memory",
    "manage_memory",
    "run_timesfm_inference",
    "compute_signal_metrics",
]
