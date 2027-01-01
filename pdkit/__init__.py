"""PDkit: The Parkinson's Disease Data Science Toolkit.

Uses PEP 562 lazy attribute loading so core sensor-processing imports do not
require optional ``[voice]``, ``[dl]``, or ``[plot]`` dependencies.
"""

from __future__ import annotations

import importlib
from typing import Any

from ._version import __version__

# symbol -> (relative_module, attribute_name, optional_extra_or_None)
_LAZY_EXPORTS: dict[str, tuple[str, str, str | None]] = {
    # Core sensor processors & utilities
    "TremorProcessor": (".tremor_processor", "TremorProcessor", None),
    "GaitProcessor": (".gait_processor", "GaitProcessor", None),
    "FingerTappingProcessor": (".finger_tapping_processor", "FingerTappingProcessor", None),
    "ReactionProcessor": (".reaction_processor", "ReactionProcessor", None),
    "load_data": (".utils", "load_data", None),
    "TremorTimeSeries": (".tremor_time_series", "TremorTimeSeries", None),
    "GaitTimeSeries": (".gait_time_series", "GaitTimeSeries", None),
    "FingerTappingTimeSeries": (".finger_tapping_time_series", "FingerTappingTimeSeries", None),
    "ReactionTimeSeries": (".reaction_time_series", "ReactionTimeSeries", None),
    "TestResultSet": (".test_result_set", "TestResultSet", None),
    "TestResultSetOPDC": (".test_result_set_opdc", "TestResultSetOPDC", None),
    "UPDRS": (".updrs", "UPDRS", None),
    "Clinical_UPDRS": (".clinical_updrs", "Clinical_UPDRS", None),
    # Optional [voice] exports
    "VoiceProcessor": (".voice_processor", "VoiceProcessor", "voice"),
    "ComprehensiveVoiceProcessor": (".voice_processor", "ComprehensiveVoiceProcessor", "voice"),
    "voice_analysis": (".voice_features.voice_analysis_toolbox", "voice_analysis", "voice"),
    # Optional [dl] exports
    "QoIProcessor": (".qoi_processor", "QoIProcessor", "dl"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    rel_module, attr_name, extra = spec
    try:
        module = importlib.import_module(rel_module, __name__)
    except ImportError as exc:
        if extra is not None:
            raise ImportError(
                f"{name} requires optional dependencies from the '{extra}' extra. "
                f"Install them with: pip install 'pdkit[{extra}]'"
            ) from exc
        raise

    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
