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
    # Typed multi-modality sensor abstractions (3D / 6D / 9D)
    "Modality": (".sensors", "Modality", None),
    "SensorPlacement": (".sensors", "SensorPlacement", None),
    "CoordinateFrame": (".sensors", "CoordinateFrame", None),
    "SensorUnits": (".sensors", "SensorUnits", None),
    "SensorMetadata": (".sensors", "SensorMetadata", None),
    "SensorRecording": (".sensors", "SensorRecording", None),
    "Accel3D": (".sensors", "Accel3D", None),
    "IMU6D": (".sensors", "IMU6D", None),
    "MARG9D": (".sensors", "MARG9D", None),
    "load_sensor_csv": (".sensors", "load_sensor_csv", None),
    "load_sensor_parquet": (".sensors", "load_sensor_parquet", None),
    "pair_sensor_streams": (".sensors", "pair_sensor_streams", None),
    "load_opdc_imu": (".sensors", "load_opdc_imu", None),
    # Orientation & frame standardization (3D gravity, 6D AHRS, 9D auto-gated MARG)
    "OrientationMode": (".orientation", "OrientationMode", None),
    "OrientationResult": (".orientation", "OrientationResult", None),
    "standardize_orientation": (".orientation", "standardize_orientation", None),
    "detect_magnetic_disturbance": (".orientation", "detect_magnetic_disturbance", None),
    "estimate_ahrs_6d": (".orientation", "estimate_ahrs_6d", None),
    "estimate_ahrs_9d": (".orientation", "estimate_ahrs_9d", None),
    # Composable multi-modality gait pipeline abstractions
    "GaitStage": (".gait_pipeline", "GaitStage", None),
    "GaitResult": (".gait_pipeline", "GaitResult", None),
    "Legacy3DGaitStage": (".gait_pipeline", "Legacy3DGaitStage", None),
    "GyroTurnDetectionStage": (".gait_pipeline", "GyroTurnDetectionStage", None),
    "MagneticHeadingQualityStage": (".gait_pipeline", "MagneticHeadingQualityStage", None),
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
