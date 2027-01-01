"""Composable, capability-driven multi-modality gait pipeline abstractions.

Defines the MIT-clean :class:`GaitStage` protocol, structured multi-level
:class:`GaitResult` container (recording, walking-bout, stride, and turn
granularities), and built-in 3D/6D/9D gait stages. Designed so future
clean-room Mobilise-D algorithmic blocks (GSD, initial contacts, cadence,
stride length, walking speed, turns) plug directly into
:class:`~pdkit.gait_processor.GaitProcessor` without coupling to external
frameworks or non-MIT dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from pdkit.orientation import detect_magnetic_disturbance
from pdkit.sensors import (
    Accel3D,
    CoordinateFrame,
    Modality,
    SensorPlacement,
    SensorRecording,
)

ALL_PLACEMENTS: frozenset[SensorPlacement] = frozenset(SensorPlacement)


@runtime_checkable
class GaitStage(Protocol):
    """MIT-clean composable gait processing stage contract.

    Each stage declares its minimum required sensor modality, supported
    anatomical placements, and whether it expects body-frame coordinates.
    """

    name: str
    required_modality: Modality
    supported_placements: frozenset[SensorPlacement]
    requires_body_frame: bool

    def run(self, recording: SensorRecording, context: dict[str, Any]) -> dict[str, Any]:
        """Execute this stage on ``recording`` and return structured outputs.

        Recognised output keys (all optional):
          - ``"summary"``: ``dict[str, float]`` merged into ``GaitResult.recording_summary``
          - ``"bouts"``: ``pandas.DataFrame`` of walking-bout metrics
          - ``"strides"``: ``pandas.DataFrame`` of per-step/stride metrics
          - ``"turns"``: ``pandas.DataFrame`` of detected turn events
          - ``"artifacts"``: ``dict[str, Any]`` shared via ``context[stage.name]``
        """
        ...


@dataclass(frozen=True)
class GaitResult:
    """Structured multi-level output from :meth:`GaitProcessor.process`."""

    recording_summary: dict[str, float]
    bouts: pd.DataFrame | None = None
    strides: pd.DataFrame | None = None
    turns: pd.DataFrame | None = None
    modality_used: Modality = Modality.ACCEL_3D
    provenance: dict[str, Any] = field(default_factory=dict)
    skipped_stages: dict[str, str] = field(default_factory=dict)
    stage_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)


class Legacy3DGaitStage:
    """Wraps legacy 3D accelerometer ``GaitProcessor`` algorithms as a composable stage.

    Produces recording-level gait features, per-step/stride rows, and a
    recording-span walking bout summary while preserving exact parity with
    legacy ``GaitProcessor.gait()`` outputs when run on unrotated 3D data.
    """

    name: str = "legacy_3d_gait"
    required_modality: Modality = Modality.ACCEL_3D
    supported_placements: frozenset[SensorPlacement] = ALL_PLACEMENTS
    requires_body_frame: bool = False

    def __init__(
        self,
        *,
        distance: float | None = None,
        duration: float | None = None,
        signal_channel: str = "magnitude",
    ) -> None:
        self.distance = distance
        self.duration = duration
        self.signal_channel = signal_channel

    def run(self, recording: SensorRecording, context: dict[str, Any]) -> dict[str, Any]:
        from pdkit.gait_processor import GaitProcessor

        gp: GaitProcessor | None = context.get("processor")
        if gp is None:
            gp = GaitProcessor(
                sampling_frequency=recording.sampling_rate_hz,
                duration=self.duration,
                distance=self.distance,
            )

        # Build a clean 1D float64 Series for legacy heel-strike & regularity methods
        if self.signal_channel == "magnitude":
            sig_vals = recording.acc_magnitude.copy()
        elif self.signal_channel in recording.data.columns:
            sig_vals = recording.data[self.signal_channel].to_numpy(dtype=np.float64, copy=True)
        else:
            raise ValueError(
                f"Unknown signal_channel {self.signal_channel!r}; expected 'magnitude' "
                f"or one of {list(recording.data.columns)}"
            )

        idx = recording.data.index.copy()
        sig_series = pd.Series(sig_vals, index=idx, name="mag_sum_acc")

        # Determine effective duration & distance (prefer explicit stage/processor args, else recording duration)
        eff_duration = (
            self.duration
            if self.duration is not None
            else (gp.duration if gp.duration is not None else recording.duration_s)
        )
        eff_distance = self.distance if self.distance is not None else gp.distance

        # Run legacy algorithms via a lightweight helper instance so we don't mutate caller's processor
        runner = GaitProcessor(
            sampling_frequency=recording.sampling_rate_hz,
            cutoff_frequency=gp.cutoff_frequency,
            filter_order=gp.filter_order,
            window=gp.window,
            lower_frequency=gp.lower_frequency,
            upper_frequency=gp.upper_frequency,
            loco_band=gp.loco_band,
            freeze_band=gp.freeze_band,
            step_size=gp.step_size,
            delta=gp.delta,
            stride_fraction=gp.stride_fraction,
            duration=eff_duration if eff_duration and eff_duration > 0 else None,
            distance=eff_distance,
        )

        summary: dict[str, float] = {}
        strides_df: pd.DataFrame | None = None
        bouts_df: pd.DataFrame | None = None
        artifacts: dict[str, Any] = {}

        if eff_duration and eff_duration > 0 and recording.n_samples >= 16:
            gait_list = runner.gait(sig_series)
            (
                number_of_steps,
                cadence,
                velocity,
                avg_step_length,
                avg_stride_length,
                step_durations,
                avg_step_duration,
                sd_step_durations,
                strides_indices,
                stride_durations,
                avg_number_of_strides,
                avg_stride_duration,
                sd_stride_durations,
                step_regularity,
                stride_regularity,
                symmetry,
            ) = gait_list

            summary.update(
                {
                    "number_of_steps": float(number_of_steps),
                    "cadence": float(cadence),
                    "avg_step_duration_s": float(avg_step_duration),
                    "sd_step_durations_s": float(sd_step_durations),
                    "avg_number_of_strides": float(avg_number_of_strides),
                    "avg_stride_duration_s": float(avg_stride_duration),
                    "sd_stride_durations_s": float(sd_stride_durations),
                    "step_regularity": float(step_regularity),
                    "stride_regularity": float(stride_regularity),
                    "symmetry": float(symmetry),
                }
            )
            if velocity is not None:
                summary["velocity_mps"] = float(velocity)
            if avg_step_length is not None:
                summary["avg_step_length_m"] = float(avg_step_length)
            if avg_stride_length is not None:
                summary["avg_stride_length_m"] = float(avg_stride_length)

            # Build stride/step-level DataFrame
            strikes, strike_idx = runner.heel_strikes(sig_series)
            step_durs = np.asarray(step_durations, dtype=np.float64)
            step_durs_padded = (
                np.concatenate([step_durs, [np.nan]])
                if len(strike_idx) == len(step_durs) + 1
                else np.full(len(strike_idx), np.nan)
            )
            strides_df = pd.DataFrame(
                {
                    "step_index": np.arange(len(strike_idx), dtype=np.int64),
                    "ic_sample": np.asarray(strike_idx, dtype=np.int64),
                    "ic_time_s": np.asarray(strikes, dtype=np.float64),
                    "step_duration_s": step_durs_padded[: len(strike_idx)],
                }
            )

            # Single-bout summary covering the recording
            bouts_df = pd.DataFrame(
                [
                    {
                        "bout_id": 0,
                        "start_s": 0.0,
                        "end_s": float(recording.duration_s),
                        "duration_s": float(eff_duration),
                        "n_steps": int(number_of_steps),
                        "cadence_spm": float(cadence * 60.0),
                        "velocity_mps": float(velocity) if velocity is not None else np.nan,
                    }
                ]
            )
            artifacts = {
                "legacy_gait_list": gait_list,
                "strike_indices": np.asarray(strike_idx, dtype=np.int64),
                "stride_durations": stride_durations,
                "strides_indices": strides_indices,
            }

        # Multi-axis 3D regularity/symmetry when all 3 axes have non-degenerate variance
        if recording.n_samples >= 16 and bool(np.all(np.std(recording.acc, axis=0) > 1e-9)):
            try:
                legacy_df = recording.to_legacy_dataframe()
                step_reg_xyz, stride_reg_xyz, walk_sym_xyz = runner.walk_regularity_symmetry(legacy_df)
                artifacts["xyz_step_regularity"] = np.asarray(step_reg_xyz, dtype=np.float64)
                artifacts["xyz_stride_regularity"] = np.asarray(stride_reg_xyz, dtype=np.float64)
                artifacts["xyz_walk_symmetry"] = np.asarray(walk_sym_xyz, dtype=np.float64)
            except (IndexError, ValueError):
                pass

        return {
            "summary": summary,
            "bouts": bouts_df,
            "strides": strides_df,
            "artifacts": artifacts,
        }


class GyroTurnDetectionStage:
    """MIT-clean 6D/9D gyroscope vertical-axis turn detection stage.

    Low-pass filters angular velocity about the vertical (gravity-aligned) axis
    (``gyr_x`` in ``BODY_IS_ML_PA`` or ``gyr_z`` in ``WORLD_ENU``), identifies
    contiguous turning episodes exceeding ``min_turn_rate_deg_s``, merges brief
    gaps, integrates turn angle via the trapezoidal rule, and retains turns
    exceeding ``min_turn_angle_deg``.
    """

    name: str = "gyro_turn_detection"
    required_modality: Modality = Modality.IMU_6D
    supported_placements: frozenset[SensorPlacement] = ALL_PLACEMENTS
    requires_body_frame: bool = True

    def __init__(
        self,
        *,
        lowpass_hz: float = 1.5,
        min_turn_rate_deg_s: float = 15.0,
        min_turn_angle_deg: float = 45.0,
        min_duration_s: float = 0.4,
        max_duration_s: float = 10.0,
        merge_gap_s: float = 0.3,
    ) -> None:
        self.lowpass_hz = float(lowpass_hz)
        self.min_turn_rate_deg_s = float(min_turn_rate_deg_s)
        self.min_turn_angle_deg = float(min_turn_angle_deg)
        self.min_duration_s = float(min_duration_s)
        self.max_duration_s = float(max_duration_s)
        self.merge_gap_s = float(merge_gap_s)

    def run(self, recording: SensorRecording, context: dict[str, Any]) -> dict[str, Any]:
        if recording.gyr is None:
            raise ValueError("GyroTurnDetectionStage requires gyroscope channels (6D or 9D).")

        fs = recording.sampling_rate_hz
        dt = 1.0 / fs
        gyr = recording.gyr  # (N, 3) rad/s

        # Vertical axis index depends on coordinate frame convention:
        # BODY_IS_ML_PA -> axis 0 (IS = Up); WORLD_ENU / DEVICE -> axis 2 (Z = Up)
        vert_axis = 0 if recording.metadata.frame is CoordinateFrame.BODY_IS_ML_PA else 2
        omega_deg_s = np.degrees(gyr[:, vert_axis]).astype(np.float64)

        # Zero-phase Butterworth low-pass filter when recording is long enough
        nyq = 0.5 * fs
        if len(omega_deg_s) > 15 and 0.0 < self.lowpass_hz < nyq:
            b, a = butter(4, self.lowpass_hz / nyq, btype="low")
            omega_filt = filtfilt(b, a, omega_deg_s)
        else:
            omega_filt = omega_deg_s.copy()

        active = np.abs(omega_filt) >= self.min_turn_rate_deg_s
        # Extract contiguous active spans
        spans: list[list[int]] = []
        in_span = False
        start_i = 0
        for i, flag in enumerate(active):
            if flag and not in_span:
                start_i = i
                in_span = True
            elif not flag and in_span:
                spans.append([start_i, i - 1])
                in_span = False
        if in_span:
            spans.append([start_i, len(active) - 1])

        # Merge closely spaced same-sign turning spans
        merged: list[list[int]] = []
        max_gap_samples = int(round(self.merge_gap_s * fs))
        for sp in spans:
            if not merged:
                merged.append(sp)
                continue
            prev = merged[-1]
            same_sign = np.sign(np.mean(omega_filt[prev[0] : prev[1] + 1])) == np.sign(
                np.mean(omega_filt[sp[0] : sp[1] + 1])
            )
            if same_sign and (sp[0] - prev[1] - 1) <= max_gap_samples:
                prev[1] = sp[1]
            else:
                merged.append(sp)

        turn_rows: list[dict[str, Any]] = []
        for s_idx, e_idx in merged:
            dur_s = float((e_idx - s_idx) * dt)
            if dur_s < self.min_duration_s or dur_s > self.max_duration_s:
                continue
            seg = omega_filt[s_idx : e_idx + 1]
            angle_deg = float(np.trapezoid(seg, dx=dt))
            if abs(angle_deg) < self.min_turn_angle_deg:
                continue
            peak_vel = float(np.max(np.abs(seg)))
            turn_rows.append(
                {
                    "turn_id": len(turn_rows),
                    "start_sample": int(s_idx),
                    "end_sample": int(e_idx),
                    "start_s": float(s_idx * dt),
                    "end_s": float(e_idx * dt),
                    "duration_s": dur_s,
                    "angle_deg": angle_deg,
                    "abs_angle_deg": abs(angle_deg),
                    "direction": "left" if angle_deg > 0.0 else "right",
                    "peak_angular_velocity_deg_s": peak_vel,
                }
            )

        turn_cols = [
            "turn_id",
            "start_sample",
            "end_sample",
            "start_s",
            "end_s",
            "duration_s",
            "angle_deg",
            "abs_angle_deg",
            "direction",
            "peak_angular_velocity_deg_s",
        ]
        turns_df = pd.DataFrame(turn_rows, columns=turn_cols)

        summary: dict[str, float] = {
            "turn_count": float(len(turn_rows)),
            "mean_turn_angle_deg": float(turns_df["abs_angle_deg"].mean()) if turn_rows else 0.0,
            "mean_turn_duration_s": float(turns_df["duration_s"].mean()) if turn_rows else 0.0,
            "peak_turn_velocity_deg_s": float(turns_df["peak_angular_velocity_deg_s"].max()) if turn_rows else 0.0,
        }
        return {
            "summary": summary,
            "turns": turns_df,
            "artifacts": {"vertical_axis": vert_axis, "omega_vertical_deg_s": omega_filt},
        }


class MagneticHeadingQualityStage:
    """9D MARG diagnostic stage reporting geomagnetic field quality and disturbance ratio."""

    name: str = "magnetic_heading_quality"
    required_modality: Modality = Modality.MARG_9D
    supported_placements: frozenset[SensorPlacement] = ALL_PLACEMENTS
    requires_body_frame: bool = False

    def run(self, recording: SensorRecording, context: dict[str, Any]) -> dict[str, Any]:
        if recording.mag is None:
            raise ValueError("MagneticHeadingQualityStage requires magnetometer channels (9D).")
        mask, ratio = detect_magnetic_disturbance(recording.mag, recording.acc)
        norms = np.linalg.norm(recording.mag, axis=1)
        return {
            "summary": {
                "mag_field_median_ut": float(np.median(norms)),
                "magnetic_interference_ratio": float(ratio),
            },
            "artifacts": {"disturbed_mask": mask},
        }
