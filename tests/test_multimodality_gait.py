"""Tests for PR-M6: Multi-modality GaitProcessor pipeline, stages & Mobilise-D readiness."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

import pdkit
from pdkit.gait_pipeline import (
    GaitResult,
    GaitStage,
    GyroTurnDetectionStage,
    Legacy3DGaitStage,
    MagneticHeadingQualityStage,
)
from pdkit.gait_processor import GaitProcessor
from pdkit.gait_time_series import GaitTimeSeries
from pdkit.orientation import quat_conjugate, quat_multiply, quat_normalize, rotate_vectors
from pdkit.sensors import (
    STANDARD_GRAVITY,
    Accel3D,
    CoordinateFrame,
    IMU6D,
    MARG9D,
    Modality,
    SensorPlacement,
    SensorRecording,
)
from tests.parity.fixtures import DATA_DIR


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float64,
        )
    )


def _simulate_walking_with_turns(
    duration_s: float = 20.0,
    fs: float = 100.0,
    *,
    tilt_roll_deg: float = 20.0,
    tilt_pitch_deg: float = -15.0,
    placement: SensorPlacement = SensorPlacement.LOWER_BACK,
) -> MARG9D:
    """Simulate a tilted lower-back MARG walking recording with +90 deg left & -180 deg right turns."""
    n = int(round(duration_s * fs))
    dt = 1.0 / fs
    t = np.arange(n, dtype=np.float64) * dt

    # Smooth raised-cosine angular velocity pulses about WORLD_ENU vertical (+Z):
    # Turn 1: t in [4.0, 6.5]s -> +90 deg left turn (mean 36 deg/s, peak 72 deg/s)
    # Turn 2: t in [12.0, 16.0]s -> -180 deg right U-turn (mean -45 deg/s, peak -90 deg/s)
    omega_z_enu = np.zeros(n, dtype=np.float64)
    m1 = (t >= 4.0) & (t <= 6.5)
    omega_z_enu[m1] = math.radians(36.0) * (1.0 - np.cos(2.0 * np.pi * (t[m1] - 4.0) / 2.5))
    m2 = (t >= 12.0) & (t <= 16.0)
    omega_z_enu[m2] = -math.radians(45.0) * (1.0 - np.cos(2.0 * np.pi * (t[m2] - 12.0) / 4.0))

    # Fixed mounting tilt R_mount (device -> body_enu) composed with yaw(t)
    q_mount = _euler_to_quat(math.radians(tilt_roll_deg), math.radians(tilt_pitch_deg), 0.0)
    yaw = np.cumsum(omega_z_enu) * dt

    g_enu = np.array([0.0, 0.0, STANDARD_GRAVITY], dtype=np.float64)
    b_enu = np.array([0.0, 20.0, -45.0], dtype=np.float64)

    acc_dev = np.empty((n, 3), dtype=np.float64)
    gyr_dev = np.empty((n, 3), dtype=np.float64)
    mag_dev = np.empty((n, 3), dtype=np.float64)

    for i in range(n):
        q_yaw = np.array([math.cos(yaw[i] / 2.0), 0.0, 0.0, math.sin(yaw[i] / 2.0)], dtype=np.float64)
        q_dev_to_enu = quat_normalize(quat_multiply(q_yaw, q_mount))
        q_enu_to_dev = quat_conjugate(q_dev_to_enu)

        # Mild vertical stepping oscillation (~1.8 Hz) + gravity in ENU
        a_enu = g_enu + np.array(
            [
                0.25 * math.sin(2.0 * math.pi * 0.9 * t[i]),
                0.35 * math.cos(2.0 * math.pi * 1.8 * t[i]),
                1.4 * math.sin(2.0 * math.pi * 1.8 * t[i]),
            ],
            dtype=np.float64,
        )
        w_enu = np.array([0.0, 0.0, omega_z_enu[i]], dtype=np.float64)

        acc_dev[i] = rotate_vectors(q_enu_to_dev, a_enu)
        gyr_dev[i] = rotate_vectors(q_enu_to_dev, w_enu)
        mag_dev[i] = rotate_vectors(q_enu_to_dev, b_enu)

    df = pd.DataFrame(
        {
            "acc_x": acc_dev[:, 0],
            "acc_y": acc_dev[:, 1],
            "acc_z": acc_dev[:, 2],
            "gyr_x": gyr_dev[:, 0],
            "gyr_y": gyr_dev[:, 1],
            "gyr_z": gyr_dev[:, 2],
            "mag_x": mag_dev[:, 0],
            "mag_y": mag_dev[:, 1],
            "mag_z": mag_dev[:, 2],
        },
        index=pd.to_datetime(t, unit="s"),
    )
    return MARG9D.from_dataframe(df, sampling_rate_hz=fs, placement=placement)


def test_legacy_3d_dataframe_and_series_parity_via_process():
    df = GaitTimeSeries.load_data(str(DATA_DIR / "cloudupdrs_gait.csv"), "cloudupdrs")
    gp = GaitProcessor(
        sampling_frequency=df.sampling_rate,
        duration=120,
        distance=90,
        orientation_mode="none",
    )

    # Reference legacy positional list output at recording's sampling rate
    legacy = gp.gait(df["mag_sum_acc"])

    # 1. Process raw legacy DataFrame -> exact parity with legacy 3D metrics
    res_df = gp.process(df)
    assert isinstance(res_df, GaitResult)
    assert res_df.modality_used is Modality.ACCEL_3D
    assert res_df.provenance["input_was_legacy"] is True
    assert "gyro_turn_detection" in res_df.skipped_stages
    assert res_df.turns is None
    assert res_df.bouts is not None and len(res_df.bouts) == 1
    assert res_df.strides is not None and len(res_df.strides) > 0

    s = res_df.recording_summary
    assert s["number_of_steps"] == legacy[0]
    assert s["cadence"] == pytest.approx(legacy[1], rel=1e-12)
    assert s["velocity_mps"] == pytest.approx(legacy[2], rel=1e-12)
    assert s["avg_step_length_m"] == pytest.approx(legacy[3], rel=1e-12)
    assert s["avg_stride_length_m"] == pytest.approx(legacy[4], rel=1e-12)
    assert s["step_regularity"] == pytest.approx(legacy[13], rel=1e-10)
    assert s["stride_regularity"] == pytest.approx(legacy[14], rel=1e-10)
    assert s["symmetry"] == pytest.approx(legacy[15], rel=1e-10)

    # 2. Process legacy 1D Series (inheriting df.attrs["sampling_rate"]) -> matches legacy at df.sampling_rate
    res_ser = gp.process(df["mag_sum_acc"])
    assert res_ser.recording_summary["number_of_steps"] == legacy[0]
    assert res_ser.recording_summary["cadence"] == pytest.approx(legacy[1], rel=1e-12)
    assert res_ser.recording_summary["step_regularity"] == pytest.approx(legacy[13], rel=1e-10)

    # 2b. Plain 1D Series without attrs falls back to processor.sampling_frequency (100 Hz)
    plain_ser = pd.Series(df["mag_sum_acc"].to_numpy(copy=True), index=df.index.copy())
    gp_100 = GaitProcessor(duration=120, distance=90, orientation_mode="none")
    legacy_100 = gp_100.gait(plain_ser)
    res_plain = gp_100.process(plain_ser)
    assert res_plain.recording_summary["number_of_steps"] == legacy_100[0]
    assert res_plain.recording_summary["cadence"] == pytest.approx(legacy_100[1], rel=1e-12)

    # 3. Process typed Accel3D from GaitTimeSeries.load_recording
    rec3 = GaitTimeSeries.load_recording(DATA_DIR / "cloudupdrs_gait.csv", "cloudupdrs")
    res_rec3 = gp.process(rec3)
    assert res_rec3.recording_summary["number_of_steps"] == legacy[0]
    assert res_rec3.provenance["input_was_legacy"] is False


def test_imu_6d_pipeline_detects_turns_after_tilt_standardization():
    marg = _simulate_walking_with_turns(duration_s=20.0, fs=100.0)
    imu6 = marg.as_imu6d()

    gp = GaitProcessor()
    res = gp.process(imu6)

    assert res.modality_used is Modality.IMU_6D
    assert res.skipped_stages == {}
    assert res.provenance["orientation"]["effective_mode"] == "ahrs_6d"
    assert res.provenance["frame"] == CoordinateFrame.BODY_IS_ML_PA.value
    assert res.provenance["executed_stages"] == ["legacy_3d_gait", "gyro_turn_detection"]

    assert res.turns is not None
    assert len(res.turns) == 2
    assert res.recording_summary["turn_count"] == 2.0

    # Turn 0: +90 deg left turn; Turn 1: -180 deg right U-turn
    t0, t1 = res.turns.iloc[0], res.turns.iloc[1]
    assert t0["direction"] == "left"
    assert t0["angle_deg"] == pytest.approx(90.0, abs=10.0)
    assert t1["direction"] == "right"
    assert t1["angle_deg"] == pytest.approx(-180.0, abs=15.0)
    assert res.recording_summary["peak_turn_velocity_deg_s"] > 70.0


def test_marg_9d_pipeline_clean_and_indoor_magnetic_fallback():
    clean_marg = _simulate_walking_with_turns(duration_s=20.0, fs=100.0)
    stages = (Legacy3DGaitStage(), GyroTurnDetectionStage(), MagneticHeadingQualityStage())

    # Clean 9D run with opt-in ahrs_9d_auto
    gp = GaitProcessor(stages=stages, orientation_mode="ahrs_9d_auto")
    res_clean = gp.process(clean_marg)
    assert res_clean.modality_used is Modality.MARG_9D
    assert res_clean.skipped_stages == {}
    assert res_clean.provenance["orientation"]["effective_mode"] == "ahrs_9d"
    assert res_clean.provenance["orientation"]["mag_fallback_triggered"] is False
    assert res_clean.recording_summary["magnetic_interference_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_clean.recording_summary["turn_count"] == 2.0

    # Severe indoor magnetic disturbance (70% corrupted) -> automatic 6D fallback, turns unaffected!
    dist_df = clean_marg.to_dataframe()
    dist_df.iloc[200:1600, dist_df.columns.get_loc("mag_x")] += 160.0
    dist_marg = MARG9D.from_dataframe(dist_df, metadata=clean_marg.metadata, convert_to_si=False)

    res_dist = gp.process(dist_marg)
    assert res_dist.provenance["orientation"]["effective_mode"] == "ahrs_6d"
    assert res_dist.provenance["orientation"]["mag_fallback_triggered"] is True
    assert res_dist.recording_summary["magnetic_interference_ratio"] >= 0.65
    assert res_dist.recording_summary["turn_count"] == 2.0


def test_custom_mobilised_style_stage_placement_and_strict_error_modes():
    """Verify clean-room GaitStage protocol extensibility (placement + modality contracts)."""

    class _LowerBackCadenceProbeStage:
        name = "lower_back_cadence_probe"
        required_modality = Modality.IMU_6D
        supported_placements = frozenset({SensorPlacement.LOWER_BACK})
        requires_body_frame = True

        def run(self, recording: SensorRecording, context: dict[str, Any]) -> dict[str, Any]:
            assert recording.metadata.frame is CoordinateFrame.BODY_IS_ML_PA
            # Vertical IS acceleration mean should be close to +g
            return {
                "summary": {
                    "probe_vertical_mean_mps2": float(np.mean(recording.acc[:, 0])),
                    "probe_saw_legacy_stage": float("legacy_3d_gait" in context),
                }
            }

    probe = _LowerBackCadenceProbeStage()
    assert isinstance(probe, GaitStage)
    assert isinstance(Legacy3DGaitStage(), GaitStage)
    assert isinstance(GyroTurnDetectionStage(), GaitStage)
    assert isinstance(MagneticHeadingQualityStage(), GaitStage)

    marg_lb = _simulate_walking_with_turns(duration_s=8.0, fs=100.0, placement=SensorPlacement.LOWER_BACK)
    imu_lb = marg_lb.as_imu6d()
    imu_pocket = imu_lb.with_metadata(placement=SensorPlacement.POCKET)
    acc_lb = marg_lb.as_accel3d()

    gp_custom = GaitProcessor(stages=(Legacy3DGaitStage(), probe))

    # 1. Lower-back 6D -> custom stage executes and sees upstream legacy_3d_gait context
    res_ok = gp_custom.process(imu_lb)
    assert res_ok.skipped_stages == {}
    assert res_ok.recording_summary["probe_saw_legacy_stage"] == 1.0
    assert res_ok.recording_summary["probe_vertical_mean_mps2"] == pytest.approx(STANDARD_GRAVITY, abs=0.5)

    # 2. Wrong placement (pocket) -> gracefully skipped under degrade, raises under raise
    res_wrong_place = gp_custom.process(imu_pocket)
    assert "lower_back_cadence_probe" in res_wrong_place.skipped_stages
    assert "placement" in res_wrong_place.skipped_stages["lower_back_cadence_probe"]
    with pytest.raises(ValueError, match="placement"):
        gp_custom.process(imu_pocket, on_unsupported_placement="raise")

    # 3. Missing modality (3D Accel3D) -> gracefully skipped under degrade, raises under raise
    res_3d = gp_custom.process(acc_lb)
    assert "lower_back_cadence_probe" in res_3d.skipped_stages
    with pytest.raises(ValueError, match="requires modality"):
        gp_custom.process(acc_lb, on_missing_modality="raise")

    # 4. Lazy top-level pdkit exports
    assert pdkit.GaitResult is GaitResult
    assert pdkit.GaitStage is GaitStage
    assert pdkit.Legacy3DGaitStage is Legacy3DGaitStage
    assert pdkit.GyroTurnDetectionStage is GyroTurnDetectionStage
    assert pdkit.MagneticHeadingQualityStage is MagneticHeadingQualityStage
