"""Tier 3 informational modality benchmark suite (6D/9D GaitProcessor & Mobilise-D readiness).

Evaluates new algorithmic pathways where exact bit-for-bit parity with v1.5.0
3D accelerometer outputs is neither expected nor desired—comparing 6D ``IMU6D``
(and future clean-room Mobilise-D stages) against legacy 3D ``Accel3D`` via
per-cohort Bland-Altman 95% LoA, ``ICC(A,1)``, and downstream stability.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pdkit.gait_processor import GaitProcessor
from pdkit.orientation import quat_conjugate, quat_multiply, quat_normalize, rotate_vectors
from pdkit.sensors import (
    STANDARD_GRAVITY,
    Accel3D,
    IMU6D,
    SensorPlacement,
)
from pdkit.utils import load_data
from tests.parity.fixtures import FIXTURES_DIR
from tests.parity.staging import discover_cohort_sessions, staged_corpus
from tests.parity.statistics import PHYSICAL_LOA_BOUNDS, evaluate_statistical_agreement

pytestmark = pytest.mark.benchmark


def _pair_opdc_accel_gyro_to_6d(
    accel_path: Path,
    gyro_path: Path,
    *,
    placement: SensorPlacement = SensorPlacement.POCKET,
) -> tuple[Accel3D, IMU6D, float]:
    """Load OPDC accel (~100 Hz) and gyro (~200 Hz) CSVs into paired Accel3D & IMU6D."""
    acc_df = load_data(str(accel_path), format_file="opdc")
    gyr_df = load_data(str(gyro_path), format_file="opdc")

    t_acc = acc_df["td"].to_numpy(dtype=np.float64)
    t_gyr = gyr_df["td"].to_numpy(dtype=np.float64)
    duration_s = float(max(1.0, t_acc[-1] - t_acc[0])) if len(t_acc) > 1 else 1.0
    dt_med = float(np.median(np.diff(t_acc))) if len(t_acc) > 1 else 0.01
    fs = 1.0 / dt_med if dt_med > 0 else 100.0

    # Interpolate higher-rate gyro channels onto the accelerometer sample timeline
    gx = np.interp(t_acc, t_gyr, gyr_df["x"].to_numpy(dtype=np.float64))
    gy = np.interp(t_acc, t_gyr, gyr_df["y"].to_numpy(dtype=np.float64))
    gz = np.interp(t_acc, t_gyr, gyr_df["z"].to_numpy(dtype=np.float64))

    df3 = pd.DataFrame(
        {
            "acc_x": acc_df["x"].to_numpy(dtype=np.float64),
            "acc_y": acc_df["y"].to_numpy(dtype=np.float64),
            "acc_z": acc_df["z"].to_numpy(dtype=np.float64),
        },
        index=acc_df.index,
    )
    df6 = df3.copy()
    df6["gyr_x"] = gx
    df6["gyr_y"] = gy
    df6["gyr_z"] = gz

    rec3 = Accel3D.from_dataframe(df3, sampling_rate_hz=fs, placement=placement)
    rec6 = IMU6D.from_dataframe(df6, sampling_rate_hz=fs, placement=placement)
    return rec3, rec6, duration_s


def _simulate_tilted_walking_pair(
    tilt_roll_deg: float,
    tilt_pitch_deg: float,
    *,
    duration_s: float = 16.0,
    fs: float = 100.0,
) -> tuple[Accel3D, IMU6D]:
    """Generate a synthetic tilted 6D walking bout with a +90 deg left turn."""
    n = int(round(duration_s * fs))
    dt = 1.0 / fs
    t = np.arange(n, dtype=np.float64) * dt

    omega_z = np.zeros(n, dtype=np.float64)
    mask = (t >= 5.0) & (t <= 7.5)
    omega_z[mask] = math.radians(36.0) * (1.0 - np.cos(2.0 * np.pi * (t[mask] - 5.0) / 2.5))
    yaw = np.cumsum(omega_z) * dt

    cr, sr = math.cos(math.radians(tilt_roll_deg) / 2), math.sin(math.radians(tilt_roll_deg) / 2)
    cp, sp = math.cos(math.radians(tilt_pitch_deg) / 2), math.sin(math.radians(tilt_pitch_deg) / 2)
    q_mount = quat_normalize(np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64))

    acc_dev = np.empty((n, 3), dtype=np.float64)
    gyr_dev = np.empty((n, 3), dtype=np.float64)
    g_enu = np.array([0.0, 0.0, STANDARD_GRAVITY], dtype=np.float64)
    for i in range(n):
        q_yaw = np.array([math.cos(yaw[i] / 2), 0.0, 0.0, math.sin(yaw[i] / 2)], dtype=np.float64)
        q_inv = quat_conjugate(quat_normalize(quat_multiply(q_yaw, q_mount)))
        a_enu = g_enu + np.array(
            [
                0.30 * math.sin(2.0 * math.pi * 0.95 * t[i]),
                0.40 * math.cos(2.0 * math.pi * 1.90 * t[i]),
                1.30 * math.sin(2.0 * math.pi * 1.90 * t[i]),
            ],
            dtype=np.float64,
        )
        acc_dev[i] = rotate_vectors(q_inv, a_enu)
        gyr_dev[i] = rotate_vectors(q_inv, np.array([0.0, 0.0, omega_z[i]], dtype=np.float64))

    idx = pd.to_datetime(t, unit="s")
    df3 = pd.DataFrame(
        {"acc_x": acc_dev[:, 0], "acc_y": acc_dev[:, 1], "acc_z": acc_dev[:, 2]},
        index=idx,
    )
    df6 = df3.copy()
    df6["gyr_x"] = gyr_dev[:, 0]
    df6["gyr_y"] = gyr_dev[:, 1]
    df6["gyr_z"] = gyr_dev[:, 2]

    rec3 = Accel3D.from_dataframe(df3, sampling_rate_hz=fs, placement=SensorPlacement.LOWER_BACK)
    rec6 = IMU6D.from_dataframe(df6, sampling_rate_hz=fs, placement=SensorPlacement.LOWER_BACK)
    return rec3, rec6


def _turn_count(result) -> int:
    if result.turns is None:
        return 0
    return int(len(result.turns))


def test_benchmark_track_a_6d_vs_3d_gait(parity_collector) -> None:
    """Tier 3 informational benchmark: 6D IMU6D vs legacy 3D Accel3D on Track A."""
    velocities_3d: list[float] = []
    velocities_6d: list[float] = []
    cadences_3d: list[float] = []
    cadences_6d: list[float] = []
    turns_6d: list[int] = []

    # 1. Paired synthetic OPDC 6D fixture
    rec3_opdc, rec6_opdc, dur_opdc = _pair_opdc_accel_gyro_to_6d(
        FIXTURES_DIR / "opdc_gait_accel.csv",
        FIXTURES_DIR / "opdc_gait_gyro.csv",
    )
    gp_opdc = GaitProcessor(duration=dur_opdc, distance=10.0)
    res3 = gp_opdc.process(rec3_opdc)
    res6 = gp_opdc.process(rec6_opdc)
    velocities_3d.append(float(res3.recording_summary["velocity_mps"]))
    velocities_6d.append(float(res6.recording_summary["velocity_mps"]))
    cadences_3d.append(float(res3.recording_summary["cadence"]))
    cadences_6d.append(float(res6.recording_summary["cadence"]))
    turns_6d.append(_turn_count(res6))

    # 2. Tilted lower-back 6D walking bouts with known +90 deg turns (Mobilise-D readiness)
    for roll_deg, pitch_deg in [(0.0, 0.0), (15.0, -10.0), (-20.0, 12.0), (25.0, -18.0)]:
        r3, r6 = _simulate_tilted_walking_pair(roll_deg, pitch_deg)
        gp = GaitProcessor(duration=16.0, distance=15.0)
        o3 = gp.process(r3)
        o6 = gp.process(r6)
        velocities_3d.append(float(o3.recording_summary["velocity_mps"]))
        velocities_6d.append(float(o6.recording_summary["velocity_mps"]))
        cadences_3d.append(float(o3.recording_summary["cadence"]))
        cadences_6d.append(float(o6.recording_summary["cadence"]))
        turns_6d.append(_turn_count(o6))

    ev_vel = evaluate_statistical_agreement(
        velocities_3d,
        velocities_6d,
        cohort="track_a_synthetic_6d",
        modality="gait_6d_vs_3d",
        feature="velocity_mps",
        mode="benchmark",
        max_loa_bound=PHYSICAL_LOA_BOUNDS["gait_speed_mps"]["backend_swap"],
    )
    ev_cad = evaluate_statistical_agreement(
        cadences_3d,
        cadences_6d,
        cohort="track_a_synthetic_6d",
        modality="gait_6d_vs_3d",
        feature="cadence",
        mode="benchmark",
        max_loa_bound=1.0,
    )
    parity_collector.add_agreement(ev_vel)
    parity_collector.add_agreement(ev_cad)

    assert ev_vel.passed
    assert ev_cad.passed
    assert all(np.isfinite(velocities_6d))
    # 6D orientation-aware turn detection must detect turns on the tilted +90 deg bouts
    assert sum(turns_6d[1:]) >= 4


def test_benchmark_track_b_opdc_real_6d_vs_3d_gait(
    private_data_dir: Path,
    parity_collector,
) -> None:
    """Tier 3 real-corpus benchmark across OPDC's 10 paired 6D accel+gyro gait sessions."""
    velocities_3d: list[float] = []
    velocities_6d: list[float] = []
    steps_3d: list[float] = []
    steps_6d: list[float] = []
    turns_6d: list[int] = []

    with staged_corpus(private_data_dir, verify_integrity=True) as staged:
        opdc_sessions = discover_cohort_sessions(staged.staged_dir).get("OPDC", [])
        assert len(opdc_sessions) > 0, "Expected OPDC sessions in PDKIT_DATA_DIR"

        for sess in opdc_sessions:
            acc_files = sess.files_by_modality["gait_accel"]
            gyr_files = sess.files_by_modality["gait_gyro"]
            if not acc_files or not gyr_files:
                continue
            placement = (
                SensorPlacement.LOWER_BACK
                if "opdc_belt_placement" in sess.anomalies
                else SensorPlacement.POCKET
            )
            rec3, rec6, dur_s = _pair_opdc_accel_gyro_to_6d(
                acc_files[0], gyr_files[0], placement=placement
            )
            gp = GaitProcessor(duration=dur_s, distance=10.0)
            out3 = gp.process(rec3)
            out6 = gp.process(rec6)

            velocities_3d.append(float(out3.recording_summary["velocity_mps"]))
            velocities_6d.append(float(out6.recording_summary["velocity_mps"]))
            steps_3d.append(float(out3.recording_summary["number_of_steps"]))
            steps_6d.append(float(out6.recording_summary["number_of_steps"]))
            turns_6d.append(_turn_count(out6))

    assert len(velocities_6d) >= 1, "No paired OPDC 6D gait sessions processed"

    ev_vel = evaluate_statistical_agreement(
        velocities_3d,
        velocities_6d,
        cohort="OPDC",
        modality="gait_6d_vs_3d",
        feature="velocity_mps",
        mode="benchmark",
        max_loa_bound=PHYSICAL_LOA_BOUNDS["gait_speed_mps"]["backend_swap"],
    )
    ev_steps = evaluate_statistical_agreement(
        steps_3d,
        steps_6d,
        cohort="OPDC",
        modality="gait_6d_vs_3d",
        feature="number_of_steps",
        mode="benchmark",
        max_loa_bound=5.0,
    )
    parity_collector.add_agreement(ev_vel)
    parity_collector.add_agreement(ev_steps)

    assert ev_vel.passed
    assert ev_steps.passed
    assert all(np.isfinite(velocities_6d))
