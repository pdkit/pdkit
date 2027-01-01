"""Unit tests for PR-M5: MIT-clean 3D/6D/9D orientation & frame standardization."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import pdkit
from pdkit.orientation import (
    _Q_ENU_TO_BODY,
    _R_ENU_TO_BODY,
    OrientationMode,
    detect_magnetic_disturbance,
    estimate_ahrs_6d,
    estimate_ahrs_9d,
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    quat_to_rotation_matrix,
    quaternion_between_vectors,
    rotate_vectors,
    rotation_matrix_to_quat,
    standardize_orientation,
)
from pdkit.sensors import (
    STANDARD_GRAVITY,
    Accel3D,
    CoordinateFrame,
    IMU6D,
    MARG9D,
    SensorPlacement,
    SensorRecording,
)


def _euler_xyz_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic ZYX (yaw-pitch-roll) rotation mapping device -> WORLD_ENU."""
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


def _angular_error_deg(q_est: np.ndarray, q_true: np.ndarray) -> np.ndarray:
    """Geodesic rotation error in degrees between unit quaternions."""
    dots = np.abs(np.sum(quat_normalize(q_est) * quat_normalize(q_true), axis=-1))
    dots = np.clip(dots, 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def _simulate_rigid_body_marg(
    duration_s: float = 10.0,
    fs: float = 100.0,
    *,
    q_init: np.ndarray | None = None,
    omega_fn=None,
    mag_enu: tuple[float, float, float] = (0.0, 20.0, -45.0),
) -> tuple[MARG9D, np.ndarray]:
    """Simulate an exact rigid-body MARG recording with known ground-truth DEVICE->ENU quats."""
    n = int(round(duration_s * fs))
    dt = 1.0 / fs
    t = np.arange(n, dtype=np.float64) * dt
    q_true = np.empty((n, 4), dtype=np.float64)
    gyr = np.zeros((n, 3), dtype=np.float64)
    acc = np.zeros((n, 3), dtype=np.float64)
    mag = np.zeros((n, 3), dtype=np.float64)

    g_enu = np.array([0.0, 0.0, STANDARD_GRAVITY], dtype=np.float64)
    b_enu = np.array(mag_enu, dtype=np.float64)

    q = quat_normalize(np.array([1.0, 0.0, 0.0, 0.0]) if q_init is None else q_init)
    for i in range(n):
        w = np.zeros(3, dtype=np.float64) if omega_fn is None else np.asarray(omega_fn(t[i]), dtype=np.float64)
        gyr[i] = w
        if i > 0:
            # Exact midpoint exponential step: q_i = q_{i-1} ⊗ exp(0.5 * dt * w_mid)
            w_mid = 0.5 * (gyr[i - 1] + w)
            theta = float(np.linalg.norm(w_mid) * dt)
            if theta > 1e-12:
                axis = w_mid / np.linalg.norm(w_mid)
                dq = np.array(
                    [math.cos(theta / 2.0), *(axis * math.sin(theta / 2.0))],
                    dtype=np.float64,
                )
                q = quat_normalize(quat_multiply(q, dq))
        q_true[i] = q
        q_inv = quat_conjugate(q)
        acc[i] = rotate_vectors(q_inv, g_enu)
        mag[i] = rotate_vectors(q_inv, b_enu)

    idx = pd.to_datetime(t, unit="s")
    df = pd.DataFrame(
        {
            "acc_x": acc[:, 0],
            "acc_y": acc[:, 1],
            "acc_z": acc[:, 2],
            "gyr_x": gyr[:, 0],
            "gyr_y": gyr[:, 1],
            "gyr_z": gyr[:, 2],
            "mag_x": mag[:, 0],
            "mag_y": mag[:, 1],
            "mag_z": mag[:, 2],
        },
        index=idx,
    )
    rec = MARG9D.from_dataframe(df, sampling_rate_hz=fs, placement=SensorPlacement.LOWER_BACK)
    return rec, q_true


def test_quaternion_and_frame_primitives():
    # Right-handed SO(3) check on ENU -> BODY_IS_ML_PA permutation
    assert np.linalg.det(_R_ENU_TO_BODY) == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(quat_to_rotation_matrix(_Q_ENU_TO_BODY), _R_ENU_TO_BODY, atol=1e-14)
    np.testing.assert_allclose(
        rotate_vectors(_Q_ENU_TO_BODY, np.array([0.0, 0.0, STANDARD_GRAVITY])),
        np.array([STANDARD_GRAVITY, 0.0, 0.0]),
        atol=1e-14,
    )

    # Round-trip matrix <-> quaternion and vector rotation equivalence
    q = _euler_xyz_to_quat(0.4, -0.3, 1.1)
    R = quat_to_rotation_matrix(q)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
    q_rt = rotation_matrix_to_quat(R)
    assert _angular_error_deg(q_rt, q) == pytest.approx(0.0, abs=1e-10)

    v = np.array([1.2, -3.4, 5.6])
    np.testing.assert_allclose(rotate_vectors(q, v), R @ v, atol=1e-14)

    # quaternion_between_vectors: parallel, arbitrary, and 180-deg antiparallel
    for src, dst in (
        ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]),
        ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
        ([0.3, -0.7, 0.6], [0.0, 0.0, 1.0]),
    ):
        u = np.array(src, dtype=np.float64)
        u /= np.linalg.norm(u)
        w = np.array(dst, dtype=np.float64)
        w /= np.linalg.norm(w)
        q_align = quaternion_between_vectors(u, w)
        assert np.linalg.norm(q_align) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(rotate_vectors(q_align, u), w, atol=1e-12)


def test_gravity_3d_static_tilt_alignment():
    # Tilted 3D accelerometer (roll=30 deg, pitch=-20 deg) with small walking oscillation
    q_true = _euler_xyz_to_quat(math.radians(30.0), math.radians(-20.0), 0.0)
    n = 500
    fs = 100.0
    t = np.arange(n, dtype=np.float64) / fs
    acc_enu = np.column_stack(
        [
            0.3 * np.sin(2.0 * math.pi * 1.8 * t),
            0.2 * np.cos(2.0 * math.pi * 1.8 * t),
            STANDARD_GRAVITY + 0.8 * np.sin(2.0 * math.pi * 2.0 * t),
        ]
    )
    acc_dev = rotate_vectors(quat_conjugate(q_true), acc_enu)
    df = pd.DataFrame(
        {"acc_x": acc_dev[:, 0], "acc_y": acc_dev[:, 1], "acc_z": acc_dev[:, 2]},
        index=pd.to_datetime(t, unit="s"),
    )
    rec3 = Accel3D.from_dataframe(df, sampling_rate_hz=fs, placement=SensorPlacement.LOWER_BACK)

    # Align to WORLD_ENU -> gravity along +Z
    res_enu = standardize_orientation(rec3, mode="gravity_3d", target_frame=CoordinateFrame.WORLD_ENU)
    assert res_enu.effective_mode == "gravity_3d"
    assert res_enu.recording.metadata.frame is CoordinateFrame.WORLD_ENU
    assert res_enu.quaternions.flags.writeable is False
    mean_enu = np.mean(res_enu.recording.acc, axis=0)
    np.testing.assert_allclose(mean_enu, [0.0, 0.0, STANDARD_GRAVITY], atol=0.15)
    np.testing.assert_allclose(res_enu.recording.acc_magnitude, rec3.acc_magnitude, rtol=1e-13)

    # Align to BODY_IS_ML_PA -> gravity along +IS (axis 0)
    res_body = standardize_orientation(rec3, mode="auto", target_frame=CoordinateFrame.BODY_IS_ML_PA)
    assert res_body.effective_mode == "gravity_3d"
    assert res_body.recording.metadata.frame is CoordinateFrame.BODY_IS_ML_PA
    mean_body = np.mean(res_body.recording.acc, axis=0)
    np.testing.assert_allclose(mean_body, [STANDARD_GRAVITY, 0.0, 0.0], atol=0.15)


def test_ahrs_6d_tracks_dynamic_rigid_body_rotation_and_gates_impacts():
    # Dynamic pitch + roll + yaw rigid-body rotation over 12 seconds
    q0 = _euler_xyz_to_quat(math.radians(25.0), math.radians(-15.0), 0.0)

    def omega(t_s: float) -> tuple[float, float, float]:
        return (
            0.35 * math.sin(2.0 * math.pi * 0.25 * t_s),
            0.25 * math.cos(2.0 * math.pi * 0.20 * t_s),
            0.40 * math.sin(2.0 * math.pi * 0.15 * t_s),
        )

    marg, _q_true = _simulate_rigid_body_marg(duration_s=12.0, fs=100.0, q_init=q0, omega_fn=omega)
    imu6 = marg.as_imu6d()

    res_enu = standardize_orientation(imu6, mode="ahrs_6d", target_frame=CoordinateFrame.WORLD_ENU)
    assert res_enu.effective_mode == "ahrs_6d"
    assert res_enu.recording.metadata.frame is CoordinateFrame.WORLD_ENU
    assert res_enu.magnetic_interference_ratio is None
    assert res_enu.mag_fallback_triggered is False

    # Rotated gravity vector in WORLD_ENU should stay aligned to [0, 0, +g] (< 0.2 m/s^2 RMS)
    err_g = res_enu.recording.acc - np.array([0.0, 0.0, STANDARD_GRAVITY])
    rms_err = float(np.sqrt(np.mean(np.sum(err_g**2, axis=1))))
    assert rms_err < 0.20, f"6D AHRS gravity alignment RMS error too large: {rms_err:.4f} m/s^2"

    # High-impact heel-strike spikes (+25 m/s^2) must be gated without corrupting tilt
    spiked_df = imu6.to_dataframe()
    spiked_df.iloc[200:215, 0] += 25.0
    spiked_imu = IMU6D.from_dataframe(spiked_df, metadata=imu6.metadata, convert_to_si=False)
    quats_clean = estimate_ahrs_6d(imu6.acc, imu6.gyr, imu6.sampling_rate_hz, acc_gate_tol_mps2=2.5)
    quats_spiked = estimate_ahrs_6d(spiked_imu.acc, spiked_imu.gyr, spiked_imu.sampling_rate_hz, acc_gate_tol_mps2=2.5)
    # Because spike exceeds 2.5 m/s^2 gate, tilt remains closely aligned (< 1.5 deg max diff)
    assert float(np.max(_angular_error_deg(quats_spiked, quats_clean))) < 1.5


def test_ahrs_9d_auto_clean_heading_and_indoor_magnetic_disturbance_fallback():
    # 90-degree smooth yaw turn + small tilt in clean geomagnetic field
    q0 = _euler_xyz_to_quat(math.radians(10.0), math.radians(-10.0), math.radians(20.0))

    def turn_omega(t_s: float) -> tuple[float, float, float]:
        if 2.0 <= t_s <= 5.0:
            return (0.0, 0.0, math.radians(30.0))  # 90 deg total yaw turn
        return (0.0, 0.0, 0.0)

    clean_marg, q_true = _simulate_rigid_body_marg(duration_s=8.0, fs=100.0, q_init=q0, omega_fn=turn_omega)

    # 1. Default mode="auto" on MARG9D MUST use 6D AHRS (opt-in magnetometer policy)
    res_auto = standardize_orientation(clean_marg, mode="auto")
    assert res_auto.effective_mode == "ahrs_6d"
    assert res_auto.magnetic_interference_ratio is None

    # 2. Clean 9D recording with mode="ahrs_9d_auto" -> tracks full 3D orientation including yaw!
    res_9d_clean = standardize_orientation(
        clean_marg,
        mode="ahrs_9d_auto",
        target_frame=CoordinateFrame.WORLD_ENU,
    )
    assert res_9d_clean.effective_mode == "ahrs_9d"
    assert res_9d_clean.magnetic_interference_ratio == pytest.approx(0.0, abs=1e-12)
    assert res_9d_clean.mag_fallback_triggered is False
    ang_err = _angular_error_deg(res_9d_clean.quaternions, q_true)
    assert float(np.mean(ang_err)) < 1.5
    assert float(np.max(ang_err)) < 3.0

    # 3. Transient indoor magnetic disturbance (20% of samples: steel lift / radiator at ~180 uT)
    transient_df = clean_marg.to_dataframe()
    transient_df.iloc[240:400, transient_df.columns.get_loc("mag_x")] += 150.0
    transient_df.iloc[240:400, transient_df.columns.get_loc("mag_y")] -= 90.0
    transient_marg = MARG9D.from_dataframe(transient_df, metadata=clean_marg.metadata, convert_to_si=False)

    mask, ratio = detect_magnetic_disturbance(transient_marg.mag, transient_marg.acc)
    assert ratio == pytest.approx(160.0 / 800.0, abs=0.02)
    assert bool(np.all(mask[240:400]))

    res_gated = standardize_orientation(
        transient_marg,
        mode="ahrs_9d_auto",
        target_frame=CoordinateFrame.WORLD_ENU,
    )
    assert res_gated.effective_mode == "ahrs_9d_gated"
    assert res_gated.mag_fallback_triggered is False
    assert res_gated.magnetic_interference_ratio == pytest.approx(0.20, abs=0.02)
    assert float(np.max(_angular_error_deg(res_gated.quaternions, q_true))) < 3.5

    # 4. Severe persistent indoor distortion (70% disturbed -> full automatic fallback to 6D AHRS)
    severe_df = clean_marg.to_dataframe()
    severe_df.iloc[100:660, severe_df.columns.get_loc("mag_x")] += 140.0
    severe_marg = MARG9D.from_dataframe(severe_df, metadata=clean_marg.metadata, convert_to_si=False)

    res_fallback = standardize_orientation(
        severe_marg,
        mode="ahrs_9d_auto",
        target_frame=CoordinateFrame.WORLD_ENU,
    )
    assert res_fallback.effective_mode == "ahrs_6d"
    assert res_fallback.mag_fallback_triggered is True
    assert res_fallback.magnetic_interference_ratio is not None
    assert res_fallback.magnetic_interference_ratio >= 0.65
    assert res_fallback.provenance["mag_fallback_triggered"] is True

    # Must match direct 6D AHRS bit-for-bit
    res_6d_ref = standardize_orientation(
        severe_marg,
        mode="ahrs_6d",
        target_frame=CoordinateFrame.WORLD_ENU,
    )
    np.testing.assert_array_equal(res_fallback.quaternions, res_6d_ref.quaternions)


def test_modality_degradation_none_mode_and_lazy_exports():
    clean_marg, _ = _simulate_rigid_body_marg(duration_s=2.0, fs=50.0)
    rec3 = clean_marg.as_accel3d()

    # Degrade gracefully when 6D/9D mode requested on 3D Accel3D
    res_deg = standardize_orientation(rec3, mode="ahrs_9d_auto", on_missing_modality="degrade")
    assert res_deg.effective_mode == "gravity_3d"
    assert "degraded_reason" in res_deg.provenance

    with pytest.raises(ValueError, match="requires a 6D or 9D"):
        standardize_orientation(rec3, mode="ahrs_6d", on_missing_modality="raise")
    with pytest.raises(ValueError, match="requires a 9D MARG"):
        standardize_orientation(clean_marg.as_imu6d(), mode="ahrs_9d_auto", on_missing_modality="raise")

    # NONE mode leaves DEVICE frame untouched
    res_none = standardize_orientation(rec3, mode=OrientationMode.NONE)
    assert res_none.effective_mode == "none"
    assert res_none.recording.metadata.frame is CoordinateFrame.DEVICE
    np.testing.assert_array_equal(res_none.recording.acc, rec3.acc)

    # Lazy exports via top-level pdkit
    assert pdkit.standardize_orientation is standardize_orientation
    assert pdkit.OrientationMode is OrientationMode
    assert pdkit.detect_magnetic_disturbance is detect_magnetic_disturbance
    assert pdkit.estimate_ahrs_6d is estimate_ahrs_6d
    assert pdkit.estimate_ahrs_9d is estimate_ahrs_9d
