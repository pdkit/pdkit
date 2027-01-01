"""MIT-clean 3D, 6D, and 9D IMU orientation estimation and frame standardization.

Transforms raw device-frame sensor recordings (:class:`~pdkit.sensors.Accel3D`,
:class:`~pdkit.sensors.IMU6D`, :class:`~pdkit.sensors.MARG9D`) into canonical
gravity-aligned world (:attr:`~pdkit.sensors.CoordinateFrame.WORLD_ENU`) or
anatomical body (:attr:`~pdkit.sensors.CoordinateFrame.BODY_IS_ML_PA`) frames.

Coordinate Conventions
----------------------
- **Quaternions:** Scalar-first Hamilton convention ``q = [w, x, y, z]`` with
  unit norm ``||q|| = 1``, representing the active rotation from ``DEVICE`` to
  the target frame: ``v_target = R(q) @ v_device``.
- **WORLD_ENU:** Right-handed East (+X), North (+Y), Up (+Z). A stationary
  accelerometer measures specific force ``[0, 0, +g]``.
- **BODY_IS_ML_PA:** Right-handed Inferior-Superior (+X / Up),
  Medio-Lateral (+Y / Right), Posterior-Anterior (+Z / Forward). A stationary
  upright accelerometer measures ``[+g, 0, 0]``. Note that ``BODY_IS_ML_PA`` is
  the right-handed cyclic permutation ``(Z, X, Y)`` of ``WORLD_ENU``.

Clinical Magnetometer Policy
----------------------------
Indoor environments routinely exhibit severe ferromagnetic field distortions.
Accordingly, 6D gyro-accelerometer fusion (:attr:`OrientationMode.AHRS_6D`) is
the default for 6D/9D recordings, while 9D magnetometer heading fusion is
opt-in (:attr:`OrientationMode.AHRS_9D_AUTO`) with automatic magnetic norm and
dip-angle disturbance rejection and graceful fallback to 6D.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from pdkit.sensors import (
    ACC_COLUMNS,
    GYR_COLUMNS,
    MAG_COLUMNS,
    STANDARD_GRAVITY,
    Accel3D,
    CoordinateFrame,
    IMU6D,
    MARG9D,
    Modality,
    SensorRecording,
)

# Right-handed rotation mapping WORLD_ENU (E, N, U) -> BODY_IS_ML_PA (IS=U, ML=E, PA=N)
_R_ENU_TO_BODY = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
# Equivalent unit quaternion [w, x, y, z] for _R_ENU_TO_BODY (+120 deg about (+1, +1, +1)/sqrt(3))
_Q_ENU_TO_BODY = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)


class OrientationMode(str, Enum):
    """Orientation and frame standardization algorithm selector."""

    NONE = "none"
    GRAVITY_3D = "gravity_3d"
    AHRS_6D = "ahrs_6d"
    AHRS_9D_AUTO = "ahrs_9d_auto"
    AHRS_9D = "ahrs_9d"


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize scalar-first quaternion(s) ``[w, x, y, z]`` to unit length."""
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 1e-15, norm, 1.0)
    out = arr / safe_norm
    if arr.ndim == 1:
        if norm.item() <= 1e-15:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return out
    degenerate = (norm[..., 0] <= 1e-15)
    if np.any(degenerate):
        out = out.copy()
        out[degenerate] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return out


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return the conjugate (inverse for unit quaternions) of ``[w, x, y, z]``."""
    arr = np.asarray(q, dtype=np.float64)
    out = arr.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product ``q1 ⊗ q2`` for scalar-first quaternions ``[w, x, y, z]``."""
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit scalar-first quaternion(s) ``[w, x, y, z]`` to ``(..., 3, 3)`` SO(3) matrices."""
    qn = quat_normalize(q)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def rotation_matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a ``(3, 3)`` proper rotation matrix to a unit quaternion ``[w, x, y, z]``."""
    M = np.asarray(R, dtype=np.float64)
    if M.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got shape {M.shape}")

    trace = float(M[0, 0] + M[1, 1] + M[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (M[2, 1] - M[1, 2]) / s
        y = (M[0, 2] - M[2, 0]) / s
        z = (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = 2.0 * math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2])
        w = (M[2, 1] - M[1, 2]) / s
        x = 0.25 * s
        y = (M[0, 1] + M[1, 0]) / s
        z = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = 2.0 * math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2])
        w = (M[0, 2] - M[2, 0]) / s
        x = (M[0, 1] + M[1, 0]) / s
        y = 0.25 * s
        z = (M[1, 2] + M[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1])
        w = (M[1, 0] - M[0, 1]) / s
        x = (M[0, 2] + M[2, 0]) / s
        y = (M[1, 2] + M[2, 1]) / s
        z = 0.25 * s

    q = quat_normalize(np.array([w, x, y, z], dtype=np.float64))
    if q[0] < 0.0:
        q = -q
    return q


def rotate_vectors(q: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) ``v`` by scalar-first unit quaternion(s) ``q`` (``R(q) @ v``)."""
    v = np.asarray(vectors, dtype=np.float64)
    qn = quat_normalize(q)
    # Rodrigues-form quaternion rotation: v' = v + 2*w*(q_vec x v) + 2*(q_vec x (q_vec x v))
    w = qn[..., 0:1]
    q_vec = qn[..., 1:4]
    t = 2.0 * np.cross(q_vec, v)
    return v + w * t + np.cross(q_vec, t)


def quaternion_between_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return the minimum-angle unit quaternion mapping 3D vector ``src`` onto ``dst``."""
    u = np.asarray(src, dtype=np.float64)
    v = np.asarray(dst, dtype=np.float64)
    un = float(np.linalg.norm(u))
    vn = float(np.linalg.norm(v))
    if un <= 1e-15 or vn <= 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = u / un
    v = v / vn
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))

    if dot > 1.0 - 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + 1e-12:
        # 180-degree rotation around any axis orthogonal to u
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(u[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(u, ortho)
        axis = axis / np.linalg.norm(axis)
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)

    cross = np.cross(u, v)
    q = np.array([1.0 + dot, cross[0], cross[1], cross[2]], dtype=np.float64)
    return quat_normalize(q)


def _initial_enu_quaternion_from_acc_mag(
    acc_vec: np.ndarray,
    mag_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Compute initial ``DEVICE -> WORLD_ENU`` quaternion from gravity (and optional mag)."""
    up_d = np.asarray(acc_vec, dtype=np.float64)
    up_norm = float(np.linalg.norm(up_d))
    if up_norm <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    up_d = up_d / up_norm

    if mag_vec is None:
        return quaternion_between_vectors(up_d, np.array([0.0, 0.0, 1.0], dtype=np.float64))

    m_d = np.asarray(mag_vec, dtype=np.float64)
    # East = North_mag x Up (in ENU: East = m_horizontal x Up, wait: North x Up = East!)
    east_d = np.cross(m_d, up_d)
    east_norm = float(np.linalg.norm(east_d))
    if east_norm <= 1e-12:
        return quaternion_between_vectors(up_d, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    east_d = east_d / east_norm
    north_d = np.cross(up_d, east_d)
    north_d = north_d / np.linalg.norm(north_d)

    # Rows of R_dev_to_enu are the ENU basis vectors expressed in device coordinates
    R = np.vstack([east_d, north_d, up_d])
    return rotation_matrix_to_quat(R)


def detect_magnetic_disturbance(
    mag: np.ndarray,
    acc: np.ndarray,
    *,
    norm_range_ut: tuple[float, float] = (20.0, 70.0),
    norm_rel_tol: float = 0.15,
    dip_tol_deg: float = 15.0,
) -> tuple[np.ndarray, float]:
    """Flag samples with indoor ferromagnetic distortion via field-norm and dip invariants.

    Parameters
    ----------
    mag : numpy.ndarray
        ``(N, 3)`` magnetometer samples in microtesla (uT).
    acc : numpy.ndarray
        ``(N, 3)`` accelerometer samples in ``m/s^2``.
    norm_range_ut : tuple[float, float], optional
        Plausible Earth geomagnetic field magnitude range in uT (default: ``(20, 70)``).
    norm_rel_tol : float, optional
        Maximum relative deviation from clean baseline ``||mag||`` (default: ``0.15``).
    dip_tol_deg : float, optional
        Maximum angular deviation (degrees) in magnetic inclination relative to
        gravity (default: ``15.0``).

    Returns
    -------
    disturbed_mask : numpy.ndarray
        Boolean mask of shape ``(N,)`` where ``True`` marks a magnetically disturbed sample.
    interference_ratio : float
        Fraction of samples flagged as magnetically disturbed in ``[0.0, 1.0]``.
    """
    m = np.asarray(mag, dtype=np.float64)
    a = np.asarray(acc, dtype=np.float64)
    n = len(m)
    if n == 0:
        return np.zeros(0, dtype=bool), 0.0

    m_norm = np.linalg.norm(m, axis=1)
    a_norm = np.linalg.norm(a, axis=1)
    lo, hi = float(norm_range_ut[0]), float(norm_range_ut[1])

    out_of_earth_range = (~np.isfinite(m_norm)) | (m_norm < lo) | (m_norm > hi)

    # Estimate clean baseline field norm and dip angle from plausible geomagnetic samples
    plausible = ~out_of_earth_range
    if not np.any(plausible):
        mask = np.ones(n, dtype=bool)
        return mask, 1.0

    ref_norm = float(np.median(m_norm[plausible]))
    norm_deviated = np.abs(m_norm - ref_norm) > (norm_rel_tol * ref_norm)

    # Magnetic dip angle relative to gravity (only evaluated where acceleration is near 1g)
    dip_deviated = np.zeros(n, dtype=bool)
    quasi_static = plausible & (np.abs(a_norm - STANDARD_GRAVITY) <= 2.5) & (a_norm > 1e-6)
    if np.sum(quasi_static) >= 3:
        m_hat = m / np.where(m_norm[:, None] > 1e-12, m_norm[:, None], 1.0)
        a_hat = a / np.where(a_norm[:, None] > 1e-12, a_norm[:, None], 1.0)
        cos_theta = np.clip(np.sum(m_hat * a_hat, axis=1), -1.0, 1.0)
        dip_deg = np.degrees(np.arccos(cos_theta))
        ref_dip = float(np.median(dip_deg[quasi_static]))
        dip_deviated = quasi_static & (np.abs(dip_deg - ref_dip) > float(dip_tol_deg))

    disturbed = out_of_earth_range | norm_deviated | dip_deviated
    ratio = float(np.mean(disturbed))
    return disturbed, ratio


def _estimate_gravity_3d_quaternions(acc: np.ndarray) -> np.ndarray:
    """Estimate a constant ``DEVICE -> WORLD_ENU`` tilt quaternion from 3D acceleration."""
    a = np.asarray(acc, dtype=np.float64)
    n = len(a)
    norms = np.linalg.norm(a, axis=1)
    # Use quasi-static samples near 1g when available to resist transient impact spikes
    near_g = np.isfinite(norms) & (np.abs(norms - STANDARD_GRAVITY) <= 3.0) & (norms > 1e-6)
    if np.sum(near_g) >= max(3, int(0.05 * n)):
        g_est = np.median(a[near_g], axis=0)
    else:
        g_est = np.nanmedian(a, axis=0)

    q0 = quaternion_between_vectors(g_est, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    return np.repeat(q0[None, :], n, axis=0)


def _madgwick_6d_step(
    q: np.ndarray,
    gyr: np.ndarray,
    acc: np.ndarray,
    dt: float,
    beta: float,
    acc_gate_tol_mps2: float | None,
) -> np.ndarray:
    """Single Madgwick 6-DOF IMU gradient-descent update (``DEVICE -> WORLD_ENU``)."""
    q0, q1, q2, q3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    gx, gy, gz = float(gyr[0]), float(gyr[1]), float(gyr[2])

    # Gyroscope quaternion rate of change: q_dot = 0.5 * q ⊗ [0, gx, gy, gz]
    q_dot0 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz)
    q_dot1 = 0.5 * (q0 * gx + q2 * gz - q3 * gy)
    q_dot2 = 0.5 * (q0 * gy - q1 * gz + q3 * gx)
    q_dot3 = 0.5 * (q0 * gz + q1 * gy - q2 * gx)

    ax, ay, az = float(acc[0]), float(acc[1]), float(acc[2])
    a_norm = math.sqrt(ax * ax + ay * ay + az * az)
    use_acc = a_norm > 1e-9
    if use_acc and acc_gate_tol_mps2 is not None:
        if abs(a_norm - STANDARD_GRAVITY) > acc_gate_tol_mps2:
            use_acc = False

    if use_acc and beta > 0.0:
        ax /= a_norm
        ay /= a_norm
        az /= a_norm

        # Objective f(q, a) = R(q)^T @ [0, 0, 1] - a
        f1 = 2.0 * (q1 * q3 - q0 * q2) - ax
        f2 = 2.0 * (q0 * q1 + q2 * q3) - ay
        f3 = 1.0 - 2.0 * (q1 * q1 + q2 * q2) - az

        # Gradient J^T @ f
        s0 = -2.0 * q2 * f1 + 2.0 * q1 * f2
        s1 = 2.0 * q3 * f1 + 2.0 * q0 * f2 - 4.0 * q1 * f3
        s2 = -2.0 * q0 * f1 + 2.0 * q3 * f2 - 4.0 * q2 * f3
        s3 = 2.0 * q1 * f1 + 2.0 * q2 * f2

        s_norm = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
        if s_norm > 1e-12:
            inv_s = beta / s_norm
            q_dot0 -= s0 * inv_s
            q_dot1 -= s1 * inv_s
            q_dot2 -= s2 * inv_s
            q_dot3 -= s3 * inv_s

    qn = np.array(
        [
            q0 + q_dot0 * dt,
            q1 + q_dot1 * dt,
            q2 + q_dot2 * dt,
            q3 + q_dot3 * dt,
        ],
        dtype=np.float64,
    )
    return quat_normalize(qn)


def _madgwick_9d_step(
    q: np.ndarray,
    gyr: np.ndarray,
    acc: np.ndarray,
    mag: np.ndarray,
    dt: float,
    beta: float,
    acc_gate_tol_mps2: float | None,
) -> np.ndarray:
    """Single Madgwick 9-DOF MARG gradient-descent update (``DEVICE -> WORLD_ENU``)."""
    mx, my, mz = float(mag[0]), float(mag[1]), float(mag[2])
    m_norm = math.sqrt(mx * mx + my * my + mz * mz)
    if m_norm <= 1e-9:
        return _madgwick_6d_step(q, gyr, acc, dt, beta, acc_gate_tol_mps2)

    q0, q1, q2, q3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    gx, gy, gz = float(gyr[0]), float(gyr[1]), float(gyr[2])

    q_dot0 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz)
    q_dot1 = 0.5 * (q0 * gx + q2 * gz - q3 * gy)
    q_dot2 = 0.5 * (q0 * gy - q1 * gz + q3 * gx)
    q_dot3 = 0.5 * (q0 * gz + q1 * gy - q2 * gx)

    ax, ay, az = float(acc[0]), float(acc[1]), float(acc[2])
    a_norm = math.sqrt(ax * ax + ay * ay + az * az)
    use_acc = a_norm > 1e-9
    if use_acc and acc_gate_tol_mps2 is not None:
        if abs(a_norm - STANDARD_GRAVITY) > acc_gate_tol_mps2:
            use_acc = False

    if not use_acc or beta <= 0.0:
        # When acceleration is gated during impact, fall back to pure gyro integration
        qn = np.array(
            [
                q0 + q_dot0 * dt,
                q1 + q_dot1 * dt,
                q2 + q_dot2 * dt,
                q3 + q_dot3 * dt,
            ],
            dtype=np.float64,
        )
        return quat_normalize(qn)

    ax /= a_norm
    ay /= a_norm
    az /= a_norm
    mx /= m_norm
    my /= m_norm
    mz /= m_norm

    # Rotate measured magnetic field into WORLD_ENU to extract horizontal (North=+Y) & vertical (+Z) ref
    h = rotate_vectors(q, np.array([mx, my, mz], dtype=np.float64))
    by = math.hypot(float(h[0]), float(h[1]))  # horizontal geomagnetic component along ENU +Y (North)
    bz = float(h[2])  # vertical geomagnetic component along ENU +Z (Up)

    # Gravity objective f_g = R(q)^T @ [0, 0, 1] - a
    fg1 = 2.0 * (q1 * q3 - q0 * q2) - ax
    fg2 = 2.0 * (q0 * q1 + q2 * q3) - ay
    fg3 = 1.0 - 2.0 * (q1 * q1 + q2 * q2) - az

    # Magnetic objective f_b = R(q)^T @ [0, by, bz] - m
    # Note R(q)^T columns for Y and Z:
    # col_Y = [2(q1*q2 + q0*q3), 1 - 2(q1^2 + q3^2), 2(q2*q3 - q0*q1)]
    # col_Z = [2(q1*q3 - q0*q2), 2(q0*q1 + q2*q3), 1 - 2(q1^2 + q2^2)]
    fb1 = 2.0 * by * (q1 * q2 + q0 * q3) + 2.0 * bz * (q1 * q3 - q0 * q2) - mx
    fb2 = by * (1.0 - 2.0 * (q1 * q1 + q3 * q3)) + 2.0 * bz * (q0 * q1 + q2 * q3) - my
    fb3 = 2.0 * by * (q2 * q3 - q0 * q1) + bz * (1.0 - 2.0 * (q1 * q1 + q2 * q2)) - mz

    # Combined gradient J_g^T f_g + J_b^T f_b
    s0 = (
        -2.0 * q2 * fg1
        + 2.0 * q1 * fg2
        + (2.0 * by * q3 - 2.0 * bz * q2) * fb1
        + (2.0 * bz * q1) * fb2
        + (-2.0 * by * q1) * fb3
    )
    s1 = (
        2.0 * q3 * fg1
        + 2.0 * q0 * fg2
        - 4.0 * q1 * fg3
        + (2.0 * by * q2 + 2.0 * bz * q3) * fb1
        + (-4.0 * by * q1 + 2.0 * bz * q0) * fb2
        + (-2.0 * by * q0 - 4.0 * bz * q1) * fb3
    )
    s2 = (
        -2.0 * q0 * fg1
        + 2.0 * q3 * fg2
        - 4.0 * q2 * fg3
        + (2.0 * by * q1 - 2.0 * bz * q0) * fb1
        + (2.0 * bz * q3) * fb2
        + (2.0 * by * q3 - 4.0 * bz * q2) * fb3
    )
    s3 = (
        2.0 * q1 * fg1
        + 2.0 * q2 * fg2
        + (2.0 * by * q0 + 2.0 * bz * q1) * fb1
        + (-4.0 * by * q3 + 2.0 * bz * q2) * fb2
        + (2.0 * by * q2) * fb3
    )

    s_norm = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
    if s_norm > 1e-12:
        inv_s = beta / s_norm
        q_dot0 -= s0 * inv_s
        q_dot1 -= s1 * inv_s
        q_dot2 -= s2 * inv_s
        q_dot3 -= s3 * inv_s

    qn = np.array(
        [
            q0 + q_dot0 * dt,
            q1 + q_dot1 * dt,
            q2 + q_dot2 * dt,
            q3 + q_dot3 * dt,
        ],
        dtype=np.float64,
    )
    return quat_normalize(qn)


def estimate_ahrs_6d(
    acc: np.ndarray,
    gyr: np.ndarray,
    sampling_rate_hz: float,
    *,
    beta: float = 0.05,
    acc_gate_tol_mps2: float | None = 2.5,
    initial_quat: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate per-sample ``DEVICE -> WORLD_ENU`` quaternions via 6D Madgwick AHRS.

    Parameters
    ----------
    acc : numpy.ndarray
        ``(N, 3)`` accelerometer array in ``m/s^2``.
    gyr : numpy.ndarray
        ``(N, 3)`` gyroscope array in ``rad/s``.
    sampling_rate_hz : float
        Nominal sampling rate in Hz.
    beta : float, optional
        Madgwick gradient-descent gain (default: ``0.05``).
    acc_gate_tol_mps2 : float or None, optional
        Skip accelerometer tilt update when ``| ||acc|| - g |`` exceeds this
        threshold (default: ``2.5 m/s^2``); set ``None`` to disable gating.
    initial_quat : numpy.ndarray, optional
        Optional initial ``[w, x, y, z]`` quaternion; defaults to initial gravity tilt.

    Returns
    -------
    numpy.ndarray
        ``(N, 4)`` ``float64`` unit quaternions mapping ``DEVICE -> WORLD_ENU``.
    """
    a = np.asarray(acc, dtype=np.float64)
    g = np.asarray(gyr, dtype=np.float64)
    n = len(a)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64)

    dt = 1.0 / float(sampling_rate_hz)
    quats = np.empty((n, 4), dtype=np.float64)
    if initial_quat is not None:
        q = quat_normalize(initial_quat)
    else:
        init_n = min(n, max(1, int(round(0.2 * sampling_rate_hz))))
        q = _initial_enu_quaternion_from_acc_mag(np.median(a[:init_n], axis=0))

    quats[0] = q
    for i in range(1, n):
        q = _madgwick_6d_step(q, g[i], a[i], dt, beta, acc_gate_tol_mps2)
        quats[i] = q
    return quats


def estimate_ahrs_9d(
    acc: np.ndarray,
    gyr: np.ndarray,
    mag: np.ndarray,
    sampling_rate_hz: float,
    *,
    beta: float = 0.05,
    acc_gate_tol_mps2: float | None = 2.5,
    mag_disturbed_mask: np.ndarray | None = None,
    initial_quat: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate per-sample ``DEVICE -> WORLD_ENU`` quaternions via 9D Madgwick MARG.

    Samples where ``mag_disturbed_mask[i]`` is ``True`` seamlessly step with
    6D gyro-accelerometer fusion so transient magnetic spikes do not corrupt heading.
    """
    a = np.asarray(acc, dtype=np.float64)
    g = np.asarray(gyr, dtype=np.float64)
    m = np.asarray(mag, dtype=np.float64)
    n = len(a)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64)

    dt = 1.0 / float(sampling_rate_hz)
    disturbed = (
        np.zeros(n, dtype=bool)
        if mag_disturbed_mask is None
        else np.asarray(mag_disturbed_mask, dtype=bool)
    )

    quats = np.empty((n, 4), dtype=np.float64)
    if initial_quat is not None:
        q = quat_normalize(initial_quat)
    else:
        init_n = min(n, max(1, int(round(0.2 * sampling_rate_hz))))
        clean_init = ~disturbed[:init_n]
        acc_init = np.median(a[:init_n], axis=0)
        mag_init = np.median(m[:init_n][clean_init], axis=0) if np.any(clean_init) else None
        q = _initial_enu_quaternion_from_acc_mag(acc_init, mag_init)

    quats[0] = q
    for i in range(1, n):
        if disturbed[i]:
            q = _madgwick_6d_step(q, g[i], a[i], dt, beta, acc_gate_tol_mps2)
        else:
            q = _madgwick_9d_step(q, g[i], a[i], m[i], dt, beta, acc_gate_tol_mps2)
        quats[i] = q
    return quats


@dataclass(frozen=True)
class OrientationResult:
    """Output of :func:`standardize_orientation` with transformed recording and provenance."""

    recording: Accel3D
    quaternions: np.ndarray
    requested_mode: OrientationMode
    effective_mode: str
    magnetic_interference_ratio: float | None = None
    mag_fallback_triggered: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        q = np.asarray(self.quaternions, dtype=np.float64).copy()
        q.flags.writeable = False
        object.__setattr__(self, "quaternions", q)


def _rotate_recording(
    recording: Accel3D,
    quats: np.ndarray,
    target_frame: CoordinateFrame,
) -> Accel3D:
    """Apply per-sample quaternions ``quats`` to all tri-axial channels in ``recording``."""
    cols: dict[str, np.ndarray] = {}
    acc_rot = rotate_vectors(quats, recording.acc)
    for idx, col in enumerate(ACC_COLUMNS):
        cols[col] = acc_rot[:, idx]

    if recording.has_gyro and recording.gyr is not None:
        gyr_rot = rotate_vectors(quats, recording.gyr)
        for idx, col in enumerate(GYR_COLUMNS):
            cols[col] = gyr_rot[:, idx]

    if recording.has_mag and recording.mag is not None:
        mag_rot = rotate_vectors(quats, recording.mag)
        for idx, col in enumerate(MAG_COLUMNS):
            cols[col] = mag_rot[:, idx]

    new_df = pd.DataFrame(cols, index=recording.data.index.copy())
    new_meta = replace(recording.metadata, frame=target_frame)
    return recording.with_data(new_df, metadata=new_meta)


def standardize_orientation(
    recording: SensorRecording,
    *,
    mode: OrientationMode | Literal["auto", "none", "gravity_3d", "ahrs_6d", "ahrs_9d_auto", "ahrs_9d"] = "auto",
    target_frame: CoordinateFrame = CoordinateFrame.BODY_IS_ML_PA,
    on_missing_modality: Literal["degrade", "raise"] = "degrade",
    beta: float = 0.05,
    acc_gate_tol_mps2: float | None = 2.5,
    max_mag_interference_ratio: float = 0.50,
    mag_norm_range_ut: tuple[float, float] = (20.0, 70.0),
    mag_norm_rel_tol: float = 0.15,
    mag_dip_tol_deg: float = 15.0,
) -> OrientationResult:
    """Standardize a 3D, 6D, or 9D recording into ``BODY_IS_ML_PA`` or ``WORLD_ENU``.

    When ``mode="auto"``, 3D recordings use :attr:`OrientationMode.GRAVITY_3D`
    and 6D/9D recordings default to :attr:`OrientationMode.AHRS_6D` (keeping 9D
    magnetometer heading opt-in via ``mode="ahrs_9d_auto"``).
    """
    if not isinstance(recording, Accel3D):
        raise TypeError(
            f"Expected an Accel3D/IMU6D/MARG9D recording, got {type(recording).__name__}"
        )

    if not isinstance(target_frame, CoordinateFrame):
        target_frame = CoordinateFrame(target_frame)

    if mode == "auto":
        requested = (
            OrientationMode.AHRS_6D
            if recording.modality.satisfies(Modality.IMU_6D)
            else OrientationMode.GRAVITY_3D
        )
    else:
        requested = mode if isinstance(mode, OrientationMode) else OrientationMode(mode)

    n = recording.n_samples
    identity_quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n, 1))

    if requested is OrientationMode.NONE or target_frame is CoordinateFrame.DEVICE:
        return OrientationResult(
            recording=recording,
            quaternions=identity_quats,
            requested_mode=requested,
            effective_mode="none",
            magnetic_interference_ratio=None,
            mag_fallback_triggered=False,
            provenance={
                "requested_mode": requested.value,
                "effective_mode": "none",
                "target_frame": recording.metadata.frame.value,
            },
        )

    # Check modality compatibility for requested mode
    degraded_reason: str | None = None
    active_mode = requested
    if requested in (OrientationMode.AHRS_9D_AUTO, OrientationMode.AHRS_9D) and not recording.has_mag:
        if on_missing_modality == "raise":
            raise ValueError(
                f"Orientation mode {requested.value!r} requires a 9D MARG recording, "
                f"got {recording.modality.value!r}."
            )
        if recording.has_gyro:
            active_mode = OrientationMode.AHRS_6D
            degraded_reason = f"degraded from {requested.value} to ahrs_6d (no magnetometer)"
        else:
            active_mode = OrientationMode.GRAVITY_3D
            degraded_reason = f"degraded from {requested.value} to gravity_3d (no gyroscope/magnetometer)"
    elif requested is OrientationMode.AHRS_6D and not recording.has_gyro:
        if on_missing_modality == "raise":
            raise ValueError(
                f"Orientation mode 'ahrs_6d' requires a 6D or 9D recording, "
                f"got {recording.modality.value!r}."
            )
        active_mode = OrientationMode.GRAVITY_3D
        degraded_reason = "degraded from ahrs_6d to gravity_3d (no gyroscope)"

    mag_interference_ratio: float | None = None
    mag_fallback_triggered = False

    if active_mode is OrientationMode.GRAVITY_3D:
        quats_enu = _estimate_gravity_3d_quaternions(recording.acc)
        effective_mode = "gravity_3d"
    elif active_mode is OrientationMode.AHRS_6D:
        assert recording.gyr is not None
        quats_enu = estimate_ahrs_6d(
            recording.acc,
            recording.gyr,
            recording.sampling_rate_hz,
            beta=beta,
            acc_gate_tol_mps2=acc_gate_tol_mps2,
        )
        effective_mode = "ahrs_6d"
    elif active_mode is OrientationMode.AHRS_9D_AUTO:
        assert recording.gyr is not None and recording.mag is not None
        disturbed_mask, mag_interference_ratio = detect_magnetic_disturbance(
            recording.mag,
            recording.acc,
            norm_range_ut=mag_norm_range_ut,
            norm_rel_tol=mag_norm_rel_tol,
            dip_tol_deg=mag_dip_tol_deg,
        )
        if mag_interference_ratio >= float(max_mag_interference_ratio):
            quats_enu = estimate_ahrs_6d(
                recording.acc,
                recording.gyr,
                recording.sampling_rate_hz,
                beta=beta,
                acc_gate_tol_mps2=acc_gate_tol_mps2,
            )
            effective_mode = "ahrs_6d"
            mag_fallback_triggered = True
        else:
            quats_enu = estimate_ahrs_9d(
                recording.acc,
                recording.gyr,
                recording.mag,
                recording.sampling_rate_hz,
                beta=beta,
                acc_gate_tol_mps2=acc_gate_tol_mps2,
                mag_disturbed_mask=disturbed_mask,
            )
            effective_mode = "ahrs_9d_gated" if mag_interference_ratio > 0.0 else "ahrs_9d"
    else:  # OrientationMode.AHRS_9D (explicit ungated 9D)
        assert recording.gyr is not None and recording.mag is not None
        _, mag_interference_ratio = detect_magnetic_disturbance(
            recording.mag,
            recording.acc,
            norm_range_ut=mag_norm_range_ut,
            norm_rel_tol=mag_norm_rel_tol,
            dip_tol_deg=mag_dip_tol_deg,
        )
        quats_enu = estimate_ahrs_9d(
            recording.acc,
            recording.gyr,
            recording.mag,
            recording.sampling_rate_hz,
            beta=beta,
            acc_gate_tol_mps2=acc_gate_tol_mps2,
            mag_disturbed_mask=None,
        )
        effective_mode = "ahrs_9d"

    if target_frame is CoordinateFrame.BODY_IS_ML_PA:
        # Compose DEVICE -> WORLD_ENU -> BODY_IS_ML_PA
        quats_target = quat_normalize(quat_multiply(_Q_ENU_TO_BODY, quats_enu))
    else:
        quats_target = quats_enu

    rotated = _rotate_recording(recording, quats_target, target_frame)
    provenance: dict[str, Any] = {
        "requested_mode": requested.value,
        "effective_mode": effective_mode,
        "target_frame": target_frame.value,
        "beta": float(beta),
        "magnetic_interference_ratio": mag_interference_ratio,
        "mag_fallback_triggered": mag_fallback_triggered,
        "mean_acc_norm_mps2": float(np.mean(recording.acc_magnitude)),
    }
    if degraded_reason is not None:
        provenance["degraded_reason"] = degraded_reason

    return OrientationResult(
        recording=rotated,
        quaternions=quats_target,
        requested_mode=requested,
        effective_mode=effective_mode,
        magnetic_interference_ratio=mag_interference_ratio,
        mag_fallback_triggered=mag_fallback_triggered,
        provenance=provenance,
    )
