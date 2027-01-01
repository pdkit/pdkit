"""Unit tests for PR-M4: Typed 3D/6D/9D sensor abstractions and multi-modality ingestion."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib.util
from typing import Any

import numpy as np
import pandas as pd
import pytest

import pdkit
from pdkit.gait_time_series import GaitTimeSeries
from pdkit.sensors import (
    CANONICAL_SI_UNITS,
    DEG_TO_RAD,
    GAUSS_TO_UT,
    STANDARD_GRAVITY,
    Accel3D,
    CoordinateFrame,
    IMU6D,
    MARG9D,
    Modality,
    SensorMetadata,
    SensorPlacement,
    SensorRecording,
    SensorUnits,
    load_opdc_imu,
    load_sensor_csv,
    load_sensor_parquet,
    pair_sensor_streams,
)
from tests.parity.fixtures import DATA_DIR, FIXTURES_DIR


def _make_sample_df(
    n: int = 200,
    fs: float = 100.0,
    *,
    include_gyr: bool = False,
    include_mag: bool = False,
    dtype: Any = np.float64,
    time_unit: str = "ns",
) -> pd.DataFrame:
    t = np.arange(n, dtype=np.float64) / fs
    idx = pd.to_datetime(t, unit="s").as_unit(time_unit)
    cols: dict[str, np.ndarray] = {
        "acc_x": (0.1 * np.sin(2 * np.pi * 1.0 * t)).astype(dtype),
        "acc_y": (0.2 * np.cos(2 * np.pi * 1.0 * t)).astype(dtype),
        "acc_z": np.full(n, 1.0, dtype=dtype),
    }
    if include_gyr:
        cols.update(
            {
                "gyr_x": np.full(n, 10.0, dtype=dtype),
                "gyr_y": np.full(n, -20.0, dtype=dtype),
                "gyr_z": np.full(n, 90.0, dtype=dtype),
            }
        )
    if include_mag:
        cols.update(
            {
                "mag_x": np.full(n, 0.20, dtype=dtype),
                "mag_y": np.full(n, -0.10, dtype=dtype),
                "mag_z": np.full(n, 0.45, dtype=dtype),
            }
        )
    return pd.DataFrame(cols, index=idx)


def test_modality_ordering_and_metadata_validation():
    assert Modality.MARG_9D.satisfies(Modality.MARG_9D)
    assert Modality.MARG_9D.satisfies(Modality.IMU_6D)
    assert Modality.MARG_9D.satisfies(Modality.ACCEL_3D)
    assert Modality.IMU_6D.satisfies(Modality.ACCEL_3D)
    assert not Modality.IMU_6D.satisfies(Modality.MARG_9D)
    assert not Modality.ACCEL_3D.satisfies(Modality.IMU_6D)

    with pytest.raises(ValueError, match="accelerometer unit"):
        SensorUnits(acc="ft/s^2")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gyroscope unit"):
        SensorUnits(gyr="rpm")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="magnetometer unit"):
        SensorUnits(mag="T")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="sampling_rate_hz"):
        SensorMetadata(sampling_rate_hz=0.0)
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        SensorMetadata(sampling_rate_hz=np.nan)
    with pytest.raises(ValueError, match="participant_height_m"):
        SensorMetadata(sampling_rate_hz=100.0, participant_height_m=-1.7)

    meta = SensorMetadata(
        sampling_rate_hz=100,
        frame="body_is_ml_pa",  # type: ignore[arg-type]
        placement="lower_back",  # type: ignore[arg-type]
        participant_height_m=1.75,
        sensor_height_m=1.02,
    )
    assert meta.sampling_rate_hz == 100.0
    assert meta.frame is CoordinateFrame.BODY_IS_ML_PA
    assert meta.placement is SensorPlacement.LOWER_BACK
    with pytest.raises(FrozenInstanceError):
        meta.sampling_rate_hz = 50.0  # type: ignore[misc]


def test_typed_dispatch_hierarchy_and_unit_conversion():
    units_non_si = SensorUnits(acc="g", gyr="deg/s", mag="G")

    df3 = _make_sample_df(include_gyr=False, include_mag=False)
    rec3 = SensorRecording.from_dataframe(df3, units=units_non_si)
    assert type(rec3) is Accel3D
    assert rec3.modality is Modality.ACCEL_3D
    assert rec3.has_gyro is False
    assert rec3.has_mag is False
    assert rec3.gyr is None and rec3.mag is None
    assert rec3.metadata.units == CANONICAL_SI_UNITS
    np.testing.assert_allclose(rec3.acc[:, 2], STANDARD_GRAVITY, rtol=1e-14, atol=1e-14)

    df6 = _make_sample_df(include_gyr=True, include_mag=False)
    rec6 = SensorRecording.from_dataframe(df6, units=units_non_si)
    assert type(rec6) is IMU6D
    assert isinstance(rec6, Accel3D)
    assert rec6.modality is Modality.IMU_6D
    assert rec6.has_gyro is True and rec6.has_mag is False
    np.testing.assert_allclose(rec6.gyr[:, 2], 90.0 * DEG_TO_RAD, rtol=1e-14, atol=1e-14)

    df9 = _make_sample_df(include_gyr=True, include_mag=True)
    rec9 = SensorRecording.from_dataframe(df9, units=units_non_si)
    assert type(rec9) is MARG9D
    assert isinstance(rec9, IMU6D) and isinstance(rec9, Accel3D)
    assert rec9.modality is Modality.MARG_9D
    assert rec9.has_gyro is True and rec9.has_mag is True
    np.testing.assert_allclose(rec9.mag[:, 0], 0.20 * GAUSS_TO_UT, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(rec9.mag[:, 2], 0.45 * GAUSS_TO_UT, rtol=1e-14, atol=1e-14)

    # convert_to_si=False preserves original units & values verbatim
    rec9_raw = SensorRecording.from_dataframe(df9, units=units_non_si, convert_to_si=False)
    assert rec9_raw.metadata.units == units_non_si
    np.testing.assert_allclose(rec9_raw.acc[:, 2], 1.0, rtol=1e-15)
    np.testing.assert_allclose(rec9_raw.gyr[:, 2], 90.0, rtol=1e-15)
    np.testing.assert_allclose(rec9_raw.mag[:, 2], 0.45, rtol=1e-15)

    # Clean degradation views
    imu_from_marg = rec9.as_imu6d()
    assert type(imu_from_marg) is IMU6D
    assert list(imu_from_marg.data.columns) == ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
    acc_from_marg = rec9.as_accel3d()
    assert type(acc_from_marg) is Accel3D
    assert list(acc_from_marg.data.columns) == ["acc_x", "acc_y", "acc_z"]


def test_schema_validation_errors():
    df3 = _make_sample_df()
    df6 = _make_sample_df(include_gyr=True)

    with pytest.raises(ValueError, match="IMU6D requires"):
        IMU6D.from_dataframe(df3)
    with pytest.raises(ValueError, match="MARG9D requires"):
        MARG9D.from_dataframe(df6)

    with pytest.raises(ValueError, match="at least one sample"):
        SensorRecording.from_dataframe(df3.iloc[:0], sampling_rate_hz=100.0)

    with pytest.raises(ValueError, match="Missing required accelerometer"):
        SensorRecording.from_dataframe(df3.drop(columns=["acc_z"]), sampling_rate_hz=100.0)

    bad_gyr = df3.assign(gyr_x=0.0, gyr_y=0.0)
    with pytest.raises(ValueError, match="Incomplete gyroscope triad"):
        SensorRecording.from_dataframe(bad_gyr, sampling_rate_hz=100.0)

    bad_mag = df6.assign(mag_x=1.0)
    with pytest.raises(ValueError, match="Incomplete magnetometer triad"):
        SensorRecording.from_dataframe(bad_mag, sampling_rate_hz=100.0)

    mag_no_gyr = df3.assign(mag_x=1.0, mag_y=2.0, mag_z=3.0)
    with pytest.raises(ValueError, match="require gyroscope columns"):
        SensorRecording.from_dataframe(mag_no_gyr, sampling_rate_hz=100.0)


def test_float64_enforcement_readonly_views_and_cow_isolation():
    df32 = _make_sample_df(include_gyr=True, include_mag=True, dtype=np.float32)
    rec = SensorRecording.from_dataframe(df32)

    for col in rec.data.columns:
        assert rec.data[col].dtype == np.float64

    assert rec.acc.dtype == np.float64
    assert rec.gyr.dtype == np.float64
    assert rec.mag.dtype == np.float64
    assert rec.acc_magnitude.dtype == np.float64

    # Arrays must be read-only
    with pytest.raises(ValueError, match="read-only"):
        rec.acc[0, 0] = 999.0
    with pytest.raises(ValueError, match="read-only"):
        rec.gyr[0, 0] = 999.0
    with pytest.raises(ValueError, match="read-only"):
        rec.mag[0, 0] = 999.0

    # Mutating original input DataFrame or exported copy must not alter recording
    orig_val = float(rec.acc[0, 2])
    df32.iloc[0, 2] = -999.0
    exported = rec.to_dataframe(include_magnitude=True)
    assert "acc_norm" in exported.columns
    exported.iloc[0, 2] = -123.0
    assert float(rec.acc[0, 2]) == orig_val

    # Functional metadata update & legacy bridge
    relocated = rec.with_metadata(placement=SensorPlacement.LOWER_BACK, frame=CoordinateFrame.BODY_IS_ML_PA)
    assert relocated.metadata.placement is SensorPlacement.LOWER_BACK
    assert rec.metadata.placement is SensorPlacement.UNKNOWN

    legacy = rec.to_legacy_dataframe()
    assert list(legacy.columns) == ["td", "x", "y", "z", "mag_sum_acc"]
    assert legacy.attrs["sampling_rate"] == pytest.approx(100.0)
    np.testing.assert_allclose(legacy["mag_sum_acc"].to_numpy(), rec.acc_magnitude, rtol=1e-14)


def test_datetime64_us_and_ns_resolution_parity():
    df_ns = _make_sample_df(n=150, fs=50.0, include_gyr=True, time_unit="ns")
    df_us = _make_sample_df(n=150, fs=50.0, include_gyr=True, time_unit="us")

    rec_ns = SensorRecording.from_dataframe(df_ns)
    rec_us = SensorRecording.from_dataframe(df_us)

    assert rec_ns.sampling_rate_hz == pytest.approx(50.0, rel=1e-12)
    assert rec_us.sampling_rate_hz == pytest.approx(50.0, rel=1e-12)
    assert rec_ns.duration_s == pytest.approx(rec_us.duration_s, rel=1e-12)
    assert rec_us.duration_s == pytest.approx(149.0 / 50.0, rel=1e-12)


def test_load_sensor_csv_and_parquet_roundtrip(tmp_path):
    df9 = _make_sample_df(n=120, fs=100.0, include_gyr=True, include_mag=True)
    csv_df = df9.rename(columns={"acc_x": "ax", "acc_y": "ay", "acc_z": "az"}).copy()
    csv_df.insert(0, "time", np.arange(len(csv_df), dtype=np.float64) / 100.0)
    csv_path = tmp_path / "marg_sample.csv"
    csv_df.to_csv(csv_path, index=False)

    rec = load_sensor_csv(
        csv_path,
        units=SensorUnits(acc="g", gyr="deg/s", mag="G"),
        placement=SensorPlacement.LOWER_BACK,
        column_map={"ax": "acc_x", "ay": "acc_y", "az": "acc_z"},
    )
    assert isinstance(rec, MARG9D)
    assert rec.sampling_rate_hz == pytest.approx(100.0, rel=1e-9)
    assert rec.metadata.placement is SensorPlacement.LOWER_BACK
    assert rec.metadata.units == CANONICAL_SI_UNITS
    np.testing.assert_allclose(rec.acc[:, 2], STANDARD_GRAVITY, rtol=1e-12)

    pq_path = tmp_path / "marg_sample.parquet"
    if importlib.util.find_spec("pyarrow") is not None or importlib.util.find_spec("fastparquet") is not None:
        df9.to_parquet(pq_path)
        rec_pq = load_sensor_parquet(pq_path, placement=SensorPlacement.LOWER_BACK)
        assert isinstance(rec_pq, MARG9D)
        np.testing.assert_allclose(rec_pq.acc, df9[["acc_x", "acc_y", "acc_z"]].to_numpy(), rtol=1e-12)
    else:
        with pytest.raises(ImportError, match="pyarrow"):
            load_sensor_parquet(pq_path)


def test_pair_sensor_streams_and_opdc_imu_loader(tmp_path):
    # Separate slightly offset, unsynchronized streams (100 Hz accel, 50 Hz gyro, 25 Hz mag)
    t0 = pd.Timestamp("2025-01-01T00:00:00")
    t_acc = np.arange(0.0, 2.0, 0.01)
    t_gyr = np.arange(0.05, 1.95, 0.02)
    t_mag = np.arange(0.10, 1.90, 0.04)

    acc_df = pd.DataFrame(
        {"x": np.sin(t_acc), "y": np.cos(t_acc), "z": np.full_like(t_acc, 9.81)},
        index=t0 + pd.to_timedelta(t_acc, unit="s"),
    )
    gyr_df = pd.DataFrame(
        {"x": np.full_like(t_gyr, 0.1), "y": np.full_like(t_gyr, -0.2), "z": t_gyr},
        index=t0 + pd.to_timedelta(t_gyr, unit="s"),
    )
    mag_df = pd.DataFrame(
        {"x": np.full_like(t_mag, 20.0), "y": np.full_like(t_mag, 5.0), "z": np.full_like(t_mag, 45.0)},
        index=t0 + pd.to_timedelta(t_mag, unit="s"),
    )

    # Pair 6D
    imu = pair_sensor_streams(acc_df, gyr_df, resample_hz=100.0, placement=SensorPlacement.POCKET)
    assert type(imu) is IMU6D
    assert imu.sampling_rate_hz == pytest.approx(100.0)
    assert imu.duration_s == pytest.approx(1.88, abs=0.03)
    np.testing.assert_allclose(imu.gyr[:, 0], 0.1, rtol=1e-12)
    np.testing.assert_allclose(imu.gyr[:, 2], np.linspace(0.05, 0.05 + (imu.n_samples - 1) / 100.0, imu.n_samples), rtol=1e-12, atol=1e-12)

    # Pair 9D
    marg = pair_sensor_streams(acc_df, gyr_df, mag_df, resample_hz=50.0)
    assert type(marg) is MARG9D
    assert marg.sampling_rate_hz == pytest.approx(50.0)
    np.testing.assert_allclose(marg.mag[:, 2], 45.0, rtol=1e-12)

    # Disjoint streams raise ValueError
    disjoint_gyr = gyr_df.copy()
    disjoint_gyr.index = disjoint_gyr.index + pd.Timedelta(seconds=100)
    with pytest.raises(ValueError, match="do not overlap"):
        pair_sensor_streams(acc_df, disjoint_gyr)

    # OPDC dual-file loader (reusing deterministic OPDC fixture + synthetic paired gyro CSV)
    opdc_acc_fixture = FIXTURES_DIR / "opdc_accel.csv"
    opdc_acc_only = load_opdc_imu(opdc_acc_fixture)
    assert type(opdc_acc_only) is Accel3D
    assert opdc_acc_only.metadata.placement is SensorPlacement.POCKET

    raw = np.genfromtxt(opdc_acc_fixture, delimiter=",")
    gyr_csv = tmp_path / "OPDCv1.0.0-gait_pocket_gyro_001.csv"
    gyr_rows = np.column_stack([raw[:, 0], np.full(len(raw), 0.05), np.zeros(len(raw)), np.full(len(raw), -0.1)])
    np.savetxt(gyr_csv, gyr_rows, delimiter=",")

    opdc_6d = load_opdc_imu(opdc_acc_fixture, gyr_csv, resample_hz=100.0)
    assert type(opdc_6d) is IMU6D
    assert opdc_6d.metadata.placement is SensorPlacement.POCKET
    np.testing.assert_allclose(opdc_6d.gyr[:, 0], 0.05, rtol=1e-12)
    np.testing.assert_allclose(opdc_6d.gyr[:, 2], -0.1, rtol=1e-12)


def test_gait_time_series_load_recording_and_lazy_pdkit_exports():
    # Legacy load_data unchanged + attrs['sampling_rate'] populated
    legacy_df = GaitTimeSeries.load_data(str(DATA_DIR / "cloudupdrs_gait.csv"), "cloudupdrs")
    assert legacy_df.attrs["sampling_rate"] == legacy_df.sampling_rate

    # New load_recording for CloudUPDRS (m/s^2) and mPower (g -> m/s^2)
    rec_cu = GaitTimeSeries.load_recording(
        DATA_DIR / "cloudupdrs_gait.csv",
        "cloudupdrs",
        placement=SensorPlacement.POCKET,
    )
    assert type(rec_cu) is Accel3D
    assert rec_cu.metadata.units == CANONICAL_SI_UNITS
    assert rec_cu.n_samples == len(legacy_df)
    np.testing.assert_allclose(rec_cu.acc[:, 0], legacy_df["x"].to_numpy(), rtol=1e-14)

    rec_mp = GaitTimeSeries.load_recording(
        DATA_DIR / "mpower_gait.json",
        "mpower",
        placement=SensorPlacement.POCKET,
    )
    assert type(rec_mp) is Accel3D
    assert rec_mp.metadata.units == CANONICAL_SI_UNITS
    raw_mp = GaitTimeSeries.load_data(str(DATA_DIR / "mpower_gait.json"), "mpower")
    np.testing.assert_allclose(rec_mp.acc[:, 2], raw_mp["z"].to_numpy() * STANDARD_GRAVITY, rtol=1e-12)

    # Top-level lazy exports
    assert pdkit.Accel3D is Accel3D
    assert pdkit.IMU6D is IMU6D
    assert pdkit.MARG9D is MARG9D
    assert pdkit.SensorRecording is SensorRecording
    assert pdkit.pair_sensor_streams is pair_sensor_streams
