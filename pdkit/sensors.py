"""Typed physical sensor abstractions and multi-modality ingestion for PDkit.

Provides immutable, validated containers for 3D accelerometer (:class:`Accel3D`),
6D inertial (:class:`IMU6D`), and 9D MARG (:class:`MARG9D`) recordings with
explicit physical units, coordinate frames, anatomical placement metadata, and
``float64`` numerical precision hygiene.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

# Canonical SI conversion factors
STANDARD_GRAVITY: float = 9.80665  # m/s^2 per standard g
DEG_TO_RAD: float = math.pi / 180.0  # rad/s per deg/s
GAUSS_TO_UT: float = 100.0  # microtesla per Gauss

ACC_COLUMNS: tuple[str, str, str] = ("acc_x", "acc_y", "acc_z")
GYR_COLUMNS: tuple[str, str, str] = ("gyr_x", "gyr_y", "gyr_z")
MAG_COLUMNS: tuple[str, str, str] = ("mag_x", "mag_y", "mag_z")
LEGACY_ACC_COLUMNS: tuple[str, str, str] = ("x", "y", "z")

_VALID_ACC_UNITS = frozenset({"m/s^2", "g"})
_VALID_GYR_UNITS = frozenset({"rad/s", "deg/s"})
_VALID_MAG_UNITS = frozenset({"uT", "G"})


class Modality(str, Enum):
    """Sensor hardware modality class ordered by channel capability."""

    ACCEL_3D = "3d"  # tri-axial accelerometer (acc_x, acc_y, acc_z)
    IMU_6D = "6d"  # tri-axial accelerometer + tri-axial gyroscope
    MARG_9D = "9d"  # accelerometer + gyroscope + magnetometer

    def satisfies(self, required: Modality) -> bool:
        """Return ``True`` if this modality provides all channels of ``required``."""
        order = {
            Modality.ACCEL_3D: 3,
            Modality.IMU_6D: 6,
            Modality.MARG_9D: 9,
        }
        return order[self] >= order[required]


class SensorPlacement(str, Enum):
    """Anatomical sensor mounting location."""

    LOWER_BACK = "lower_back"  # L5 / sacrum
    POCKET = "pocket"  # Trouser / jacket pocket (smartphone)
    WRIST = "wrist"
    ANKLE = "ankle"
    UNKNOWN = "unknown"


class CoordinateFrame(str, Enum):
    """Coordinate frame convention for tri-axial sensor signals."""

    DEVICE = "device"  # Raw device-fixed axes (unaligned)
    BODY_IS_ML_PA = "body_is_ml_pa"  # Canonical anatomical frame (IS, ML, PA)
    WORLD_ENU = "world_enu"  # Gravity-aligned East-North-Up frame


@dataclass(frozen=True)
class SensorUnits:
    """Physical unit contract for accelerometer, gyroscope, and magnetometer channels."""

    acc: Literal["m/s^2", "g"] = "m/s^2"
    gyr: Literal["rad/s", "deg/s"] = "rad/s"
    mag: Literal["uT", "G"] = "uT"

    def __post_init__(self) -> None:
        if self.acc not in _VALID_ACC_UNITS:
            raise ValueError(
                f"Unsupported accelerometer unit {self.acc!r}; expected one of {sorted(_VALID_ACC_UNITS)}"
            )
        if self.gyr not in _VALID_GYR_UNITS:
            raise ValueError(
                f"Unsupported gyroscope unit {self.gyr!r}; expected one of {sorted(_VALID_GYR_UNITS)}"
            )
        if self.mag not in _VALID_MAG_UNITS:
            raise ValueError(
                f"Unsupported magnetometer unit {self.mag!r}; expected one of {sorted(_VALID_MAG_UNITS)}"
            )


CANONICAL_SI_UNITS = SensorUnits(acc="m/s^2", gyr="rad/s", mag="uT")


@dataclass(frozen=True)
class SensorMetadata:
    """Immutable physical and clinical metadata describing a sensor recording."""

    sampling_rate_hz: float
    units: SensorUnits = field(default_factory=SensorUnits)
    frame: CoordinateFrame = CoordinateFrame.DEVICE
    placement: SensorPlacement = SensorPlacement.UNKNOWN
    participant_height_m: float | None = None
    sensor_height_m: float | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        fs = float(self.sampling_rate_hz)
        if not np.isfinite(fs) or fs <= 0.0:
            raise ValueError(
                f"sampling_rate_hz must be a finite positive number, got {self.sampling_rate_hz!r}"
            )
        object.__setattr__(self, "sampling_rate_hz", fs)

        if not isinstance(self.units, SensorUnits):
            raise TypeError(f"units must be a SensorUnits instance, got {type(self.units).__name__}")
        if not isinstance(self.frame, CoordinateFrame):
            object.__setattr__(self, "frame", CoordinateFrame(self.frame))
        if not isinstance(self.placement, SensorPlacement):
            object.__setattr__(self, "placement", SensorPlacement(self.placement))

        for attr in ("participant_height_m", "sensor_height_m"):
            val = getattr(self, attr)
            if val is not None:
                fval = float(val)
                if not np.isfinite(fval) or fval <= 0.0:
                    raise ValueError(f"{attr} must be a finite positive number, got {val!r}")
                object.__setattr__(self, attr, fval)


def _infer_sampling_rate_hz(index: pd.Index) -> float:
    """Infer sampling rate in Hz from a DatetimeIndex or TimedeltaIndex."""
    if len(index) < 2:
        raise ValueError(
            "Cannot infer sampling_rate_hz from fewer than 2 samples; provide sampling_rate_hz explicitly."
        )
    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        diffs = pd.Series(index).diff().dropna().dt.total_seconds().to_numpy(dtype=np.float64)
        pos = diffs[diffs > 0.0]
        if pos.size == 0:
            raise ValueError("Timestamps contain no positive time increments; cannot infer sampling_rate_hz.")
        median_dt = float(np.median(pos))
        return 1.0 / median_dt
    raise ValueError(
        "Cannot infer sampling_rate_hz without a DatetimeIndex or TimedeltaIndex; "
        "provide sampling_rate_hz explicitly."
    )


def _normalize_channel_columns(
    df: pd.DataFrame,
    column_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` with canonical channel names and ``float64`` dtypes."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas.DataFrame, got {type(df).__name__}")
    if df.empty:
        raise ValueError("Sensor DataFrame must contain at least one sample.")

    work = df.copy()
    if column_map:
        work = work.rename(columns=dict(column_map))

    # Map legacy PDkit ('x', 'y', 'z') columns -> ('acc_x', 'acc_y', 'acc_z')
    has_any_acc = any(c in work.columns for c in ACC_COLUMNS)
    if not has_any_acc and all(c in work.columns for c in LEGACY_ACC_COLUMNS):
        work = work.rename(
            columns={"x": "acc_x", "y": "acc_y", "z": "acc_z"}
        )

    return work


def _detect_modality_and_validate_channels(df: pd.DataFrame) -> tuple[Modality, list[str]]:
    """Validate tri-axial channel completeness and return ``(modality, ordered_cols)``."""
    acc_present = [c for c in ACC_COLUMNS if c in df.columns]
    gyr_present = [c for c in GYR_COLUMNS if c in df.columns]
    mag_present = [c for c in MAG_COLUMNS if c in df.columns]

    if len(acc_present) != 3:
        missing = [c for c in ACC_COLUMNS if c not in df.columns]
        raise ValueError(
            f"Missing required accelerometer columns: {missing}. "
            "Provide ('acc_x', 'acc_y', 'acc_z') or legacy ('x', 'y', 'z')."
        )

    if 0 < len(gyr_present) < 3:
        missing = [c for c in GYR_COLUMNS if c not in df.columns]
        raise ValueError(f"Incomplete gyroscope triad; missing columns: {missing}")

    if 0 < len(mag_present) < 3:
        missing = [c for c in MAG_COLUMNS if c not in df.columns]
        raise ValueError(f"Incomplete magnetometer triad; missing columns: {missing}")

    if len(mag_present) == 3 and len(gyr_present) == 0:
        raise ValueError(
            "Magnetometer columns ('mag_x', 'mag_y', 'mag_z') require gyroscope columns "
            "('gyr_x', 'gyr_y', 'gyr_z') to form a 9D MARG recording."
        )

    if len(mag_present) == 3:
        return Modality.MARG_9D, list(ACC_COLUMNS + GYR_COLUMNS + MAG_COLUMNS)
    if len(gyr_present) == 3:
        return Modality.IMU_6D, list(ACC_COLUMNS + GYR_COLUMNS)
    return Modality.ACCEL_3D, list(ACC_COLUMNS)


def _convert_units_to_si(
    df: pd.DataFrame,
    modality: Modality,
    units: SensorUnits,
) -> tuple[pd.DataFrame, SensorUnits]:
    """Scale channel columns to canonical SI units (m/s^2, rad/s, uT) in float64."""
    out = df.copy()
    if units.acc == "g":
        for col in ACC_COLUMNS:
            out[col] = out[col] * STANDARD_GRAVITY
    if modality.satisfies(Modality.IMU_6D) and units.gyr == "deg/s":
        for col in GYR_COLUMNS:
            out[col] = out[col] * DEG_TO_RAD
    if modality.satisfies(Modality.MARG_9D) and units.mag == "G":
        for col in MAG_COLUMNS:
            out[col] = out[col] * GAUSS_TO_UT
    return out, CANONICAL_SI_UNITS


def _readonly_float64(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    arr = df.loc[:, list(cols)].to_numpy(dtype=np.float64, copy=True)
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class SensorRecording:
    """Validated, immutable multi-modality IMU recording.

    Prefer constructing via :meth:`from_dataframe`, :func:`load_sensor_csv`,
    :func:`load_sensor_parquet`, or :func:`pair_sensor_streams`, which normalize
    column names, enforce ``float64`` precision, convert units to SI, and return
    the concrete modality subclass (:class:`Accel3D`, :class:`IMU6D`, or
    :class:`MARG9D`).
    """

    data: pd.DataFrame
    metadata: SensorMetadata
    modality: Modality

    def __post_init__(self) -> None:
        if not isinstance(self.data, pd.DataFrame):
            raise TypeError(f"data must be a pandas.DataFrame, got {type(self.data).__name__}")
        if not isinstance(self.metadata, SensorMetadata):
            raise TypeError(
                f"metadata must be a SensorMetadata instance, got {type(self.metadata).__name__}"
            )
        if not isinstance(self.modality, Modality):
            object.__setattr__(self, "modality", Modality(self.modality))

        detected, cols = _detect_modality_and_validate_channels(self.data)
        if not detected.satisfies(self.modality):
            raise ValueError(
                f"DataFrame provides modality {detected.value!r}, which cannot satisfy "
                f"declared modality {self.modality.value!r}"
            )

        # Enforce float64 and store an isolated copy of canonical channel columns
        clean = pd.DataFrame(index=self.data.index.copy())
        for col in cols:
            series = pd.to_numeric(self.data[col], errors="raise").astype(np.float64)
            clean[col] = series
        clean.attrs["sampling_rate"] = self.metadata.sampling_rate_hz
        object.__setattr__(self, "data", clean)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        metadata: SensorMetadata | None = None,
        *,
        sampling_rate_hz: float | None = None,
        units: SensorUnits | None = None,
        frame: CoordinateFrame = CoordinateFrame.DEVICE,
        placement: SensorPlacement = SensorPlacement.UNKNOWN,
        participant_height_m: float | None = None,
        sensor_height_m: float | None = None,
        source: str | None = None,
        convert_to_si: bool = True,
        column_map: Mapping[str, str] | None = None,
    ) -> Accel3D:
        """Validate a DataFrame and return a concrete ``Accel3D``, ``IMU6D``, or ``MARG9D``.

        Parameters
        ----------
        df : pandas.DataFrame
            Sensor time series containing canonical columns (``acc_x..z``,
            optionally ``gyr_x..z`` and ``mag_x..z``) or legacy ``x, y, z``.
        metadata : SensorMetadata, optional
            Pre-constructed metadata. If omitted, built from keyword arguments
            (inferring ``sampling_rate_hz`` from ``df.index`` when available).
        convert_to_si : bool, optional
            Convert accelerometer (``g`` -> ``m/s^2``), gyroscope
            (``deg/s`` -> ``rad/s``), and magnetometer (``G`` -> ``uT``) to
            canonical SI units (default: ``True``).
        column_map : Mapping[str, str], optional
            Optional column rename mapping applied prior to schema validation.
        """
        work = _normalize_channel_columns(df, column_map=column_map)
        detected, ordered_cols = _detect_modality_and_validate_channels(work)

        if metadata is None:
            fs = sampling_rate_hz
            if fs is None:
                fs = getattr(df, "sampling_rate", None) or df.attrs.get("sampling_rate")
            if fs is None:
                fs = _infer_sampling_rate_hz(work.index)
            metadata = SensorMetadata(
                sampling_rate_hz=float(fs),
                units=units if units is not None else SensorUnits(),
                frame=frame,
                placement=placement,
                participant_height_m=participant_height_m,
                sensor_height_m=sensor_height_m,
                source=source,
            )

        # Keep only canonical sensor columns in float64
        canonical = pd.DataFrame(index=work.index.copy())
        for col in ordered_cols:
            canonical[col] = pd.to_numeric(work[col], errors="raise").astype(np.float64)

        if convert_to_si:
            canonical, new_units = _convert_units_to_si(canonical, detected, metadata.units)
            metadata = replace(metadata, units=new_units)

        # Dispatch to concrete subclass (or validate requested subclass)
        target_cls_map: dict[Modality, type[Accel3D]] = {
            Modality.ACCEL_3D: Accel3D,
            Modality.IMU_6D: IMU6D,
            Modality.MARG_9D: MARG9D,
        }
        inferred_cls = target_cls_map[detected]

        if cls is SensorRecording:
            return inferred_cls(data=canonical, metadata=metadata, modality=detected)

        required_map: dict[type[SensorRecording], Modality] = {
            Accel3D: Modality.ACCEL_3D,
            IMU6D: Modality.IMU_6D,
            MARG9D: Modality.MARG_9D,
        }
        required_mod = required_map.get(cls, detected)
        if not detected.satisfies(required_mod):
            raise ValueError(
                f"{cls.__name__} requires {required_mod.value!r} channels, "
                f"but DataFrame only contains {detected.value!r} channels."
            )
        return cls(data=canonical, metadata=metadata, modality=detected)  # type: ignore[return-value]

    @property
    def n_samples(self) -> int:
        """Number of time samples in the recording."""
        return len(self.data)

    @property
    def sampling_rate_hz(self) -> float:
        """Nominal sampling rate in Hz."""
        return self.metadata.sampling_rate_hz

    @property
    def duration_s(self) -> float:
        """Recording duration in seconds (resolution-independent)."""
        if self.n_samples <= 1:
            return 0.0
        idx = self.data.index
        if isinstance(idx, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            return float((idx[-1] - idx[0]).total_seconds())
        return float((self.n_samples - 1) / self.metadata.sampling_rate_hz)

    @property
    def has_gyro(self) -> bool:
        """Return ``True`` if tri-axial gyroscope channels are present."""
        return self.modality.satisfies(Modality.IMU_6D)

    @property
    def has_mag(self) -> bool:
        """Return ``True`` if tri-axial magnetometer channels are present."""
        return self.modality.satisfies(Modality.MARG_9D)

    @property
    def acc(self) -> np.ndarray:
        """Read-only ``(N, 3)`` ``float64`` accelerometer array ``[acc_x, acc_y, acc_z]``."""
        return _readonly_float64(self.data, ACC_COLUMNS)

    @property
    def acc_magnitude(self) -> np.ndarray:
        """Read-only ``(N,)`` ``float64`` Euclidean acceleration norm."""
        mag = np.linalg.norm(self.acc, axis=1)
        mag.flags.writeable = False
        return mag

    @property
    def gyr(self) -> np.ndarray | None:
        """Read-only ``(N, 3)`` ``float64`` gyroscope array, or ``None`` for 3D recordings."""
        if not self.has_gyro:
            return None
        return _readonly_float64(self.data, GYR_COLUMNS)

    @property
    def mag(self) -> np.ndarray | None:
        """Read-only ``(N, 3)`` ``float64`` magnetometer array, or ``None`` if absent."""
        if not self.has_mag:
            return None
        return _readonly_float64(self.data, MAG_COLUMNS)

    def to_dataframe(self, *, copy: bool = True, include_magnitude: bool = False) -> pd.DataFrame:
        """Return sensor channels as a DataFrame (copied by default for CoW safety)."""
        df = self.data.copy() if copy else self.data
        if include_magnitude:
            if not copy:
                df = df.copy()
            df["acc_norm"] = self.acc_magnitude
        return df

    def to_legacy_dataframe(self) -> pd.DataFrame:
        """Return a legacy 3D PDkit DataFrame (``td, x, y, z, mag_sum_acc``) for compatibility."""
        idx = self.data.index
        if isinstance(idx, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            td = (idx - idx[0]).total_seconds().to_numpy(dtype=np.float64)
        else:
            td = np.arange(self.n_samples, dtype=np.float64) / self.sampling_rate_hz
        acc = self.acc
        legacy = pd.DataFrame(
            {
                "td": td,
                "x": acc[:, 0].copy(),
                "y": acc[:, 1].copy(),
                "z": acc[:, 2].copy(),
                "mag_sum_acc": self.acc_magnitude.copy(),
            },
            index=idx.copy(),
        )
        legacy.attrs["sampling_rate"] = self.sampling_rate_hz
        legacy.sampling_rate = self.sampling_rate_hz  # legacy attribute bridge
        return legacy

    def with_metadata(self, **changes: Any) -> SensorRecording:
        """Return a new recording with updated :class:`SensorMetadata` fields."""
        new_meta = replace(self.metadata, **changes)
        return type(self)(data=self.data.copy(), metadata=new_meta, modality=self.modality)

    def with_data(
        self,
        new_data: pd.DataFrame,
        *,
        metadata: SensorMetadata | None = None,
    ) -> Accel3D:
        """Return a new validated recording from transformed channel data."""
        return SensorRecording.from_dataframe(
            new_data,
            metadata=metadata if metadata is not None else self.metadata,
            convert_to_si=False,
        )

    def as_accel3d(self) -> Accel3D:
        """Return an :class:`Accel3D` view retaining only accelerometer channels."""
        sub = self.data.loc[:, list(ACC_COLUMNS)].copy()
        return Accel3D(data=sub, metadata=self.metadata, modality=Modality.ACCEL_3D)


@dataclass(frozen=True)
class Accel3D(SensorRecording):
    """Class 1 (3D): Tri-axial accelerometer recording (``acc_x, acc_y, acc_z``)."""

    modality: Modality = Modality.ACCEL_3D


@dataclass(frozen=True)
class IMU6D(Accel3D):
    """Class 2 (6D): Tri-axial accelerometer + tri-axial gyroscope recording."""

    modality: Modality = Modality.IMU_6D

    def __post_init__(self) -> None:
        if not self.modality.satisfies(Modality.IMU_6D):
            object.__setattr__(self, "modality", Modality.IMU_6D)
        super().__post_init__()

    @property
    def gyr(self) -> np.ndarray:
        """Read-only ``(N, 3)`` ``float64`` gyroscope array ``[gyr_x, gyr_y, gyr_z]``."""
        return _readonly_float64(self.data, GYR_COLUMNS)

    def as_imu6d(self) -> IMU6D:
        """Return an :class:`IMU6D` view retaining accelerometer and gyroscope channels."""
        sub = self.data.loc[:, list(ACC_COLUMNS + GYR_COLUMNS)].copy()
        return IMU6D(data=sub, metadata=self.metadata, modality=Modality.IMU_6D)


@dataclass(frozen=True)
class MARG9D(IMU6D):
    """Class 3 (9D / MARG): Accelerometer + gyroscope + magnetometer recording."""

    modality: Modality = Modality.MARG_9D

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality", Modality.MARG_9D)
        super().__post_init__()

    @property
    def mag(self) -> np.ndarray:
        """Read-only ``(N, 3)`` ``float64`` magnetometer array ``[mag_x, mag_y, mag_z]``."""
        return _readonly_float64(self.data, MAG_COLUMNS)


def _apply_timestamp_index(
    df: pd.DataFrame,
    timestamp_col: str | None = None,
    timestamp_unit: str | None = None,
) -> pd.DataFrame:
    """Promote an explicit or recognized timestamp column to a ``DatetimeIndex``."""
    work = df.copy()
    if isinstance(work.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        return work

    col = timestamp_col
    if col is None:
        for candidate in ("timestamp", "time", "datetime", "td"):
            if candidate in work.columns:
                col = candidate
                break

    if col is None:
        return work

    if col not in work.columns:
        raise ValueError(f"timestamp_col {col!r} not found in columns: {list(work.columns)}")

    ts = work.pop(col)
    if pd.api.types.is_numeric_dtype(ts):
        unit = timestamp_unit or ("s" if col in ("td", "time") else "ns")
        origin = pd.to_numeric(ts, errors="raise").to_numpy(dtype=np.float64)
        idx = pd.to_datetime(origin - origin[0], unit=unit)
    else:
        idx = pd.to_datetime(ts)
    work.index = idx
    return work


def load_sensor_csv(
    path: str | Path,
    *,
    metadata: SensorMetadata | None = None,
    sampling_rate_hz: float | None = None,
    units: SensorUnits | None = None,
    frame: CoordinateFrame = CoordinateFrame.DEVICE,
    placement: SensorPlacement = SensorPlacement.UNKNOWN,
    participant_height_m: float | None = None,
    sensor_height_m: float | None = None,
    timestamp_col: str | None = None,
    timestamp_unit: str | None = None,
    column_map: Mapping[str, str] | None = None,
    convert_to_si: bool = True,
    read_csv_kwargs: Mapping[str, Any] | None = None,
) -> Accel3D:
    """Load a 3D, 6D, or 9D sensor CSV file into a typed :class:`SensorRecording`."""
    kwargs = dict(read_csv_kwargs) if read_csv_kwargs else {}
    df = pd.read_csv(path, **kwargs)
    df = _apply_timestamp_index(df, timestamp_col=timestamp_col, timestamp_unit=timestamp_unit)
    return SensorRecording.from_dataframe(
        df,
        metadata=metadata,
        sampling_rate_hz=sampling_rate_hz,
        units=units,
        frame=frame,
        placement=placement,
        participant_height_m=participant_height_m,
        sensor_height_m=sensor_height_m,
        source=f"csv:{Path(path).name}",
        convert_to_si=convert_to_si,
        column_map=column_map,
    )


def load_sensor_parquet(
    path: str | Path,
    *,
    metadata: SensorMetadata | None = None,
    sampling_rate_hz: float | None = None,
    units: SensorUnits | None = None,
    frame: CoordinateFrame = CoordinateFrame.DEVICE,
    placement: SensorPlacement = SensorPlacement.UNKNOWN,
    participant_height_m: float | None = None,
    sensor_height_m: float | None = None,
    timestamp_col: str | None = None,
    timestamp_unit: str | None = None,
    column_map: Mapping[str, str] | None = None,
    convert_to_si: bool = True,
) -> Accel3D:
    """Load a 3D, 6D, or 9D Parquet file into a typed :class:`SensorRecording`."""
    try:
        df = pd.read_parquet(path)
    except ImportError as exc:
        raise ImportError(
            "Reading Parquet files requires 'pyarrow' or 'fastparquet'. "
            "Install with: pip install pyarrow"
        ) from exc
    df = _apply_timestamp_index(df, timestamp_col=timestamp_col, timestamp_unit=timestamp_unit)
    return SensorRecording.from_dataframe(
        df,
        metadata=metadata,
        sampling_rate_hz=sampling_rate_hz,
        units=units,
        frame=frame,
        placement=placement,
        participant_height_m=participant_height_m,
        sensor_height_m=sensor_height_m,
        source=f"parquet:{Path(path).name}",
        convert_to_si=convert_to_si,
        column_map=column_map,
    )


def _extract_triad_with_time_seconds(
    df: pd.DataFrame,
    canonical_cols: tuple[str, str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t_seconds, values_Nx3)`` in float64 from a single-sensor DataFrame."""
    if not isinstance(df.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        raise ValueError(
            "Pairing multiple sensor streams requires a DatetimeIndex or TimedeltaIndex on each stream."
        )
    if all(c in df.columns for c in canonical_cols):
        cols = list(canonical_cols)
    elif all(c in df.columns for c in LEGACY_ACC_COLUMNS):
        cols = list(LEGACY_ACC_COLUMNS)
    else:
        raise ValueError(
            f"Stream must contain columns {list(canonical_cols)} or {list(LEGACY_ACC_COLUMNS)}; "
            f"got {list(df.columns)}"
        )

    # Sort stably by timestamp and collapse duplicate timestamps by mean
    work = df.loc[:, cols].astype(np.float64)
    if not work.index.is_monotonic_increasing:
        order = np.argsort(work.index.to_numpy(), kind="stable")
        work = work.iloc[order]
    if work.index.has_duplicates:
        work = work.groupby(level=0).mean()

    t_origin = work.index[0]
    t_sec = (work.index - t_origin).total_seconds().to_numpy(dtype=np.float64)
    return t_sec, work.to_numpy(dtype=np.float64, copy=True)


def pair_sensor_streams(
    acc_df: pd.DataFrame,
    gyr_df: pd.DataFrame | None = None,
    mag_df: pd.DataFrame | None = None,
    *,
    units: SensorUnits | None = None,
    frame: CoordinateFrame = CoordinateFrame.DEVICE,
    placement: SensorPlacement = SensorPlacement.UNKNOWN,
    resample_hz: float | None = None,
    participant_height_m: float | None = None,
    sensor_height_m: float | None = None,
    source: str | None = "paired_streams",
    convert_to_si: bool = True,
) -> Accel3D:
    """Align separate accelerometer, gyroscope, and magnetometer DataFrames onto a common grid.

    Each input stream must have a ``DatetimeIndex`` (or ``TimedeltaIndex``) and
    either its canonical columns (``acc_x..z`` / ``gyr_x..z`` / ``mag_x..z``) or
    legacy ``('x', 'y', 'z')`` columns (e.g. separate OPDC accelerometer and
    gyroscope CSV files). Streams are linearly interpolated in ``float64`` over
    their common overlapping time interval.
    """
    if mag_df is not None and gyr_df is None:
        raise ValueError("Cannot pair accelerometer and magnetometer without gyroscope stream.")

    streams: list[tuple[tuple[str, str, str], pd.DataFrame]] = [(ACC_COLUMNS, acc_df)]
    if gyr_df is not None:
        streams.append((GYR_COLUMNS, gyr_df))
    if mag_df is not None:
        streams.append((MAG_COLUMNS, mag_df))

    for _, sdf in streams:
        if not isinstance(sdf.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            raise ValueError("All streams passed to pair_sensor_streams must have a DatetimeIndex or TimedeltaIndex.")
        if len(sdf) < 2:
            raise ValueError("Each sensor stream must contain at least 2 samples to pair.")

    # Use common absolute timestamp reference (acc_df start) so relative offsets stay exact
    ref_start = acc_df.index[0]
    prepared: list[tuple[tuple[str, str, str], np.ndarray, np.ndarray]] = []
    for cols, sdf in streams:
        t_local, vals = _extract_triad_with_time_seconds(sdf, cols)
        offset_s = float((sdf.index.min() - ref_start).total_seconds())
        prepared.append((cols, t_local + offset_s, vals))

    t_start = max(float(t[0]) for _, t, _ in prepared)
    t_end = min(float(t[-1]) for _, t, _ in prepared)
    if t_end <= t_start:
        raise ValueError(
            f"Sensor streams do not overlap in time (overlap start={t_start:.6f}s, end={t_end:.6f}s)."
        )

    if resample_hz is not None:
        fs = float(resample_hz)
        if not np.isfinite(fs) or fs <= 0.0:
            raise ValueError(f"resample_hz must be finite and positive, got {resample_hz!r}")
    else:
        fs = _infer_sampling_rate_hz(acc_df.index)

    n_grid = int(np.floor((t_end - t_start) * fs)) + 1
    if n_grid < 2:
        raise ValueError("Overlapping window between sensor streams is too short for the sampling rate.")

    t_grid = t_start + np.arange(n_grid, dtype=np.float64) / fs
    aligned_cols: dict[str, np.ndarray] = {}
    for cols, t_src, vals in prepared:
        for axis_i, col_name in enumerate(cols):
            aligned_cols[col_name] = np.interp(t_grid, t_src, vals[:, axis_i]).astype(np.float64)

    grid_index = ref_start + pd.to_timedelta(t_grid, unit="s")
    merged = pd.DataFrame(aligned_cols, index=grid_index)

    return SensorRecording.from_dataframe(
        merged,
        sampling_rate_hz=fs,
        units=units,
        frame=frame,
        placement=placement,
        participant_height_m=participant_height_m,
        sensor_height_m=sensor_height_m,
        source=source,
        convert_to_si=convert_to_si,
    )


def load_opdc_imu(
    acc_path: str | Path,
    gyr_path: str | Path | None = None,
    mag_path: str | Path | None = None,
    *,
    placement: SensorPlacement = SensorPlacement.POCKET,
    units: SensorUnits | None = None,
    frame: CoordinateFrame = CoordinateFrame.DEVICE,
    resample_hz: float | None = None,
    participant_height_m: float | None = None,
    sensor_height_m: float | None = None,
    convert_to_si: bool = True,
) -> Accel3D:
    """Load OPDC accelerometer (and optional gyroscope/magnetometer) CSV files into a typed recording."""
    from pdkit.utils import load_opdc_data

    acc_df = load_opdc_data(str(acc_path))
    if acc_df is None:
        raise FileNotFoundError(f"Could not load OPDC accelerometer file: {acc_path}")

    if gyr_path is None and mag_path is None:
        return SensorRecording.from_dataframe(
            acc_df,
            sampling_rate_hz=resample_hz if resample_hz is not None else _infer_sampling_rate_hz(acc_df.index),
            units=units if units is not None else SensorUnits(acc="m/s^2", gyr="rad/s", mag="uT"),
            frame=frame,
            placement=placement,
            participant_height_m=participant_height_m,
            sensor_height_m=sensor_height_m,
            source=f"opdc:{Path(acc_path).name}",
            convert_to_si=convert_to_si,
        )

    gyr_df = None
    if gyr_path is not None:
        gyr_df = load_opdc_data(str(gyr_path))
        if gyr_df is None:
            raise FileNotFoundError(f"Could not load OPDC gyroscope file: {gyr_path}")

    mag_df = None
    if mag_path is not None:
        mag_df = load_opdc_data(str(mag_path))
        if mag_df is None:
            raise FileNotFoundError(f"Could not load OPDC magnetometer file: {mag_path}")

    return pair_sensor_streams(
        acc_df,
        gyr_df=gyr_df,
        mag_df=mag_df,
        units=units if units is not None else SensorUnits(acc="m/s^2", gyr="rad/s", mag="uT"),
        frame=frame,
        placement=placement,
        resample_hz=resample_hz,
        participant_height_m=participant_height_m,
        sensor_height_m=sensor_height_m,
        source=f"opdc:{Path(acc_path).name}",
        convert_to_si=convert_to_si,
    )
