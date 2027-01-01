#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2018 Birkbeck College. All rights reserved.
#
# Licensed under the MIT license. See file LICENSE for details.
#
# Author: Cosmin Stamate

import logging
from pathlib import Path

from pdkit.sensors import (
    Accel3D,
    CoordinateFrame,
    SensorPlacement,
    SensorRecording,
    SensorUnits,
)
from pdkit.utils import get_sampling_rate_from_timestamp, load_data


class GaitTimeSeries:
    """
    Wrapper class to load Gait Time Series data into legacy DataFrames or
    typed multi-modality :class:`~pdkit.sensors.SensorRecording` containers.
    """

    def __init__(self):
        logging.debug("GaitTimeSeries init")

    @staticmethod
    def load_data(filename, format_file='cloudupdrs'):
        """
        Load legacy 3-axis accelerometer gait data into a pandas DataFrame.

        :param str filename: The path to load data from
        :param str format_file: format of the file. Default is CloudUPDRS ('cloudupdrs'). Set to 'mpower' for mpower data.

        :return DataFrame dataframe: data_frame.x, data_frame.y, data_frame.z: x, y, z components of the acceleration data_frame.index is the datetime-like index
        """

        logging.debug("{} data --> Loaded".format(format_file))

        data_frame = load_data(filename, format_file)
        fs = get_sampling_rate_from_timestamp(data_frame)
        data_frame.attrs["sampling_rate"] = fs
        data_frame.sampling_rate = fs

        return data_frame

    @staticmethod
    def load_recording(
        filename: str | Path,
        format_file: str = "cloudupdrs",
        *,
        units: SensorUnits | None = None,
        frame: CoordinateFrame = CoordinateFrame.DEVICE,
        placement: SensorPlacement = SensorPlacement.UNKNOWN,
        sampling_rate_hz: float | None = None,
        participant_height_m: float | None = None,
        sensor_height_m: float | None = None,
        convert_to_si: bool = True,
    ) -> Accel3D:
        """Load a PDkit gait file directly into a validated :class:`~pdkit.sensors.Accel3D`.

        Preserves backward compatibility with all legacy ``load_data`` formats
        (``'cloudupdrs'``, ``'mpower'``, ``'opdc'``, ``'hopkinsdp'``) while
        attaching explicit physical units, coordinate frame, and placement metadata.
        """
        df = load_data(str(filename), format_file)
        if df is None:
            raise FileNotFoundError(f"Could not load gait file {filename!r} with format {format_file!r}")

        if units is None:
            # mPower iOS CoreMotion reports acceleration in standard g;
            # Android CloudUPDRS / OPDC report acceleration in m/s^2.
            default_acc_unit = "g" if format_file == "mpower" else "m/s^2"
            units = SensorUnits(acc=default_acc_unit)

        fs = (
            float(sampling_rate_hz)
            if sampling_rate_hz is not None
            else float(get_sampling_rate_from_timestamp(df))
        )
        return SensorRecording.from_dataframe(
            df,
            sampling_rate_hz=fs,
            units=units,
            frame=frame,
            placement=placement,
            participant_height_m=participant_height_m,
            sensor_height_m=sensor_height_m,
            source=f"{format_file}:{Path(filename).name}",
            convert_to_si=convert_to_si,
        )
