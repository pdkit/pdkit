# Copyright 2018 Birkbeck College. All rights reserved.
#
# Licensed under the MIT license. See file LICENSE for details.
#
# Author(s): Cosmin Stamate

import sys
import logging

import numpy as np
import pandas as pd

from scipy import signal, fft

from .utils import get_sampling_rate_from_timestamp, butter_lowpass_filter

class Processor:
    """Base signal-processing class for accelerometer time series.

    Once loaded, the input ``data_frame`` provides ``x``, ``y``, ``z``, and
    ``mag_sum_acc`` columns with a ``DatetimeIndex``. Default parameter values
    follow the CloudUPDRS pilot study (:cite:`p-Kassavetis2015`).

    Parameters
    ----------
    sampling_frequency : float, optional
        Target sampling frequency in Hz (default: ``100.0``).
    cutoff_frequency : float, optional
        Butterworth filter cutoff frequency in Hz (default: ``2.0``).
    filter_order : int, optional
        Order of the Butterworth filter (default: ``2``).
    window : int, optional
        FFT / spectral analysis window length in samples (default: ``256``).
    lower_frequency : float, optional
        Lower frequency bound in Hz (default: ``2.0``).
    upper_frequency : float, optional
        Upper frequency bound in Hz (default: ``10.0``).
    """

    def __init__(self, sampling_frequency=100.0, cutoff_frequency=2.0, filter_order=2,
                 window=256, lower_frequency=2.0, upper_frequency=10.0):
        try:
            self.sampling_frequency = sampling_frequency
            self.cutoff_frequency = cutoff_frequency
            self.filter_order = filter_order
            self.window = window
            self.lower_frequency = lower_frequency
            self.upper_frequency = upper_frequency

            logging.debug("Processor init")

        except IOError as e:
            ierr = "({}): {}".format(e.errno, e.strerror)
            logging.error("Processor I/O error %s", ierr)

        except ValueError as verr:
            logging.error("Processor ValueError ->%s", verr)

        except:
            logging.error("Unexpected error on Processor init: %s", sys.exc_info()[0])


    def resample_signal(self, data_frame):
        """Resample and linearly interpolate a time-indexed data frame to ``self.sampling_frequency``.

        Parameters
        ----------
        data_frame : pandas.DataFrame
            Time series data frame with a :class:`pandas.DatetimeIndex`.

        Returns
        -------
        pandas.DataFrame
            Resampled and linearly interpolated data frame.
        """
        new_freq = np.round(1 / self.sampling_frequency, decimals=6)
        df_resampled = data_frame.resample(f"{new_freq}s").mean(numeric_only=True)

        # f = interpolate.interp1d(data_frame.td, data_frame.mag_sum_acc)
        
        # new_timestamp = np.arange(data_frame.td[0], data_frame.td[-1], 1.0 / self.sampling_frequency)
        # df_resampled.mag_sum_acc = f(new_timestamp)
        
        logging.debug("resample signal")
        df_resampled = df_resampled.interpolate(method='linear')
        get_sampling_rate_from_timestamp(df_resampled)
        
        # df_resampled['td'] = df_resampled.index - df_resampled.index[0]
        
        return df_resampled
        

    def cut_data_frame(self, data_frame, start=0, stop=-1):
        """Slice a data frame by positional indices and reset its index relative to ``start``.

        Parameters
        ----------
        data_frame : pandas.DataFrame
            Input time-indexed data frame.
        start : int, optional
            Inclusive starting row index (default: ``0``).
        stop : int, optional
            Exclusive ending row index (default: ``-1``).

        Returns
        -------
        pandas.DataFrame
            Sliced data frame with timestamps shifted to start at zero.
        """
        
        df = data_frame.iloc[start: stop].copy()
        # df.td = df.td - df.td[0]
        if len(df) > 0:
            df.index = pd.Timestamp(0) + (df.index - df.index[0])
        
        return df
    
    def filter_data_frame(self, data_frame, centre=False, keep_cols=['anno']):
        """Apply a Butterworth low-pass filter column-wise across a data frame.

        Uses :func:`pdkit.utils.butter_lowpass_filter` with
        ``self.sampling_frequency``, ``self.cutoff_frequency``, and
        ``self.filter_order``.

        Parameters
        ----------
        data_frame : pandas.DataFrame
            Input time series data frame.
        centre : bool, optional
            If ``True``, de-mean each column and zero samples prior to the
            first positive crossing (default: ``False``).
        keep_cols : list[str], optional
            Columns copied back unfiltered from ``data_frame`` (default: ``['anno']``).

        Returns
        -------
        pandas.DataFrame or None
            Filtered data frame, or ``None`` if any column in ``keep_cols`` is absent.
        """        
        b_f = lambda x: butter_lowpass_filter(x.values, self.sampling_frequency, cutoff=self.cutoff_frequency, order=self.filter_order)
        filtered_data_frame = data_frame.apply(b_f, 0)
        
        # we don't need to filter the time difference
        # filtered_data_frame.td = data_frame.td
        
        logging.debug("filtered whole dataframe!")
        
        # I need to fix this as I am losing some important information
        # one idea would be to look at where the sign changes (first and second peak)
        # and keep that information aswell.
        if centre:
            # de-mean
            filtered_data_frame = filtered_data_frame - filtered_data_frame.mean()
            
            for col in filtered_data_frame:
                first_zero_crossing = int(np.argwhere(filtered_data_frame[col].to_numpy() > 0)[0][0])
                col_idx = filtered_data_frame.columns.get_loc(col)
                filtered_data_frame.iloc[:first_zero_crossing, col_idx] = 0
        
        # No python3 support :(
        # if {*keep_cols}.issubset(filtered_data_frame.columns):
        for c in keep_cols:
            if c not in filtered_data_frame.columns:
                return

        filtered_data_frame[keep_cols] = data_frame[keep_cols]
        return filtered_data_frame

    def filter_signal(self, data_frame):
        """High-pass filter ``data_frame.mag_sum_acc`` with a Butterworth digital filter.

        Designs the filter with :func:`scipy.signal.butter` and applies it with
        :func:`scipy.signal.lfilter`, storing the output in
        ``data_frame['filtered_signal']``.

        Parameters
        ----------
        data_frame : pandas.DataFrame
            Input data frame containing ``mag_sum_acc``.

        Returns
        -------
        pandas.DataFrame
            Input data frame with an added ``'filtered_signal'`` column.
        """
        data_frame = data_frame.copy()
        b, a = signal.butter(self.filter_order, 2 * self.cutoff_frequency / self.sampling_frequency, 'high', analog=False)
        filtered_signal = signal.lfilter(b, a, data_frame.mag_sum_acc.to_numpy(dtype=np.float64, copy=False))
        data_frame['filtered_signal'] = filtered_signal

        logging.debug("filter signal")
        return data_frame


    def fft_signal(self, data_frame):
        """Compute the FFT over the central ``self.window`` samples using a Hann window.

        Parameters
        ----------
        data_frame : pandas.DataFrame
            Data frame containing ``filtered_signal`` and ``td`` columns.

        Returns
        -------
        pandas.DataFrame
            Data frame with ``'filtered_signal'``, ``'transformed_signal'``,
            and ``'dt'`` columns.

        .. seealso::
            :func:`scipy.signal.windows.hann`
        """
        signal_length = len(data_frame.filtered_signal.values)
        ll = int ( signal_length / 2 - self.window / 2 )
        rr = int ( signal_length / 2 + self.window / 2 )
        msa = data_frame.filtered_signal.iloc[ll:rr].to_numpy(dtype=np.float64, copy=False)
        hann_window = signal.windows.hann(self.window)

        msa_window = (msa * hann_window)
        transformed_signal = fft(msa_window)

        data = {'filtered_signal': msa_window, 'transformed_signal': transformed_signal,
                'dt': data_frame.td.iloc[ll:rr].to_numpy(dtype=np.float64, copy=False)}

        data_frame_fft = pd.DataFrame(data, index=data_frame.index[ll:rr],
                                      columns=['filtered_signal', 'transformed_signal', 'dt'])
        logging.debug("fft signal")
        return data_frame_fft
        
