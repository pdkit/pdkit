#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2018 Birkbeck College. All rights reserved.
#
# Licensed under the MIT license. See file LICENSE for details.
#
# Author(s): J.S. Pons

import sys
import logging

import numpy as np
import pandas as pd
from scipy import interpolate, signal, fft
from tsfresh.feature_extraction import feature_calculators


class TremorProcessor:
    """
        This is the main Tremor Processor class. Once the data is loaded it will be
        accessible at data_frame (pandas.DataFrame), where it looks like:
        data_frame.x, data_frame.y, data_frame.z: x, y, z components of the acceleration
        data_frame.index is the datetime-like index

        These values are recommended by the author of the pilot study :cite:`Kassavetis2015`

        :param sampling_frequency: (optional) the sampling frequency in Hz (100.0Hz)
        :type sampling_frequency: float
        :param cutoff_frequency: (optional) the cutoff frequency in Hz (2.0Hz)
        :type cutoff_frequency: float
        :param filter_order: (optional) filter order (2)
        :type filter_order: int
        :param window: (optional) window (256)
        :type window: int
        :param lower_frequency: (optional) lower frequency in Hz (2.0Hz)
        :type lower_frequency: float
        :param upper_frequency: (optional) upper frequency in Hz (10.0Hz)
        :type upper_frequency: float

        :Example:

        >>> import pdkit
        >>> tp = pdkit.TremorProcessor()
        >>> ts = pdkit.TremorTimeSeries().load(path_to_data)
        >>> amplitude, frequency = tp.amplitude(ts)
    """

    def __init__(self, sampling_frequency=100.0, cutoff_frequency=2.0, filter_order=2,
                 window=256, lower_frequency=2.0, upper_frequency=10.0):
        try:
            self.ampl = 0
            self.freq = 0

            self.sampling_frequency = sampling_frequency
            self.cutoff_frequency = cutoff_frequency
            self.filter_order = filter_order
            self.window = window
            self.lower_frequency = lower_frequency
            self.upper_frequency = upper_frequency

            logging.debug("TremorProcessor init")

        except IOError as e:
            ierr = "({}): {}".format(e.errno, e.strerror)
            logging.error("TremorProcessor I/O error %s", ierr)

        except ValueError as verr:
            logging.error("TremorProcessor ValueError ->%s", verr.message)

        except:
            logging.error("Unexpected error on TremorProcessor init: %s", sys.exc_info()[0])

    def resample_signal(self, data_frame):
        """
            Convenience method for frequency conversion and resampling of data frame.
            Object must have a DatetimeIndex. After re-sampling, this methods interpolate the time magnitude sum
            acceleration values and the x,y,z values of the data frame acceleration

            :param data_frame: the data frame to resample
            :type data_frame: pandas.DataFrame
            :return: the resampled data frame
            :rtype: pandas.DataFrame

        """
        df_resampled = data_frame.resample(f"{1 / self.sampling_frequency}s").mean()

        f = interpolate.interp1d(data_frame.td, data_frame.mag_sum_acc)

        new_timestamp = np.arange(data_frame.td.iloc[0], data_frame.td.iloc[-1], 1.0 / self.sampling_frequency)
        df_resampled["mag_sum_acc"] = f(new_timestamp)

        logging.debug("resample signal")
        return df_resampled.interpolate(method='linear')

    def filter_signal(self, data_frame, ts='mag_sum_acc'):
        """
            Filters a data frame signal as suggested in :cite:`Kassavetis2015`.

            First designs a high-pass Butterworth digital filter via
            :func:`scipy.signal.butter` using ``self.filter_order`` and
            ``self.cutoff_frequency``, then applies it along one dimension with
            :func:`scipy.signal.lfilter`.

            :param data_frame: the input data frame
            :type data_frame: pandas.DataFrame
            :param ts: column name in ``data_frame`` to filter (default: ``'mag_sum_acc'``)
            :type ts: str
            :return: input data frame with an added ``'filtered_signal'`` column
            :rtype: pandas.DataFrame
        """
        data_frame = data_frame.copy()
        b, a = signal.butter(self.filter_order, 2*self.cutoff_frequency/self.sampling_frequency,'high', analog=False)
        filtered_signal = signal.lfilter(b, a, data_frame[ts].to_numpy(dtype=np.float64, copy=False))
        data_frame['filtered_signal'] = filtered_signal

        logging.debug("filter signal")
        return data_frame

    def fft_signal(self, data_frame):
        """
            Computes the Fast Fourier Transform on the central ``self.window`` samples
            of ``data_frame.filtered_signal`` using a Hann window
            (:func:`scipy.signal.windows.hann`).

            :param data_frame: data frame containing ``filtered_signal`` and ``td`` columns
            :type data_frame: pandas.DataFrame
            :return: data frame with ``'filtered_signal'``, ``'transformed_signal'``, and ``'dt'`` columns
            :rtype: pandas.DataFrame
        """
        signal_length = len(data_frame.filtered_signal.values)
        ll = int(signal_length / 2 - self.window / 2)
        rr = int(signal_length / 2 + self.window / 2)
        msa = data_frame.filtered_signal.iloc[ll:rr].to_numpy(dtype=np.float64, copy=False)
        hann_window = signal.windows.hann(self.window)

        msa_window = (msa * hann_window)
        transformed_signal = fft.fft(msa_window)

        data = {'filtered_signal': msa_window, 'transformed_signal': transformed_signal,
                'dt': data_frame.td.iloc[ll:rr].to_numpy(dtype=np.float64, copy=False)}

        data_frame_fft = pd.DataFrame(data, index=data_frame.index[ll:rr],
                                      columns=['filtered_signal', 'transformed_signal', 'dt'])
        logging.debug("fft signal")
        return data_frame_fft

    def amplitude_by_fft(self, data_frame):
        """
            This methods extract the fft components and sum the ones from lower to upper freq as per \
            :cite:`Kassavetis2015`

            :param data_frame: the data frame
            :type data_frame: pandas.DataFrame
            :return ampl: the ampl
            :rtype ampl: float
            :return freq: the freq
            :rtype freq: float
        """
        signal_length = len(data_frame.filtered_signal)
        normalised_transformed_signal = data_frame.transformed_signal.values / signal_length

        k = np.arange(signal_length)
        T = signal_length / self.sampling_frequency
        f = k / T  # two sides frequency range

        f = f[range(int(signal_length / 2))]  # one side frequency range
        ts = normalised_transformed_signal[range(int(signal_length / 2))]
        ampl = sum(abs(ts[(f > self.lower_frequency) & (f < self.upper_frequency)]))
        freq = f[abs(ts).argmax(axis=0)]

        logging.debug("tremor ampl calculated")

        return ampl, freq

    def amplitude_by_welch(self, data_frame):
        """
            Estimates tremor amplitude and dominant frequency from the power spectral
            density computed with Welch's method (:cite:`Welch1967`,
            :func:`scipy.signal.welch`), as a robust alternative to
            :meth:`fft_signal` + :meth:`amplitude_by_fft`.

            :param data_frame: data frame containing ``filtered_signal``
            :type data_frame: pandas.DataFrame
            :return: ``(ampl, freq)`` summed power in ``(lower_frequency, upper_frequency)`` and peak frequency in Hz
            :rtype: tuple[float, float]
        """
        frq, Pxx_den = signal.welch(data_frame.filtered_signal.values, self.sampling_frequency, nperseg=self.window)
        freq = frq[Pxx_den.argmax(axis=0)]
        ampl = sum(Pxx_den[(frq > self.lower_frequency) & (frq < self.upper_frequency)])

        logging.debug("tremor amplitude by welch calculated")

        return ampl, freq

    def approximate_entropy(self, x, m=None, r=None):
        """
        Computes the approximate entropy of a tremor time series to quantify
        signal regularity and predictability.

        For short time series this measure is sensitive to parameters, and is
        generally stable for ``N > 2000`` (:cite:`Yentes2013`; see also
        :cite:`Richman2000`). If either ``m`` or ``r`` is ``None``, PDkit
        defaults to ``m=2`` and ``r=0.3``.

        :param x: time series to evaluate
        :type x: pandas.Series
        :param m: length of compared runs of data (default: ``2`` when ``None``)
        :type m: int, optional
        :param r: filtering tolerance level, must be positive (default: ``0.3`` when ``None``)
        :type r: float, optional
        :return: approximate entropy value
        :rtype: float

        .. seealso::
            :func:`tsfresh.feature_extraction.feature_calculators.approximate_entropy`
        """
        if m is None or r is None:
            m = 2
            r = 0.3
        entropy = feature_calculators.approximate_entropy(x, m, r)
        logging.debug("approximate entropy by tsfresh calculated")
        return entropy

    def autocorrelation(self, x, lag):
        """
        Calculates the autocorrelation of ``x`` at the specified ``lag``:

        .. math::

            \\frac{1}{(n-l)\\sigma^{2}} \\sum_{t=1}^{n-l}(X_{t}-\\mu)(X_{t+l}-\\mu)

        where :math:`n` is the length of the time series :math:`X_i`,
        :math:`\\sigma^2` its variance, :math:`\\mu` its mean, and :math:`l`
        the lag. If ``lag`` is ``None``, PDkit defaults to ``lag=0``.

        :param x: time series to evaluate
        :type x: pandas.Series
        :param lag: lag index (default: ``0`` when ``None``)
        :type lag: int or None
        :return: autocorrelation value at ``lag``
        :rtype: float

        .. seealso::
            :func:`tsfresh.feature_extraction.feature_calculators.autocorrelation`
        """
        # This is important: If a series is passed, the product below is calculated
        # based on the index, which corresponds to squaring the series.
        if lag is None:
            lag = 0
        _autoc = feature_calculators.autocorrelation(x, lag)
        logging.debug("autocorrelation by tsfresh calculated")
        return _autoc

    def partial_autocorrelation(self, x, param=None):
        """
        Calculates the partial autocorrelation function of ``x`` at the
        specified lag(s) (:cite:`Wilson2015`):

        .. math::

            \\alpha_k = \\frac{\\operatorname{Cov}(x_t, x_{t-k} \\mid x_{t-1}, \\ldots, x_{t-k+1})}
            {\\sqrt{\\operatorname{Var}(x_t \\mid x_{t-1}, \\ldots, x_{t-k+1})
            \\operatorname{Var}(x_{t-k} \\mid x_{t-1}, \\ldots, x_{t-k+1})}}

        When ``param`` is ``None``, PDkit defaults to
        ``[{'lag': 3}, {'lag': 5}, {'lag': 6}]``.

        :param x: time series to evaluate
        :type x: pandas.Series
        :param param: list of ``{"lag": int}`` dictionaries specifying lags to compute
        :type param: list[dict], optional
        :return: list of ``(param_key, value)`` pairs for each requested lag
        :rtype: list[tuple[str, float]]

        .. seealso::
            :func:`tsfresh.feature_extraction.feature_calculators.partial_autocorrelation`
        """
        if param is None:
            param = [{'lag': 3}, {'lag': 5}, {'lag': 6}]
        _partialc = feature_calculators.partial_autocorrelation(x, param)
        logging.debug("partial autocorrelation by tsfresh calculated")
        return _partialc

    def minimum(self, x):
        """
        Calculates the lowest value of the time series x.

        :param x: the time series to calculate the feature of
        :type x: pandas.Series
        :return: the value of this feature
        :rtype: float
        """
        return np.min(x)

    def mean(self, x):
        """
            Returns the mean of x

            :param x: the time series to calculate the feature of
            :type x: pandas.Series
            :return: the value of this feature
            :rtype: float
            """
        logging.debug("mean calculated")

        return np.mean(x)

    def ratio_value_number_to_time_series_length(self, x):
        """
            Returns the ratio of unique values to total samples in ``x``
            (``# unique values / # values``). Equals ``1.0`` when every sample
            is distinct and decreases when repeated values occur.

            :param x: time series to evaluate
            :type x: pandas.Series
            :return: ratio of unique values to series length
            :rtype: float

            .. seealso::
                :func:`tsfresh.feature_extraction.feature_calculators.ratio_value_number_to_time_series_length`
        """
        ratio = feature_calculators.ratio_value_number_to_time_series_length(x)
        logging.debug("ratio value number to time series length by tsfresh calculated")
        return ratio

    def change_quantiles(self, x, ql=None, qh=None, isabs=None, f_agg=None):
        """
            Fixes a value corridor defined by the quantiles ``ql`` and ``qh`` of
            ``x``, then aggregates consecutive differences inside that corridor
            using ``f_agg``.

            If any of ``ql``, ``qh``, ``isabs``, or ``f_agg`` is ``None``, PDkit
            defaults to ``ql=0.0``, ``qh=0.2``, ``isabs=True``, and
            ``f_agg='mean'``.

            :param x: time series to evaluate
            :type x: pandas.Series
            :param ql: lower quantile bound of the corridor (default: ``0.0``)
            :type ql: float, optional
            :param qh: upper quantile bound of the corridor (default: ``0.2``)
            :type qh: float, optional
            :param isabs: whether to take absolute differences (default: ``True``)
            :type isabs: bool, optional
            :param f_agg: NumPy aggregation function name, e.g. ``'mean'``, ``'var'``, ``'std'``, ``'median'`` (default: ``'mean'``)
            :type f_agg: str, optional
            :return: aggregated change value inside the quantile corridor
            :rtype: float

            .. seealso::
                :func:`tsfresh.feature_extraction.feature_calculators.change_quantiles`
        """
        if ql is None or qh is None or isabs is None or f_agg is None:
            f_agg = 'mean'
            isabs = True
            qh = 0.2
            ql = 0.0
        quantile = feature_calculators.change_quantiles(x, ql, qh, isabs, f_agg)
        logging.debug("change_quantiles by tsfresh calculated")
        return quantile

    def number_peaks(self, x, n=None):
        """
            Calculates the number of peaks of support at least ``n`` in ``x``
            (values strictly larger than their ``n`` neighbours to both the left
            and the right). When ``n`` is ``None``, PDkit defaults to ``n=5``.

            :param x: time series to evaluate
            :type x: pandas.Series
            :param n: peak support width (default: ``5`` when ``None``)
            :type n: int, optional
            :return: number of peaks of support ``n``
            :rtype: int

            .. seealso::
                :func:`tsfresh.feature_extraction.feature_calculators.number_peaks`
        """
        if n is None:
            n = 5
        peaks = feature_calculators.number_peaks(x, n)
        logging.debug("agg linear trend by tsfresh calculated")
        return peaks

    def agg_linear_trend(self, x, param=None):
        """
            Computes linear least-squares regression statistics over chunked
            aggregations of a uniformly sampled time series ``x``.

            Supported attributes in ``param`` are ``"pvalue"``, ``"rvalue"``,
            ``"intercept"``, ``"slope"``, and ``"stderr"`` (see
            :func:`scipy.stats.linregress`), and supported chunk aggregators are
            ``"max"``, ``"min"``, ``"mean"``, and ``"median"``. When ``param`` is
            ``None``, PDkit defaults to::

                [
                    {'attr': 'intercept', 'chunk_len': 5, 'f_agg': 'min'},
                    {'attr': 'rvalue', 'chunk_len': 10, 'f_agg': 'var'},
                    {'attr': 'intercept', 'chunk_len': 10, 'f_agg': 'min'},
                ]

            :param x: time series to evaluate
            :type x: pandas.Series
            :param param: list of ``{"attr": str, "chunk_len": int, "f_agg": str}`` specifications
            :type param: list[dict], optional
            :return: list of ``(param_key, value)`` feature tuples
            :rtype: list[tuple[str, float]]

            .. seealso::
                :func:`tsfresh.feature_extraction.feature_calculators.agg_linear_trend`
        """
        if param is None:
            param = [{'attr': 'intercept', 'chunk_len': 5, 'f_agg': 'min'},
                     {'attr': 'rvalue', 'chunk_len': 10, 'f_agg': 'var'},
                     {'attr': 'intercept', 'chunk_len': 10, 'f_agg': 'min'}]
        agg = feature_calculators.agg_linear_trend(x, param)
        logging.debug("agg linear trend by tsfresh calculated")
        return list(agg)

    def spkt_welch_density(self, x, param=None):
        """
            Estimates the Welch power spectral density of ``x`` at selected
            frequency bin indices. When ``param`` is ``None``, PDkit defaults to
            ``[{'coeff': 2}, {'coeff': 5}, {'coeff': 8}]``.

            :param x: time series to evaluate
            :type x: pandas.Series
            :param param: list of ``{"coeff": int}`` dictionaries specifying frequency bin indices
            :type param: list[dict], optional
            :return: list of ``(param_key, value)`` spectral density tuples
            :rtype: list[tuple[str, float]]

            .. seealso::
                :func:`tsfresh.feature_extraction.feature_calculators.spkt_welch_density`
        """
        if param is None:
            param = [{'coeff': 2}, {'coeff': 5}, {'coeff': 8}]
        welch = feature_calculators.spkt_welch_density(x, param)
        logging.debug("spkt welch density by tsfresh calculated")
        return list(welch)

    def percentage_of_reoccurring_datapoints_to_all_datapoints(self, x):
        """
        Returns the fraction of data points in ``x`` whose value occurs more
        than once in the time series.

        :param x: time series to evaluate
        :type x: pandas.Series
        :return: fraction of reoccurring data points
        :rtype: float

        .. seealso::
            :func:`tsfresh.feature_extraction.feature_calculators.percentage_of_reoccurring_datapoints_to_all_datapoints`
        """
        _perc = feature_calculators.percentage_of_reoccurring_datapoints_to_all_datapoints(x)
        logging.debug("percentage of reoccurring datapoints to all datapoints by tsfresh calculated")
        return _perc

    def abs_energy(self, x):
        """
        Returns the absolute energy of ``x``, defined as the sum of squared
        sample values:

        .. math::

            E = \\sum_{i=1}^{n} x_i^2

        :param x: time series to evaluate
        :type x: pandas.Series
        :return: absolute signal energy
        :rtype: float

        .. seealso::
            :func:`tsfresh.feature_extraction.feature_calculators.abs_energy`
        """
        _energy = feature_calculators.abs_energy(x)
        logging.debug("abs energy by tsfresh calculated")
        return _energy

    def fft_aggregated(self, x, param=None):
        """
        Returns spectral moments (centroid, variance, skew, and/or kurtosis) of
        the absolute Fourier transform spectrum of ``x``. When ``param`` is
        ``None``, PDkit defaults to ``[{'aggtype': 'centroid'}]``.

        :param x: time series to evaluate
        :type x: pandas.Series
        :param param: list of ``{"aggtype": str}`` dictionaries with values in ``["centroid", "variance", "skew", "kurtosis"]``
        :type param: list[dict], optional
        :return: list of ``(param_key, value)`` spectral moment tuples
        :rtype: list[tuple[str, float]]

        .. seealso::
            :func:`tsfresh.feature_extraction.feature_calculators.fft_aggregated`
        """
        if param is None:
            param = [{'aggtype': 'centroid'}]
        _fft_agg = feature_calculators.fft_aggregated(x, param)
        logging.debug("fft aggregated by tsfresh calculated")
        return list(_fft_agg)

    def fft_coefficient(self, x, param=None):
        """
        Calculates Fourier coefficients of the one-dimensional discrete Fourier
        transform for real input ``x``:

        .. math::

            A_k = \\sum_{m=0}^{n-1} a_m \\exp\\left\\{-2 \\pi i \\frac{m k}{n}\\right\\},
            \\qquad k = 0, \\ldots, n-1.

        Each entry in ``param`` selects a coefficient index ``coeff`` and
        attribute ``attr`` in ``{"real", "imag", "abs", "angle"}``. When
        ``param`` is ``None``, PDkit defaults to::

            [
                {'attr': 'abs', 'coeff': 44},
                {'attr': 'abs', 'coeff': 63},
                {'attr': 'abs', 'coeff': 0},
                {'attr': 'real', 'coeff': 0},
                {'attr': 'real', 'coeff': 23},
            ]

        :param x: time series to evaluate
        :type x: pandas.Series
        :param param: list of ``{"coeff": int, "attr": str}`` specifications
        :type param: list[dict], optional
        :return: list of ``(param_key, value)`` Fourier coefficient tuples
        :rtype: list[tuple[str, float]]

        .. seealso::
            :func:`tsfresh.feature_extraction.feature_calculators.fft_coefficient`
        """
        if param is None:
            param = [{'attr': 'abs', 'coeff': 44}, {'attr': 'abs', 'coeff': 63}, {'attr': 'abs', 'coeff': 0},
                     {'attr': 'real', 'coeff': 0}, {'attr': 'real', 'coeff': 23}]
        _fft_coef = feature_calculators.fft_coefficient(x, param)
        logging.debug("fft coefficient by tsfresh calculated")
        return list(_fft_coef)

    def sum_values(self, x):
        """
        Calculates the sum over the time series values, returning ``0`` for an
        empty series.

        :param x: time series to evaluate
        :type x: pandas.Series
        :return: sum of values in ``x``
        :rtype: float
        """
        if len(x) == 0:
            return 0

        return np.sum(x)

    def dc_remove_signal(self, data_frame):
        """
            Removes the dc component of the signal as per :cite:`Kassavetis2015`

            :param data_frame: the data frame
            :type data_frame: pandas.DataFrame
            :return: the data frame with dc remove signal field
            :rtype: pandas.DataFrame
        """

        data_frame = data_frame.copy()
        mean_signal = np.mean(data_frame.mag_sum_acc)
        data_frame['dc_mag_sum_acc'] = data_frame.mag_sum_acc - mean_signal
        logging.debug("dc remove signal")
        return data_frame

    def bradykinesia(self, data_frame, method='fft'):
        """
            This method calculates the bradykinesia amplitude of the data frame. It accepts two different methods, \
            'fft' and 'welch'. First the signal gets re-sampled, dc removed and then high pass filtered.

            :param data_frame: the data frame
            :type data_frame: pandas.DataFrame
            :param method: fft or welch.
            :type method: str
            :return ampl: the amplitude of the Bradykinesia
            :rtype ampl: float
            :return freq: the frequency of the Bradykinesia
            :rtype freq: float

        """
        try:
            data_frame_resampled = self.resample_signal(data_frame)
            data_frame_dc = self.dc_remove_signal(data_frame_resampled)
            data_frame_filtered = self.filter_signal(data_frame_dc, 'dc_mag_sum_acc')

            if method == 'fft':
                data_frame_fft = self.fft_signal(data_frame_filtered)
                return self.amplitude_by_fft(data_frame_fft)
            else:
                return self.amplitude_by_welch(data_frame_filtered)
        except ValueError as verr:
            logging.error("TremorProcessor bradykinesia ValueError ->%s", verr.message)
        except:
            logging.error("Unexpected error on TemorProcessor bradykinesia: %s", sys.exc_info()[0])

    def amplitude(self, data_frame, method='fft'):
        """
            This method calculates the tremor amplitude of the data frame. It accepts two different methods, \
            'fft' and 'welch'. First the signal gets re-sampled and then high pass filtered.

            :param data_frame: the data frame
            :type data_frame: pandas.DataFrame
            :param method: fft or welch
            :type method: str
            :return ampl: the amplitude of the Tremor
            :rtype ampl: float
            :return freq: the frequency of the Tremor
            :rtype freq: float

        """
        try:
            data_frame_resampled = self.resample_signal(data_frame)
            data_frame_filtered = self.filter_signal(data_frame_resampled)

            if method == 'fft':
                data_frame_fft = self.fft_signal(data_frame_filtered)
                return self.amplitude_by_fft(data_frame_fft)
            else:
                return self.amplitude_by_welch(data_frame_filtered)

        except ValueError as verr:
            logging.error("TremorProcessor ValueError ->%s", verr.message)
        except:
            logging.error("Unexpected error on TremorProcessor process: %s", sys.exc_info()[0])

    def extract_features(self, data_frame, pre=''):
        """
            This method extracts all the features available to the Tremor Processor class.

            :param data_frame: the data frame
            :type data_frame: pandas.DataFrame
            :return: amplitude_by_fft, frequency_by_fft, amplitude_by_welch, frequency_by_fft, bradykinesia_amplitude_by_fft, \
                   bradykinesia_frequency_by_fft, bradykinesia_amplitude_by_welch, bradykinesia_frequency_by_welch, \
                   magnitude_approximate_entropy, magnitude_autocorrelation_lag_8, magnitude_autocorrelation_lag_9, \
                   magnitude_partial_autocorrelation_lag_3, magnitude_partial_autocorrelation_lag_5, \
                   magnitude_partial_autocorrelation_lag_6, magnitude_minimum, magnitude_mean, \
                   magnitude_ratio_value_number_to_time_series_length, magnitude_change_quantiles, magnitude_number_peaks, \
                   magnitude_agg_linear_trend_min_chunk_len_5_attr_intercept, \
                   magnitude_agg_linear_trend_var_chunk_len_10_attr_rvalue, \
                   magnitude_agg_linear_trend_min_chunk_len_10_attr_intercept, \
                   magnitude_spkt_welch_density_coeff_2, magnitude_spkt_welch_density_coeff_5, \
                   magnitude_spkt_welch_density_coeff_8, magnitude_percentage_of_reoccurring_datapoints_to_all_datapoints, \
                   magnitude_abs_energy, magnitude_fft_aggregated_centroid, magnitude_fft_aggregated_centroid, \
                   magnitude_fft_coefficient_abs_coeff_44, magnitude_fft_coefficient_abs_coeff_63, \
                   magnitude_fft_coefficient_abs_coeff_0, magnitude_fft_coefficient_real_coeff_0, \
                   magnitude_fft_coefficient_real_coeff_23, magnitude_sum_values
            :rtype: list

        """
        try:
            magnitude_partial_autocorrelation = self.partial_autocorrelation(data_frame.mag_sum_acc)
            magnitude_agg_linear = self.agg_linear_trend(data_frame.mag_sum_acc)
            magnitude_spkt_welch_density = self.spkt_welch_density(data_frame.mag_sum_acc)
            magnitude_fft_coefficient = self.fft_coefficient(data_frame.mag_sum_acc)
            try:
                magnitutde_approximate_entropy = self.approximate_entropy(data_frame.mag_sum_acc)
            except MemoryError as error:
                magnitutde_approximate_entropy = 0
                logging.error("Failed to allocate memory, setting to zero and skipping approximate entropy calculation.")

            return {pre+'amplitude_by_fft': self.amplitude(data_frame)[0],
                    pre+'frequency_by_fft': self.amplitude(data_frame)[1],
                    pre+'amplitude_by_welch': self.amplitude(data_frame, 'welch')[0],
                    pre+'frequency_by_welch': self.amplitude(data_frame, 'welch')[1],
                    pre+'bradykinesia_amplitude_by_fft': self.bradykinesia(data_frame)[0],
                    pre+'bradykinesia_frequency_by_fft': self.bradykinesia(data_frame)[1],
                    pre+'bradykinesia_amplitude_by_welch': self.bradykinesia(data_frame, 'welch')[0],
                    pre+'bradykinesia_frequency_by_welch': self.bradykinesia(data_frame, 'welch')[1],
                    pre+'magnitude_approximate_entropy': magnitutde_approximate_entropy,
                    pre+'magnitude_autocorrelation_lag_8': self.autocorrelation(data_frame.mag_sum_acc, 8),
                    pre+'magnitude_autocorrelation_lag_9': self.autocorrelation(data_frame.mag_sum_acc, 9),
                    pre+'magnitude_partial_autocorrelation_lag_3': magnitude_partial_autocorrelation[0][1],
                    pre+'magnitude_partial_autocorrelation_lag_5': magnitude_partial_autocorrelation[1][1],
                    pre+'magnitude_partial_autocorrelation_lag_6': magnitude_partial_autocorrelation[2][1],
                    pre+'magnitude_minimum': self.minimum(data_frame.mag_sum_acc),
                    pre+'magnitude_mean': self.mean(data_frame.mag_sum_acc),
                    pre+'magnitude_ratio_value_number_to_time_series_length':
                        self.ratio_value_number_to_time_series_length(data_frame.mag_sum_acc),
                    pre+'magnitude_change_quantiles': self.change_quantiles(data_frame.mag_sum_acc),
                    pre+'magnitude_number_peaks': self.number_peaks(data_frame.mag_sum_acc),
                    pre+'magnitude_agg_linear_trend_min_chunk_len_5_attr_intercept': magnitude_agg_linear[0][1],
                    pre+'magnitude_agg_linear_trend_var_chunk_len_10_attr_rvalue': magnitude_agg_linear[1][1],
                    pre+'magnitude_agg_linear_trend_min_chunk_len_10_attr_intercept': magnitude_agg_linear[2][1],
                    pre+'magnitude_spkt_welch_density_coeff_2': magnitude_spkt_welch_density[0][1],
                    pre+'magnitude_spkt_welch_density_coeff_5': magnitude_spkt_welch_density[1][1],
                    pre+'magnitude_spkt_welch_density_coeff_8': magnitude_spkt_welch_density[2][1],
                    pre+'magnitude_percentage_of_reoccurring_datapoints_to_all_datapoints':
                        self.percentage_of_reoccurring_datapoints_to_all_datapoints(data_frame.mag_sum_acc),
                    pre+'magnitude_abs_energy': self.abs_energy(data_frame.mag_sum_acc),
                    pre+'magnitude_fft_aggregated_centroid': self.fft_aggregated(data_frame.mag_sum_acc)[0][1],
                    pre+'magnitude_fft_coefficient_abs_coeff_44': magnitude_fft_coefficient[0][1],
                    pre+'magnitude_fft_coefficient_abs_coeff_63': magnitude_fft_coefficient[1][1],
                    pre+'magnitude_fft_coefficient_abs_coeff_0': magnitude_fft_coefficient[2][1],
                    pre+'magnitude_fft_coefficient_real_coeff_0': magnitude_fft_coefficient[3][1],
                    pre+'magnitude_fft_coefficient_real_coeff_23': magnitude_fft_coefficient[4][1],
                    pre+'magnitude_sum_values': self.sum_values(data_frame.mag_sum_acc)}

        except:
            logging.error("Error on TremorProcessor process, extract features: %s", sys.exc_info()[0])
