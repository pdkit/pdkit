Feature Reference
=================

Overview of the digital biomarker feature families extracted by PDkit across
motor and speech modalities, including features delegated to external scientific
libraries.

Tremor & Bradykinesia (:class:`~pdkit.tremor_processor.TremorProcessor`)
------------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - Feature / Method
     - Backing Implementation
     - Description
   * - ``amplitude`` (FFT / Welch), ``bradykinesia``
     - :func:`scipy.signal.butter`, :func:`scipy.signal.lfilter`, :func:`scipy.signal.welch`, :func:`scipy.signal.windows.hann`
     - Band-limited tremor/bradykinesia amplitude and dominant frequency in Hz.
   * - ``approximate_entropy``
     - :func:`tsfresh.feature_extraction.feature_calculators.approximate_entropy`
     - Time-series regularity (PDkit defaults: ``m=2, r=0.3``).
   * - ``autocorrelation``
     - :func:`tsfresh.feature_extraction.feature_calculators.autocorrelation`
     - Lagged linear autocorrelation (PDkit default: ``lag=0``).
   * - ``partial_autocorrelation``
     - :func:`tsfresh.feature_extraction.feature_calculators.partial_autocorrelation`
     - Partial autocorrelation at lags ``3, 5, 6`` by default.
   * - ``ratio_value_number_to_time_series_length``
     - :func:`tsfresh.feature_extraction.feature_calculators.ratio_value_number_to_time_series_length`
     - Fraction of unique samples in the signal.
   * - ``change_quantiles``
     - :func:`tsfresh.feature_extraction.feature_calculators.change_quantiles`
     - Aggregated consecutive differences inside a quantile corridor (defaults: ``ql=0.0, qh=0.2, isabs=True, f_agg='mean'``).
   * - ``number_peaks``
     - :func:`tsfresh.feature_extraction.feature_calculators.number_peaks`
     - Count of peaks with support ``n`` (default: ``n=5``).
   * - ``agg_linear_trend``
     - :func:`tsfresh.feature_extraction.feature_calculators.agg_linear_trend`
     - Linear regression statistics over chunked aggregations.
   * - ``spkt_welch_density``
     - :func:`tsfresh.feature_extraction.feature_calculators.spkt_welch_density`
     - Welch PSD estimates at bins ``2, 5, 8`` by default.
   * - ``percentage_of_reoccurring_datapoints_to_all_datapoints``
     - :func:`tsfresh.feature_extraction.feature_calculators.percentage_of_reoccurring_datapoints_to_all_datapoints`
     - Share of data points whose value repeats.
   * - ``abs_energy``
     - :func:`tsfresh.feature_extraction.feature_calculators.abs_energy`
     - Sum of squared sample values.
   * - ``fft_aggregated``
     - :func:`tsfresh.feature_extraction.feature_calculators.fft_aggregated`
     - Spectral centroid, variance, skew, and kurtosis.
   * - ``fft_coefficient``
     - :func:`tsfresh.feature_extraction.feature_calculators.fft_coefficient`
     - Real, imaginary, magnitude, or phase DFT coefficients.

Gait (:class:`~pdkit.gait_processor.GaitProcessor`)
---------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 28 42

   * - Feature Family
     - Backing Implementation
     - Description
   * - ``freeze_of_gait``
     - Native (SciPy FFT / band ratios)
     - Freeze index, freeze timestamps, and locomotion/freeze band power ratios.
   * - ``speed_of_gait``, ``frequency_of_peaks``
     - Native (:func:`pywt.wavedec`, SciPy)
     - Gait speed, stride cadence, and spectral peak frequency.
   * - ``walk_regularity_symmetry``
     - Native (autocorrelation)
     - Step regularity, stride regularity, and walk symmetry indices.

Finger Tapping & Reaction (:class:`~pdkit.finger_tapping_processor.FingerTappingProcessor`, :class:`~pdkit.reaction_processor.ReactionProcessor`)
---------------------------------------------------------------------------------------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 28 42

   * - Feature Family
     - Backing Implementation
     - Description
   * - Kinesia, akinesia, dysmetria, incoordination
     - Native (NumPy / pandas)
     - Tap count, dwell time, target accuracy, and inter-tap interval variability.
   * - Reaction time metrics
     - Native (NumPy / pandas)
     - Stimulus-to-press latency and hit/miss statistics.

Voice (:class:`~pdkit.voice_processor.VoiceProcessor`, :class:`~pdkit.voice_processor.ComprehensiveVoiceProcessor`)
--------------------------------------------------------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 30 44

   * - Feature Family
     - Backing Implementation
     - Description
   * - Praat prosody & shimmer
     - ``parselmouth`` (Praat), ``soundfile``
     - Fundamental frequency statistics (``f0_mean``, ``f0_SD``, quantiles), pulses, periods, and local shimmer.
   * - Jitter & Shimmer (22 measures each)
     - :func:`~pdkit.voice_features.jitter_shimmer.compute_jitter_shimmer`
     - Absolute/relative differences, 3/5/11-point Schoentgen, Baken, and AR-generalized perturbation quotients, dB, CV, and TKEO stats.
   * - HNR & NHR
     - :func:`~pdkit.voice_features.hnr_fun.compute_hnr_fun`
     - Mean and standard deviation of Harmonics-to-Noise (dB) and Noise-to-Harmonics ratios.
   * - Glottis Quotient (GQ)
     - :func:`~pdkit.voice_features.glottis_quotient.compute_glottis_quotient`, :func:`~pdkit.voice_features.dypsa.v_dypsa`
     - Vocal-fold open/closed cycle range and standard deviations from DYPSA GCIs/GOIs.
   * - VFER & GNE
     - :func:`~pdkit.voice_features.vfer_measure.compute_vfer_measure`, :func:`~pdkit.voice_features.gne_measure.compute_gne_measure` (:func:`librosa.lpc`, :func:`scipy.signal.hilbert`)
     - Vocal Fold Excitation Ratio and Glottal-to-Noise Excitation envelope correlation, TKEO, and energy ratios.
   * - MFCCs (static, Δ, ΔΔ)
     - :func:`~pdkit.voice_features.mfcc.melcepst`
     - Log-energy + 13 cepstral coefficients and their first/second temporal derivatives (mean and std).
   * - Wavelet features (``db8``)
     - :func:`~pdkit.voice_features.wavedec_features.compute_wavedec_features` (:func:`pywt.wavedec`)
     - Multi-level detail/approximation energies, Shannon & log-energy entropies, and TKEO statistics on raw and log-transformed F0.
   * - Nonlinear dynamics (PPE, DFA, RPDE)
     - :func:`~pdkit.voice_features.ppe.compute_ppe`, :func:`~pdkit.voice_features.dfa.compute_dfa`, :func:`~pdkit.voice_features.rpde.compute_rpde`
     - Pitch Period Entropy, Detrended Fluctuation Analysis, and Recurrence Period Density Entropy (uses optional native ``libclose_ret`` C library when built).
   * - IMF SNR/NSR ratios
     - :func:`~pdkit.voice_features.imf_measure.compute_imf_measure`
     - Empirical Mode Decomposition energy, TKEO, and entropy ratios (uses optional native ``libeemd`` C library with ``PyEMD`` fallback).
