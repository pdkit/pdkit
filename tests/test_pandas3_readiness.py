"""Phase 1 staging tests: Pandas 3.0 CoW, datetime64[us] resolution, string dtype & validation."""

from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd
import pytest

import pdkit
from pdkit.gait_processor import GaitProcessor
from pdkit.gait_time_series import GaitTimeSeries
from pdkit.processor import Processor
from pdkit.utils import BellmanKSegment, get_sampling_rate_from_timestamp
from pdkit.validation import DataFrameValidator, FloatColumnValidator
from tests.parity.fixtures import DATA_DIR


def test_internal_validator_rejects_invalid_and_accepts_valid():
    class _Schema(DataFrameValidator):
        column_num = 2
        row_num = 3
        a = FloatColumnValidator("a", min_value=0.0, max_value=10.0)
        b = FloatColumnValidator("b", min_value=-5.0, max_value=5.0)

    v = _Schema()
    good = pd.DataFrame({"a": [0.0, 5.0, 10.0], "b": [-1.0, 0.0, 1.0]})
    assert v.is_valid(good) is True
    assert v.is_valid(None) is False
    assert v.is_valid(good.iloc[:2]) is False  # wrong row_num
    assert v.is_valid(good.assign(c=1.0)) is False  # wrong column_num

    bad_range = pd.DataFrame({"a": [0.0, 11.0, 10.0], "b": [0.0, 0.0, 0.0]})
    assert v.is_valid(bad_range) is False

    bad_nan = pd.DataFrame({"a": [0.0, np.nan, 10.0], "b": [0.0, 0.0, 0.0]})
    assert v.is_valid(bad_nan) is False

    bad_str = pd.DataFrame({"a": ["x", "y", "z"], "b": [0.0, 0.0, 0.0]})
    assert v.is_valid(bad_str) is False


def test_copy_on_write_strict_mode_no_readonly_or_chained_assignment_errors():
    """Simulate Pandas 3.0 mandatory Copy-on-Write (read-only views & no chained assignment)."""
    pd_major = int(pd.__version__.split(".")[0])
    cow_ctx = (
        contextlib.nullcontext()
        if pd_major >= 3
        else pd.option_context("mode.copy_on_write", True)
    )
    with cow_ctx:
        # GaitProcessor.heel_strikes & walk_direction_preheel previously mutated x.values in place
        df_gait = GaitTimeSeries().load_data(str(DATA_DIR / "cloudupdrs_gait.csv"), "cloudupdrs")
        gp = GaitProcessor(duration=120, distance=90)
        strikes, strike_idx = gp.heel_strikes(df_gait["x"])
        assert len(strikes) == len(strike_idx) and len(strikes) > 0
        direction = gp.walk_direction_preheel(df_gait)
        assert direction.shape == (3,)
        seg_df = gp.add_manual_segmentation_to_data_frame(df_gait, {"walk": [(0, 10)]})
        assert "segmentation" in seg_df.columns
        assert "segmentation" not in df_gait.columns

        # Processor.filter_data_frame(centre=True) previously used chained assignment
        proc = Processor()
        df_with_anno = df_gait.iloc[:200].copy()
        df_with_anno["anno"] = 1
        filtered = proc.filter_data_frame(df_with_anno, centre=True, keep_cols=["anno"])
        assert filtered is not None
        assert filtered.shape == df_with_anno.shape

        # TremorProcessor & FingerTappingProcessor under strict CoW
        ts_tr = pdkit.TremorTimeSeries().load(
            str(DATA_DIR / "kinetic_tremor_left_hand.csv"), "cloudupdrs"
        )
        tp = pdkit.TremorProcessor()
        amp, freq = tp.amplitude(ts_tr, "fft")
        assert np.isfinite(amp) and np.isfinite(freq)
        assert "filtered_signal" not in ts_tr.columns

        ts_ft = pdkit.FingerTappingTimeSeries().load(
            str(DATA_DIR / "finger_tapping_two_target_right_hand.csv"), "ft_cloudupdrs"
        )
        ftp = pdkit.FingerTappingProcessor()
        ks, dur = ftp.kinesia_scores(ts_ft)
        assert ks == 204 and dur > 0


def test_datetime64_us_resolution_parity_no_1000x_drift():
    """Verify Pandas 3.0 default datetime64[us] produces identical results to datetime64[ns]."""
    ts_ns = pdkit.TremorTimeSeries().load(
        str(DATA_DIR / "kinetic_tremor_left_hand.csv"), "cloudupdrs"
    )
    ts_us = ts_ns.copy()
    ts_us.index = ts_us.index.as_unit("us")
    assert str(ts_us.index.dtype) == "datetime64[us]"

    tp = pdkit.TremorProcessor()
    amp_ns, freq_ns = tp.amplitude(ts_ns, "fft")
    amp_us, freq_us = tp.amplitude(ts_us, "fft")
    np.testing.assert_allclose([amp_us, freq_us], [amp_ns, freq_ns], rtol=1e-10, atol=1e-12)

    # Processor.cut_data_frame & resample_signal & get_sampling_rate_from_timestamp
    df_ns = GaitTimeSeries().load_data(str(DATA_DIR / "cloudupdrs_gait.csv"), "cloudupdrs")
    df_us = df_ns.copy()
    df_us.index = df_us.index.as_unit("us")

    assert get_sampling_rate_from_timestamp(df_us) == pytest.approx(
        get_sampling_rate_from_timestamp(df_ns), rel=1e-12
    )

    gp = GaitProcessor()
    cut_ns = gp.cut_data_frame(df_ns, 10, 210)
    cut_us = gp.cut_data_frame(df_us, 10, 210)
    dur_ns = (cut_ns.index[-1] - cut_ns.index[0]) / pd.Timedelta("1s")
    dur_us = (cut_us.index[-1] - cut_us.index[0]) / pd.Timedelta("1s")
    assert dur_us == pytest.approx(dur_ns, rel=1e-6, abs=1e-6)

    res_ns = gp.resample_signal(df_ns)
    res_us = gp.resample_signal(df_us)
    assert len(res_us) == len(res_ns)
    np.testing.assert_allclose(
        res_us["mag_sum_acc"].to_numpy(),
        res_ns["mag_sum_acc"].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )


def test_bellman_k_segment_without_np_matrix_or_np_int():
    x = np.array([1.0, 1.1, 0.9, 1.0, 5.0, 5.1, 4.9, 5.0], dtype=np.float64)
    labels = BellmanKSegment(x, 2)
    assert labels.shape == (8,)
    np.testing.assert_array_equal(labels, np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64))
