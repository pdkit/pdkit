"""Phase 2 NumPy 2.x & NEP 50 precision stability verification tests."""

from __future__ import annotations

import numpy as np
import pytest

import pdkit
from pdkit.gait_processor import GaitProcessor
from pdkit.gait_time_series import GaitTimeSeries
from tests.parity.fixtures import DATA_DIR


def test_numpy2_and_modern_tsfresh_runtime():
    """Confirm Phase 2 actually runs on NumPy 2.x and modern tsfresh (>=0.21.2)."""
    np_major = int(np.__version__.split(".")[0])
    assert np_major >= 2, f"Expected NumPy 2.x, got {np.__version__}"

    import tsfresh

    parts = tuple(int(p) for p in tsfresh.__version__.split(".")[:3])
    assert parts >= (0, 21, 2), f"Expected tsfresh>=0.21.2, got {tsfresh.__version__}"


def test_nep50_float32_input_retains_float64_dsp_precision():
    """Ensure NEP 50 does not silently downgrade FFT/filter precision on float32 inputs."""
    ts64 = pdkit.TremorTimeSeries().load(
        str(DATA_DIR / "kinetic_tremor_left_hand.csv"), "cloudupdrs"
    )
    ts32 = ts64.copy()
    for col in ("x", "y", "z", "mag_sum_acc"):
        ts32[col] = ts32[col].astype(np.float32)

    tp = pdkit.TremorProcessor()
    filt32 = tp.filter_signal(tp.resample_signal(ts32))
    assert filt32["filtered_signal"].dtype == np.float64

    fft32 = tp.fft_signal(filt32)
    assert fft32["filtered_signal"].dtype == np.float64
    assert fft32["transformed_signal"].dtype == np.complex128

    amp64, freq64 = tp.amplitude(ts64, "fft")
    amp32, freq32 = tp.amplitude(ts32, "fft")
    # float32 input quantization (~1e-7) must not blow up FFT precision
    np.testing.assert_allclose(amp32, amp64, rtol=1e-5, atol=1e-6)
    assert freq32 == pytest.approx(freq64, rel=1e-12)


def test_nep50_gait_float32_input_promotes_to_float64_internally():
    df64 = GaitTimeSeries().load_data(str(DATA_DIR / "cloudupdrs_gait.csv"), "cloudupdrs")
    df32 = df64.copy()
    for col in ("x", "y", "z", "mag_sum_acc"):
        df32[col] = df32[col].astype(np.float32)

    gp = GaitProcessor(duration=120, distance=90)
    strikes64, idx64 = gp.heel_strikes(df64["x"])
    strikes32, idx32 = gp.heel_strikes(df32["x"])
    np.testing.assert_array_equal(idx32, idx64)
    np.testing.assert_allclose(strikes32, strikes64, rtol=1e-10, atol=1e-12)


def test_nep50_voice_float32_promotes_to_float64():
    """librosa.load returns float32; voice_analysis must promote to float64 under NEP 50."""
    pytest.importorskip("librosa")
    from pdkit.voice_features.voice_analysis_toolbox import voice_analysis

    rng = np.random.default_rng(42)
    fs = 8000
    t = np.arange(fs) / fs
    sig32 = (0.5 * np.sin(2.0 * np.pi * 150.0 * t) + 0.05 * rng.standard_normal(fs)).astype(
        np.float32
    )
    sig64 = sig32.astype(np.float64)

    v32, names32, f0_32 = voice_analysis(sig32, fs=fs)
    v64, names64, f0_64 = voice_analysis(sig64, fs=fs)
    assert names32 == names64
    assert v32.dtype == np.float64
    np.testing.assert_allclose(v32, v64, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(f0_32, f0_64, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_dypsa_stable_sort_gci_counts_deterministic():
    """DYPSA with kind='stable' must produce identical GCI counts across CPUs/Python versions."""
    librosa = pytest.importorskip("librosa")
    from pdkit.voice_features.dypsa import dypsa

    expected_counts = {
        DATA_DIR / "audio" / "hc" / "AH_064F_7AB034C9-72E4-438B-A9B3-AD7FDA1596C5.wav": 565,
        DATA_DIR / "audio" / "hc" / "AH_114S_A89F3548-0B61-4770-B800-2E26AB3908B6.wav": 322,
    }
    for wav_path, expected_gcis in expected_counts.items():
        data, fs = librosa.load(str(wav_path), sr=None)
        data = np.asarray(data, dtype=np.float64)
        data = data - np.mean(data)
        data = data / (np.max(np.abs(data)) + 1e-6)
        gci, goi = dypsa(data, fs)
        assert len(gci) == expected_gcis
        assert len(goi) == expected_gcis
