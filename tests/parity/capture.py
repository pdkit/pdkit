"""Deterministic artifact capture routines for PDkit numerical parity testing.

Every helper returns `(metadata_dict, arrays_dict)` using strictly lossless
types (`float64`, `int64`, `bool` NumPy arrays and JSON-serializable scalars,
names, dtypes, and canonical timestamp durations).
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import pdkit
from pdkit.gait_processor import GaitProcessor
from pdkit.gait_time_series import GaitTimeSeries
from pdkit.utils import compute_interpeak, load_data
from tests.parity.fixtures import (
    DATA_DIR,
    FIXTURES_DIR,
    MPOWER_FT_LEFT_RECT,
    MPOWER_FT_RIGHT_RECT,
)
from tests.parity.tolerances import canonical_dtype_family, current_env_signature

REPO_ROOT = Path(__file__).resolve().parents[2]


def _canonical_duration_ns(index: pd.Index) -> int:
    """Resolution-independent elapsed duration in integer nanoseconds."""
    if len(index) < 2:
        return 0
    delta = pd.Timestamp(index[-1]) - pd.Timestamp(index[0])
    return int(delta / pd.Timedelta(nanoseconds=1))


def _dataframe_snapshot(
    prefix: str, df: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture lossless schema, canonical duration, NaN masks, and float64 columns."""
    meta: dict[str, Any] = {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {col: canonical_dtype_family(df[col].dtype) for col in df.columns},
        "index_dtype": canonical_dtype_family(df.index.dtype),
    }
    if isinstance(df.index, pd.DatetimeIndex):
        dur_ns = _canonical_duration_ns(df.index)
        meta["duration_ns"] = dur_ns
        meta["duration_s"] = dur_ns / 1e9
    if hasattr(df, "sampling_rate"):
        meta["sampling_rate_attr"] = float(df.sampling_rate)

    arrays: dict[str, np.ndarray] = {}
    for col in df.columns:
        ser = df[col]
        if pd.api.types.is_bool_dtype(ser.dtype):
            arrays[f"{prefix}__{col}"] = ser.to_numpy(dtype=bool, copy=True)
        elif pd.api.types.is_numeric_dtype(ser.dtype):
            arr = ser.to_numpy(dtype=np.float64, copy=True)
            arrays[f"{prefix}__{col}"] = arr
            arrays[f"{prefix}__{col}__isnan"] = np.isnan(arr)
    return meta, arrays


def _native_bin_path(stem: str) -> Path:
    sysname = platform.system()
    if sysname == "Windows":
        fname = f"lib{stem}.dll"
    elif sysname == "Darwin":
        fname = f"lib{stem}.dylib"
    else:
        fname = f"lib{stem}.so"
    return Path(pdkit.__file__).resolve().parent / "voice_features" / "_bin" / fname


def capture_environment() -> dict[str, Any]:
    """Snapshot the exact runtime environment (Python, OS, BLAS, pip freeze, C/GSL)."""
    try:
        freeze_out = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True,
            stderr=subprocess.STDOUT,
        )
        pip_freeze = [line.strip() for line in freeze_out.splitlines() if line.strip()]
    except Exception as exc:
        pip_freeze = [f"<pip freeze failed: {exc}>"]

    try:
        blas_cfg: Any = np.__config__.show(mode="dicts")
    except Exception:
        try:
            blas_cfg = {
                k: str(v) for k, v in np.__config__.get_info("blas_opt_info").items()
            }
        except Exception:
            blas_cfg = "unavailable"

    libeemd_bin = _native_bin_path("eemd")
    libclose_ret_bin = _native_bin_path("close_ret")

    def _pkg_ver(mod_name: str) -> str | None:
        try:
            mod = __import__(mod_name)
            return str(getattr(mod, "__version__", "unknown"))
        except Exception:
            return None

    try:
        from pdkit.voice_features.native.libeemd import eemd_hook as _eemd_hook

        pyemd_available = _eemd_hook._PyEMD is not None
    except Exception:
        pyemd_available = False

    return {
        "python_version": sys.version,
        "python_version_info": list(sys.version_info[:3]),
        "platform": platform.platform(),
        "env_signature": current_env_signature(),
        "blas_config": blas_cfg,
        "package_versions": {
            "pdkit": pdkit.__version__,
            "numpy": _pkg_ver("numpy"),
            "pandas": _pkg_ver("pandas"),
            "scipy": _pkg_ver("scipy"),
            "scikit-learn": _pkg_ver("sklearn"),
            "tsfresh": _pkg_ver("tsfresh"),
            "PyWavelets": _pkg_ver("pywt"),
            "librosa": _pkg_ver("librosa"),
            "soundfile": _pkg_ver("soundfile"),
            "parselmouth": _pkg_ver("parselmouth"),
            "PyEMD": _pkg_ver("PyEMD"),
        },
        "native_extensions": {
            "libeemd_bin_exists": libeemd_bin.exists(),
            "libeemd_bin_name": libeemd_bin.name,
            "libclose_ret_bin_exists": libclose_ret_bin.exists(),
            "libclose_ret_bin_name": libclose_ret_bin.name,
            "pyemd_available": pyemd_available,
        },
        "pip_freeze": pip_freeze,
    }


def compute_loaders_and_edge_cases() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture loader outputs across cloudUPDRS, mPower, HopkinsPD, OPDC & edge cases."""
    meta: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    cases: list[tuple[str, str, str, dict[str, Any]]] = [
        ("cloudupdrs_gait", str(DATA_DIR / "cloudupdrs_gait.csv"), "cloudupdrs", {}),
        ("cloudupdrs_tremor", str(DATA_DIR / "kinetic_tremor_left_hand.csv"), "cloudupdrs", {}),
        ("hopkinspd_gait", str(DATA_DIR / "cloudupdrs_gait.csv"), "hopkinsdp", {}),
        ("mpower_tremor", str(DATA_DIR / "mpower_tremor.json"), "mpower", {}),
        ("mpower_gait", str(DATA_DIR / "mpower_gait.json"), "mpower", {}),
        ("cloudupdrs_ft", str(DATA_DIR / "finger_tapping_two_target_right_hand.csv"), "ft_cloudupdrs", {}),
        (
            "mpower_ft",
            str(DATA_DIR / "mpower_finger_tapping.json"),
            "ft_mpower",
            {
                "button_left_rect": MPOWER_FT_LEFT_RECT,
                "button_right_rect": MPOWER_FT_RIGHT_RECT,
            },
        ),
        ("opdc_accel", str(FIXTURES_DIR / "opdc_accel.csv"), "opdc", {}),
        ("opdc_ft", str(FIXTURES_DIR / "opdc_ft.csv"), "ft_opdc", {}),
        ("opdc_react", str(FIXTURES_DIR / "opdc_react.csv"), "opdc_react", {}),
        ("edge_short_bout", str(FIXTURES_DIR / "edge_short_bout.csv"), "cloudupdrs", {}),
        ("edge_missing_samples", str(FIXTURES_DIR / "edge_missing_samples.csv"), "cloudupdrs", {}),
        (
            "edge_irregular_dup_timestamps",
            str(FIXTURES_DIR / "edge_irregular_dup_timestamps.csv"),
            "cloudupdrs",
            {},
        ),
        ("edge_equal_peaks", str(FIXTURES_DIR / "edge_equal_peaks.csv"), "cloudupdrs", {}),
    ]

    for key, fpath, fmt, kwargs in cases:
        df = load_data(fpath, format_file=fmt, **kwargs)
        m, a = _dataframe_snapshot(f"loader__{key}", df)
        meta[key] = m
        arrays.update(a)

    # Tie-breaking probe via compute_interpeak on equal-peak fixture
    df_ties = load_data(str(FIXTURES_DIR / "edge_equal_peaks.csv"), format_file="cloudupdrs")
    meta["edge_equal_peaks_interpeak"] = int(
        compute_interpeak(df_ties["mag_sum_acc"].to_numpy(dtype=np.float64), 100.0)
    )

    return meta, arrays


def compute_tremor_parity() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture TremorProcessor (tremor + bradykinesia + filtered/FFT intermediates + extract_features)."""
    meta: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    tp = pdkit.TremorProcessor()
    for name, fpath, fmt in [
        ("cloudupdrs", str(DATA_DIR / "kinetic_tremor_left_hand.csv"), "cloudupdrs"),
        ("mpower", str(DATA_DIR / "mpower_tremor.json"), "mpower"),
    ]:
        ts = pdkit.TremorTimeSeries().load(fpath, fmt)
        resampled = tp.resample_signal(ts.copy())
        filtered = tp.filter_signal(resampled.copy())
        fft_df = tp.fft_signal(filtered.copy())
        amp_fft, freq_fft = tp.amplitude(ts.copy(), "fft")
        amp_welch, freq_welch = tp.amplitude(ts.copy(), "welch")
        feats = tp.extract_features(ts.copy())
        feat_names = sorted(feats.keys())
        feat_vals = np.array([float(feats[k]) for k in feat_names], dtype=np.float64)

        meta[name] = {
            "sampling_frequency": float(tp.sampling_frequency),
            "amp_fft": float(amp_fft),
            "freq_fft": float(freq_fft),
            "amp_welch": float(amp_welch),
            "freq_welch": float(freq_welch),
            "feature_names": feat_names,
            "filtered_dtype": str(filtered["filtered_signal"].dtype),
        }
        arrays[f"tremor__{name}__resampled_msa"] = resampled["mag_sum_acc"].to_numpy(dtype=np.float64)
        arrays[f"tremor__{name}__filtered"] = filtered["filtered_signal"].to_numpy(dtype=np.float64)
        arrays[f"tremor__{name}__fft_abs"] = np.abs(fft_df["transformed_signal"].to_numpy())
        arrays[f"tremor__{name}__features"] = feat_vals

    # Bradykinesia (0-4 Hz)
    tp_brady = pdkit.TremorProcessor(lower_frequency=0.0, upper_frequency=4.0)
    ts_ps = pdkit.TremorTimeSeries().load(
        str(DATA_DIR / "pronation_supination_left_hand.csv"), "cloudupdrs"
    )
    b_amp_fft, b_freq_fft = tp_brady.bradykinesia(ts_ps.copy(), "fft")
    b_amp_welch, b_freq_welch = tp_brady.bradykinesia(ts_ps.copy(), "welch")
    meta["bradykinesia"] = {
        "amp_fft": float(b_amp_fft),
        "freq_fft": float(b_freq_fft),
        "amp_welch": float(b_amp_welch),
        "freq_welch": float(b_freq_welch),
    }

    return meta, arrays


def compute_finger_tapping_parity() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture FingerTappingProcessor discrete counts, spatial, and temporal features."""
    meta: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    ftp = pdkit.FingerTappingProcessor()
    ts_cu = pdkit.FingerTappingTimeSeries().load(
        str(DATA_DIR / "finger_tapping_two_target_right_hand.csv"), "ft_cloudupdrs"
    )
    freq, dur_freq = ftp.frequency(ts_cu)
    mov_freq, _ = ftp.moving_frequency(ts_cu)
    cont_freq, _ = ftp.continuous_frequency(ts_cu)
    mmt, _ = ftp.mean_moving_time(ts_cu)
    inc_s, _ = ftp.incoordination_score(ts_cu)
    matd, _ = ftp.mean_alnt_target_distance(ts_cu)
    ks, dur_ks = ftp.kinesia_scores(ts_cu)
    at, _ = ftp.akinesia_times(ts_cu)
    ds, _ = ftp.dysmetria_score(ts_cu)
    feats = ftp.extract_features(ts_cu)
    feat_names = sorted(feats.keys())

    meta["cloudupdrs"] = {
        "kinesia_scores": int(ks),
        "duration": int(dur_ks),
        "duration_freq": int(dur_freq),
        "frequency": float(freq),
        "mean_moving_time": float(mmt),
        "incoordination_score": float(inc_s),
        "mean_alnt_target_distance": float(matd),
        "akinesia_times": float(at),
        "dysmetria_score": float(ds),
        "feature_names": feat_names,
    }
    arrays["ft__cloudupdrs__moving_frequency"] = np.asarray(mov_freq, dtype=np.float64)
    arrays["ft__cloudupdrs__continuous_frequency"] = np.asarray(cont_freq, dtype=np.float64)
    arrays["ft__cloudupdrs__features"] = np.array(
        [float(feats[k]) for k in feat_names], dtype=np.float64
    )

    # mPower finger tapping
    ts_mp = pdkit.FingerTappingTimeSeries().load(
        str(DATA_DIR / "mpower_finger_tapping.json"),
        "ft_mpower",
        button_left_rect=MPOWER_FT_LEFT_RECT,
        button_right_rect=MPOWER_FT_RIGHT_RECT,
    )
    mp_ks, mp_dur = ftp.kinesia_scores(ts_mp)
    mp_freq, _ = ftp.frequency(ts_mp)
    mp_mmt, _ = ftp.mean_moving_time(ts_mp)
    meta["mpower"] = {
        "kinesia_scores": int(mp_ks),
        "duration": int(mp_dur),
        "frequency": float(mp_freq),
        "mean_moving_time": float(mp_mmt),
    }

    return meta, arrays


def compute_legacy_gait_parity() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture legacy 3D GaitProcessor resampling, norms, peak/step indices, and summary features."""
    meta: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    gp = GaitProcessor(duration=120, distance=90)
    df = GaitTimeSeries().load_data(str(DATA_DIR / "cloudupdrs_gait.csv"), "cloudupdrs")
    resampled = gp.resample_signal(df.copy())

    freeze_times, freeze_indexes, loco_freezes = gp.freeze_of_gait(df.x)
    freq_peaks = gp.frequency_of_peaks(df.x)
    speed = gp.speed_of_gait(df.mag_sum_acc, wavelet_level=6)
    step_reg_xyz, stride_reg_xyz, walk_sym_xyz = gp.walk_regularity_symmetry(df)
    direction = gp.walk_direction_preheel(df)
    strikes, strike_indices = gp.heel_strikes(df.x)
    gait_reg_sym = gp.gait_regularity_symmetry(df.x)
    the_gait = gp.gait(df.mag_sum_acc)

    meta["cloudupdrs"] = {
        "sampling_rate": float(df.sampling_rate),
        "frequency_of_peaks": float(freq_peaks),
        "speed_of_gait": float(speed),
        "number_of_steps": int(the_gait[0]),
        "cadence": float(the_gait[1]),
        "velocity": float(the_gait[2]),
        "avg_step_length": float(the_gait[3]),
        "avg_stride_length": float(the_gait[4]),
        "avg_step_duration": float(the_gait[6]),
        "sd_step_durations": float(the_gait[7]),
        "avg_number_of_strides": float(the_gait[10]),
        "avg_stride_duration": float(the_gait[11]),
        "sd_stride_durations": float(the_gait[12]),
        "step_regularity": float(the_gait[13]),
        "stride_regularity": float(the_gait[14]),
        "symmetry": float(the_gait[15]),
        "freeze_indexes_dtype": str(freeze_indexes.dtype),
        "loco_freezes_dtype": str(loco_freezes.dtype),
    }
    arrays["gait__resampled_msa"] = resampled["mag_sum_acc"].to_numpy(dtype=np.float64)
    arrays["gait__mag_sum_acc"] = df["mag_sum_acc"].to_numpy(dtype=np.float64)
    arrays["gait__freeze_times"] = np.asarray(freeze_times, dtype=np.int64)
    arrays["gait__freeze_indexes"] = np.asarray(freeze_indexes, dtype=np.float64)
    arrays["gait__loco_freezes"] = np.asarray(loco_freezes, dtype=np.float64)
    arrays["gait__xyz_step_regularity"] = np.asarray(step_reg_xyz, dtype=np.float64)
    arrays["gait__xyz_stride_regularity"] = np.asarray(stride_reg_xyz, dtype=np.float64)
    arrays["gait__xyz_walk_symmetry"] = np.asarray(walk_sym_xyz, dtype=np.float64)
    arrays["gait__direction"] = np.asarray(direction, dtype=np.float64)
    arrays["gait__strikes"] = np.asarray(strikes, dtype=np.float64)
    arrays["gait__strike_indices"] = np.asarray(strike_indices, dtype=np.int64)
    arrays["gait__regularity_symmetry"] = np.asarray(gait_reg_sym, dtype=np.float64)
    arrays["gait__step_durations"] = np.asarray(the_gait[5], dtype=np.float64)
    arrays["gait__strides_0"] = np.asarray(the_gait[8][0], dtype=np.float64)
    arrays["gait__strides_1"] = np.asarray(the_gait[8][1], dtype=np.float64)
    arrays["gait__stride_durations_0"] = np.asarray(the_gait[9][0], dtype=np.float64)
    arrays["gait__stride_durations_1"] = np.asarray(the_gait[9][1], dtype=np.float64)

    return meta, arrays


def compute_voice_and_dual_imf_parity() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture ComprehensiveVoiceProcessor vectors, f0 contours, and dual C/GSL vs Python IMF/RPDE."""
    import librosa
    from pdkit import ComprehensiveVoiceProcessor
    from pdkit.voice_features.imf_measure import compute_imf_measure
    from pdkit.voice_features.native.close_ret import close_ret_hook
    from pdkit.voice_features.native.libeemd import eemd_hook
    from pdkit.voice_features.rpde import compute_rpde

    meta: dict[str, Any] = {"samples": {}}
    arrays: dict[str, np.ndarray] = {}

    wav_cases = [
        ("hc_1", DATA_DIR / "audio" / "hc" / "AH_064F_7AB034C9-72E4-438B-A9B3-AD7FDA1596C5.wav"),
        ("hc_2", DATA_DIR / "audio" / "hc" / "AH_114S_A89F3548-0B61-4770-B800-2E26AB3908B6.wav"),
        ("pd_1", DATA_DIR / "audio" / "pd" / "AH_545616858-3A749CBC-3FEB-4D35-820E-E45C3E5B9B6A.wav"),
        ("pd_2", DATA_DIR / "audio" / "pd" / "AH_545622717-461DFFFE-54AF-42AF-BA78-528BD505D624.wav"),
    ]

    for key, wav_path in wav_cases:
        vp = ComprehensiveVoiceProcessor(str(wav_path))
        measures, names, f0 = vp.extract_voice_analysis_features()
        m_arr = np.asarray(measures, dtype=np.float64)
        f0_arr = np.asarray(f0, dtype=np.float64)
        meta["samples"][key] = {
            "feature_names": list(names),
            "n_features": int(len(names)),
            "f0_length": int(len(f0_arr)),
        }
        arrays[f"voice__{key}__measures"] = m_arr
        arrays[f"voice__{key}__measures__isnan"] = np.isnan(m_arr)
        arrays[f"voice__{key}__f0"] = f0_arr
        arrays[f"voice__{key}__f0__isnan"] = np.isnan(f0_arr)

    # Dual IMF & Dual RPDE on deterministic normalized slice of hc_1
    sig, _fs = librosa.load(str(wav_cases[0][1]), sr=None)
    sig = np.asarray(sig, dtype=np.float64)
    sig = sig - np.mean(sig)
    sig = sig / (np.max(np.abs(sig)) + 1e-6)
    imf_slice = np.ascontiguousarray(sig[:4000], dtype=np.float64)
    rpde_slice = np.ascontiguousarray(sig[:2000], dtype=np.float64)

    # 1. Compiled C/GSL libeemd path
    libeemd_bin = _native_bin_path("eemd")
    meta["dual_imf"] = {"native_available": False, "pyemd_available": False}
    if libeemd_bin.exists():
        native_eemd = eemd_hook._load_native_fast_eemd(str(libeemd_bin))
        orig_fast_eemd = eemd_hook.fast_eemd
        import pdkit.voice_features.imf_measure as imf_mod

        orig_mod_fn = imf_mod.fast_eemd
        try:
            imf_mod.fast_eemd = native_eemd
            imf_raw_c = native_eemd(imf_slice, S_number=15, num_siftings=5000)
            imf_meas_c = compute_imf_measure(imf_slice)
        finally:
            imf_mod.fast_eemd = orig_mod_fn
            eemd_hook.fast_eemd = orig_fast_eemd

        meta["dual_imf"]["native_available"] = True
        meta["dual_imf"]["native_imfs_shape"] = list(imf_raw_c.shape)
        arrays["voice__dual_imf__c_gsl_imfs"] = np.asarray(imf_raw_c, dtype=np.float64)
        arrays["voice__dual_imf__c_gsl_measures"] = np.asarray(imf_meas_c, dtype=np.float64)

    # 2. Pure-Python EMD-signal (PyEMD) path
    if eemd_hook._PyEMD is not None:
        import pdkit.voice_features.imf_measure as imf_mod

        def _pyemd_fn(signal, **kwargs):
            return eemd_hook._PyEMD().emd(np.asarray(signal, dtype=np.float64))

        orig_mod_fn = imf_mod.fast_eemd
        try:
            imf_mod.fast_eemd = _pyemd_fn
            imf_raw_py = _pyemd_fn(imf_slice)
            imf_meas_py = compute_imf_measure(imf_slice)
        finally:
            imf_mod.fast_eemd = orig_mod_fn

        meta["dual_imf"]["pyemd_available"] = True
        meta["dual_imf"]["pyemd_imfs_shape"] = list(imf_raw_py.shape)
        arrays["voice__dual_imf__pyemd_imfs"] = np.asarray(imf_raw_py, dtype=np.float64)
        arrays["voice__dual_imf__pyemd_measures"] = np.asarray(imf_meas_py, dtype=np.float64)

    # Dual RPDE: native C libclose_ret + pure-Python float32 path
    meta["dual_rpde"] = {"native_available": False}
    libclose_ret_bin = _native_bin_path("close_ret")
    if libclose_ret_bin.exists():
        native_cr = close_ret_hook._load_native_close_ret(str(libclose_ret_bin))
        import pdkit.voice_features.rpde as rpde_mod

        orig_cr = rpde_mod.fast_close_ret
        try:
            rpde_mod.fast_close_ret = native_cr
            rpde_c = compute_rpde(rpde_slice, standardize=False, step=1)
        finally:
            rpde_mod.fast_close_ret = orig_cr
        meta["dual_rpde"]["native_available"] = True
        meta["dual_rpde"]["c_value"] = float(rpde_c)

    rpde_py = compute_rpde(rpde_slice, standardize=True, step=2)
    meta["dual_rpde"]["python_value"] = float(rpde_py)

    return meta, arrays


def compute_result_set_and_updrs_parity() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture TestResultSet end-to-end table, Clinical_UPDRS KNN, and UPDRS scoring."""
    meta: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    orig_cwd = os.getcwd()
    try:
        os.chdir(str(REPO_ROOT))
        trs = pdkit.TestResultSet("./tests/data")
        trs.process()
        df = trs.features
    finally:
        os.chdir(orig_cwd)

    sorted_cols = sorted(df.columns)
    df_sorted = df.sort_values(by=["id"]).reset_index(drop=True)[sorted_cols]
    trs_meta, trs_arrays = _dataframe_snapshot("trs", df_sorted)
    trs_meta["id_values"] = [str(v) for v in df_sorted["id"].tolist()]
    meta["test_result_set"] = trs_meta
    arrays.update(trs_arrays)

    # Clinical_UPDRS (deterministic KNN)
    clin = pdkit.Clinical_UPDRS(
        str(DATA_DIR / "classification_clinical.csv"),
        data_frame_file_path=str(DATA_DIR / "cussp_dataframe.csv"),
    )
    cussp_df = pd.read_csv(str(DATA_DIR / "cussp_dataframe.csv"))
    cussp_df = cussp_df.fillna(cussp_df.mean(numeric_only=True)).sort_values(by=["id"])
    probe_row = cussp_df.iloc[[0]]
    clin_pred = clin.predict(probe_row)
    meta["clinical_updrs"] = {
        "probe_id": int(probe_row["id"].iloc[0]),
        "observations": list(clin.observations),
    }
    arrays["updrs__clinical_pred"] = np.asarray(clin_pred, dtype=np.int64)

    # UPDRS deterministic scoring kernel (using seeded clusters + frozen single-score probe)
    np.random.seed(42)
    updrs = pdkit.UPDRS(data_frame_file_path=str(DATA_DIR / "cussp_dataframe.csv"))
    updrs_score = updrs.score(probe_row)
    meta["updrs"] = {
        "probe_id": int(probe_row["id"].iloc[0]),
        "observations": list(updrs.observations),
        "n_clusters_trained": int(len(updrs.clusters)),
    }
    arrays["updrs__unsupervised_score"] = np.asarray(updrs_score, dtype=np.int64)

    return meta, arrays


def compute_all_parity_artifacts() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run every Phase 0 capture group and return merged (metadata, arrays)."""
    sections = {
        "loaders": compute_loaders_and_edge_cases,
        "tremor": compute_tremor_parity,
        "finger_tapping": compute_finger_tapping_parity,
        "gait": compute_legacy_gait_parity,
        "voice": compute_voice_and_dual_imf_parity,
        "result_set_updrs": compute_result_set_and_updrs_parity,
    }
    all_meta: dict[str, Any] = {}
    all_arrays: dict[str, np.ndarray] = {}
    for name, fn in sections.items():
        m, a = fn()
        all_meta[name] = m
        all_arrays.update(a)
    return all_meta, all_arrays


def _safe_float_dict(d: dict[str, Any] | None) -> tuple[list[str], np.ndarray]:
    if not d:
        return [], np.array([], dtype=np.float64)
    names = sorted(d.keys())
    vals = np.array(
        [float(d[k]) if d[k] is not None else float("nan") for k in names],
        dtype=np.float64,
    )
    return names, vals


def compute_reaction_parity() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture ReactionTimeSeries ingestion and ReactionProcessor outputs on Track A."""
    meta: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    rp = pdkit.ReactionProcessor()

    cases = [
        ("opdc_react", FIXTURES_DIR / "opdc_react.csv"),
        ("hopkinspd_2014_react", FIXTURES_DIR / "hopkinspd_2014_react.csv"),
        ("hopkinspd_2018_react", FIXTURES_DIR / "hopkinspd_2018_react.csv"),
        ("synthetic_reaction_clean", FIXTURES_DIR / "synthetic_reaction_clean.csv"),
    ]

    for key, fpath in cases:
        rts = pdkit.ReactionTimeSeries().load(str(fpath), "opdc_react")
        df_meta, df_arrs = _dataframe_snapshot(f"reaction__{key}__stage1_ingestion", rts)
        arrays.update(df_arrs)

        # Probe reaction_times directly to distinguish numeric results vs v1.5.0 exceptions
        entry: dict[str, Any] = {"stage_1_ingestion": df_meta}
        try:
            press_t, raise_t, total_t = rp.reaction_times(rts)
            feats = rp.extract_features(rts)
            fnames, fvals = _safe_float_dict(feats)
            entry["stage_4_features"] = {
                "status": "ok",
                "press_t": float(press_t),
                "raise_t": float(raise_t),
                "total_t": float(total_t),
                "feature_names": fnames,
            }
            arrays[f"reaction__{key}__stage4_features"] = fvals
        except Exception as exc:
            entry["stage_4_features"] = {
                "status": "error",
                "error_type": type(exc).__name__,
                "extract_features_returned": rp.extract_features(rts),
            }
            arrays[f"reaction__{key}__stage4_features"] = np.array([], dtype=np.float64)
        meta[key] = entry

    return meta, arrays


def compute_track_a_checkpoints(
    *,
    include_voice: bool = True,
    sections: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, pd.DataFrame]]:
    """Capture structured 5-stage checkpoints across all public Track A fixtures."""
    from tests.parity.fixtures import generate_raw_fixtures

    if not (FIXTURES_DIR / "synthetic_reaction_clean.csv").exists():
        generate_raw_fixtures(FIXTURES_DIR)

    section_map: dict[str, Any] = {
        "loaders": compute_loaders_and_edge_cases,
        "tremor": compute_tremor_parity,
        "finger_tapping": compute_finger_tapping_parity,
        "gait": compute_legacy_gait_parity,
        "reaction": compute_reaction_parity,
        "result_set_updrs": compute_result_set_and_updrs_parity,
    }
    if include_voice:
        section_map["voice"] = compute_voice_and_dual_imf_parity

    selected = set(section_map.keys()) if sections is None else (set(sections) & set(section_map.keys()))

    all_meta: dict[str, Any] = {}
    all_arrays: dict[str, np.ndarray] = {}
    tables: dict[str, pd.DataFrame] = {}

    for name in sorted(selected):
        m, a = section_map[name]()
        all_meta[name] = m
        all_arrays.update(a)

    # Also capture explicit refusal-sentinel handling & paired 6D OPDC synthetic gait
    if sections is None or "loaders" in selected:
        from tests.parity.staging import is_cloudupdrs_refusal_file

        refusal_path = FIXTURES_DIR / "edge_cloudupdrs_refusal.csv"
        all_meta.setdefault("track_a_edge_mirrors", {})["cloudupdrs_refusal_detected"] = bool(
            is_cloudupdrs_refusal_file(refusal_path)
        )
        acc6 = load_data(str(FIXTURES_DIR / "opdc_gait_accel.csv"), format_file="opdc")
        gyr6 = load_data(str(FIXTURES_DIR / "opdc_gait_gyro.csv"), format_file="opdc")
        m_acc, a_acc = _dataframe_snapshot("loader__opdc_gait_accel", acc6)
        m_gyr, a_gyr = _dataframe_snapshot("loader__opdc_gait_gyro", gyr6)
        all_meta["track_a_edge_mirrors"]["opdc_gait_accel"] = m_acc
        all_meta["track_a_edge_mirrors"]["opdc_gait_gyro"] = m_gyr
        all_arrays.update(a_acc)
        all_arrays.update(a_gyr)

    if "result_set_updrs" in selected:
        # Build lossless tabular summary from TestResultSet output
        orig_cwd = os.getcwd()
        try:
            os.chdir(str(REPO_ROOT))
            trs = pdkit.TestResultSet("./tests/data")
            trs.process()
            df = trs.features
        finally:
            os.chdir(orig_cwd)
        tables["track_a_trs"] = df.sort_values(by=["id"]).reset_index(drop=True)[sorted(df.columns)]

    return all_meta, all_arrays, tables


def _capture_dual_voice_raw(
    raw_path: Path,
    key_prefix: str,
    *,
    max_seconds: float = 2.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Capture dual C/GSL & pure-Python IMF + RPDE checkpoints on a staged .raw voice file."""
    import wave

    from pdkit.voice_features.imf_measure import compute_imf_measure
    from pdkit.voice_features.native.close_ret import close_ret_hook
    from pdkit.voice_features.native.libeemd import eemd_hook
    from pdkit.voice_features.rpde import compute_rpde

    raw_bytes = raw_path.read_bytes()
    samples = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float64)
    sr = 44100
    n_samples = int(min(len(samples), sr * max_seconds))
    # Select the highest-energy contiguous window of length n_samples (deterministic voiced slice)
    if len(samples) > n_samples:
        step = sr // 4
        best_start = 0
        best_energy = -1.0
        for start in range(0, len(samples) - n_samples + 1, step):
            e = float(np.dot(samples[start : start + n_samples], samples[start : start + n_samples]))
            if e > best_energy:
                best_energy = e
                best_start = start
        seg = samples[best_start : best_start + n_samples]
    else:
        best_start = 0
        seg = samples

    # Normalize exactly like voice_analysis_toolbox (float64)
    sig = seg - np.mean(seg)
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig = sig / (peak + 1e-6)
    imf_slice = np.ascontiguousarray(sig[: min(4000, len(sig))], dtype=np.float64)
    rpde_slice = np.ascontiguousarray(sig[: min(2000, len(sig))], dtype=np.float64)

    # Also write a short staged WAV inside raw_path's staged parent for ComprehensiveVoiceProcessor
    wav_path = raw_path.with_suffix(".staged_slice.wav")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(seg, -32768, 32767).astype("<i2").tobytes())

    meta: dict[str, Any] = {
        "raw_total_samples": int(len(samples)),
        "slice_start_sample": int(best_start),
        "slice_samples": int(len(seg)),
        "sample_rate": sr,
    }
    arrays: dict[str, np.ndarray] = {}

    # ComprehensiveVoiceProcessor on staged voiced slice
    from pdkit import ComprehensiveVoiceProcessor

    vp = ComprehensiveVoiceProcessor(str(wav_path))
    measures, names, f0 = vp.extract_voice_analysis_features()
    m_arr = np.asarray(measures, dtype=np.float64)
    f0_arr = np.asarray(f0, dtype=np.float64)
    meta["comprehensive"] = {
        "feature_names": list(names),
        "n_features": int(len(names)),
        "f0_length": int(len(f0_arr)),
    }
    arrays[f"{key_prefix}__measures"] = m_arr
    arrays[f"{key_prefix}__measures__isnan"] = np.isnan(m_arr)
    arrays[f"{key_prefix}__f0"] = f0_arr
    arrays[f"{key_prefix}__f0__isnan"] = np.isnan(f0_arr)

    # Dual IMF (C/GSL + PyEMD)
    libeemd_bin = _native_bin_path("eemd")
    meta["dual_imf"] = {"native_available": False, "pyemd_available": False}
    if libeemd_bin.exists():
        import pdkit.voice_features.imf_measure as imf_mod

        native_eemd = eemd_hook._load_native_fast_eemd(str(libeemd_bin))
        orig_fn = imf_mod.fast_eemd
        try:
            imf_mod.fast_eemd = native_eemd
            imf_meas_c = compute_imf_measure(imf_slice)
        finally:
            imf_mod.fast_eemd = orig_fn
        meta["dual_imf"]["native_available"] = True
        arrays[f"{key_prefix}__imf_c_gsl"] = np.asarray(imf_meas_c, dtype=np.float64)

    if eemd_hook._PyEMD is not None:
        import pdkit.voice_features.imf_measure as imf_mod

        def _pyemd_fn(signal, **kwargs):
            return eemd_hook._PyEMD().emd(np.asarray(signal, dtype=np.float64))

        orig_fn = imf_mod.fast_eemd
        try:
            imf_mod.fast_eemd = _pyemd_fn
            imf_meas_py = compute_imf_measure(imf_slice)
        finally:
            imf_mod.fast_eemd = orig_fn
        meta["dual_imf"]["pyemd_available"] = True
        arrays[f"{key_prefix}__imf_emd_signal"] = np.asarray(imf_meas_py, dtype=np.float64)

    # Dual RPDE
    meta["dual_rpde"] = {"native_available": False}
    libclose_ret_bin = _native_bin_path("close_ret")
    if libclose_ret_bin.exists():
        import pdkit.voice_features.rpde as rpde_mod

        native_cr = close_ret_hook._load_native_close_ret(str(libclose_ret_bin))
        orig_cr = rpde_mod.fast_close_ret
        try:
            rpde_mod.fast_close_ret = native_cr
            meta["dual_rpde"]["c_value"] = float(
                compute_rpde(rpde_slice, standardize=False, step=1)
            )
            meta["dual_rpde"]["native_available"] = True
        finally:
            rpde_mod.fast_close_ret = orig_cr
    meta["dual_rpde"]["python_value"] = float(
        compute_rpde(rpde_slice, standardize=True, step=2)
    )
    return meta, arrays


def _capture_tremor_file(
    fpath: Path,
    fmt: str,
    key_prefix: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    tp = pdkit.TremorProcessor()
    ts = pdkit.TremorTimeSeries().load(str(fpath), fmt)
    if ts is None or ts.empty:
        return {"status": "load_empty"}, {}
    ing_meta, _ = _dataframe_snapshot(f"{key_prefix}__stage1", ts)
    resampled = tp.resample_signal(ts.copy())
    filtered = tp.filter_signal(resampled.copy())
    amp_fft, freq_fft = tp.amplitude(ts.copy(), "fft")
    amp_welch, freq_welch = tp.amplitude(ts.copy(), "welch")
    feats = tp.extract_features(ts.copy())
    fnames, fvals = _safe_float_dict(feats)

    meta = {
        "status": "ok",
        "stage_1_ingestion": {
            "shape": ing_meta["shape"],
            "duration_ns": ing_meta.get("duration_ns", 0),
            "dtypes": ing_meta["dtypes"],
        },
        "stage_2_preprocessing": {
            "sampling_frequency": float(tp.sampling_frequency),
            "filtered_len": int(len(filtered)),
        },
        "stage_3_dsp": {
            "amp_fft": float(amp_fft),
            "freq_fft": float(freq_fft),
            "amp_welch": float(amp_welch),
            "freq_welch": float(freq_welch),
        },
        "stage_4_features": {"feature_names": fnames},
    }
    arrays = {
        f"{key_prefix}__stage2_filtered": filtered["filtered_signal"].to_numpy(dtype=np.float64),
        f"{key_prefix}__stage4_features": fvals,
        f"{key_prefix}__stage4_features__isnan": np.isnan(fvals),
    }
    return meta, arrays


def _capture_ft_file(
    fpath: Path,
    fmt: str,
    key_prefix: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    ftp = pdkit.FingerTappingProcessor()
    ts = pdkit.FingerTappingTimeSeries().load(str(fpath), fmt)
    if ts is None or ts.empty:
        return {"status": "load_empty"}, {}
    ing_meta, _ = _dataframe_snapshot(f"{key_prefix}__stage1", ts)
    ks, dur = ftp.kinesia_scores(ts)
    freq, _ = ftp.frequency(ts)
    feats = ftp.extract_features(ts)
    fnames, fvals = _safe_float_dict(feats)
    meta = {
        "status": "ok",
        "stage_1_ingestion": {
            "shape": ing_meta["shape"],
            "duration_ns": ing_meta.get("duration_ns", 0),
        },
        "stage_3_dsp": {
            "kinesia_scores": int(ks),
            "duration": int(dur),
            "frequency": float(freq),
        },
        "stage_4_features": {"feature_names": fnames},
    }
    arrays = {
        f"{key_prefix}__stage4_features": fvals,
        f"{key_prefix}__stage4_features__isnan": np.isnan(fvals),
    }
    return meta, arrays


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if np.isnan(f) else f


def _capture_gait_file(
    fpath: Path,
    fmt: str,
    key_prefix: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    df = GaitTimeSeries().load_data(str(fpath), fmt)
    if df is None or df.empty:
        return {"status": "load_empty"}, {}
    ing_meta, _ = _dataframe_snapshot(f"{key_prefix}__stage1", df)
    dur_s = max(1.0, ing_meta.get("duration_ns", 0) / 1e9)
    gp = GaitProcessor(duration=dur_s, distance=10.0)
    resampled = gp.resample_signal(df.copy())
    speed = gp.speed_of_gait(df.mag_sum_acc, wavelet_level=6)
    freq_peaks = gp.frequency_of_peaks(df.x)

    heel_strikes_error: str | None = None
    try:
        _strikes, strike_indices = gp.heel_strikes(df.x)
        strike_arr = np.asarray(strike_indices, dtype=np.int64)
    except Exception as exc:
        heel_strikes_error = type(exc).__name__
        strike_arr = np.array([], dtype=np.int64)

    gait_error: str | None = None
    try:
        the_gait = gp.gait(df.mag_sum_acc)
        stage4 = {
            "cadence": _opt_float(the_gait[1]),
            "velocity": _opt_float(the_gait[2]),
            "avg_step_length": _opt_float(the_gait[3]),
            "avg_stride_length": _opt_float(the_gait[4]),
            "avg_step_duration": _opt_float(the_gait[6]),
            "step_regularity": _opt_float(the_gait[13]),
            "stride_regularity": _opt_float(the_gait[14]),
            "symmetry": _opt_float(the_gait[15]),
        }
        num_steps = int(the_gait[0]) if the_gait[0] is not None else 0
    except Exception as exc:
        gait_error = type(exc).__name__
        stage4 = {"error_type": gait_error}
        num_steps = 0

    meta = {
        "status": "ok",
        "stage_1_ingestion": {
            "shape": ing_meta["shape"],
            "duration_ns": ing_meta.get("duration_ns", 0),
            "sampling_rate": float(df.sampling_rate),
        },
        "stage_3_dsp": {
            "speed_of_gait": _opt_float(speed),
            "frequency_of_peaks": _opt_float(freq_peaks),
            "number_of_steps": num_steps,
            "n_strike_indices": int(len(strike_arr)),
            "heel_strikes_error": heel_strikes_error,
            "gait_error": gait_error,
        },
        "stage_4_features": stage4,
    }
    arrays = {
        f"{key_prefix}__stage2_resampled_msa": resampled["mag_sum_acc"].to_numpy(dtype=np.float64),
        f"{key_prefix}__stage3_strike_indices": strike_arr,
    }
    return meta, arrays


def _capture_reaction_file(
    fpath: Path,
    key_prefix: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rp = pdkit.ReactionProcessor()
    rts = pdkit.ReactionTimeSeries().load(str(fpath), "opdc_react")
    if rts is None or rts.empty:
        return {"status": "load_empty"}, {}
    ing_meta, _ = _dataframe_snapshot(f"{key_prefix}__stage1", rts)
    entry: dict[str, Any] = {
        "stage_1_ingestion": {
            "shape": ing_meta["shape"],
            "duration_ns": ing_meta.get("duration_ns", 0),
        }
    }
    try:
        press_t, raise_t, total_t = rp.reaction_times(rts)
        feats = rp.extract_features(rts)
        fnames, fvals = _safe_float_dict(feats)
        entry["status"] = "ok"
        entry["stage_4_features"] = {
            "press_t": float(press_t),
            "raise_t": float(raise_t),
            "total_t": float(total_t),
            "feature_names": fnames,
        }
        return entry, {f"{key_prefix}__stage4_features": fvals}
    except Exception as exc:
        entry["status"] = "error"
        entry["error_type"] = type(exc).__name__
        return entry, {f"{key_prefix}__stage4_features": np.array([], dtype=np.float64)}


def compute_track_b_real_sessions(
    data_root: Path,
    *,
    include_voice: bool = True,
    cohorts: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, pd.DataFrame]]:
    """Capture PII-free 5-stage checkpoints across real cloudUPDRS, OPDC & HopkinsPD sessions.

    Always stages ``data_root`` via :func:`staged_corpus` so the source tree is
    verified byte-for-byte unchanged before and after capture.
    """
    from tests.parity.staging import discover_cohort_sessions, staged_corpus

    meta: dict[str, Any] = {"cohorts": {}}
    arrays: dict[str, np.ndarray] = {}
    tables: dict[str, pd.DataFrame] = {}

    target_cohorts = {"cloudUPDRS", "OPDC", "HopkinsPD"} if cohorts is None else set(cohorts)

    with staged_corpus(data_root, verify_integrity=True) as staged:
        discovered = discover_cohort_sessions(staged.staged_dir)

        for cohort in ("cloudUPDRS", "OPDC", "HopkinsPD"):
            if cohort not in target_cohorts:
                continue
            sessions = discovered.get(cohort, [])
            cohort_meta: dict[str, Any] = {
                "n_sessions": len(sessions),
                "sessions": {},
            }
            summary_rows: list[dict[str, Any]] = []

            for sess in sessions:
                sid = sess.anon_id
                s_meta: dict[str, Any] = {
                    "anomalies": list(sess.anomalies),
                    "modality_counts": {k: len(v) for k, v in sorted(sess.files_by_modality.items())},
                    "checkpoints": {},
                }
                row: dict[str, Any] = {"anon_id": sid, "cohort": cohort}

                if cohort == "cloudUPDRS":
                    if sess.files_by_modality["tremor"]:
                        tm, ta = _capture_tremor_file(
                            sess.files_by_modality["tremor"][0], "cloudupdrs", f"{sid}__tremor_0"
                        )
                        s_meta["checkpoints"]["tremor_0"] = tm
                        arrays.update(ta)
                        if tm.get("status") == "ok":
                            row["tremor_freq_fft"] = tm["stage_3_dsp"]["freq_fft"]
                            row["tremor_amp_fft"] = tm["stage_3_dsp"]["amp_fft"]
                    if sess.files_by_modality["finger_tapping"]:
                        fm, fa = _capture_ft_file(
                            sess.files_by_modality["finger_tapping"][0],
                            "ft_cloudupdrs",
                            f"{sid}__ft_0",
                        )
                        s_meta["checkpoints"]["ft_0"] = fm
                        arrays.update(fa)
                        if fm.get("status") == "ok":
                            row["ft_kinesia_scores"] = fm["stage_3_dsp"]["kinesia_scores"]
                            row["ft_frequency"] = fm["stage_3_dsp"]["frequency"]
                    if sess.files_by_modality["gait_accel"]:
                        gm, ga = _capture_gait_file(
                            sess.files_by_modality["gait_accel"][0],
                            "cloudupdrs",
                            f"{sid}__gait_0",
                        )
                        s_meta["checkpoints"]["gait_0"] = gm
                        arrays.update(ga)
                        if gm.get("status") == "ok":
                            row["gait_speed"] = gm["stage_3_dsp"]["speed_of_gait"]
                            row["gait_steps"] = gm["stage_3_dsp"]["number_of_steps"]
                            row["gait_cadence"] = gm["stage_4_features"].get("cadence")

                elif cohort == "OPDC":
                    if sess.files_by_modality["tremor_accel"]:
                        tm, ta = _capture_tremor_file(
                            sess.files_by_modality["tremor_accel"][0],
                            "opdc",
                            f"{sid}__tremor_accel_0",
                        )
                        s_meta["checkpoints"]["tremor_accel_0"] = tm
                        arrays.update(ta)
                        if tm.get("status") == "ok":
                            row["tremor_freq_fft"] = tm["stage_3_dsp"]["freq_fft"]
                            row["tremor_amp_fft"] = tm["stage_3_dsp"]["amp_fft"]
                    if sess.files_by_modality["gait_accel"]:
                        gm, ga = _capture_gait_file(
                            sess.files_by_modality["gait_accel"][0],
                            "opdc",
                            f"{sid}__gait_accel_0",
                        )
                        s_meta["checkpoints"]["gait_accel_0"] = gm
                        arrays.update(ga)
                        if gm.get("status") == "ok":
                            row["gait_speed"] = gm["stage_3_dsp"]["speed_of_gait"]
                            row["gait_steps"] = gm["stage_3_dsp"]["number_of_steps"]
                            row["gait_cadence"] = gm["stage_4_features"].get("cadence")
                    if sess.files_by_modality["gait_gyro"]:
                        gyr_df = load_data(str(sess.files_by_modality["gait_gyro"][0]), "opdc")
                        gyr_m, gyr_a = _dataframe_snapshot(f"{sid}__gait_gyro_0__stage1", gyr_df)
                        s_meta["checkpoints"]["gait_gyro_0"] = {
                            "shape": gyr_m["shape"],
                            "duration_ns": gyr_m.get("duration_ns", 0),
                        }
                        arrays[f"{sid}__gait_gyro_0__mag"] = gyr_a[
                            f"{sid}__gait_gyro_0__stage1__mag_sum_acc"
                        ]
                    if sess.files_by_modality["finger_tapping"]:
                        fm, fa = _capture_ft_file(
                            sess.files_by_modality["finger_tapping"][0],
                            "ft_opdc",
                            f"{sid}__ft_0",
                        )
                        s_meta["checkpoints"]["ft_0"] = fm
                        arrays.update(fa)
                        if fm.get("status") == "ok":
                            row["ft_kinesia_scores"] = fm["stage_3_dsp"]["kinesia_scores"]
                            row["ft_frequency"] = fm["stage_3_dsp"]["frequency"]
                    if sess.files_by_modality["reaction"]:
                        rm, ra = _capture_reaction_file(
                            sess.files_by_modality["reaction"][-1], f"{sid}__reaction_0"
                        )
                        s_meta["checkpoints"]["reaction_0"] = rm
                        arrays.update(ra)
                        if rm.get("status") == "ok":
                            row["react_press_t"] = rm["stage_4_features"]["press_t"]
                            row["react_raise_t"] = rm["stage_4_features"]["raise_t"]
                            row["react_total_t"] = rm["stage_4_features"]["total_t"]
                    if include_voice and sess.files_by_modality["voice"]:
                        vm, va = _capture_dual_voice_raw(
                            sess.files_by_modality["voice"][-1], f"{sid}__voice_0"
                        )
                        s_meta["checkpoints"]["voice_0"] = vm
                        arrays.update(va)
                        f0_arr = va.get(f"{sid}__voice_0__f0")
                        if f0_arr is not None and f0_arr.size:
                            valid_f0 = f0_arr[np.isfinite(f0_arr) & (f0_arr > 0)]
                            row["voice_f0_mean"] = float(np.mean(valid_f0)) if valid_f0.size else float("nan")

                elif cohort == "HopkinsPD":
                    if sess.files_by_modality["tremor_accel"]:
                        tm, ta = _capture_tremor_file(
                            sess.files_by_modality["tremor_accel"][0],
                            "opdc",
                            f"{sid}__tremor_accel_0",
                        )
                        s_meta["checkpoints"]["tremor_accel_0"] = tm
                        arrays.update(ta)
                        if tm.get("status") == "ok":
                            row["tremor_freq_fft"] = tm["stage_3_dsp"]["freq_fft"]
                    if sess.files_by_modality["gait_accel"]:
                        gm, ga = _capture_gait_file(
                            sess.files_by_modality["gait_accel"][0],
                            "opdc",
                            f"{sid}__gait_accel_0",
                        )
                        s_meta["checkpoints"]["gait_accel_0"] = gm
                        arrays.update(ga)
                        if gm.get("status") == "ok":
                            row["gait_speed"] = gm["stage_3_dsp"]["speed_of_gait"]
                            row["gait_steps"] = gm["stage_3_dsp"]["number_of_steps"]
                    if sess.files_by_modality["finger_tapping"]:
                        fm, fa = _capture_ft_file(
                            sess.files_by_modality["finger_tapping"][0],
                            "ft_opdc",
                            f"{sid}__ft_0",
                        )
                        s_meta["checkpoints"]["ft_0"] = fm
                        arrays.update(fa)
                        if fm.get("status") == "ok":
                            row["ft_kinesia_scores"] = fm["stage_3_dsp"]["kinesia_scores"]
                    if sess.files_by_modality["reaction"]:
                        rm, ra = _capture_reaction_file(
                            sess.files_by_modality["reaction"][0], f"{sid}__reaction_0"
                        )
                        s_meta["checkpoints"]["reaction_0"] = rm
                        arrays.update(ra)
                        if rm.get("status") == "ok":
                            row["react_press_t"] = rm["stage_4_features"]["press_t"]
                    if include_voice and sess.files_by_modality["voice"]:
                        vm, va = _capture_dual_voice_raw(
                            sess.files_by_modality["voice"][0], f"{sid}__voice_0"
                        )
                        s_meta["checkpoints"]["voice_0"] = vm
                        arrays.update(va)
                        f0_arr = va.get(f"{sid}__voice_0__f0")
                        if f0_arr is not None and f0_arr.size:
                            valid_f0 = f0_arr[np.isfinite(f0_arr) & (f0_arr > 0)]
                            row["voice_f0_mean"] = float(np.mean(valid_f0)) if valid_f0.size else float("nan")

                cohort_meta["sessions"][sid] = s_meta
                summary_rows.append(row)

            meta["cohorts"][cohort] = cohort_meta
            if summary_rows:
                tables[f"{cohort.lower()}_features"] = pd.DataFrame(summary_rows)

    return meta, arrays, tables
