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
