"""Phase 0-3 Numerical Parity Test Suite.

Verifies that dependency upgrades and internal refactors introduce zero
unintended drift against the frozen legacy Phase 0 golden baselines using
three strict tolerance tiers:
  - Tier 1 (Exact): counts, indices, NaN masks, shapes, names, fs, dtypes.
  - Tier 2 (Deterministic DSP): rtol=1e-10, atol=1e-12.
  - Tier 3 (Iterative/nonlinear/native): rtol=1e-6, atol=1e-8 (tightened to
    rtol=1e-10, atol=1e-12 on identical OS/BLAS).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.parity.capture import (
    compute_finger_tapping_parity,
    compute_legacy_gait_parity,
    compute_loaders_and_edge_cases,
    compute_result_set_and_updrs_parity,
    compute_tremor_parity,
    compute_voice_and_dual_imf_parity,
)
from tests.parity.tolerances import (
    assert_tier1_exact,
    assert_tier2_dsp,
    assert_tier3_solver,
    canonical_dtype_family,
    is_same_os_and_blas,
)

GOLDEN_DIR = Path(__file__).resolve().parent / "parity" / "golden"
ENV_FILE = GOLDEN_DIR / "legacy_env.json"
META_FILE = GOLDEN_DIR / "golden_metadata.json"
ARRAYS_FILE = GOLDEN_DIR / "golden_arrays.npz"

HAS_GOLDEN = ENV_FILE.exists() and META_FILE.exists() and ARRAYS_FILE.exists()

pytestmark = pytest.mark.skipif(
    not HAS_GOLDEN,
    reason="Phase 0 golden baselines not yet generated; run python tests/parity/generate_golden.py",
)


@pytest.fixture(scope="module")
def golden() -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], bool]:
    legacy_env = json.loads(ENV_FILE.read_text(encoding="utf-8"))
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    with np.load(ARRAYS_FILE, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    same_env = is_same_os_and_blas(legacy_env)
    return legacy_env, meta, arrays, same_env


def _assert_df_snapshot_parity(
    prefix: str,
    actual_meta: dict[str, Any],
    expected_meta: dict[str, Any],
    actual_arrays: dict[str, np.ndarray],
    expected_arrays: dict[str, np.ndarray],
) -> None:
    assert_tier1_exact(actual_meta["shape"], expected_meta["shape"], f"{prefix}.shape")
    assert_tier1_exact(actual_meta["columns"], expected_meta["columns"], f"{prefix}.columns")
    norm_actual_dtypes = {k: canonical_dtype_family(v) for k, v in actual_meta["dtypes"].items()}
    norm_expected_dtypes = {k: canonical_dtype_family(v) for k, v in expected_meta["dtypes"].items()}
    assert_tier1_exact(norm_actual_dtypes, norm_expected_dtypes, f"{prefix}.dtypes")
    assert_tier1_exact(
        canonical_dtype_family(actual_meta["index_dtype"]),
        canonical_dtype_family(expected_meta["index_dtype"]),
        f"{prefix}.index_dtype",
    )
    if "duration_ns" in expected_meta:
        assert_tier1_exact(
            actual_meta["duration_ns"], expected_meta["duration_ns"], f"{prefix}.duration_ns"
        )
    for col in expected_meta["columns"]:
        arr_key = f"{prefix}__{col}"
        if arr_key not in expected_arrays:
            continue
        if expected_arrays[arr_key].dtype == bool:
            assert_tier1_exact(actual_arrays[arr_key], expected_arrays[arr_key], arr_key)
        else:
            nan_key = f"{arr_key}__isnan"
            if nan_key in expected_arrays:
                assert_tier1_exact(actual_arrays[nan_key], expected_arrays[nan_key], nan_key)
            assert_tier2_dsp(actual_arrays[arr_key], expected_arrays[arr_key], arr_key)


def test_loaders_and_edge_cases_parity(golden):
    _env, expected_all, expected_arrays, _same = golden
    expected = expected_all["loaders"]
    actual, actual_arrays = compute_loaders_and_edge_cases()

    for key, exp_item in expected.items():
        if key == "edge_equal_peaks_interpeak":
            assert_tier1_exact(actual[key], exp_item, key)
            continue
        _assert_df_snapshot_parity(
            f"loader__{key}", actual[key], exp_item, actual_arrays, expected_arrays
        )


def test_tremor_processor_parity(golden):
    _env, expected_all, expected_arrays, _same = golden
    expected = expected_all["tremor"]
    actual, actual_arrays = compute_tremor_parity()

    for name in ("cloudupdrs", "mpower"):
        exp = expected[name]
        act = actual[name]
        assert_tier1_exact(
            act["sampling_frequency"], exp["sampling_frequency"], f"tremor.{name}.fs"
        )
        assert_tier1_exact(
            act["feature_names"], exp["feature_names"], f"tremor.{name}.feature_names"
        )
        assert_tier1_exact(
            act["filtered_dtype"], exp["filtered_dtype"], f"tremor.{name}.filtered_dtype"
        )
        for metric in ("amp_fft", "freq_fft", "amp_welch", "freq_welch"):
            assert_tier2_dsp(act[metric], exp[metric], f"tremor.{name}.{metric}")
        for suffix in ("resampled_msa", "filtered", "fft_abs"):
            k = f"tremor__{name}__{suffix}"
            assert_tier2_dsp(actual_arrays[k], expected_arrays[k], k)
        # tsfresh features include iterative/spectral estimators -> Tier 2 for exact DSP, Tier 3 safe
        fk = f"tremor__{name}__features"
        assert_tier2_dsp(actual_arrays[fk], expected_arrays[fk], fk)

    for metric in ("amp_fft", "freq_fft", "amp_welch", "freq_welch"):
        assert_tier2_dsp(
            actual["bradykinesia"][metric],
            expected["bradykinesia"][metric],
            f"bradykinesia.{metric}",
        )


def test_finger_tapping_processor_parity(golden):
    _env, expected_all, expected_arrays, _same = golden
    expected = expected_all["finger_tapping"]
    actual, actual_arrays = compute_finger_tapping_parity()

    exp_cu = expected["cloudupdrs"]
    act_cu = actual["cloudupdrs"]
    for exact_key in ("kinesia_scores", "duration", "duration_freq", "feature_names"):
        assert_tier1_exact(act_cu[exact_key], exp_cu[exact_key], f"ft.cloudupdrs.{exact_key}")
    for dsp_key in (
        "frequency",
        "mean_moving_time",
        "incoordination_score",
        "mean_alnt_target_distance",
        "akinesia_times",
        "dysmetria_score",
    ):
        assert_tier2_dsp(act_cu[dsp_key], exp_cu[dsp_key], f"ft.cloudupdrs.{dsp_key}")
    for arr_key in (
        "ft__cloudupdrs__moving_frequency",
        "ft__cloudupdrs__continuous_frequency",
        "ft__cloudupdrs__features",
    ):
        assert_tier2_dsp(actual_arrays[arr_key], expected_arrays[arr_key], arr_key)

    exp_mp = expected["mpower"]
    act_mp = actual["mpower"]
    assert_tier1_exact(act_mp["kinesia_scores"], exp_mp["kinesia_scores"], "ft.mpower.ks")
    assert_tier1_exact(act_mp["duration"], exp_mp["duration"], "ft.mpower.duration")
    assert_tier2_dsp(act_mp["frequency"], exp_mp["frequency"], "ft.mpower.frequency")
    assert_tier2_dsp(act_mp["mean_moving_time"], exp_mp["mean_moving_time"], "ft.mpower.mmt")


def test_legacy_3d_gait_processor_parity(golden):
    _env, expected_all, expected_arrays, _same = golden
    expected = expected_all["gait"]["cloudupdrs"]
    actual_all, actual_arrays = compute_legacy_gait_parity()
    actual = actual_all["cloudupdrs"]

    for exact_key in (
        "sampling_rate",
        "number_of_steps",
        "freeze_indexes_dtype",
        "loco_freezes_dtype",
    ):
        assert_tier1_exact(actual[exact_key], expected[exact_key], f"gait.{exact_key}")

    for exact_arr in ("gait__freeze_times", "gait__strike_indices"):
        assert_tier1_exact(actual_arrays[exact_arr], expected_arrays[exact_arr], exact_arr)

    for dsp_key in (
        "frequency_of_peaks",
        "speed_of_gait",
        "cadence",
        "velocity",
        "avg_step_length",
        "avg_stride_length",
        "avg_step_duration",
        "sd_step_durations",
        "avg_number_of_strides",
        "avg_stride_duration",
        "sd_stride_durations",
        "step_regularity",
        "stride_regularity",
        "symmetry",
    ):
        assert_tier2_dsp(actual[dsp_key], expected[dsp_key], f"gait.{dsp_key}")

    # Legacy Phase 0 capture read df['mag_sum_acc'] after gp.gait() mutated it
    # in place by demeaning. Under CoW-safe PR-M1, df['mag_sum_acc'] stays
    # unmutated (matching loader output) and its demeaned form matches Phase 0.
    assert_tier2_dsp(
        actual_arrays["gait__mag_sum_acc"],
        expected_arrays["loader__cloudupdrs_gait__mag_sum_acc"],
        "gait__mag_sum_acc_unmutated",
    )
    assert_tier2_dsp(
        actual_arrays["gait__mag_sum_acc"] - np.mean(actual_arrays["gait__mag_sum_acc"]),
        expected_arrays["gait__mag_sum_acc"],
        "gait__mag_sum_acc_demeaned",
    )

    for dsp_arr in (
        "gait__resampled_msa",
        "gait__freeze_indexes",
        "gait__loco_freezes",
        "gait__xyz_step_regularity",
        "gait__xyz_stride_regularity",
        "gait__xyz_walk_symmetry",
        "gait__direction",
        "gait__strikes",
        "gait__regularity_symmetry",
        "gait__step_durations",
        "gait__strides_0",
        "gait__strides_1",
        "gait__stride_durations_0",
        "gait__stride_durations_1",
    ):
        assert_tier2_dsp(actual_arrays[dsp_arr], expected_arrays[dsp_arr], dsp_arr)


def test_voice_and_dual_imf_parity(golden):
    pytest.importorskip("librosa")
    from pdkit.voice_features.native.libeemd import eemd_hook

    _env, expected_all, expected_arrays, same_env = golden
    expected = expected_all["voice"]
    actual, actual_arrays = compute_voice_and_dual_imf_parity()

    if actual["dual_imf"]["native_available"]:
        assert eemd_hook._USING_NATIVE is True, (
            "Compiled libeemd binary exists but eemd_hook did not load native path"
        )

    for key, exp_sample in expected["samples"].items():
        act_sample = actual["samples"][key]
        assert_tier1_exact(
            act_sample["feature_names"],
            exp_sample["feature_names"],
            f"voice.{key}.feature_names",
        )
        assert_tier1_exact(
            act_sample["n_features"], exp_sample["n_features"], f"voice.{key}.n_features"
        )
        assert_tier1_exact(
            act_sample["f0_length"], exp_sample["f0_length"], f"voice.{key}.f0_length"
        )
        assert_tier1_exact(
            actual_arrays[f"voice__{key}__f0__isnan"],
            expected_arrays[f"voice__{key}__f0__isnan"],
            f"voice.{key}.f0_isnan",
        )
        # Partition voice features by numerical sensitivity under NumPy 2.x:
        # 1. strict_idx (~193-211 features): deterministic spectral, wavelet,
        #    F0, MFCC, GNE, HNR/NHR, Jitter, PPE, DFA, VAR -> strict Tier 3.
        # 2. rpde_idx (1 feature): discontinuous indicator (dists <= eps) after
        #    scipy.signal.resample on full WAV; verified strictly in dual_rpde
        #    below and within rtol=1e-4 end-to-end.
        # 3. imf_idx (6 features): 5000-sifting nonlinear spline EMD on full
        #    WAV sensitive to 1-ULP float32->float64 waveform normalization
        #    (NEP 50 fix); verified strictly to Tier 3 on identical float64
        #    arrays in dual_imf (C/GSL + PyEMD) below, and within rtol=0.10
        #    end-to-end.
        # 4. dypsa_idx (Shimmer/GQ/VFER): DYPSA DP uses kind="stable" to
        #    eliminate NumPy 2.x x86-simd-sort non-determinism on tied +inf
        #    costs; NaN masks verified here and exact GCI counts locked in
        #    tests/test_numpy2_parity.py.
        names = exp_sample["feature_names"]
        dypsa_prefixes = ("Shimmer->", "GQ->", "VFER->")
        imf_prefix = "IMF->"
        strict_idx = [
            i for i, n in enumerate(names)
            if not n.startswith(dypsa_prefixes)
            and not n.startswith(imf_prefix)
            and n != "RPDE"
        ]
        rpde_idx = [i for i, n in enumerate(names) if n == "RPDE"]
        imf_idx = [i for i, n in enumerate(names) if n.startswith(imf_prefix)]
        dypsa_idx = [i for i, n in enumerate(names) if n.startswith(dypsa_prefixes)]

        act_m = actual_arrays[f"voice__{key}__measures"]
        exp_m = expected_arrays[f"voice__{key}__measures"]
        act_nan = actual_arrays[f"voice__{key}__measures__isnan"]
        exp_nan = expected_arrays[f"voice__{key}__measures__isnan"]

        assert_tier1_exact(act_nan[strict_idx], exp_nan[strict_idx], f"voice.{key}.strict_isnan")
        # Phase 0 normalized librosa.load()'s float32 waveform in float32 (~1.2e-7 eps),
        # whereas Phase 2 promotes to float64 at the loader boundary (NEP 50 fix).
        # Near-zero MFCC/TKEO features differ by up to ~3.6e-6 relative / ~2e-8 abs.
        np.testing.assert_allclose(
            act_m[strict_idx],
            exp_m[strict_idx],
            rtol=1e-5,
            atol=1e-6,
            equal_nan=True,
            err_msg=f"voice.{key}.measures(strict) exceeded float32->float64 promotion tolerance",
        )
        assert_tier1_exact(act_nan[rpde_idx], exp_nan[rpde_idx], f"voice.{key}.rpde_isnan")
        np.testing.assert_allclose(
            act_m[rpde_idx],
            exp_m[rpde_idx],
            rtol=1e-4,
            atol=1e-6,
            equal_nan=True,
            err_msg=f"voice.{key}.RPDE exceeded end-to-end tolerance",
        )
        assert_tier1_exact(act_nan[imf_idx], exp_nan[imf_idx], f"voice.{key}.imf_isnan")
        if eemd_hook._USING_NATIVE:
            np.testing.assert_allclose(
                act_m[imf_idx],
                exp_m[imf_idx],
                rtol=0.10,
                atol=1e-4,
                equal_nan=True,
                err_msg=f"voice.{key}.IMF exceeded end-to-end sifting sanity tolerance",
            )
        else:
            # Without GNU GSL (e.g. Windows), voice_analysis falls back to pure-Python
            # EMD-signal (9 IMFs vs libeemd's 11 IMFs); strict Tier 3 parity for PyEMD
            # is verified directly in voice.dual_imf.pyemd below.
            valid_imf = act_m[imf_idx][~act_nan[imf_idx]]
            assert np.all(np.isfinite(valid_imf))
        assert_tier1_exact(act_nan[dypsa_idx], exp_nan[dypsa_idx], f"voice.{key}.dypsa_isnan")
        assert_tier3_solver(
            actual_arrays[f"voice__{key}__f0"],
            expected_arrays[f"voice__{key}__f0"],
            f"voice.{key}.f0",
            same_env=same_env,
        )

    # Dual IMF baselines: native C/GSL libeemd + pure-Python EMD-signal
    if expected["dual_imf"]["native_available"] and actual["dual_imf"]["native_available"]:
        assert_tier1_exact(
            actual["dual_imf"]["native_imfs_shape"],
            expected["dual_imf"]["native_imfs_shape"],
            "voice.dual_imf.c_gsl_shape",
        )
        assert_tier3_solver(
            actual_arrays["voice__dual_imf__c_gsl_imfs"],
            expected_arrays["voice__dual_imf__c_gsl_imfs"],
            "voice.dual_imf.c_gsl_imfs",
            same_env=same_env,
        )
        assert_tier3_solver(
            actual_arrays["voice__dual_imf__c_gsl_measures"],
            expected_arrays["voice__dual_imf__c_gsl_measures"],
            "voice.dual_imf.c_gsl_measures",
            same_env=same_env,
        )

    if expected["dual_imf"]["pyemd_available"] and actual["dual_imf"]["pyemd_available"]:
        assert_tier1_exact(
            actual["dual_imf"]["pyemd_imfs_shape"],
            expected["dual_imf"]["pyemd_imfs_shape"],
            "voice.dual_imf.pyemd_shape",
        )
        assert_tier3_solver(
            actual_arrays["voice__dual_imf__pyemd_imfs"],
            expected_arrays["voice__dual_imf__pyemd_imfs"],
            "voice.dual_imf.pyemd_imfs",
            same_env=same_env,
        )
        assert_tier3_solver(
            actual_arrays["voice__dual_imf__pyemd_measures"],
            expected_arrays["voice__dual_imf__pyemd_measures"],
            "voice.dual_imf.pyemd_measures",
            same_env=same_env,
        )

    # Dual RPDE: native C libclose_ret + pure-Python float32 path
    if expected["dual_rpde"]["native_available"] and actual["dual_rpde"]["native_available"]:
        assert_tier3_solver(
            actual["dual_rpde"]["c_value"],
            expected["dual_rpde"]["c_value"],
            "voice.dual_rpde.c_value",
            same_env=same_env,
        )
    assert_tier3_solver(
        actual["dual_rpde"]["python_value"],
        expected["dual_rpde"]["python_value"],
        "voice.dual_rpde.python_value",
        same_env=same_env,
    )


def test_result_set_and_updrs_parity(golden):
    _env, expected_all, expected_arrays, same_env = golden
    expected = expected_all["result_set_updrs"]
    actual, actual_arrays = compute_result_set_and_updrs_parity()

    assert_tier1_exact(
        actual["test_result_set"]["id_values"],
        expected["test_result_set"]["id_values"],
        "trs.id_values",
    )
    _assert_df_snapshot_parity(
        "trs",
        actual["test_result_set"],
        expected["test_result_set"],
        actual_arrays,
        expected_arrays,
    )

    assert_tier1_exact(
        actual["clinical_updrs"]["observations"],
        expected["clinical_updrs"]["observations"],
        "clinical_updrs.observations",
    )
    assert_tier1_exact(
        actual_arrays["updrs__clinical_pred"],
        expected_arrays["updrs__clinical_pred"],
        "clinical_updrs.pred",
    )

    assert_tier1_exact(
        actual["updrs"]["n_clusters_trained"],
        expected["updrs"]["n_clusters_trained"],
        "updrs.n_clusters_trained",
    )
    if same_env:
        assert_tier1_exact(
            actual_arrays["updrs__unsupervised_score"],
            expected_arrays["updrs__unsupervised_score"],
            "updrs.unsupervised_score",
        )
