"""Tier 1 blocking PR numerical parity suite (Track A public baseline).

Verifies all 5 pipeline stages (ingestion -> preprocessing -> DSP -> features ->
scoring) against the SHA-256 verified golden baseline in
``tests/parity/golden/v1.5.0/`` and records structured ``CheckpointDiff``
telemetry into ``parity_collector`` for automated failure-diff reporting.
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
    compute_reaction_parity,
    compute_result_set_and_updrs_parity,
    compute_tremor_parity,
    compute_voice_and_dual_imf_parity,
)
from tests.parity.fixtures import FIXTURES_DIR
from tests.parity.generate_golden import (
    ACTIVE_BASELINE_VERSION,
    GOLDEN_DIR,
    verify_golden_manifest,
)
from tests.parity.staging import is_cloudupdrs_refusal_file
from tests.parity.tolerances import (
    TIER2_ATOL,
    TIER2_RTOL,
    TIER3_CROSS_ENV_ATOL,
    TIER3_CROSS_ENV_RTOL,
    TIER3_SAME_ENV_ATOL,
    TIER3_SAME_ENV_RTOL,
    assert_tier1_exact,
    assert_tier2_dsp,
    assert_tier3_solver,
    is_same_os_and_blas,
    summarize_array_diff,
)

pytestmark = pytest.mark.parity_pr

V150_GOLDEN_DIR = GOLDEN_DIR / ACTIVE_BASELINE_VERSION


def _has_voice_deps() -> bool:
    for mod in ("librosa", "soundfile", "parselmouth"):
        try:
            __import__(mod)
        except ImportError:
            return False
    return True


@pytest.fixture(scope="module")
def v150_public_golden() -> dict[str, Any]:
    manifest = verify_golden_manifest(V150_GOLDEN_DIR)
    env = json.loads((V150_GOLDEN_DIR / "runtime_env.json").read_text(encoding="utf-8"))
    meta = json.loads((V150_GOLDEN_DIR / "checkpoints_metadata.json").read_text(encoding="utf-8"))
    arrays: dict[str, np.ndarray] = {}
    with np.load(V150_GOLDEN_DIR / "checkpoints_arrays.npz") as npz:
        for k in npz.files:
            arrays[k] = npz[k]
    return {
        "manifest": manifest,
        "env": env,
        "meta": meta,
        "arrays": arrays,
        "same_env": is_same_os_and_blas(env),
    }


def _check_and_record(
    collector,
    actual: Any,
    expected: Any,
    checkpoint: str,
    *,
    tier: str,
    same_env: bool = False,
) -> None:
    if tier == "tier1_exact":
        diff = summarize_array_diff(actual, expected, checkpoint, tier=tier, exact=True)
        collector.add_checkpoint(diff)
        assert_tier1_exact(actual, expected, label=checkpoint)
    elif tier == "tier2_dsp":
        diff = summarize_array_diff(
            actual, expected, checkpoint, tier=tier, rtol=TIER2_RTOL, atol=TIER2_ATOL
        )
        collector.add_checkpoint(diff)
        assert_tier2_dsp(actual, expected, label=checkpoint)
    elif tier == "tier3_solver":
        rtol = TIER3_SAME_ENV_RTOL if same_env else TIER3_CROSS_ENV_RTOL
        atol = TIER3_SAME_ENV_ATOL if same_env else TIER3_CROSS_ENV_ATOL
        diff = summarize_array_diff(actual, expected, checkpoint, tier=tier, rtol=rtol, atol=atol)
        collector.add_checkpoint(diff)
        assert_tier3_solver(actual, expected, label=checkpoint, same_env=same_env)
    else:
        raise ValueError(f"Unknown tier: {tier!r}")


def test_manifest_and_loaders_stage1_parity(v150_public_golden, parity_collector) -> None:
    assert v150_public_golden["manifest"]["baseline_version"] == ACTIVE_BASELINE_VERSION
    assert v150_public_golden["manifest"]["track"] == "public"

    # CloudUPDRS refusal sentinel mirror
    assert is_cloudupdrs_refusal_file(FIXTURES_DIR / "edge_cloudupdrs_refusal.csv") is True

    cur_meta, cur_arrs = compute_loaders_and_edge_cases()
    ref_meta = v150_public_golden["meta"]["loaders"]
    ref_arrs = v150_public_golden["arrays"]

    assert_tier1_exact(
        cur_meta["edge_equal_peaks_interpeak"],
        ref_meta["edge_equal_peaks_interpeak"],
        label="stage1::loaders::edge_equal_peaks_interpeak",
    )

    for case_key, expected_info in ref_meta.items():
        if case_key == "edge_equal_peaks_interpeak":
            continue
        actual_info = cur_meta[case_key]
        assert_tier1_exact(actual_info["shape"], expected_info["shape"], f"stage1::{case_key}::shape")
        assert_tier1_exact(
            actual_info["columns"], expected_info["columns"], f"stage1::{case_key}::columns"
        )
        assert_tier1_exact(
            actual_info["dtypes"], expected_info["dtypes"], f"stage1::{case_key}::dtypes"
        )
        if "duration_ns" in expected_info:
            assert_tier1_exact(
                actual_info["duration_ns"],
                expected_info["duration_ns"],
                f"stage1::{case_key}::duration_ns",
            )
        prefix = f"loader__{case_key}__"
        for arr_key in sorted(k for k in ref_arrs if k.startswith(prefix)):
            if arr_key.endswith("__isnan") or ref_arrs[arr_key].dtype == bool:
                _check_and_record(
                    parity_collector, cur_arrs[arr_key], ref_arrs[arr_key], f"stage1::{arr_key}", tier="tier1_exact"
                )
            else:
                _check_and_record(
                    parity_collector, cur_arrs[arr_key], ref_arrs[arr_key], f"stage1::{arr_key}", tier="tier2_dsp"
                )


def test_tremor_and_bradykinesia_checkpoints_parity(v150_public_golden, parity_collector) -> None:
    cur_meta, cur_arrs = compute_tremor_parity()
    ref_meta = v150_public_golden["meta"]["tremor"]
    ref_arrs = v150_public_golden["arrays"]

    for name in ("cloudupdrs", "mpower"):
        assert_tier1_exact(
            cur_meta[name]["sampling_frequency"],
            ref_meta[name]["sampling_frequency"],
            f"tremor::{name}::stage2_fs",
        )
        assert_tier1_exact(
            cur_meta[name]["feature_names"],
            ref_meta[name]["feature_names"],
            f"tremor::{name}::stage4_feature_names",
        )
        for scalar in ("amp_fft", "freq_fft", "amp_welch", "freq_welch"):
            _check_and_record(
                parity_collector,
                cur_meta[name][scalar],
                ref_meta[name][scalar],
                f"tremor::{name}::stage3_{scalar}",
                tier="tier2_dsp",
            )
        for suffix, stage in [
            ("resampled_msa", "stage2_resampled"),
            ("filtered", "stage2_butterworth"),
            ("fft_abs", "stage3_fft"),
            ("features", "stage4_features"),
        ]:
            k = f"tremor__{name}__{suffix}"
            _check_and_record(
                parity_collector,
                cur_arrs[k],
                ref_arrs[k],
                f"tremor::{name}::{stage}",
                tier="tier2_dsp",
            )

    for scalar in ("amp_fft", "freq_fft", "amp_welch", "freq_welch"):
        _check_and_record(
            parity_collector,
            cur_meta["bradykinesia"][scalar],
            ref_meta["bradykinesia"][scalar],
            f"bradykinesia::stage3_{scalar}",
            tier="tier2_dsp",
        )


def test_finger_tapping_checkpoints_parity(v150_public_golden, parity_collector) -> None:
    cur_meta, cur_arrs = compute_finger_tapping_parity()
    ref_meta = v150_public_golden["meta"]["finger_tapping"]
    ref_arrs = v150_public_golden["arrays"]

    for dataset in ("cloudupdrs", "mpower"):
        assert_tier1_exact(
            cur_meta[dataset]["kinesia_scores"],
            ref_meta[dataset]["kinesia_scores"],
            f"ft::{dataset}::stage3_kinesia_scores",
        )
        assert_tier1_exact(
            cur_meta[dataset]["duration"],
            ref_meta[dataset]["duration"],
            f"ft::{dataset}::stage1_duration",
        )

    assert_tier1_exact(
        cur_meta["cloudupdrs"]["feature_names"],
        ref_meta["cloudupdrs"]["feature_names"],
        "ft::cloudupdrs::stage4_feature_names",
    )
    for k in (
        "ft__cloudupdrs__moving_frequency",
        "ft__cloudupdrs__continuous_frequency",
        "ft__cloudupdrs__features",
    ):
        _check_and_record(
            parity_collector, cur_arrs[k], ref_arrs[k], f"ft::stage4::{k}", tier="tier2_dsp"
        )


def test_legacy_3d_gait_checkpoints_parity(v150_public_golden, parity_collector) -> None:
    cur_meta, cur_arrs = compute_legacy_gait_parity()
    ref_meta = v150_public_golden["meta"]["gait"]["cloudupdrs"]
    actual_meta = cur_meta["cloudupdrs"]
    ref_arrs = v150_public_golden["arrays"]

    assert_tier1_exact(actual_meta["sampling_rate"], ref_meta["sampling_rate"], "gait::stage1_fs")
    assert_tier1_exact(
        actual_meta["number_of_steps"], ref_meta["number_of_steps"], "gait::stage3_n_steps"
    )
    _check_and_record(
        parity_collector,
        cur_arrs["gait__strike_indices"],
        ref_arrs["gait__strike_indices"],
        "gait::stage3_strike_indices",
        tier="tier1_exact",
    )
    _check_and_record(
        parity_collector,
        cur_arrs["gait__freeze_times"],
        ref_arrs["gait__freeze_times"],
        "gait::stage3_freeze_times",
        tier="tier1_exact",
    )

    for arr_key in (
        "gait__resampled_msa",
        "gait__mag_sum_acc",
        "gait__strikes",
        "gait__regularity_symmetry",
        "gait__step_durations",
        "gait__direction",
    ):
        _check_and_record(
            parity_collector, cur_arrs[arr_key], ref_arrs[arr_key], f"gait::{arr_key}", tier="tier2_dsp"
        )

    for scalar in (
        "speed_of_gait",
        "frequency_of_peaks",
        "cadence",
        "velocity",
        "avg_step_length",
        "avg_stride_length",
        "step_regularity",
        "stride_regularity",
        "symmetry",
    ):
        _check_and_record(
            parity_collector,
            actual_meta[scalar],
            ref_meta[scalar],
            f"gait::stage4_{scalar}",
            tier="tier2_dsp",
        )


def test_reaction_checkpoints_parity(v150_public_golden, parity_collector) -> None:
    cur_meta, cur_arrs = compute_reaction_parity()
    ref_meta = v150_public_golden["meta"]["reaction"]
    ref_arrs = v150_public_golden["arrays"]

    for key, expected in ref_meta.items():
        actual = cur_meta[key]
        assert_tier1_exact(
            actual["stage_1_ingestion"]["shape"],
            expected["stage_1_ingestion"]["shape"],
            f"reaction::{key}::stage1_shape",
        )
        assert_tier1_exact(
            actual["stage_4_features"]["status"],
            expected["stage_4_features"]["status"],
            f"reaction::{key}::stage4_status",
        )
        if expected["stage_4_features"]["status"] == "ok":
            arr_key = f"reaction__{key}__stage4_features"
            _check_and_record(
                parity_collector,
                cur_arrs[arr_key],
                ref_arrs[arr_key],
                f"reaction::{key}::stage4_features",
                tier="tier2_dsp",
            )
        else:
            assert_tier1_exact(
                actual["stage_4_features"]["error_type"],
                expected["stage_4_features"]["error_type"],
                f"reaction::{key}::stage4_error_type",
            )


@pytest.mark.skipif(not _has_voice_deps(), reason="Voice optional extras not installed")
def test_voice_and_dual_imf_checkpoints_parity(v150_public_golden, parity_collector) -> None:
    from pdkit.voice_features.native.libeemd import eemd_hook

    cur_meta, cur_arrs = compute_voice_and_dual_imf_parity()
    ref_meta = v150_public_golden["meta"]["voice"]
    ref_arrs = v150_public_golden["arrays"]
    same_env = v150_public_golden["same_env"]
    ref_native_imf = bool(
        v150_public_golden["env"].get("native_extensions", {}).get("libeemd_bin_exists", False)
    )
    cur_native_imf = bool(eemd_hook._USING_NATIVE)
    same_imf_backend = ref_native_imf == cur_native_imf

    for sample_key, expected in ref_meta["samples"].items():
        actual = cur_meta["samples"][sample_key]
        names = expected["feature_names"]
        assert_tier1_exact(
            actual["feature_names"],
            names,
            f"voice::{sample_key}::stage4_feature_names",
        )
        _check_and_record(
            parity_collector,
            cur_arrs[f"voice__{sample_key}__measures__isnan"],
            ref_arrs[f"voice__{sample_key}__measures__isnan"],
            f"voice::{sample_key}::stage4_nan_mask",
            tier="tier1_exact",
        )

        # Partition non-IMF (226 features) vs IMF (6 features, backend-dependent
        # when compiled C/GSL libeemd vs pure-Python EMD-signal differs across OSes)
        non_imf_idx = [i for i, n in enumerate(names) if not n.startswith("IMF->")]
        imf_idx = [i for i, n in enumerate(names) if n.startswith("IMF->")]

        act_m = cur_arrs[f"voice__{sample_key}__measures"]
        exp_m = ref_arrs[f"voice__{sample_key}__measures"]

        _check_and_record(
            parity_collector,
            act_m[non_imf_idx],
            exp_m[non_imf_idx],
            f"voice::{sample_key}::stage4_measures_non_imf",
            tier="tier3_solver",
            same_env=same_env,
        )
        if same_imf_backend:
            _check_and_record(
                parity_collector,
                act_m[imf_idx],
                exp_m[imf_idx],
                f"voice::{sample_key}::stage4_measures_imf",
                tier="tier3_solver",
                same_env=same_env,
            )
        else:
            # Cross-backend (e.g. Windows PyEMD vs Linux/macOS C/GSL): NaN mask is
            # already verified exact above and strict PyEMD parity is verified in dual_imf
            valid_imf = act_m[imf_idx][~np.isnan(act_m[imf_idx])]
            assert np.all(np.isfinite(valid_imf))

        _check_and_record(
            parity_collector,
            cur_arrs[f"voice__{sample_key}__f0"],
            ref_arrs[f"voice__{sample_key}__f0"],
            f"voice::{sample_key}::stage3_f0",
            tier="tier3_solver",
            same_env=same_env,
        )

    # Dual IMF checks (compiled C/GSL + pure-Python EMD-signal)
    if cur_meta["dual_imf"]["native_available"] and ref_meta["dual_imf"]["native_available"]:
        _check_and_record(
            parity_collector,
            cur_arrs["voice__dual_imf__c_gsl_measures"],
            ref_arrs["voice__dual_imf__c_gsl_measures"],
            "voice::dual_imf::c_gsl_measures",
            tier="tier3_solver",
            same_env=same_env,
        )
    if cur_meta["dual_imf"]["pyemd_available"] and ref_meta["dual_imf"]["pyemd_available"]:
        _check_and_record(
            parity_collector,
            cur_arrs["voice__dual_imf__pyemd_measures"],
            ref_arrs["voice__dual_imf__pyemd_measures"],
            "voice::dual_imf::emd_signal_measures",
            tier="tier3_solver",
            same_env=same_env,
        )


def test_result_set_and_updrs_stage5_parity(v150_public_golden, parity_collector) -> None:
    cur_meta, cur_arrs = compute_result_set_and_updrs_parity()
    ref_meta = v150_public_golden["meta"]["result_set_updrs"]
    ref_arrs = v150_public_golden["arrays"]

    assert_tier1_exact(
        cur_meta["test_result_set"]["shape"],
        ref_meta["test_result_set"]["shape"],
        "stage5::trs::shape",
    )
    assert_tier1_exact(
        cur_meta["test_result_set"]["id_values"],
        ref_meta["test_result_set"]["id_values"],
        "stage5::trs::id_values",
    )
    _check_and_record(
        parity_collector,
        cur_arrs["updrs__clinical_pred"],
        ref_arrs["updrs__clinical_pred"],
        "stage5::updrs::clinical_pred",
        tier="tier1_exact",
    )
    _check_and_record(
        parity_collector,
        cur_arrs["updrs__unsupervised_score"],
        ref_arrs["updrs__unsupervised_score"],
        "stage5::updrs::unsupervised_score",
        tier="tier1_exact",
    )
