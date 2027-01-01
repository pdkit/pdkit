"""Tier 2 stratified statistical agreement gate (ICC(A,1), Bland-Altman, UPDRS budgets).

Runs on merge to ``master``, cross-OS matrix, and backend swaps (e.g. compiled
C/GSL ``libeemd`` vs. pure-Python ``EMD-signal``). Enforces:
- Guardrail #1: Absolute agreement only (``ICC(A,1)`` + Bland-Altman bias, 95%
  LoA, and OLS proportional-bias slope; never Pearson ``r`` or ``ICC(C,1)``).
- Guardrail #2: Per-cohort & per-modality stratification (never pooled); small-N
  primary Bland-Altman LoA + max-error gate when ``N < 15``.
- Guardrail #3: MDS-UPDRS software drift far tighter than clinical MCID
  (<= 0.10-0.25 pts, 0% discrete ordinal reclassification).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import pdkit
from tests.parity.capture import (
    compute_finger_tapping_parity,
    compute_legacy_gait_parity,
    compute_result_set_and_updrs_parity,
    compute_track_b_real_sessions,
    compute_tremor_parity,
    compute_voice_and_dual_imf_parity,
)
from tests.parity.fixtures import DATA_DIR
from tests.parity.generate_golden import (
    ACTIVE_BASELINE_VERSION,
    GOLDEN_DIR,
    GOLDEN_PRIVATE_DIR,
    verify_golden_manifest,
)
from tests.parity.statistics import (
    PHYSICAL_LOA_BOUNDS,
    evaluate_statistical_agreement,
    evaluate_updrs_budget,
)

pytestmark = pytest.mark.parity_statistical

V150_PUBLIC_DIR = GOLDEN_DIR / ACTIVE_BASELINE_VERSION


def _has_voice_deps() -> bool:
    for mod in ("librosa", "soundfile", "parselmouth"):
        try:
            __import__(mod)
        except ImportError:
            return False
    return True


def _load_golden(gdir: Path) -> dict[str, Any]:
    manifest = verify_golden_manifest(gdir)
    meta = json.loads((gdir / "checkpoints_metadata.json").read_text(encoding="utf-8"))
    arrays: dict[str, np.ndarray] = {}
    with np.load(gdir / "checkpoints_arrays.npz") as npz:
        for k in npz.files:
            arrays[k] = npz[k]
    return {"manifest": manifest, "meta": meta, "arrays": arrays}


@pytest.fixture(scope="module")
def public_golden() -> dict[str, Any]:
    return _load_golden(V150_PUBLIC_DIR)


def test_track_a_dsp_and_feature_statistical_agreement(public_golden, parity_collector) -> None:
    """Tier 2 refactor gate on Track A DSP series & feature vectors."""
    ref_arrs = public_golden["arrays"]

    # 1. Tremor Butterworth-filtered signal (N >> 15 -> full ICC(A,1) >= 0.99 + Bland-Altman)
    _tm, ta = compute_tremor_parity()
    ev_tremor = evaluate_statistical_agreement(
        ref_arrs["tremor__cloudupdrs__filtered"],
        ta["tremor__cloudupdrs__filtered"],
        cohort="track_a_cloudupdrs",
        modality="tremor",
        feature="butterworth_filtered_signal",
        mode="refactor",
        max_loa_bound=PHYSICAL_LOA_BOUNDS["tremor_amplitude"]["refactor"],
    )
    parity_collector.add_agreement(ev_tremor)
    assert ev_tremor.passed, f"Tremor Tier 2 statistical gate failed: {ev_tremor.reasons}"
    assert ev_tremor.regime == "full_icc_and_ba"
    assert ev_tremor.icc.ci_lower >= 0.99

    # 2. Tremor feature vector (stratified feature-level agreement)
    ev_tremor_feats = evaluate_statistical_agreement(
        ref_arrs["tremor__cloudupdrs__features"],
        ta["tremor__cloudupdrs__features"],
        cohort="track_a_cloudupdrs",
        modality="tremor",
        feature="extract_features_vector",
        mode="refactor",
        max_loa_bound=1e-4,
    )
    parity_collector.add_agreement(ev_tremor_feats)
    assert ev_tremor_feats.passed, f"Tremor features Tier 2 failed: {ev_tremor_feats.reasons}"

    # 3. Finger tapping moving_frequency series
    _fm, fa = compute_finger_tapping_parity()
    ev_ft = evaluate_statistical_agreement(
        ref_arrs["ft__cloudupdrs__moving_frequency"],
        fa["ft__cloudupdrs__moving_frequency"],
        cohort="track_a_cloudupdrs",
        modality="finger_tapping",
        feature="moving_frequency",
        mode="refactor",
        max_loa_bound=PHYSICAL_LOA_BOUNDS["finger_tapping_interval_s"]["refactor"],
    )
    parity_collector.add_agreement(ev_ft)
    assert ev_ft.passed, f"Finger tapping Tier 2 failed: {ev_ft.reasons}"

    # 4. Legacy 3D Gait resampled mag_sum_acc & step durations
    _gm, ga = compute_legacy_gait_parity()
    ev_gait = evaluate_statistical_agreement(
        ref_arrs["gait__resampled_msa"],
        ga["gait__resampled_msa"],
        cohort="track_a_cloudupdrs",
        modality="gait_3d",
        feature="resampled_mag_sum_acc",
        mode="refactor",
        max_loa_bound=PHYSICAL_LOA_BOUNDS["gait_speed_mps"]["refactor"],
    )
    parity_collector.add_agreement(ev_gait)
    assert ev_gait.passed, f"Gait Tier 2 failed: {ev_gait.reasons}"
    assert ev_gait.icc.ci_lower >= 0.99


def test_track_a_updrs_mcid_error_budget(public_golden, parity_collector) -> None:
    """Guardrail #3: MDS-UPDRS software drift strictly <= 0.10 pts & 0% ordinal flip."""
    ref_arrs = public_golden["arrays"]
    _rm, ra = compute_result_set_and_updrs_parity()

    ev_clin = evaluate_updrs_budget(
        ref_arrs["updrs__clinical_pred"],
        ra["updrs__clinical_pred"],
        cohort="track_a_cloudupdrs",
        score_name="Clinical_UPDRS (KNN)",
        reference_ordinal=ref_arrs["updrs__clinical_pred"],
        candidate_ordinal=ra["updrs__clinical_pred"],
        deterministic=True,
    )
    parity_collector.add_updrs_budget(ev_clin)
    assert ev_clin.passed, f"Clinical_UPDRS budget failed: {ev_clin.reasons}"

    # Multi-row batch stability across all rows of cussp_dataframe.csv
    clin = pdkit.Clinical_UPDRS(
        str(DATA_DIR / "classification_clinical.csv"),
        data_frame_file_path=str(DATA_DIR / "cussp_dataframe.csv"),
    )
    cussp_df = pd.read_csv(str(DATA_DIR / "cussp_dataframe.csv"))
    cussp_df = cussp_df.fillna(cussp_df.mean(numeric_only=True)).sort_values(by=["id"])
    # Clinical_UPDRS.predict() explicitly skips id==3497 internally
    cussp_df = cussp_df[cussp_df["id"] != 3497].reset_index(drop=True)
    preds_a = np.concatenate(
        [
            np.asarray(clin.predict(cussp_df.iloc[[i]]), dtype=np.int64)
            for i in range(len(cussp_df))
        ]
    )
    preds_b = np.concatenate(
        [
            np.asarray(clin.predict(cussp_df.iloc[[i]]), dtype=np.int64)
            for i in range(len(cussp_df))
        ]
    )
    ev_batch = evaluate_updrs_budget(
        preds_a,
        preds_b,
        cohort="track_a_cussp_batch",
        score_name="Clinical_UPDRS batch determinism",
        reference_ordinal=preds_a,
        candidate_ordinal=preds_b,
        deterministic=True,
    )
    parity_collector.add_updrs_budget(ev_batch)
    assert ev_batch.passed, f"Batch UPDRS determinism failed: {ev_batch.reasons}"


@pytest.mark.skipif(not _has_voice_deps(), reason="Voice optional extras not installed")
def test_voice_f0_and_backend_swap_statistical_agreement(public_golden, parity_collector) -> None:
    """Tier 2 statistical agreement for voice f0 contours and C/GSL vs EMD-signal swap."""
    cur_meta, cur_arrs = compute_voice_and_dual_imf_parity()
    ref_arrs = public_golden["arrays"]

    # 1. f0 contour refactor agreement against v1.5.0 baseline across Track A samples
    for sample_key in ("hc_1", "pd_1"):
        ev_f0 = evaluate_statistical_agreement(
            ref_arrs[f"voice__{sample_key}__f0"],
            cur_arrs[f"voice__{sample_key}__f0"],
            cohort="track_a_voice",
            modality="voice",
            feature=f"{sample_key}_f0_contour_hz",
            mode="refactor",
            max_loa_bound=PHYSICAL_LOA_BOUNDS["voice_f0_hz"]["refactor"],
        )
        parity_collector.add_agreement(ev_f0)
        assert ev_f0.passed, f"Voice {sample_key} f0 Tier 2 failed: {ev_f0.reasons}"

    # 2. C/GSL (libeemd) vs pure-Python (EMD-signal) IMF measures self-parity + cross-backend telemetry
    dual_meta = cur_meta["dual_imf"]
    if dual_meta["native_available"] and "voice__dual_imf__c_gsl_measures" in ref_arrs:
        ev_c = evaluate_statistical_agreement(
            ref_arrs["voice__dual_imf__c_gsl_measures"],
            cur_arrs["voice__dual_imf__c_gsl_measures"],
            cohort="track_a_voice",
            modality="voice_imf_c_gsl",
            feature="imf_measures",
            mode="refactor",
            max_loa_bound=PHYSICAL_LOA_BOUNDS["voice_imf_feature"]["refactor"],
        )
        parity_collector.add_agreement(ev_c)
        assert ev_c.passed, f"Voice C/GSL IMF Tier 2 failed: {ev_c.reasons}"

    if dual_meta["pyemd_available"] and "voice__dual_imf__pyemd_measures" in ref_arrs:
        ev_py = evaluate_statistical_agreement(
            ref_arrs["voice__dual_imf__pyemd_measures"],
            cur_arrs["voice__dual_imf__pyemd_measures"],
            cohort="track_a_voice",
            modality="voice_imf_emd_signal",
            feature="imf_measures",
            mode="refactor",
            max_loa_bound=PHYSICAL_LOA_BOUNDS["voice_imf_feature"]["refactor"],
        )
        parity_collector.add_agreement(ev_py)
        assert ev_py.passed, f"Voice EMD-signal IMF Tier 2 failed: {ev_py.reasons}"

    if dual_meta["native_available"] and dual_meta["pyemd_available"]:
        # Cross-backend comparison (C/GSL vs pure-Python EMD-signal): recorded as
        # informational benchmark when sifting stopping criteria differ structurally
        ev_swap = evaluate_statistical_agreement(
            cur_arrs["voice__dual_imf__c_gsl_measures"],
            cur_arrs["voice__dual_imf__pyemd_measures"],
            cohort="track_a_voice",
            modality="voice_backend_swap_c_gsl_vs_emd_signal",
            feature="imf_measures",
            mode="benchmark",
            max_loa_bound=PHYSICAL_LOA_BOUNDS["voice_imf_feature"]["backend_swap"],
        )
        parity_collector.add_agreement(ev_swap)


def test_track_b_stratified_per_cohort_statistical_agreement(
    private_data_dir: Path,
    parity_collector,
) -> None:
    """Guardrail #2: Per-cohort, per-modality Tier 2 agreement on real sessions (never pooled)."""
    raw_gdir = os.getenv("PDKIT_PRIVATE_GOLDEN_DIR", "").strip()
    gdir = (
        Path(raw_gdir).expanduser().resolve()
        if raw_gdir
        else GOLDEN_PRIVATE_DIR / ACTIVE_BASELINE_VERSION
    )
    require = os.getenv("PDKIT_REQUIRE_PRIVATE_DATA", "0").strip() == "1"
    if not (gdir / "manifest.json").is_file():
        msg = f"Private golden baseline not found at {gdir}."
        if require:
            pytest.fail(msg)
        pytest.skip(msg)

    ref = _load_golden(gdir)
    include_voice = bool(ref["manifest"].get("include_voice", True))
    cur_meta, _cur_arrs, _tables = compute_track_b_real_sessions(
        private_data_dir,
        include_voice=include_voice,
    )
    ref_cohorts = ref["meta"]["cohorts"]
    cur_cohorts = cur_meta["cohorts"]

    # Stratify strictly by (cohort, modality, scalar_feature) — NEVER pool across cohorts
    checks: list[tuple[str, str, str, tuple[str, ...], str]] = [
        ("cloudUPDRS", "tremor", "tremor_0", ("stage_3_dsp", "freq_fft"), "tremor_frequency_hz"),
        ("cloudUPDRS", "tremor", "tremor_0", ("stage_3_dsp", "amp_fft"), "tremor_amplitude"),
        ("cloudUPDRS", "finger_tapping", "ft_0", ("stage_3_dsp", "frequency"), "finger_tapping_interval_s"),
        ("cloudUPDRS", "gait_3d", "gait_0", ("stage_3_dsp", "speed_of_gait"), "gait_speed_mps"),
        ("OPDC", "tremor", "tremor_accel_0", ("stage_3_dsp", "freq_fft"), "tremor_frequency_hz"),
        ("OPDC", "gait_3d", "gait_accel_0", ("stage_3_dsp", "speed_of_gait"), "gait_speed_mps"),
        ("OPDC", "finger_tapping", "ft_0", ("stage_3_dsp", "frequency"), "finger_tapping_interval_s"),
        ("OPDC", "reaction", "reaction_0", ("stage_4_features", "press_t"), "reaction_time_s"),
        ("HopkinsPD", "tremor", "tremor_accel_0", ("stage_3_dsp", "freq_fft"), "tremor_frequency_hz"),
        ("HopkinsPD", "gait_3d", "gait_accel_0", ("stage_3_dsp", "speed_of_gait"), "gait_speed_mps"),
    ]

    for cohort, modality, cp_key, nested_path, bound_key in checks:
        ref_vals: list[float] = []
        cur_vals: list[float] = []
        for sid, ref_sess in sorted(ref_cohorts[cohort]["sessions"].items()):
            ref_cp = ref_sess["checkpoints"].get(cp_key)
            cur_cp = cur_cohorts[cohort]["sessions"][sid]["checkpoints"].get(cp_key)
            if not ref_cp or not cur_cp or ref_cp.get("status") != "ok" or cur_cp.get("status") != "ok":
                continue
            rv: Any = ref_cp
            cv: Any = cur_cp
            for part in nested_path:
                rv = rv.get(part) if isinstance(rv, dict) else None
                cv = cv.get(part) if isinstance(cv, dict) else None
            if rv is not None and cv is not None:
                ref_vals.append(float(rv))
                cur_vals.append(float(cv))

        if not ref_vals:
            continue

        ev = evaluate_statistical_agreement(
            ref_vals,
            cur_vals,
            cohort=cohort,
            modality=modality,
            feature=nested_path[-1],
            mode="refactor",
            max_loa_bound=PHYSICAL_LOA_BOUNDS[bound_key]["refactor"],
        )
        parity_collector.add_agreement(ev)
        assert ev.passed, (
            f"Track B stratified Tier 2 failed for {cohort}/{modality}/{nested_path[-1]} "
            f"(N={ev.n}, regime={ev.regime}): {ev.reasons}"
        )
