"""Unit tests for MIT-clean Tier 2/3 statistical agreement & MCID budget engine."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from tests.parity.statistics import (
    HARD_CEILING_UPDRS_PART_III_MAX_DRIFT,
    compute_bland_altman,
    compute_icc_a1,
    compute_icc_a1_matrix,
    evaluate_statistical_agreement,
    evaluate_updrs_budget,
)

pytestmark = pytest.mark.unit


def test_icc_a1_matches_shrout_fleiss_1979_table2() -> None:
    """Verify ICC(A,1) point estimate, mean squares, and 95% CI against textbook data.

    Shrout & Fleiss (1979), Table 2 (n=6 targets, k=4 judges):
    MS_R = 11.241667, MS_C = 32.486111, MS_E = 1.019444, ICC(2,1) = 0.289764.
    Published R ``irr::icc(model='twoway', type='agreement', unit='single')`` 95% CI:
    [0.0189, 0.7611].
    """
    sf_table2 = np.array(
        [
            [9, 2, 5, 8],
            [6, 1, 3, 2],
            [8, 4, 6, 8],
            [7, 1, 2, 6],
            [10, 5, 6, 9],
            [6, 2, 4, 7],
        ],
        dtype=np.float64,
    )
    res = compute_icc_a1_matrix(sf_table2, alpha=0.05)
    assert res.n == 6
    assert res.k == 4
    assert res.status == "small_n_advisory"
    assert res.ms_rows == pytest.approx(11.2416666667, rel=1e-6)
    assert res.ms_cols == pytest.approx(32.4861111111, rel=1e-6)
    assert res.ms_error == pytest.approx(1.0194444444, rel=1e-6)
    assert res.icc == pytest.approx(0.2897637795, abs=1e-6)
    assert res.ci_lower == pytest.approx(0.0189, abs=1e-3)
    assert res.ci_upper == pytest.approx(0.7611, abs=1e-3)


def test_icc_a1_exact_identical_and_insufficient_n() -> None:
    x = np.linspace(1.0, 20.0, 20)
    res = compute_icc_a1(x, x.copy())
    assert res.icc == 1.0
    assert res.ci_lower == 1.0
    assert res.ci_upper == 1.0
    assert res.status == "exact_identical"

    tiny = compute_icc_a1([1.0, 2.0], [1.0, 2.0])
    assert tiny.n == 2
    assert tiny.status == "insufficient_n"
    assert math.isnan(tiny.icc)


def test_guardrail1_constant_offset_and_1000x_scaling_fail_even_with_pearson_r_1() -> None:
    """Guardrail #1: Pearson r == 1.0 MUST NOT hide additive offsets or 1,000x unit shifts."""
    rng = np.random.default_rng(42)
    x = rng.normal(loc=5.0, scale=1.0, size=25)

    # Case A: Constant additive offset (+2.5)
    y_offset = x + 2.5
    assert stats.pearsonr(x, y_offset).statistic == pytest.approx(1.0, abs=1e-12)
    eval_offset = evaluate_statistical_agreement(
        x,
        y_offset,
        cohort="synthetic",
        modality="tremor",
        feature="freq_hz",
        mode="refactor",
        max_loa_bound=0.05,
    )
    assert not eval_offset.passed
    assert eval_offset.icc.icc < 0.5
    assert eval_offset.bland_altman.mean_bias == pytest.approx(2.5, abs=1e-12)

    # Case B: 1,000x timestamp-resolution scaling bug (datetime64[us] vs datetime64[ns])
    y_scaled = x * 1000.0
    assert stats.pearsonr(x, y_scaled).statistic == pytest.approx(1.0, abs=1e-12)
    eval_scaled = evaluate_statistical_agreement(
        x,
        y_scaled,
        cohort="synthetic",
        modality="gait",
        feature="fs_hz",
        mode="refactor",
        max_loa_bound=0.05,
    )
    assert not eval_scaled.passed
    assert eval_scaled.icc.icc < 0.05
    assert eval_scaled.bland_altman.proportional_bias_significant


def test_proportional_bias_detected_but_not_on_zero_noise() -> None:
    x = np.linspace(1.0, 20.0, 20)
    # 15% multiplicative drift -> significant proportional slope
    y_prop = x * 1.15
    ba_prop = compute_bland_altman(x, y_prop)
    assert ba_prop.proportional_bias_significant
    assert ba_prop.proportional_pvalue < 0.01

    # Exact parity -> zero noise, must NOT trigger spurious proportional bias
    ba_exact = compute_bland_altman(x, x.copy())
    assert not ba_exact.proportional_bias_significant
    assert ba_exact.max_abs_error == 0.0


def test_small_n_stratification_and_modes() -> None:
    rng = np.random.default_rng(7)
    x20 = np.linspace(1.0, 10.0, 20)
    noise_small = rng.normal(0.0, 1e-4, size=20)
    ev_refactor = evaluate_statistical_agreement(
        x20,
        x20 + noise_small,
        cohort="large_cohort",
        modality="tremor",
        feature="amp",
        mode="refactor",
        max_loa_bound=1e-3,
    )
    assert ev_refactor.regime == "full_icc_and_ba"
    assert ev_refactor.passed
    assert ev_refactor.icc.ci_lower >= 0.99

    # Moderate zero-bias, zero-slope solver noise fails refactor (>=0.99)
    # but passes backend_swap (>=0.95)
    x25 = np.linspace(-10.0, 10.0, 25)
    # Alternating orthogonal perturbation: zero mean, zero slope against x25
    noise_mod = np.where(np.arange(25) % 2 == 0, 0.75, -0.75)
    noise_mod = noise_mod - np.mean(noise_mod)
    noise_mod = noise_mod - (np.dot(noise_mod, x25) / np.dot(x25, x25)) * x25
    ev_ref_fail = evaluate_statistical_agreement(
        x25,
        x25 + noise_mod,
        cohort="large_cohort",
        modality="voice",
        feature="imf_energy",
        mode="refactor",
        max_loa_bound=2.0,
    )
    ev_swap_pass = evaluate_statistical_agreement(
        x25,
        x25 + noise_mod,
        cohort="large_cohort",
        modality="voice",
        feature="imf_energy",
        mode="backend_swap",
        max_loa_bound=2.0,
    )
    assert 0.95 <= ev_swap_pass.icc.ci_lower < 0.99
    assert not ev_ref_fail.passed
    assert ev_swap_pass.passed

    # Small N (N=10, like OPDC) uses Bland-Altman primary gate with advisory ICC
    x10 = np.linspace(1.0, 10.0, 10)
    ev_small = evaluate_statistical_agreement(
        x10,
        x10 + 1e-5,
        cohort="OPDC",
        modality="gait",
        feature="speed",
        mode="refactor",
        max_loa_bound=1e-3,
    )
    assert ev_small.regime == "small_n_ba_primary"
    assert ev_small.icc.status == "small_n_advisory"
    assert ev_small.passed

    # Tiny N (N=2, like HopkinsPD) uses max abs error primary gate and ICC N/A
    ev_tiny = evaluate_statistical_agreement(
        [1.0, 2.0],
        [1.0, 2.0001],
        cohort="HopkinsPD",
        modality="gait",
        feature="speed",
        mode="refactor",
        max_loa_bound=1e-3,
    )
    assert ev_tiny.regime == "tiny_n_max_error"
    assert ev_tiny.icc.status == "insufficient_n"
    assert ev_tiny.passed

    # Benchmark mode is always informational (non-blocking)
    ev_bench = evaluate_statistical_agreement(
        x10,
        x10 + 5.0,
        cohort="OPDC",
        modality="gait_6d",
        feature="speed",
        mode="benchmark",
        max_loa_bound=1e-3,
    )
    assert ev_bench.passed


def test_guardrail3_updrs_error_budgets_much_tighter_than_mcid() -> None:
    ref = np.array([12.0, 24.5, 31.0, 18.2, 42.0])
    ref_ord = np.array([1, 2, 3, 2, 4])

    # Within strict 0.10-pt budget and 0% ordinal reclassification -> PASS
    ok = evaluate_updrs_budget(
        ref,
        ref + 0.05,
        cohort="cloudUPDRS",
        reference_ordinal=ref_ord,
        candidate_ordinal=ref_ord.copy(),
    )
    assert ok.passed
    assert ok.ordinal_reclassification_rate == 0.0

    # 0.30 pts drift is far below clinical MCID (3.25) yet MUST FAIL software budget
    drift_fail = evaluate_updrs_budget(
        ref,
        ref + 0.30,
        cohort="cloudUPDRS",
        reference_ordinal=ref_ord,
        candidate_ordinal=ref_ord.copy(),
    )
    assert not drift_fail.passed

    # Any discrete ordinal bucket flip (>0%) MUST FAIL even when continuous drift <= 0.10
    bad_ord = ref_ord.copy()
    bad_ord[2] = 2
    ord_fail = evaluate_updrs_budget(
        ref,
        ref + 0.02,
        cohort="cloudUPDRS",
        reference_ordinal=ref_ord,
        candidate_ordinal=bad_ord,
    )
    assert not ord_fail.passed
    assert ord_fail.ordinal_reclassification_count == 1

    # Deterministic pipeline forbids any continuous drift > 1e-12
    det_fail = evaluate_updrs_budget(ref, ref + 1e-4, cohort="cloudUPDRS", deterministic=True)
    assert not det_fail.passed

    # Budget above hard ceiling (0.25) is rejected at configuration time
    with pytest.raises(ValueError):
        evaluate_updrs_budget(
            ref,
            ref,
            cohort="cloudUPDRS",
            max_allowed_drift=HARD_CEILING_UPDRS_PART_III_MAX_DRIFT + 0.05,
        )
