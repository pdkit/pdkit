"""MIT-clean statistical agreement engine for Tier 2 & Tier 3 parity gates.

Implemented purely in NumPy and SciPy (no GPL dependencies) enforcing the four
mandatory methodological guardrails:

1. **Absolute Agreement Only:** Computes two-way random/mixed single-measure
   absolute agreement ``ICC(A,1)`` (McGraw & Wong 1996, Case 2A) paired with
   Bland-Altman mean bias, 95% Limits of Agreement (LoA), and OLS
   proportional-bias regression slope. Pearson ``r`` and consistency
   ``ICC(C,1)`` are never used as pass/fail gates.
2. **Per-Cohort & Per-Modality Stratification (Small-N Safe):** Never pools
   heterogeneous cohorts. When ``N < 15`` (including all three current real
   cohorts: cloudUPDRS N=12, OPDC N=10, HopkinsPD N=2), Bland-Altman 95% LoA,
   mean bias, and max abs/rel error act as the primary pass/fail gate while
   ``ICC(A,1)`` is reported with a small-N advisory flag (``N/A`` for ``N < 3``).
3. **Software Error Budgets << Clinical MCID:** Enforces MDS-UPDRS Part III
   software drift budgets (<= 0.10-0.25 pts vs. clinical MCID -3.25 / +4.63) and
   0% discrete ordinal bucket reclassification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import stats

# Published clinical MCID reference constants (Shulman et al. / Horvath et al.)
MDS_UPDRS_PART_III_MCID_IMPROVEMENT = -3.25
MDS_UPDRS_PART_III_MCID_WORSENING = 4.63
MDS_UPDRS_PARTS_I_II_IV_MCID_RANGE = (0.80, 3.05)

# Software-induced drift budgets (strictly tighter than clinical MCID)
DEFAULT_UPDRS_PART_III_MAX_DRIFT = 0.10
HARD_CEILING_UPDRS_PART_III_MAX_DRIFT = 0.25

# Tier 2 ICC(A,1) lower 95% CI thresholds (enforced when N >= SMALL_N_THRESHOLD)
SMALL_N_THRESHOLD = 15
ICC_LOWER_CI_REFACTOR = 0.99
ICC_LOWER_CI_BACKEND_SWAP = 0.95

# Pre-defined physical 95% LoA bounds by biomarker domain & comparison mode
PHYSICAL_LOA_BOUNDS: dict[str, dict[str, float]] = {
    "tremor_frequency_hz": {"refactor": 1e-2, "backend_swap": 5e-2},
    "tremor_amplitude": {"refactor": 1e-6, "backend_swap": 1e-4},
    "gait_speed_mps": {"refactor": 1e-6, "backend_swap": 1e-4},
    "finger_tapping_interval_s": {"refactor": 1e-4, "backend_swap": 1e-3},
    "voice_f0_hz": {"refactor": 1e-4, "backend_swap": 0.5},
    "voice_imf_feature": {"refactor": 1e-5, "backend_swap": 5e-2},
    "reaction_time_s": {"refactor": 1e-6, "backend_swap": 1e-4},
    "updrs_part_iii": {"refactor": 0.10, "backend_swap": 0.25},
}


@dataclass(frozen=True)
class ICCResult:
    """Two-way random/mixed single-measure absolute agreement ICC(A,1)."""

    n: int
    k: int
    icc: float
    ci_lower: float
    ci_upper: float
    alpha: float
    ms_rows: float
    ms_cols: float
    ms_error: float
    status: str  # "ok", "small_n_advisory", "insufficient_n", "exact_identical"

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "k": self.k,
            "icc": self.icc,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "alpha": self.alpha,
            "ms_rows": self.ms_rows,
            "ms_cols": self.ms_cols,
            "ms_error": self.ms_error,
            "status": self.status,
        }


@dataclass(frozen=True)
class BlandAltmanResult:
    """Bland-Altman absolute agreement and proportional-bias diagnostics."""

    n: int
    mean_bias: float
    sd_diff: float
    bias_ci_lower: float
    bias_ci_upper: float
    loa_lower: float
    loa_upper: float
    loa_t_lower: float
    loa_t_upper: float
    max_abs_error: float
    max_rel_error: float
    proportional_slope: float
    proportional_intercept: float
    proportional_pvalue: float
    proportional_bias_significant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "mean_bias": self.mean_bias,
            "sd_diff": self.sd_diff,
            "bias_ci_lower": self.bias_ci_lower,
            "bias_ci_upper": self.bias_ci_upper,
            "loa_lower": self.loa_lower,
            "loa_upper": self.loa_upper,
            "loa_t_lower": self.loa_t_lower,
            "loa_t_upper": self.loa_t_upper,
            "max_abs_error": self.max_abs_error,
            "max_rel_error": self.max_rel_error,
            "proportional_slope": self.proportional_slope,
            "proportional_intercept": self.proportional_intercept,
            "proportional_pvalue": self.proportional_pvalue,
            "proportional_bias_significant": self.proportional_bias_significant,
        }


@dataclass(frozen=True)
class AgreementEvaluation:
    """Stratified Tier 2 / Tier 3 statistical agreement outcome."""

    cohort: str
    modality: str
    feature: str
    mode: str  # "refactor", "backend_swap", or "benchmark"
    n: int
    regime: str  # "full_icc_and_ba", "small_n_ba_primary", "tiny_n_max_error"
    icc: ICCResult
    bland_altman: BlandAltmanResult
    passed: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort": self.cohort,
            "modality": self.modality,
            "feature": self.feature,
            "mode": self.mode,
            "n": self.n,
            "regime": self.regime,
            "icc": self.icc.to_dict(),
            "bland_altman": self.bland_altman.to_dict(),
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class UPDRSBudgetEvaluation:
    """Software-induced drift gate strictly tighter than clinical MCID."""

    cohort: str
    score_name: str
    n: int
    max_continuous_drift: float
    allowed_max_drift: float
    ordinal_reclassification_count: int
    ordinal_reclassification_rate: float
    passed: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort": self.cohort,
            "score_name": self.score_name,
            "n": self.n,
            "max_continuous_drift": self.max_continuous_drift,
            "allowed_max_drift": self.allowed_max_drift,
            "ordinal_reclassification_count": self.ordinal_reclassification_count,
            "ordinal_reclassification_rate": self.ordinal_reclassification_rate,
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


def _finite_pairs(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"Paired arrays must have equal length: {xa.shape} != {ya.shape}")
    mask = np.isfinite(xa) & np.isfinite(ya)
    return xa[mask], ya[mask]


def compute_icc_a1_matrix(matrix: Any, *, alpha: float = 0.05) -> ICCResult:
    """Compute McGraw & Wong (1996) Case 2A ``ICC(A,1)`` on an ``(n, k)`` matrix.

    Rows are subjects/sessions (``n >= 3``); columns are raters/methods
    (``k >= 2``). Uses the exact Satterthwaite F-distribution approximation
    from McGraw & Wong (1996), Table 7, for the two-sided ``(1 - alpha)`` CI.
    """
    X = np.asarray(matrix, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D (n, k) array, got shape {X.shape}")
    valid_rows = np.all(np.isfinite(X), axis=1)
    X = X[valid_rows]
    n, k = X.shape

    if n < 3 or k < 2:
        return ICCResult(
            n=n,
            k=k,
            icc=float("nan"),
            ci_lower=float("nan"),
            ci_upper=float("nan"),
            alpha=alpha,
            ms_rows=float("nan"),
            ms_cols=float("nan"),
            ms_error=float("nan"),
            status="insufficient_n",
        )

    grand_mean = float(np.mean(X))
    row_means = np.mean(X, axis=1)
    col_means = np.mean(X, axis=0)

    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    residuals = X - row_means[:, None] - col_means[None, :] + grand_mean
    ss_error = float(np.sum(residuals ** 2))

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    eps = 1e-30
    if ms_error <= eps and ms_cols <= eps:
        return ICCResult(
            n=n,
            k=k,
            icc=1.0,
            ci_lower=1.0,
            ci_upper=1.0,
            alpha=alpha,
            ms_rows=ms_rows,
            ms_cols=ms_cols,
            ms_error=ms_error,
            status="exact_identical" if n >= SMALL_N_THRESHOLD else "small_n_advisory",
        )

    denom = ms_rows + (k - 1) * ms_error + (k / n) * (ms_cols - ms_error)
    if denom <= eps:
        icc = 0.0
    else:
        icc = (ms_rows - ms_error) / denom

    # McGraw & Wong (1996) Table 7 Satterthwaite F-distribution CI
    if ms_error <= eps:
        # Analytical limit as MS_E -> 0+ with MS_C > 0 (pure constant rater offset)
        v = float(k - 1)
        f_l = float(stats.f.ppf(1.0 - alpha / 2.0, n - 1, v))
        f_u = float(stats.f.ppf(1.0 - alpha / 2.0, v, n - 1))
        ci_lower = (n * ms_rows) / (f_l * k * ms_cols + n * ms_rows)
        ci_upper = (n * f_u * ms_rows) / (k * ms_cols + n * f_u * ms_rows)
    elif icc >= 1.0 - 1e-15:
        ci_lower = 1.0
        ci_upper = 1.0
    else:
        a = (k * icc) / (n * (1.0 - icc))
        b = 1.0 + (k * icc * (n - 1)) / (n * (1.0 - icc))
        f_c = ms_cols / ms_error
        num_v = (a * f_c + b) ** 2
        den_v = ((a * f_c) ** 2) / (k - 1) + (b ** 2) / ((n - 1) * (k - 1))
        v = max(num_v / den_v, 1.0) if den_v > 0 else float((n - 1) * (k - 1))

        f_l = float(stats.f.ppf(1.0 - alpha / 2.0, n - 1, v))
        f_u = float(stats.f.ppf(1.0 - alpha / 2.0, v, n - 1))

        denom_l = f_l * (k * ms_cols + (k * n - k - n) * ms_error) + n * ms_rows
        denom_u = k * ms_cols + (k * n - k - n) * ms_error + n * f_u * ms_rows
        ci_lower = (n * (ms_rows - f_l * ms_error)) / denom_l if denom_l > 0 else float("nan")
        ci_upper = (n * (f_u * ms_rows - ms_error)) / denom_u if denom_u > 0 else float("nan")

    ci_lower = float(np.clip(ci_lower, -1.0, 1.0)) if math.isfinite(ci_lower) else float("nan")
    ci_upper = float(np.clip(ci_upper, -1.0, 1.0)) if math.isfinite(ci_upper) else float("nan")
    icc = float(np.clip(icc, -1.0, 1.0))

    status = "ok" if n >= SMALL_N_THRESHOLD else "small_n_advisory"
    return ICCResult(
        n=n,
        k=k,
        icc=icc,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        ms_rows=ms_rows,
        ms_cols=ms_cols,
        ms_error=ms_error,
        status=status,
    )


def compute_icc_a1(reference: Any, candidate: Any, *, alpha: float = 0.05) -> ICCResult:
    """Compute paired two-rater absolute agreement ``ICC(A,1)``."""
    x, y = _finite_pairs(reference, candidate)
    if x.size == 0:
        return compute_icc_a1_matrix(np.empty((0, 2), dtype=np.float64), alpha=alpha)
    return compute_icc_a1_matrix(np.column_stack([x, y]), alpha=alpha)


def compute_bland_altman(
    reference: Any,
    candidate: Any,
    *,
    alpha: float = 0.05,
    noise_floor: float = 1e-12,
) -> BlandAltmanResult:
    """Compute Bland-Altman bias, 95% LoA, max errors, and proportional-bias OLS."""
    x, y = _finite_pairs(reference, candidate)
    n = int(x.size)
    if n == 0:
        nan = float("nan")
        return BlandAltmanResult(
            n=0,
            mean_bias=nan,
            sd_diff=nan,
            bias_ci_lower=nan,
            bias_ci_upper=nan,
            loa_lower=nan,
            loa_upper=nan,
            loa_t_lower=nan,
            loa_t_upper=nan,
            max_abs_error=nan,
            max_rel_error=nan,
            proportional_slope=nan,
            proportional_intercept=nan,
            proportional_pvalue=nan,
            proportional_bias_significant=False,
        )

    diffs = y - x
    means = 0.5 * (x + y)
    abs_diffs = np.abs(diffs)
    denom = np.where(np.abs(x) > noise_floor, np.abs(x), 1.0)
    max_abs = float(np.max(abs_diffs))
    max_rel = float(np.max(abs_diffs / denom))
    mean_bias = float(np.mean(diffs))

    if n == 1:
        return BlandAltmanResult(
            n=1,
            mean_bias=mean_bias,
            sd_diff=0.0,
            bias_ci_lower=mean_bias,
            bias_ci_upper=mean_bias,
            loa_lower=mean_bias,
            loa_upper=mean_bias,
            loa_t_lower=mean_bias,
            loa_t_upper=mean_bias,
            max_abs_error=max_abs,
            max_rel_error=max_rel,
            proportional_slope=0.0,
            proportional_intercept=mean_bias,
            proportional_pvalue=1.0,
            proportional_bias_significant=False,
        )

    sd_diff = float(np.std(diffs, ddof=1))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    se_bias = sd_diff / math.sqrt(n)
    bias_ci_lower = mean_bias - t_crit * se_bias
    bias_ci_upper = mean_bias + t_crit * se_bias
    loa_lower = mean_bias - 1.96 * sd_diff
    loa_upper = mean_bias + 1.96 * sd_diff
    loa_t_lower = mean_bias - t_crit * sd_diff
    loa_t_upper = mean_bias + t_crit * sd_diff

    # Proportional-bias OLS regression: diff ~ mean
    if n < 3 or np.ptp(means) <= noise_floor or sd_diff <= noise_floor:
        slope = 0.0
        intercept = mean_bias
        pvalue = 1.0
        prop_sig = False
    else:
        reg = stats.linregress(means, diffs)
        slope = float(reg.slope)
        intercept = float(reg.intercept)
        pvalue = float(reg.pvalue) if math.isfinite(reg.pvalue) else 1.0
        prop_sig = bool(pvalue < alpha and abs(slope) > noise_floor)

    return BlandAltmanResult(
        n=n,
        mean_bias=mean_bias,
        sd_diff=sd_diff,
        bias_ci_lower=bias_ci_lower,
        bias_ci_upper=bias_ci_upper,
        loa_lower=loa_lower,
        loa_upper=loa_upper,
        loa_t_lower=loa_t_lower,
        loa_t_upper=loa_t_upper,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        proportional_slope=slope,
        proportional_intercept=intercept,
        proportional_pvalue=pvalue,
        proportional_bias_significant=prop_sig,
    )


def evaluate_statistical_agreement(
    reference: Any,
    candidate: Any,
    *,
    cohort: str,
    modality: str,
    feature: str,
    mode: str = "refactor",
    max_loa_bound: float,
    max_bias_bound: float | None = None,
    max_abs_bound: float | None = None,
    noise_floor: float = 1e-12,
    alpha: float = 0.05,
) -> AgreementEvaluation:
    """Evaluate Tier 2 (or Tier 3 benchmark) agreement with small-N stratification.

    Parameters
    ----------
    mode : {"refactor", "backend_swap", "benchmark"}
        - ``"refactor"``: Requires ICC(A,1) lower 95% CI >= 0.99 (when N >= 15).
        - ``"backend_swap"``: Requires ICC(A,1) lower 95% CI >= 0.95 (when N >= 15).
        - ``"benchmark"``: Informational Tier 3 evaluation (always ``passed=True``).
    """
    if mode not in {"refactor", "backend_swap", "benchmark"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    icc = compute_icc_a1(reference, candidate, alpha=alpha)
    ba = compute_bland_altman(reference, candidate, alpha=alpha, noise_floor=noise_floor)
    n = ba.n

    if n < 3:
        regime = "tiny_n_max_error"
    elif n < SMALL_N_THRESHOLD:
        regime = "small_n_ba_primary"
    else:
        regime = "full_icc_and_ba"

    reasons: list[str] = []
    if mode == "benchmark":
        return AgreementEvaluation(
            cohort=cohort,
            modality=modality,
            feature=feature,
            mode=mode,
            n=n,
            regime=regime,
            icc=icc,
            bland_altman=ba,
            passed=True,
            reasons=["Informational Tier 3 benchmark (non-blocking)"],
        )

    if n == 0:
        return AgreementEvaluation(
            cohort=cohort,
            modality=modality,
            feature=feature,
            mode=mode,
            n=0,
            regime=regime,
            icc=icc,
            bland_altman=ba,
            passed=False,
            reasons=["Zero finite paired observations available"],
        )

    bias_limit = max_loa_bound if max_bias_bound is None else max_bias_bound
    abs_limit = max_loa_bound if max_abs_bound is None else max_abs_bound

    # 1. Bias & physical LoA / max-error bounds (all N)
    if abs(ba.mean_bias) > bias_limit:
        reasons.append(
            f"Mean bias {ba.mean_bias:.4e} exceeds bound {bias_limit:.4e}"
        )

    if regime == "tiny_n_max_error":
        if ba.max_abs_error > abs_limit:
            reasons.append(
                f"Max abs error {ba.max_abs_error:.4e} exceeds bound {abs_limit:.4e} (N={n})"
            )
    else:
        loa_worst = max(abs(ba.loa_lower), abs(ba.loa_upper))
        if loa_worst > max_loa_bound:
            reasons.append(
                f"95% LoA [{ba.loa_lower:.4e}, {ba.loa_upper:.4e}] exceeds physical bound ±{max_loa_bound:.4e}"
            )
        if ba.max_abs_error > abs_limit:
            reasons.append(
                f"Max abs error {ba.max_abs_error:.4e} exceeds bound {abs_limit:.4e}"
            )
        if ba.proportional_bias_significant:
            reasons.append(
                f"Significant proportional bias slope={ba.proportional_slope:.4e} "
                f"(p={ba.proportional_pvalue:.4g} < {alpha})"
            )

    # 2. ICC(A,1) lower 95% CI hard gate when N >= 15
    if regime == "full_icc_and_ba":
        icc_threshold = (
            ICC_LOWER_CI_REFACTOR if mode == "refactor" else ICC_LOWER_CI_BACKEND_SWAP
        )
        if not math.isfinite(icc.ci_lower) or icc.ci_lower < icc_threshold:
            reasons.append(
                f"ICC(A,1) lower 95% CI {icc.ci_lower:.4f} < {icc_threshold:.2f} "
                f"(point={icc.icc:.4f}, mode={mode})"
            )

    return AgreementEvaluation(
        cohort=cohort,
        modality=modality,
        feature=feature,
        mode=mode,
        n=n,
        regime=regime,
        icc=icc,
        bland_altman=ba,
        passed=len(reasons) == 0,
        reasons=reasons,
    )


def evaluate_updrs_budget(
    reference_scores: Any,
    candidate_scores: Any,
    *,
    cohort: str,
    score_name: str = "MDS-UPDRS Part III",
    reference_ordinal: Any | None = None,
    candidate_ordinal: Any | None = None,
    deterministic: bool = False,
    max_allowed_drift: float = DEFAULT_UPDRS_PART_III_MAX_DRIFT,
) -> UPDRSBudgetEvaluation:
    """Verify software-induced UPDRS drift is far tighter than clinical MCID.

    Parameters
    ----------
    deterministic : bool, default False
        When True, requires exact 0.0 continuous drift (within 1e-12 numerical noise).
    max_allowed_drift : float, default 0.10
        Maximum allowed software drift in UPDRS points; capped strictly at
        ``HARD_CEILING_UPDRS_PART_III_MAX_DRIFT`` (0.25 pts, ~5% of MCID).
    """
    if max_allowed_drift > HARD_CEILING_UPDRS_PART_III_MAX_DRIFT:
        raise ValueError(
            f"Software drift budget {max_allowed_drift} exceeds hard ceiling "
            f"{HARD_CEILING_UPDRS_PART_III_MAX_DRIFT} (clinical MCID is "
            f"{MDS_UPDRS_PART_III_MCID_IMPROVEMENT} / +{MDS_UPDRS_PART_III_MCID_WORSENING})."
        )

    ref, cand = _finite_pairs(reference_scores, candidate_scores)
    n = int(ref.size)
    allowed = 1e-12 if deterministic else float(max_allowed_drift)
    reasons: list[str] = []

    if n == 0:
        return UPDRSBudgetEvaluation(
            cohort=cohort,
            score_name=score_name,
            n=0,
            max_continuous_drift=float("nan"),
            allowed_max_drift=allowed,
            ordinal_reclassification_count=0,
            ordinal_reclassification_rate=0.0,
            passed=False,
            reasons=["Zero finite paired UPDRS scores"],
        )

    max_drift = float(np.max(np.abs(cand - ref)))
    if max_drift > allowed:
        reasons.append(
            f"Software UPDRS drift {max_drift:.4f} pts exceeds budget {allowed:.4f} pts "
            f"(clinical MCID={MDS_UPDRS_PART_III_MCID_IMPROVEMENT}/+{MDS_UPDRS_PART_III_MCID_WORSENING})"
        )

    reclass_count = 0
    reclass_rate = 0.0
    if reference_ordinal is not None and candidate_ordinal is not None:
        ro = np.asarray(reference_ordinal).ravel()
        co = np.asarray(candidate_ordinal).ravel()
        if ro.shape != co.shape:
            raise ValueError(f"Ordinal arrays shape mismatch: {ro.shape} != {co.shape}")
        if ro.size > 0:
            reclass_count = int(np.sum(ro != co))
            reclass_rate = reclass_count / float(ro.size)
            if reclass_count > 0:
                reasons.append(
                    f"Discrete ordinal reclassification detected: {reclass_count}/{ro.size} "
                    f"({reclass_rate * 100:.2f}% > 0.0% allowed)"
                )

    return UPDRSBudgetEvaluation(
        cohort=cohort,
        score_name=score_name,
        n=n,
        max_continuous_drift=max_drift,
        allowed_max_drift=allowed,
        ordinal_reclassification_count=reclass_count,
        ordinal_reclassification_rate=reclass_rate,
        passed=len(reasons) == 0,
        reasons=reasons,
    )
