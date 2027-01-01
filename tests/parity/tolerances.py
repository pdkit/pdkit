"""Three-tier numerical parity assertion utilities for PDkit modernisation.

Tolerance Tiers (per modernisation_plan.md):
- Tier 1 (Exact equality): discrete counts, step/peak indices, NaN masks,
  shapes, feature names & ordering, canonical sampling rates (fs), dtypes.
- Tier 2 (Deterministic DSP): Butterworth-filtered series, FFT/Welch
  amplitudes & frequencies, Euclidean norms (rtol=1e-10, atol=1e-12).
- Tier 3 (Iterative / nonlinear / native solvers): IMF decompositions
  (C/GSL and EMD-signal), f0 contours, RPDE, UPDRS predictions
  (rtol=1e-6, atol=1e-8; tightened to rtol=1e-10, atol=1e-12 on identical
  OS + BLAS backend).
"""

from __future__ import annotations

from dataclasses import dataclass
import platform
from typing import Any

import numpy as np

TIER2_RTOL = 1e-10
TIER2_ATOL = 1e-12

TIER3_CROSS_ENV_RTOL = 1e-6
TIER3_CROSS_ENV_ATOL = 1e-8
TIER3_SAME_ENV_RTOL = 1e-10
TIER3_SAME_ENV_ATOL = 1e-12


def current_env_signature() -> dict[str, str]:
    """Return a compact OS/architecture/BLAS signature for tolerance tightening."""
    blas_hint = "unknown"
    try:
        cfg = np.__config__.show(mode="dicts")
        blas_name = (
            cfg.get("Build Dependencies", {})
            .get("blas", {})
            .get("name", "unknown")
        )
        blas_hint = str(blas_name)
    except Exception:
        # NumPy 1.23.x does not support show(mode="dicts")
        try:
            info = np.__config__.get_info("blas_opt_info")
            libs = info.get("libraries", [])
            blas_hint = ",".join(str(x) for x in libs) if libs else "legacy-blas"
        except Exception:
            blas_hint = "legacy-blas"

    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "blas": blas_hint,
    }


def is_same_os_and_blas(legacy_env: dict[str, Any]) -> bool:
    """True when current runtime matches the legacy OS, arch, and BLAS backend."""
    cur = current_env_signature()
    ref = legacy_env.get("env_signature", {})
    return (
        cur["system"] == ref.get("system")
        and cur["machine"] == ref.get("machine")
        and cur["blas"] == ref.get("blas")
        and cur["blas"] != "unknown"
    )


def assert_tier1_exact(actual: Any, expected: Any, label: str = "") -> None:
    """Tier 1: Exact equality for discrete counts, indices, NaN masks, names, shapes."""
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        a = np.asarray(actual)
        e = np.asarray(expected)
        assert a.shape == e.shape, f"{label}: shape mismatch {a.shape} != {e.shape}"
        np.testing.assert_array_equal(a, e, err_msg=f"{label}: exact array mismatch")
    else:
        assert actual == expected, f"{label}: exact mismatch {actual!r} != {expected!r}"


def assert_tier2_dsp(
    actual: Any,
    expected: Any,
    label: str = "",
    *,
    check_nan_mask: bool = True,
) -> None:
    """Tier 2: Deterministic DSP tolerance (rtol=1e-10, atol=1e-12) + exact NaN mask."""
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    assert a.shape == e.shape, f"{label}: shape mismatch {a.shape} != {e.shape}"
    if check_nan_mask:
        np.testing.assert_array_equal(
            np.isnan(a), np.isnan(e), err_msg=f"{label}: NaN mask mismatch"
        )
    np.testing.assert_allclose(
        a,
        e,
        rtol=TIER2_RTOL,
        atol=TIER2_ATOL,
        equal_nan=True,
        err_msg=f"{label}: Tier 2 DSP drift exceeded (rtol={TIER2_RTOL}, atol={TIER2_ATOL})",
    )


def assert_tier3_solver(
    actual: Any,
    expected: Any,
    label: str = "",
    *,
    same_env: bool = False,
    check_nan_mask: bool = True,
) -> None:
    """Tier 3: Iterative/nonlinear/native solver tolerance.

    Uses rtol=1e-6, atol=1e-8 across OS/BLAS environments and tightens to
    rtol=1e-10, atol=1e-12 on identical OS/BLAS.
    """
    rtol = TIER3_SAME_ENV_RTOL if same_env else TIER3_CROSS_ENV_RTOL
    atol = TIER3_SAME_ENV_ATOL if same_env else TIER3_CROSS_ENV_ATOL
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    assert a.shape == e.shape, f"{label}: shape mismatch {a.shape} != {e.shape}"
    if check_nan_mask:
        np.testing.assert_array_equal(
            np.isnan(a), np.isnan(e), err_msg=f"{label}: NaN mask mismatch"
        )
    np.testing.assert_allclose(
        a,
        e,
        rtol=rtol,
        atol=atol,
        equal_nan=True,
        err_msg=f"{label}: Tier 3 solver drift exceeded (rtol={rtol}, atol={atol})",
    )


def canonical_dtype_family(dtype: Any) -> str:
    """Normalize Pandas 2.x/3.x equivalent dtype families for schema verification.

    Ensures float64 stays float64, int stays integer, bool stays bool,
    datetime64 stays datetime64 (resolution-independent), and string/object
    are tracked explicitly.
    """
    s = str(dtype)
    if s.startswith("datetime64"):
        return "datetime64"
    if s.startswith("timedelta64"):
        return "timedelta64"
    if s in ("object", "string", "str", "string[python]", "string[pyarrow]"):
        return "text"
    return s


@dataclass(frozen=True)
class CheckpointDiff:
    """Structured telemetry for a single Tier 1 checkpoint comparison."""

    checkpoint: str
    tier: str
    passed: bool
    shape_actual: tuple[int, ...]
    shape_expected: tuple[int, ...]
    dtype_actual: str
    dtype_expected: str
    nan_mismatch_count: int
    max_abs_error: float
    max_rel_error: float
    mean_bias: float
    worst_index: int | None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "tier": self.tier,
            "passed": self.passed,
            "shape_actual": list(self.shape_actual),
            "shape_expected": list(self.shape_expected),
            "dtype_actual": self.dtype_actual,
            "dtype_expected": self.dtype_expected,
            "nan_mismatch_count": self.nan_mismatch_count,
            "max_abs_error": self.max_abs_error,
            "max_rel_error": self.max_rel_error,
            "mean_bias": self.mean_bias,
            "worst_index": self.worst_index,
            "message": self.message,
        }


def summarize_array_diff(
    actual: Any,
    expected: Any,
    checkpoint: str,
    *,
    tier: str = "tier2_dsp",
    rtol: float = TIER2_RTOL,
    atol: float = TIER2_ATOL,
    exact: bool = False,
) -> CheckpointDiff:
    """Compute a structured diff summary without raising, for automated reporting."""
    a_raw = np.asarray(actual)
    e_raw = np.asarray(expected)
    dtype_a = canonical_dtype_family(a_raw.dtype)
    dtype_e = canonical_dtype_family(e_raw.dtype)

    if a_raw.shape != e_raw.shape:
        return CheckpointDiff(
            checkpoint=checkpoint,
            tier=tier,
            passed=False,
            shape_actual=a_raw.shape,
            shape_expected=e_raw.shape,
            dtype_actual=dtype_a,
            dtype_expected=dtype_e,
            nan_mismatch_count=-1,
            max_abs_error=float("nan"),
            max_rel_error=float("nan"),
            mean_bias=float("nan"),
            worst_index=None,
            message=f"Shape mismatch: actual {a_raw.shape} != expected {e_raw.shape}",
        )

    if exact:
        passed = bool(np.array_equal(a_raw, e_raw))
        nan_mismatches = 0
        if np.issubdtype(a_raw.dtype, np.floating) and np.issubdtype(e_raw.dtype, np.floating):
            nan_mismatches = int(np.sum(np.isnan(a_raw) != np.isnan(e_raw)))
        if passed:
            return CheckpointDiff(
                checkpoint=checkpoint,
                tier=tier,
                passed=True,
                shape_actual=a_raw.shape,
                shape_expected=e_raw.shape,
                dtype_actual=dtype_a,
                dtype_expected=dtype_e,
                nan_mismatch_count=nan_mismatches,
                max_abs_error=0.0,
                max_rel_error=0.0,
                mean_bias=0.0,
                worst_index=None,
                message="Exact match",
            )
        flat_a = a_raw.ravel()
        flat_e = e_raw.ravel()
        neq = np.flatnonzero(flat_a != flat_e)
        worst_idx = int(neq[0]) if neq.size else None
        max_abs = float("nan")
        max_rel = float("nan")
        bias = float("nan")
        if np.issubdtype(a_raw.dtype, np.number) and np.issubdtype(e_raw.dtype, np.number):
            af = flat_a.astype(np.float64)
            ef = flat_e.astype(np.float64)
            finite = np.isfinite(af) & np.isfinite(ef)
            if np.any(finite):
                diffs = af[finite] - ef[finite]
                abs_d = np.abs(diffs)
                max_abs = float(np.max(abs_d))
                denom = np.where(np.abs(ef[finite]) > 0, np.abs(ef[finite]), 1.0)
                max_rel = float(np.max(abs_d / denom))
                bias = float(np.mean(diffs))
        return CheckpointDiff(
            checkpoint=checkpoint,
            tier=tier,
            passed=False,
            shape_actual=a_raw.shape,
            shape_expected=e_raw.shape,
            dtype_actual=dtype_a,
            dtype_expected=dtype_e,
            nan_mismatch_count=nan_mismatches,
            max_abs_error=max_abs,
            max_rel_error=max_rel,
            mean_bias=bias,
            worst_index=worst_idx,
            message=f"Exact mismatch at {neq.size} element(s); first index={worst_idx}",
        )

    a = a_raw.astype(np.float64).ravel()
    e = e_raw.astype(np.float64).ravel()
    nan_a = np.isnan(a)
    nan_e = np.isnan(e)
    nan_mismatches = int(np.sum(nan_a != nan_e))
    finite = np.isfinite(a) & np.isfinite(e)

    if np.any(finite):
        diffs = a[finite] - e[finite]
        abs_d = np.abs(diffs)
        max_abs = float(np.max(abs_d))
        denom = np.where(np.abs(e[finite]) > 0, np.abs(e[finite]), 1.0)
        max_rel = float(np.max(abs_d / denom))
        bias = float(np.mean(diffs))
        finite_indices = np.flatnonzero(finite)
        worst_idx = int(finite_indices[int(np.argmax(abs_d))])
    else:
        max_abs = 0.0 if nan_mismatches == 0 else float("nan")
        max_rel = 0.0 if nan_mismatches == 0 else float("nan")
        bias = 0.0 if nan_mismatches == 0 else float("nan")
        worst_idx = None

    passed = (
        nan_mismatches == 0
        and bool(np.allclose(a, e, rtol=rtol, atol=atol, equal_nan=True))
    )
    msg = (
        "Within tolerance"
        if passed
        else (
            f"Exceeded {tier} (rtol={rtol}, atol={atol}): "
            f"max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, "
            f"bias={bias:.3e}, nan_mismatches={nan_mismatches}, worst_idx={worst_idx}"
        )
    )
    return CheckpointDiff(
        checkpoint=checkpoint,
        tier=tier,
        passed=passed,
        shape_actual=a_raw.shape,
        shape_expected=e_raw.shape,
        dtype_actual=dtype_a,
        dtype_expected=dtype_e,
        nan_mismatch_count=nan_mismatches,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        mean_bias=bias,
        worst_index=worst_idx,
        message=msg,
    )
