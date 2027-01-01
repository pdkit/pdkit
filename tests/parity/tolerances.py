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
