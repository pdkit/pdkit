"""Tier 1 full real-session checkpoint parity suite (Track B private corpus).

Exercises complete real-world participant sessions across ``cloudUPDRS``,
``OPDC``, and ``HopkinsPD`` from ``PDKIT_DATA_DIR`` via disposable SHA-256
verified staging (never touching source ``data/``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.parity.capture import compute_track_b_real_sessions
from tests.parity.generate_golden import (
    ACTIVE_BASELINE_VERSION,
    GOLDEN_PRIVATE_DIR,
    verify_golden_manifest,
)
from tests.parity.staging import compute_tree_manifest, verify_tree_unchanged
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

pytestmark = pytest.mark.parity_full


def _resolve_private_golden_dir() -> Path:
    raw = os.getenv("PDKIT_PRIVATE_GOLDEN_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return GOLDEN_PRIVATE_DIR / ACTIVE_BASELINE_VERSION


@pytest.fixture(scope="module")
def private_golden() -> dict[str, Any]:
    gdir = _resolve_private_golden_dir()
    require = os.getenv("PDKIT_REQUIRE_PRIVATE_DATA", "0").strip() == "1"
    if not (gdir / "manifest.json").is_file():
        msg = (
            f"Private golden baseline not found at {gdir}. Generate it locally via: "
            "PDKIT_DATA_DIR=../data python -m tests.parity.generate_golden "
            "--track private --baseline-version v1.5.0"
        )
        if require:
            pytest.fail(msg)
        pytest.skip(msg)

    manifest = verify_golden_manifest(gdir)
    env = json.loads((gdir / "runtime_env.json").read_text(encoding="utf-8"))
    meta = json.loads((gdir / "checkpoints_metadata.json").read_text(encoding="utf-8"))
    arrays: dict[str, np.ndarray] = {}
    with np.load(gdir / "checkpoints_arrays.npz") as npz:
        for k in npz.files:
            arrays[k] = npz[k]
    return {
        "manifest": manifest,
        "env": env,
        "meta": meta,
        "arrays": arrays,
        "same_env": is_same_os_and_blas(env),
        "include_voice": bool(manifest.get("include_voice", True)),
    }


def test_real_sessions_full_checkpoint_parity(
    private_data_dir: Path,
    private_golden: dict[str, Any],
    parity_collector,
) -> None:
    """Verify every cohort and session in PDKIT_DATA_DIR against private v1.5.0 golden."""
    before_manifest = compute_tree_manifest(private_data_dir)
    cur_meta, cur_arrs, _tables = compute_track_b_real_sessions(
        private_data_dir,
        include_voice=private_golden["include_voice"],
    )
    # Explicit end-to-end read-only guarantee on real data/
    verify_tree_unchanged(private_data_dir, before_manifest)

    ref_meta = private_golden["meta"]["cohorts"]
    ref_arrs = private_golden["arrays"]
    same_env = private_golden["same_env"]

    for cohort in ("cloudUPDRS", "OPDC", "HopkinsPD"):
        assert_tier1_exact(
            cur_meta["cohorts"][cohort]["n_sessions"],
            ref_meta[cohort]["n_sessions"],
            f"track_b::{cohort}::n_sessions",
        )
        for sid, ref_sess in ref_meta[cohort]["sessions"].items():
            cur_sess = cur_meta["cohorts"][cohort]["sessions"][sid]
            assert_tier1_exact(
                cur_sess["anomalies"],
                ref_sess["anomalies"],
                f"track_b::{cohort}::{sid}::anomalies",
            )
            assert_tier1_exact(
                cur_sess["modality_counts"],
                ref_sess["modality_counts"],
                f"track_b::{cohort}::{sid}::modality_counts",
            )
            for cp_name, ref_cp in ref_sess["checkpoints"].items():
                cur_cp = cur_sess["checkpoints"][cp_name]
                if "status" in ref_cp:
                    assert_tier1_exact(
                        cur_cp.get("status"),
                        ref_cp["status"],
                        f"track_b::{cohort}::{sid}::{cp_name}::status",
                    )
                if "stage_1_ingestion" in ref_cp:
                    assert_tier1_exact(
                        cur_cp["stage_1_ingestion"]["shape"],
                        ref_cp["stage_1_ingestion"]["shape"],
                        f"track_b::{cohort}::{sid}::{cp_name}::stage1_shape",
                    )
                    assert_tier1_exact(
                        cur_cp["stage_1_ingestion"]["duration_ns"],
                        ref_cp["stage_1_ingestion"]["duration_ns"],
                        f"track_b::{cohort}::{sid}::{cp_name}::stage1_duration_ns",
                    )
                if "stage_3_dsp" in ref_cp:
                    for exact_key in (
                        "kinesia_scores",
                        "duration",
                        "number_of_steps",
                        "n_strike_indices",
                        "heel_strikes_error",
                        "gait_error",
                    ):
                        if exact_key in ref_cp["stage_3_dsp"]:
                            assert_tier1_exact(
                                cur_cp["stage_3_dsp"][exact_key],
                                ref_cp["stage_3_dsp"][exact_key],
                                f"track_b::{cohort}::{sid}::{cp_name}::stage3_{exact_key}",
                            )

    # Array-level tiered checks across all captured real-session checkpoints
    for key in sorted(ref_arrs.keys()):
        assert key in cur_arrs, f"Missing array checkpoint: {key}"
        if key.endswith(("__isnan", "__stage3_strike_indices")):
            diff = summarize_array_diff(
                cur_arrs[key], ref_arrs[key], key, tier="tier1_exact", exact=True
            )
            parity_collector.add_checkpoint(diff)
            assert_tier1_exact(cur_arrs[key], ref_arrs[key], label=key)
        elif "__voice_" in key:
            rtol = TIER3_SAME_ENV_RTOL if same_env else TIER3_CROSS_ENV_RTOL
            atol = TIER3_SAME_ENV_ATOL if same_env else TIER3_CROSS_ENV_ATOL
            diff = summarize_array_diff(
                cur_arrs[key], ref_arrs[key], key, tier="tier3_solver", rtol=rtol, atol=atol
            )
            parity_collector.add_checkpoint(diff)
            assert_tier3_solver(cur_arrs[key], ref_arrs[key], label=key, same_env=same_env)
        else:
            diff = summarize_array_diff(
                cur_arrs[key],
                ref_arrs[key],
                key,
                tier="tier2_dsp",
                rtol=TIER2_RTOL,
                atol=TIER2_ATOL,
            )
            parity_collector.add_checkpoint(diff)
            assert_tier2_dsp(cur_arrs[key], ref_arrs[key], label=key)
