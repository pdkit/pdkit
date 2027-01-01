"""Unit tests for safe read-only staging, cohort discovery, and parity reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.parity.reporting import (
    ParityReportCollector,
    diff_golden_directories,
    render_golden_diff_markdown,
)
from tests.parity.staging import (
    CLOUDUPDRS_REFUSAL_SENTINEL,
    compute_tree_manifest,
    discover_cohort_sessions,
    staged_corpus,
    verify_tree_unchanged,
)
from tests.parity.statistics import evaluate_statistical_agreement, evaluate_updrs_budget
from tests.parity.tolerances import summarize_array_diff

pytestmark = pytest.mark.unit


def _build_synthetic_corpus(root: Path) -> None:
    # 1. cloudUPDRS session with refusal sentinel & missing gait
    cu = root / "cloudUPDRS" / "99901"
    cu.mkdir(parents=True)
    (cu / "T_-_REST_HAND_-_LEFT_HAND_100.csv").write_text("0,0.1,0.2,9.8,1\n", encoding="utf-8")
    (cu / "T_-_PRONATION_SUPINATION_-_LEFT_HAND_100.csv").write_text(
        CLOUDUPDRS_REFUSAL_SENTINEL, encoding="utf-8"
    )
    (cu / "FT_-_ONE_TARGET_-_LEFT_HAND_100.csv").write_text(
        "0,0,1,10,20,0,0,10,20\n", encoding="utf-8"
    )
    (cu / "FREE_TEXT_ENTRY_100.txt").write_text("private clinical note", encoding="utf-8")

    # 2. OPDC session with belt placement, retry duplicates, and IMEI-like filename
    opdc = root / "OPDC" / "FAKE_PARTICIPANT_IMEI_351870082927220"
    opdc.mkdir(parents=True)
    (opdc / "OPDCv1.0.0-gait_belt_accel_351870082927220.csv").write_text(
        "0.0,0.1,0.2,9.8\n", encoding="utf-8"
    )
    (opdc / "OPDCv1.0.0-gait_belt_gyro_351870082927220.csv").write_text(
        "0.0,0.0,0.0,0.0\n", encoding="utf-8"
    )
    (opdc / "OPDCv1.0.0-reaction_react_01.csv").write_text("0.0,1,2,1,1\n", encoding="utf-8")
    (opdc / "OPDCv1.0.0-reaction_react_02.csv").write_text("0.0,1,2,1,1\n", encoding="utf-8")
    (opdc / "OPDCv1.0.0-voice_audio_01.raw").write_bytes(b"\x00\x01" * 10)

    # 3. HopkinsPD sessions covering both 2014 numeric and 2018 semantic schemas
    hp1 = root / "HopkinsPD" / "fake_2014"
    hp1.mkdir(parents=True)
    (hp1 / "test0_audio.raw").write_bytes(b"\x00\x01" * 10)
    (hp1 / "test3_tap.csv").write_text("0.0,1,2\n", encoding="utf-8")
    (hp1 / "test4_react.csv").write_text("0.0,1,2,1,1\n", encoding="utf-8")

    hp2 = root / "HopkinsPD" / "fake_2018"
    hp2.mkdir(parents=True)
    (hp2 / "test-gait_accel.csv").write_text("0.0,0.1,0.2,9.8\n", encoding="utf-8")
    (hp2 / "test-dexterity_tap.csv").write_text("0.0,1,2\n", encoding="utf-8")


def test_staged_corpus_isolates_destructive_side_effects_and_guards_source(tmp_path: Path) -> None:
    src = tmp_path / "source_data"
    _build_synthetic_corpus(src)
    before = compute_tree_manifest(src)

    with staged_corpus(src, work_root=tmp_path) as staged:
        # Simulate TestResultSetOPDC calling os.remove() and VoiceProcessor writing .wav
        opdc_staged = staged.staged_dir / "OPDC" / "FAKE_PARTICIPANT_IMEI_351870082927220"
        (opdc_staged / "OPDCv1.0.0-reaction_react_01.csv").unlink()
        (opdc_staged / "OPDCv1.0.0-voice_audio_01.wav").write_bytes(b"RIFF")

    # Side effects inside staged workspace were recorded
    assert any(p.endswith("reaction_react_01.csv") for p in staged.side_effects.deleted)
    assert any(p.endswith("voice_audio_01.wav") for p in staged.side_effects.created)
    # Source directory remained byte-for-byte untouched
    verify_tree_unchanged(src, before)


def test_verify_tree_unchanged_detects_tampering(tmp_path: Path) -> None:
    src = tmp_path / "source_data"
    src.mkdir()
    f = src / "sample.csv"
    f.write_text("1,2,3\n", encoding="utf-8")
    before = compute_tree_manifest(src)

    f.write_text("1,2,4\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="integrity violation"):
        verify_tree_unchanged(src, before)


def test_discover_cohort_sessions_anomalies_and_pii_anonymization(tmp_path: Path) -> None:
    src = tmp_path / "source_data"
    _build_synthetic_corpus(src)
    discovered = discover_cohort_sessions(src)

    assert len(discovered["cloudUPDRS"]) == 1
    cu = discovered["cloudUPDRS"][0]
    assert cu.anon_id == "cloudupdrs_s01"
    assert "cloudupdrs_refusal_sentinel" in cu.anomalies
    assert "missing_gait" in cu.anomalies
    assert len(cu.files_by_modality["tremor"]) == 1  # sentinel excluded from tremor list

    assert len(discovered["OPDC"]) == 1
    opdc = discovered["OPDC"][0]
    assert opdc.anon_id == "opdc_s01"
    assert "opdc_belt_placement" in opdc.anomalies
    assert "opdc_retry_duplicates" in opdc.anomalies

    assert len(discovered["HopkinsPD"]) == 2
    assert "hopkinspd_2014_numeric_schema" in discovered["HopkinsPD"][0].anomalies
    assert "hopkinspd_2018_semantic_schema" in discovered["HopkinsPD"][1].anomalies

    # PII check: summary_dict must never contain IMEI or raw participant folder names
    serialized = json.dumps(
        {k: [s.summary_dict() for s in v] for k, v in discovered.items()}
    )
    assert "351870082927220" not in serialized
    assert "FAKE_PARTICIPANT" not in serialized
    assert "99901" not in serialized


def test_reporting_collector_and_golden_diff(tmp_path: Path) -> None:
    collector = ParityReportCollector()
    collector.add_checkpoint(
        summarize_array_diff(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 2.0, 3.0]),
            "opdc_s01::gait::stage_1_ingestion",
            exact=True,
            tier="tier1_exact",
        )
    )
    collector.add_checkpoint(
        summarize_array_diff(
            np.array([1.0, 2.5, 3.0]),
            np.array([1.0, 2.0, 3.0]),
            "opdc_s01::gait::stage_2_butterworth",
            tier="tier2_dsp",
        )
    )
    collector.add_agreement(
        evaluate_statistical_agreement(
            np.linspace(1.0, 10.0, 10),
            np.linspace(1.0, 10.0, 10) + 1e-6,
            cohort="OPDC",
            modality="gait",
            feature="speed_mps",
            mode="refactor",
            max_loa_bound=1e-3,
        )
    )
    collector.add_updrs_budget(
        evaluate_updrs_budget(
            np.array([10.0, 20.0]),
            np.array([10.01, 20.01]),
            cohort="cloudUPDRS",
        )
    )

    assert collector.earliest_failure() is not None
    assert collector.earliest_failure().checkpoint == "opdc_s01::gait::stage_2_butterworth"

    json_path = tmp_path / "parity_report.json"
    md_path = tmp_path / "parity_report.md"
    collector.write_json(json_path)
    collector.write_markdown(md_path)

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["checkpoints_failed"] == 1
    assert loaded["summary"]["earliest_failing_checkpoint"] == "opdc_s01::gait::stage_2_butterworth"
    md_text = md_path.read_text(encoding="utf-8")
    assert "opdc_s01::gait::stage_2_butterworth" in md_text
    assert "Tier 2 Stratified Statistical Agreement" in md_text
    assert "MDS-UPDRS Software Error Budgets" in md_text

    # Golden diff CLI helper
    old_dir = tmp_path / "old_golden"
    new_dir = tmp_path / "new_golden"
    old_dir.mkdir()
    new_dir.mkdir()
    np.savez_compressed(
        old_dir / "checkpoints_arrays.npz",
        unchanged=np.array([1.0, 2.0, 3.0]),
        reaction=np.array([0.2, 0.3, 0.4, 0.5]),
    )
    np.savez_compressed(
        new_dir / "checkpoints_arrays.npz",
        unchanged=np.array([1.0, 2.0, 3.0]),
        reaction=np.array([0.4, 0.6, 0.8, 1.0]),
    )
    diff_payload = diff_golden_directories(old_dir, new_dir)
    assert diff_payload["changed_keys"] == 1
    diff_md = render_golden_diff_markdown(diff_payload)
    assert "`reaction`" in diff_md
    assert "`unchanged`" not in diff_md
