"""Unit tests for non-destructive TestResultSetOPDC & belt-placement support (ADR-0003)."""

from __future__ import annotations

from pathlib import Path

import pytest

import pdkit
from tests.parity.fixtures import FIXTURES_DIR
from tests.parity.staging import compute_tree_manifest, verify_tree_unchanged

pytestmark = pytest.mark.unit


def test_deduplicate_session_files_retains_latest_and_supports_belt() -> None:
    files = [
        "OPDCv1.0.0-gait_belt_accel_001_20200101_100000.csv",
        "OPDCv1.0.0-gait_belt_accel_001_20200101_100500.csv",
        "OPDCv1.0.0-balance_belt_gyro_001_20200101_100000.csv",
        "OPDCv1.0.0-balance_belt_gyro_001_20200101_100600.csv",
        "OPDCv1.0.0-reaction_react_001_20200101_100000.csv",
        "OPDCv1.0.0-reaction_react_001_20200101_100700.csv",
        "OPDCv1.0.0-voice_audio_001_20200101_100000.wav",
        "OPDCv1.0.0-voice_audio_001_20200101_100000.raw",
        "OPDCv1.0.0-voice_audio_001_20200101_100800.raw",
    ]
    retained = pdkit.TestResultSetOPDC.deduplicate_session_files(files)
    assert retained == sorted(
        [
            "OPDCv1.0.0-gait_belt_accel_001_20200101_100500.csv",
            "OPDCv1.0.0-balance_belt_gyro_001_20200101_100600.csv",
            "OPDCv1.0.0-reaction_react_001_20200101_100700.csv",
            "OPDCv1.0.0-voice_audio_001_20200101_100800.raw",
        ]
    )


def test_test_result_set_opdc_never_mutates_input_directory(tmp_path: Path) -> None:
    """ADR-0003: __init__ and process() MUST NOT call os.remove() on duplicates or .wav files."""
    opdc_root = tmp_path / "OPDC"
    sess_dir = opdc_root / "OPDC_S01_DEV_001_20200101_100000"
    sess_dir.mkdir(parents=True)

    accel_txt = (FIXTURES_DIR / "opdc_accel.csv").read_text(encoding="utf-8")
    react_txt = (FIXTURES_DIR / "synthetic_reaction_clean.csv").read_text(encoding="utf-8")

    # Populate belt placement + retry duplicates + pre-existing .wav sentinel
    (sess_dir / "OPDCv1.0.0-gait_belt_accel_001_20200101_100000.csv").write_text(
        accel_txt, encoding="utf-8"
    )
    (sess_dir / "OPDCv1.0.0-gait_belt_accel_001_20200101_100500.csv").write_text(
        accel_txt, encoding="utf-8"
    )
    (sess_dir / "OPDCv1.0.0-rest-tremor-left_accel_001_20200101_100000.csv").write_text(
        accel_txt, encoding="utf-8"
    )
    (sess_dir / "OPDCv1.0.0-reaction_react_001_20200101_100000.csv").write_text(
        react_txt, encoding="utf-8"
    )
    (sess_dir / "OPDCv1.0.0-reaction_react_001_20200101_100600.csv").write_text(
        react_txt, encoding="utf-8"
    )
    (sess_dir / "existing_audio.wav").write_bytes(b"RIFF-SENTINEL")

    before = compute_tree_manifest(opdc_root)

    trs = pdkit.TestResultSetOPDC(str(opdc_root))
    trs.process()

    # Source tree MUST be byte-for-byte unchanged (zero deletions, zero overwrites)
    verify_tree_unchanged(opdc_root, before)

    assert not trs.features.empty
    assert len(trs.features) == 1
    # Both belt gait and deduplicated reaction features were extracted
    cols = set(trs.features.columns)
    assert any("gait-belt-accel" in c for c in cols)
    assert any("reaction-react--mean_press_button_time" in c for c in cols)
    # Exactly one reaction feature column (deduplicated in memory, not duplicated)
    press_cols = [c for c in trs.features.columns if "mean_press_button_time" in c]
    assert len(press_cols) == 1
    assert trs.features[press_cols[0]].iloc[0] == pytest.approx(0.40, abs=1e-9)
