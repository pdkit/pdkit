"""Unit tests for the versioned golden baseline generator and manifest integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.parity.fixtures import generate_raw_fixtures
from tests.parity.generate_golden import (
    generate_versioned_baseline,
    verify_golden_manifest,
)
from tests.parity.staging import compute_tree_manifest, verify_tree_unchanged

pytestmark = pytest.mark.unit


def test_versioned_public_baseline_manifest_and_adr_bump(tmp_path: Path) -> None:
    out_v1 = tmp_path / "v1.5.0"
    generate_versioned_baseline(
        track="public",
        baseline_version="v1.5.0",
        output_dir=out_v1,
        only_sections={"reaction"},
        include_voice=False,
    )
    manifest = verify_golden_manifest(out_v1)
    assert manifest["baseline_version"] == "v1.5.0"
    assert manifest["track"] == "public"
    assert manifest["adr_refs"] == []
    assert "checkpoints_arrays.npz" in manifest["file_sha256"]

    meta = json.loads((out_v1 / "checkpoints_metadata.json").read_text(encoding="utf-8"))
    # Post ADR-0001, HopkinsPD 2018 fixture (starts with bVis=0, bPres=NaN) succeeds cleanly
    assert meta["reaction"]["hopkinspd_2018_react"]["stage_4_features"]["status"] == "ok"
    assert meta["reaction"]["synthetic_reaction_clean"]["stage_4_features"]["press_t"] == pytest.approx(0.40, abs=1e-9)

    # Missing ADR file must fail fast
    with pytest.raises(FileNotFoundError):
        generate_versioned_baseline(
            track="public",
            baseline_version="v1.5.0+adr0001",
            output_dir=tmp_path / "bad_adr",
            bump_adr=tmp_path / "does_not_exist.md",
            only_sections={"reaction"},
            include_voice=False,
        )

    # Valid ADR file is recorded and --only merges cleanly onto base_golden_dir
    adr_file = tmp_path / "ADR-0001-test.md"
    adr_file.write_text("# ADR-0001\n", encoding="utf-8")
    out_v2 = tmp_path / "v1.5.0+adr0001"
    generate_versioned_baseline(
        track="public",
        baseline_version="v1.5.0+adr0001",
        output_dir=out_v2,
        bump_adr=adr_file,
        base_golden_dir=out_v1,
        only_sections={"reaction"},
        include_voice=False,
    )
    m2 = verify_golden_manifest(out_v2)
    assert len(m2["adr_refs"]) == 1
    assert "ADR-0001-test.md" in m2["adr_refs"][0]

    # Tampering with checkpoints_metadata.json must be caught by verify_golden_manifest
    (out_v2 / "checkpoints_metadata.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_golden_manifest(out_v2)


def test_private_track_capture_is_read_only_and_pii_free(tmp_path: Path) -> None:
    fixtures_dir = tmp_path / "raw_fixtures"
    paths = generate_raw_fixtures(fixtures_dir)

    corpus = tmp_path / "private_corpus"
    opdc_sess = corpus / "OPDC" / "SECRET_ID_IMEI_351870082927220"
    opdc_sess.mkdir(parents=True)
    (opdc_sess / "OPDCv1.0.0-rest-tremor-left_accel_351870082927220.csv").write_text(
        paths["opdc_accel"].read_text(encoding="utf-8"), encoding="utf-8"
    )
    (opdc_sess / "OPDCv1.0.0-gait_pocket_accel_351870082927220.csv").write_text(
        paths["opdc_gait_accel"].read_text(encoding="utf-8"), encoding="utf-8"
    )
    (opdc_sess / "OPDCv1.0.0-gait_pocket_gyro_351870082927220.csv").write_text(
        paths["opdc_gait_gyro"].read_text(encoding="utf-8"), encoding="utf-8"
    )
    (opdc_sess / "OPDCv1.0.0-dexterity-left_tap_351870082927220.csv").write_text(
        paths["opdc_ft"].read_text(encoding="utf-8"), encoding="utf-8"
    )
    (opdc_sess / "OPDCv1.0.0-reaction_react_351870082927220.csv").write_text(
        paths["opdc_react"].read_text(encoding="utf-8"), encoding="utf-8"
    )

    before = compute_tree_manifest(corpus)
    out_priv = tmp_path / "golden_private"
    generate_versioned_baseline(
        track="private",
        baseline_version="v1.5.0",
        output_dir=out_priv,
        data_dir=corpus,
        include_voice=False,
    )
    verify_tree_unchanged(corpus, before)
    verify_golden_manifest(out_priv)

    meta_text = (out_priv / "checkpoints_metadata.json").read_text(encoding="utf-8")
    assert "351870082927220" not in meta_text
    assert "SECRET_ID" not in meta_text
    assert "opdc_s01" in meta_text

    with np.load(out_priv / "checkpoints_arrays.npz") as npz:
        assert "opdc_s01__gait_accel_0__stage3_strike_indices" in npz.files
        assert "opdc_s01__gait_gyro_0__mag" in npz.files
