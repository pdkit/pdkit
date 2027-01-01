"""Analytical ground-truth unit tests for ReactionProcessor (ADR-0001)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

import pdkit
from tests.parity.fixtures import FIXTURES_DIR

pytestmark = pytest.mark.unit


def _make_df(rows: list[tuple[float, bool, bool]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "td": [r[0] for r in rows],
            "x": [150.0] * len(rows),
            "y": [300.0] * len(rows),
            "bVis": [r[1] for r in rows],
            "bPres": [r[2] for r in rows],
        }
    )


def test_reaction_processor_matches_analytical_ground_truth() -> None:
    """Closed-form synthetic fixture: 4 clean trials with press=0.40s, release=0.30s."""
    rts = pdkit.ReactionTimeSeries().load(
        str(FIXTURES_DIR / "synthetic_reaction_clean.csv"), "opdc_react"
    )
    rp = pdkit.ReactionProcessor()
    press_t, raise_t, total_t = rp.reaction_times(rts)

    assert press_t == pytest.approx(0.40, abs=1e-9)
    assert raise_t == pytest.approx(0.30, abs=1e-9)
    assert total_t == pytest.approx(0.70, abs=1e-9)


def test_reaction_processor_handles_leading_idle_rows_without_unbound_local() -> None:
    """Mirrors HopkinsPD/pdspa054 starting with bVis=False, bPres=False (v1.5.0 crashed)."""
    rts = pdkit.ReactionTimeSeries().load(
        str(FIXTURES_DIR / "hopkinspd_2018_react.csv"), "opdc_react"
    )
    rp = pdkit.ReactionProcessor()
    press_t, raise_t, total_t = rp.reaction_times(rts)

    # Row 1: bVis=1 at td=1.003s; Row 2: bPres=1 at td=1.391s -> press=0.388s
    # Row 3: bVis=0 at td=2.003s; Row 4: bPres=0 at td=2.303s -> raise=0.300s
    assert press_t == pytest.approx(0.388, abs=1e-3)
    assert raise_t == pytest.approx(0.300, abs=1e-3)
    assert total_t == pytest.approx(0.688, abs=1e-3)


def test_reaction_processor_missed_trial_never_produces_negative_time() -> None:
    """A missed stimulus (visible then hidden without press) must not corrupt later trials."""
    df = _make_df(
        [
            # Trial 1: MISSED (never pressed)
            (0.0, True, False),
            (1.0, False, False),
            (1.2, False, False),  # trailing idle row
            # Trial 2: clean (press=0.50s, raise=0.25s)
            (5.0, True, False),
            (5.5, True, True),
            (6.0, False, True),  # stimulus disappears while finger held down
            (6.25, False, False),  # finger released
            (7.0, False, False),  # extra trailing idle row (must NOT emit duplicate 'up')
        ]
    )
    rp = pdkit.ReactionProcessor()
    press_t, raise_t, total_t = rp.reaction_times(df)

    assert press_t == pytest.approx(0.50, abs=1e-12)
    assert raise_t == pytest.approx(0.25, abs=1e-12)
    assert total_t == pytest.approx(0.75, abs=1e-12)


def test_reaction_processor_empty_or_no_responses_returns_nan_without_crash() -> None:
    rp = pdkit.ReactionProcessor()

    empty_df = _make_df([])
    p, r, t = rp.reaction_times(empty_df)
    assert math.isnan(p) and math.isnan(r) and math.isnan(t)

    # Stimulus shown and hidden with zero presses
    no_resp = _make_df([(0.0, True, False), (1.0, False, False)])
    p2, r2, t2 = rp.reaction_times(no_resp)
    assert math.isnan(p2) and math.isnan(r2) and math.isnan(t2)


def test_reaction_processor_extract_features_keys_and_prefix() -> None:
    rts = pdkit.ReactionTimeSeries().load(
        str(FIXTURES_DIR / "synthetic_reaction_clean.csv"), "opdc_react"
    )
    rp = pdkit.ReactionProcessor()
    feats = rp.extract_features(rts, pre="react-")
    assert set(feats.keys()) == {
        "react-mean_press_button_time",
        "react-mean_release_button_time",
        "react-mean_total_reaction_time",
    }
    assert feats["react-mean_press_button_time"] == pytest.approx(0.40, abs=1e-9)
    assert feats["react-mean_release_button_time"] == pytest.approx(0.30, abs=1e-9)
    assert feats["react-mean_total_reaction_time"] == pytest.approx(0.70, abs=1e-9)
