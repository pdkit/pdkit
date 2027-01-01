"""Pytest configuration supporting Phase 1 Pandas 2.3 -> 3.0 staging flags."""

from __future__ import annotations

import os

import pandas as pd


def pytest_configure(config) -> None:
    if os.getenv("PDKIT_PANDAS3_STAGING") == "1":
        if hasattr(pd.options.mode, "copy_on_write"):
            pd.options.mode.copy_on_write = "warn"
        if hasattr(pd.options, "future") and hasattr(pd.options.future, "infer_string"):
            pd.options.future.infer_string = True
