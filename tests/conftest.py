"""Pytest configuration supporting Pandas 2.3 staging and Pandas 3.x runs."""

from __future__ import annotations

import os

import pandas as pd


def pytest_configure(config) -> None:
    pd_major = int(pd.__version__.split(".")[0])
    if os.getenv("PDKIT_PANDAS3_STAGING") == "1" and pd_major < 3:
        if hasattr(pd.options.mode, "copy_on_write"):
            pd.options.mode.copy_on_write = "warn"
        if hasattr(pd.options, "future") and hasattr(pd.options.future, "infer_string"):
            pd.options.future.infer_string = True
