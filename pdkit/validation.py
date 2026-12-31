#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2026 Birkbeck College. All rights reserved.
#
# Licensed under the MIT license. See file LICENSE for details.

"""Lightweight, zero-dependency DataFrame schema validation for PDkit.

Replaces the unmaintained ``pandas-validator`` package while preserving
compatible ``DataFrameValidator`` and ``FloatColumnValidator`` interfaces
across Pandas 2.x and 3.x.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FloatColumnValidator:
    """Validate that a DataFrame column is numeric and within optional bounds."""

    label: str
    min_value: float | None = None
    max_value: float | None = None

    def is_valid(self, series: Any) -> bool:
        if not isinstance(series, pd.Series):
            return False
        if not pd.api.types.is_numeric_dtype(series.dtype):
            return False
        values = series.to_numpy(dtype=np.float64, copy=False)
        if np.isnan(values).any():
            return False
        if self.min_value is not None and bool(np.any(values < self.min_value)):
            return False
        if self.max_value is not None and bool(np.any(values > self.max_value)):
            return False
        return True


class DataFrameValidator:
    """Declarative DataFrame validator compatible with legacy ``pandas_validator`` subclasses."""

    column_num: int | None = None
    row_num: int | None = None

    def _column_validators(self) -> list[FloatColumnValidator]:
        validators: list[FloatColumnValidator] = []
        for cls in reversed(type(self).__mro__):
            for val in cls.__dict__.values():
                if isinstance(val, FloatColumnValidator):
                    validators.append(val)
        return validators

    def is_valid(self, df: Any) -> bool:
        if not isinstance(df, pd.DataFrame):
            return False
        if self.column_num is not None and len(df.columns) != self.column_num:
            return False
        if self.row_num is not None and len(df) != self.row_num:
            return False
        for col_val in self._column_validators():
            if col_val.label not in df.columns:
                return False
            if not col_val.is_valid(df[col_val.label]):
                return False
        return True
