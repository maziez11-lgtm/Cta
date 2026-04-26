"""Small shared helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

TRADING_DAYS_PER_YEAR = 252


def load_config(path: str | Path = "config.yaml") -> dict:
    """Load the YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


def business_days(start: str, end: str) -> pd.DatetimeIndex:
    """Business-day calendar between two dates (inclusive)."""
    return pd.bdate_range(start=start, end=end)


def annualization_factor(periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Square-root-of-time annualization factor."""
    return float(periods_per_year) ** 0.5
