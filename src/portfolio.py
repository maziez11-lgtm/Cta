"""Position sizing: vol targeting on top of a raw signal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import TRADING_DAYS_PER_YEAR


def vol_target_position(
    signal: pd.Series,
    returns: pd.Series,
    target_vol: float = 0.15,
    vol_lookback: int = 60,
    max_leverage: float = 3.0,
    annualization: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Convert a raw signal in [-1, 1] into a vol-targeted position.

    position_t = signal_t * target_vol / realized_vol_t,  capped at +/- max_leverage.

    Parameters
    ----------
    signal : Series in [-1, 1].
    returns : daily returns of the underlying (same index as `signal`).
    target_vol : annualized volatility target (e.g. 0.15 = 15%).
    vol_lookback : window (business days) for realized vol estimation.
    max_leverage : absolute cap on the resulting position.
    annualization : trading days per year for vol annualization.
    """
    if not signal.index.equals(returns.index):
        signal, returns = signal.align(returns, join="inner")

    realized_vol = returns.rolling(
        vol_lookback, min_periods=max(10, vol_lookback // 2)
    ).std() * np.sqrt(annualization)
    realized_vol = realized_vol.replace(0.0, np.nan)

    raw_position = signal * (target_vol / realized_vol)
    position = raw_position.clip(lower=-max_leverage, upper=max_leverage)
    # Lag by 1 day: signal computed at close_t, position held from t+1 onward.
    position = position.shift(1).fillna(0.0)
    return position.rename("position")
