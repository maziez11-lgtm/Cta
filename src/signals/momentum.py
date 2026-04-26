"""Trend-following signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Signal


class TimeSeriesMomentum(Signal):
    """Sign of the trailing total return over `lookback_days`.

    Output is in {-1, 0, +1}, scaled smoothly near zero by a tanh of the
    trailing return / its trailing volatility so it doesn't whipsaw on
    near-flat windows.
    """

    name = "ts_momentum"

    def __init__(self, lookback_days: int = 252):
        if lookback_days < 2:
            raise ValueError("lookback_days must be >= 2")
        self.lookback_days = int(lookback_days)

    def _raw(self, prices: pd.Series) -> pd.Series:
        rets = prices.pct_change()
        trailing = prices.pct_change(self.lookback_days)
        # Scale by trailing realized vol so signal magnitudes are comparable.
        vol = rets.rolling(self.lookback_days, min_periods=20).std() * np.sqrt(self.lookback_days)
        z = trailing / vol.replace(0.0, np.nan)
        return np.tanh(z.fillna(0.0))


class EWMACrossover(Signal):
    """Dunn/Winton-style exponentially-weighted moving average crossover.

    The raw signal is `(EMA_fast - EMA_slow)` normalized by the trailing
    volatility of the price level (in price units) so its magnitude is
    interpretable across regimes. We then squash with tanh so the output
    sits in [-1, 1].
    """

    name = "ewmac"

    def __init__(self, fast: int = 32, slow: int = 128):
        if fast >= slow:
            raise ValueError("`fast` must be < `slow`")
        self.fast = int(fast)
        self.slow = int(slow)

    def _raw(self, prices: pd.Series) -> pd.Series:
        ema_fast = prices.ewm(span=self.fast, adjust=False).mean()
        ema_slow = prices.ewm(span=self.slow, adjust=False).mean()
        spread = ema_fast - ema_slow
        # Normalize by rolling stdev of daily price changes scaled to slow horizon.
        price_vol = prices.diff().rolling(self.slow, min_periods=self.fast).std() * np.sqrt(
            self.slow
        )
        z = spread / price_vol.replace(0.0, np.nan)
        return np.tanh(z.fillna(0.0))
