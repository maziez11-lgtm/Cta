"""Abstract base class for signals."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Signal(ABC):
    """A signal maps a price series to a [-1, 1] strength series.

    Subclasses implement `_raw(prices)` which may return any unbounded
    series; the public `generate` method clips to [-1, 1] so that all
    signals share a comparable scale before vol targeting.
    """

    name: str = "Signal"

    @abstractmethod
    def _raw(self, prices: pd.Series) -> pd.Series:
        """Return the raw (unclipped) signal."""
        ...

    def generate(self, prices: pd.Series) -> pd.Series:
        if not isinstance(prices, pd.Series):
            raise TypeError("Signal.generate expects a pd.Series of prices.")
        raw = self._raw(prices.astype(float))
        clipped = raw.clip(-1.0, 1.0)
        return clipped.rename(self.name).replace([np.inf, -np.inf], 0.0).fillna(0.0)
