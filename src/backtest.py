"""Vectorized backtest engine."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import metrics as metrics_mod


@dataclass
class BacktestResult:
    """Container for backtest output."""

    pnl: pd.Series  # daily strategy return (net of costs)
    gross_pnl: pd.Series  # daily strategy return before costs
    cost: pd.Series  # daily cost drag
    positions: pd.Series  # held position, in vol-target units
    trades: pd.Series  # daily change in position
    equity: pd.Series  # cumulative equity curve (start = 1.0)

    def metrics(self) -> pd.Series:
        return metrics_mod.summary(self.pnl, self.positions)


@dataclass
class Backtest:
    """Run a vol-targeted strategy on a continuous price series.

    Parameters
    ----------
    prices : Series
        Adjusted continuous price (used to compute returns).
    positions : Series
        Position series, already lagged so that `positions[t]` is the
        position held over day `t` (i.e. earned return `prices.pct_change()[t]`).
    cost_bps : float
        Round-trip transaction cost charged on |delta position|, in basis points.
    """

    prices: pd.Series
    positions: pd.Series
    cost_bps: float = 5.0
    _result: BacktestResult | None = field(default=None, init=False, repr=False)

    def run(self) -> BacktestResult:
        prices = self.prices.astype(float).dropna()
        positions = self.positions.reindex(prices.index).fillna(0.0)
        returns = prices.pct_change().fillna(0.0)

        gross = positions * returns
        trades = positions.diff().abs().fillna(positions.abs())
        cost = trades * (self.cost_bps / 10_000.0)
        pnl = gross - cost
        equity = (1.0 + pnl).cumprod()

        self._result = BacktestResult(
            pnl=pnl.rename("pnl"),
            gross_pnl=gross.rename("gross_pnl"),
            cost=cost.rename("cost"),
            positions=positions.rename("position"),
            trades=positions.diff().fillna(positions).rename("trade"),
            equity=equity.rename("equity"),
        )
        return self._result

    @property
    def result(self) -> BacktestResult:
        if self._result is None:
            return self.run()
        return self._result

    def metrics(self) -> pd.Series:
        return self.result.metrics()


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Helper: drawdown series (equity / running-peak - 1)."""
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    return equity / equity.cummax() - 1.0


__all__ = ["Backtest", "BacktestResult", "drawdown_series"]
