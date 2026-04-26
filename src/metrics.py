"""Performance metrics for backtest output."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import TRADING_DAYS_PER_YEAR


def _to_series(x: pd.Series | np.ndarray) -> pd.Series:
    return x if isinstance(x, pd.Series) else pd.Series(x)


_VOL_EPS = 1e-12  # treat sub-epsilon stdev as zero (avoids float noise blow-ups)


def sharpe(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized Sharpe ratio (rf=0)."""
    r = _to_series(returns).dropna()
    sd = r.std(ddof=0)
    if not np.isfinite(sd) or sd <= _VOL_EPS:
        return 0.0
    return float(r.mean() / sd * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized Sortino ratio using downside deviation."""
    r = _to_series(returns).dropna()
    downside = r[r < 0]
    if len(downside) == 0:
        return 0.0
    dd = downside.std(ddof=0)
    if not np.isfinite(dd) or dd <= _VOL_EPS:
        return 0.0
    return float(r.mean() / dd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough drawdown of the cumulative return curve.

    Returns a non-positive number (e.g. -0.23 means a 23% drawdown).
    """
    r = _to_series(returns).fillna(0.0)
    equity = (1.0 + r).cumprod()
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0
    return float(drawdown.min()) if len(drawdown) else 0.0


def calmar(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized return / |max drawdown|."""
    r = _to_series(returns).dropna()
    if len(r) == 0:
        return 0.0
    ann_ret = (1.0 + r).prod() ** (periods_per_year / max(len(r), 1)) - 1.0
    mdd = max_drawdown(r)
    if mdd == 0:
        return 0.0
    return float(ann_ret / abs(mdd))


def hit_rate(returns: pd.Series) -> float:
    """Fraction of days with strictly positive return."""
    r = _to_series(returns).dropna()
    if len(r) == 0:
        return 0.0
    return float((r > 0).mean())


def avg_win_loss(returns: pd.Series) -> tuple[float, float]:
    """(average winning day, average losing day) — both expressed as returns."""
    r = _to_series(returns).dropna()
    wins = r[r > 0]
    losses = r[r < 0]
    return (
        float(wins.mean()) if len(wins) else 0.0,
        float(losses.mean()) if len(losses) else 0.0,
    )


def turnover(positions: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized turnover = sum(|delta_position|) per year, in units of |position|."""
    p = _to_series(positions).fillna(0.0)
    if len(p) == 0:
        return 0.0
    daily = p.diff().abs().sum() / len(p)
    return float(daily * periods_per_year)


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    r = _to_series(returns).dropna()
    if len(r) == 0:
        return 0.0
    return float((1.0 + r).prod() ** (periods_per_year / len(r)) - 1.0)


def annualized_vol(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    r = _to_series(returns).dropna()
    return float(r.std(ddof=0) * np.sqrt(periods_per_year))


def summary(
    returns: pd.Series,
    positions: pd.Series | None = None,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """One-shot summary of all the headline metrics."""
    win, loss = avg_win_loss(returns)
    out = {
        "ann_return": annualized_return(returns, periods_per_year),
        "ann_vol": annualized_vol(returns, periods_per_year),
        "sharpe": sharpe(returns, periods_per_year),
        "sortino": sortino(returns, periods_per_year),
        "calmar": calmar(returns, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "hit_rate": hit_rate(returns),
        "avg_win": win,
        "avg_loss": loss,
    }
    if positions is not None:
        out["turnover"] = turnover(positions, periods_per_year)
    return pd.Series(out, name="metrics")
