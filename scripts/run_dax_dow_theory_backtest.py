"""Backtest DowTheoryTrend on the DAX at 10x leverage.

Tries live 5y Yahoo Finance data for ^GDAXI first; if that isn't reachable
(e.g. a sandboxed environment with restricted outbound network access),
falls back to synthetic DAX-like OHLCV data and says so explicitly rather
than presenting synthetic results as if they were live-market ones.

Usage:
    python scripts/run_dax_dow_theory_backtest.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.backtest import Backtest
from src.data_loader import fetch_dax_yahoo, generate_synthetic_dax_ohlcv
from src.signals.dow_theory import DowTheoryTrend
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
LEVERAGE = 10.0


def load_dax_ohlcv() -> tuple[pd.DataFrame, str]:
    try:
        ohlcv = fetch_dax_yahoo(period="5y", interval="1d")
        return ohlcv, "live Yahoo Finance data for ^GDAXI"
    except RuntimeError as exc:
        print(f"[warning] fetch_dax_yahoo() failed: {exc}")
        print("[warning] falling back to synthetic DAX-like OHLCV data.")
        return (
            generate_synthetic_dax_ohlcv(years=5),
            "synthetic DAX-like data (NOT live market data)",
        )


def trade_stats(positions: pd.Series, pnl: pd.Series) -> tuple[int, float]:
    """Number of trade episodes and the fraction with positive cumulative
    return. A trade episode is a maximal run of consecutive days holding a
    non-zero position of one sign."""
    pos_sign = positions.apply(lambda x: 0 if x == 0 else (1 if x > 0 else -1))
    episode_id = (pos_sign != pos_sign.shift(1)).cumsum()

    episodes = []
    for _eid, group in pnl.groupby(episode_id):
        if pos_sign.loc[group.index].iloc[0] == 0:
            continue
        episodes.append(group.sum())

    if not episodes:
        return 0, 0.0
    wins = sum(1 for r in episodes if r > 0)
    return len(episodes), wins / len(episodes)


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    dow_cfg = cfg["signal"]["dow_theory"]
    cost_bps = cfg["costs"]["bps_per_trade"]

    ohlcv, source = load_dax_ohlcv()
    print(f"Data source: {source}")
    print(f"Bars: {len(ohlcv)}  ({ohlcv.index[0].date()} .. {ohlcv.index[-1].date()})")

    strategy = DowTheoryTrend(
        ema_fast=dow_cfg["ema_fast"],
        ema_slow=dow_cfg["ema_slow"],
        slope_lookback=dow_cfg["slope_lookback"],
        swing_order=dow_cfg["swing_order"],
        volume_ma_window=dow_cfg["volume_ma_window"],
        volume_multiplier=dow_cfg["volume_multiplier"],
    )
    diagnostics = strategy.compute(ohlcv)
    signal = diagnostics["signal"]

    # Lag by 1 bar: signal decided at close_t, position held from t+1 onward.
    positions = (signal.shift(1).fillna(0.0) * LEVERAGE).rename("position")

    bt = Backtest(prices=ohlcv["close"], positions=positions, cost_bps=cost_bps)
    result = bt.run()
    metrics = result.metrics()

    n_trades, win_rate = trade_stats(result.positions, result.pnl)

    print("\n=== DowTheoryTrend on DAX — leverage 10:1 ===")
    print(metrics.round(4).to_string())
    print(f"\nnumber_of_trades   {n_trades}")
    print(f"trade_win_rate     {win_rate:.4f}")

    print("\n--- headline ---")
    print(f"Sharpe          : {metrics['sharpe']:.3f}")
    print(f"Max drawdown    : {metrics['max_drawdown']:.2%}")
    print(f"Trade win rate  : {win_rate:.2%}")
    print(f"Number of trades: {n_trades}")


if __name__ == "__main__":
    main()
