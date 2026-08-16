"""Dow Theory-style trend-following signal with volume confirmation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from .base import Signal

SWING_COLUMNS = ["index", "price", "kind", "confirmed_at"]


class DowTheoryTrend(Signal):
    """Trend-following signal built on the classic three planks of Dow Theory.

    1. Primary trend: the slope of the slow EMA (default 200-period) over a
       trailing window, positive or negative.
    2. Secondary trend confirmation: whether the fast EMA (default 50-period)
       sits above or below the slow EMA.
    3. Price structure: swing highs/lows are detected with
       `scipy.signal.argrelextrema` and classified as a sequence of
       higher-highs / higher-lows (uptrend) or lower-highs / lower-lows
       (downtrend).

    A long entry additionally requires a breakout above the most recent
    confirmed swing high on volume above its rolling average (short entries
    mirror this on the downside). Positions exit on a structure break (the
    trend's most recent higher-low, for longs, or lower-high, for shorts,
    is violated) or when the fast/slow EMAs cross against the position.

    A swing found by `argrelextrema` with `order=swing_order` needs
    `swing_order` bars on both sides to be identified, so a swing at bar `i`
    only becomes usable in the signal from bar `i + swing_order` onward.
    This confirmation lag keeps the signal free of look-ahead bias.

    This signal needs OHLCV data (close + volume, plus optional high/low
    for swing detection) rather than a single price series, so it does not
    implement the base `Signal.generate(prices)` contract. Use
    `generate_from_ohlcv(ohlcv)` instead.
    """

    name = "dow_theory"

    def __init__(
        self,
        ema_fast: int = 50,
        ema_slow: int = 200,
        slope_lookback: int = 20,
        swing_order: int = 5,
        volume_ma_window: int = 20,
        volume_multiplier: float = 1.0,
    ):
        if ema_fast >= ema_slow:
            raise ValueError("`ema_fast` must be < `ema_slow`")
        if slope_lookback < 1:
            raise ValueError("slope_lookback must be >= 1")
        if swing_order < 1:
            raise ValueError("swing_order must be >= 1")
        if volume_ma_window < 1:
            raise ValueError("volume_ma_window must be >= 1")
        if volume_multiplier <= 0:
            raise ValueError("volume_multiplier must be > 0")
        self.ema_fast = int(ema_fast)
        self.ema_slow = int(ema_slow)
        self.slope_lookback = int(slope_lookback)
        self.swing_order = int(swing_order)
        self.volume_ma_window = int(volume_ma_window)
        self.volume_multiplier = float(volume_multiplier)

    def _raw(self, prices: pd.Series) -> pd.Series:
        raise NotImplementedError(
            "DowTheoryTrend requires OHLCV data with volume; call "
            "generate_from_ohlcv(ohlcv) instead of generate(prices)."
        )

    # ------------------------------------------------------------------
    # Primary + secondary trend
    # ------------------------------------------------------------------

    def ema_trend_state(self, close: pd.Series) -> pd.DataFrame:
        """EMA fast/slow, primary trend slope sign, and crossover state.

        `primary_trend` is +1/-1/0 for the slow EMA slope over
        `slope_lookback` bars; `cross_state` is +1/-1 for fast EMA above or
        below slow EMA.
        """
        close = close.astype(float)
        ema_fast = close.ewm(span=self.ema_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.ema_slow, adjust=False).mean()
        slope = ema_slow.diff(self.slope_lookback)
        return pd.DataFrame(
            {
                "ema_fast": ema_fast,
                "ema_slow": ema_slow,
                "primary_trend": np.sign(slope),
                "cross_state": np.sign(ema_fast - ema_slow),
            },
            index=close.index,
        )

    # ------------------------------------------------------------------
    # Swing structure
    # ------------------------------------------------------------------

    def swing_points(self, high: pd.Series, low: pd.Series) -> pd.DataFrame:
        """Detect swing highs/lows and when each becomes knowable.

        Returns a DataFrame with columns `index`, `price`, `kind`
        ('high'/'low'), and `confirmed_at` (the earliest index at which the
        swing is available for use in the signal), sorted by `index`.
        """
        order = self.swing_order
        n = len(high)
        high_vals = high.to_numpy()
        low_vals = low.to_numpy()
        high_idx = argrelextrema(high_vals, np.greater, order=order)[0]
        low_idx = argrelextrema(low_vals, np.less, order=order)[0]

        rows = []
        for i in high_idx:
            confirmed_pos = min(i + order, n - 1)
            rows.append(
                {
                    "index": high.index[i],
                    "price": float(high_vals[i]),
                    "kind": "high",
                    "confirmed_at": high.index[confirmed_pos],
                }
            )
        for i in low_idx:
            confirmed_pos = min(i + order, n - 1)
            rows.append(
                {
                    "index": low.index[i],
                    "price": float(low_vals[i]),
                    "kind": "low",
                    "confirmed_at": low.index[confirmed_pos],
                }
            )

        if not rows:
            return pd.DataFrame(columns=SWING_COLUMNS)
        return pd.DataFrame(rows, columns=SWING_COLUMNS).sort_values("index").reset_index(drop=True)

    @staticmethod
    def classify_swings(swings: pd.DataFrame) -> pd.DataFrame:
        """Label each swing HH/LH (highs) or HL/LL (lows) vs. the prior
        swing of the same kind. The first high and first low are unlabeled
        (no prior swing to compare against).
        """
        labeled = swings.copy()
        labeled["label"] = None
        prev_high = None
        prev_low = None
        for i, row in labeled.iterrows():
            if row["kind"] == "high":
                if prev_high is not None:
                    labeled.at[i, "label"] = "HH" if row["price"] > prev_high else "LH"
                prev_high = row["price"]
            else:
                if prev_low is not None:
                    labeled.at[i, "label"] = "HL" if row["price"] > prev_low else "LL"
                prev_low = row["price"]
        return labeled

    def structure_state(self, index: pd.Index, swings: pd.DataFrame) -> pd.DataFrame:
        """Time series of market structure derived from classified swings.

        Returns a DataFrame aligned to `index` with:
          - `structure`: 'uptrend' (last high=HH and last low=HL),
            'downtrend' (last high=LH and last low=LL), or 'none'.
          - `last_swing_high` / `last_swing_low`: most recent confirmed
            swing price of each kind (for breakout detection).
          - `last_hl_level` / `last_lh_level`: most recent swing low
            labeled HL / swing high labeled LH (for structure-break exits).
        """
        structure = pd.Series("none", index=index, dtype=object)
        last_swing_high = pd.Series(np.nan, index=index, dtype=float)
        last_swing_low = pd.Series(np.nan, index=index, dtype=float)
        last_hl_level = pd.Series(np.nan, index=index, dtype=float)
        last_lh_level = pd.Series(np.nan, index=index, dtype=float)

        if swings.empty:
            return pd.DataFrame(
                {
                    "structure": structure,
                    "last_swing_high": last_swing_high,
                    "last_swing_low": last_swing_low,
                    "last_hl_level": last_hl_level,
                    "last_lh_level": last_lh_level,
                }
            )

        labeled = self.classify_swings(swings).sort_values("confirmed_at").reset_index(drop=True)
        events = list(labeled.itertuples())

        cur_structure = "none"
        cur_high = np.nan
        cur_low = np.nan
        cur_hl = np.nan
        cur_lh = np.nan
        last_high_label = None
        last_low_label = None
        ei = 0
        n_events = len(events)

        for i, t in enumerate(index):
            while ei < n_events and events[ei].confirmed_at <= t:
                ev = events[ei]
                if ev.kind == "high":
                    cur_high = ev.price
                    last_high_label = ev.label
                    if ev.label == "LH":
                        cur_lh = ev.price
                else:
                    cur_low = ev.price
                    last_low_label = ev.label
                    if ev.label == "HL":
                        cur_hl = ev.price
                if last_high_label == "HH" and last_low_label == "HL":
                    cur_structure = "uptrend"
                elif last_high_label == "LH" and last_low_label == "LL":
                    cur_structure = "downtrend"
                else:
                    cur_structure = "none"
                ei += 1
            structure.iloc[i] = cur_structure
            last_swing_high.iloc[i] = cur_high
            last_swing_low.iloc[i] = cur_low
            last_hl_level.iloc[i] = cur_hl
            last_lh_level.iloc[i] = cur_lh

        return pd.DataFrame(
            {
                "structure": structure,
                "last_swing_high": last_swing_high,
                "last_swing_low": last_swing_low,
                "last_hl_level": last_hl_level,
                "last_lh_level": last_lh_level,
            }
        )

    # ------------------------------------------------------------------
    # Volume confirmation
    # ------------------------------------------------------------------

    def volume_confirmation(self, volume: pd.Series) -> pd.Series:
        """True where volume exceeds `volume_multiplier` times its rolling
        average over `volume_ma_window` bars."""
        volume = volume.astype(float)
        volume_ma = volume.rolling(self.volume_ma_window, min_periods=self.volume_ma_window).mean()
        return (volume > volume_ma * self.volume_multiplier).rename("volume_confirmed")

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Run the full Dow Theory pipeline and return all diagnostics plus
        the resulting position signal (`signal`, in {-1, 0, +1})."""
        required = {"close", "volume"}
        missing = required - set(ohlcv.columns)
        if missing:
            raise ValueError(f"ohlcv is missing required columns: {sorted(missing)}")

        close = ohlcv["close"].astype(float)
        volume = ohlcv["volume"].astype(float)
        high = ohlcv["high"].astype(float) if "high" in ohlcv.columns else close
        low = ohlcv["low"].astype(float) if "low" in ohlcv.columns else close

        trend = self.ema_trend_state(close)
        swings = self.swing_points(high, low)
        structure = self.structure_state(close.index, swings)
        volume_confirmed = self.volume_confirmation(volume)

        out = pd.concat([trend, structure], axis=1)
        out["volume_confirmed"] = volume_confirmed.fillna(False)
        out["close"] = close

        signal = pd.Series(0.0, index=close.index)
        position = 0
        cross = out["cross_state"].to_numpy()
        struct = out["structure"].to_numpy()
        vol_ok = out["volume_confirmed"].to_numpy()
        prior_high = out["last_swing_high"].to_numpy()
        prior_low = out["last_swing_low"].to_numpy()
        hl_level = out["last_hl_level"].to_numpy()
        lh_level = out["last_lh_level"].to_numpy()
        close_vals = close.to_numpy()

        for i in range(len(out)):
            if position == 0:
                breakout_up = not np.isnan(prior_high[i]) and close_vals[i] > prior_high[i]
                breakout_down = not np.isnan(prior_low[i]) and close_vals[i] < prior_low[i]
                if cross[i] > 0 and struct[i] == "uptrend" and breakout_up and vol_ok[i]:
                    position = 1
                elif cross[i] < 0 and struct[i] == "downtrend" and breakout_down and vol_ok[i]:
                    position = -1
            elif position == 1:
                structure_break = not np.isnan(hl_level[i]) and close_vals[i] < hl_level[i]
                if structure_break or cross[i] < 0:
                    position = 0
            elif position == -1:
                structure_break = not np.isnan(lh_level[i]) and close_vals[i] > lh_level[i]
                if structure_break or cross[i] > 0:
                    position = 0
            signal.iloc[i] = float(position)

        out["signal"] = signal
        return out

    def generate_from_ohlcv(self, ohlcv: pd.DataFrame) -> pd.Series:
        """Return the {-1, 0, +1} position signal for OHLCV data with at
        least `close` and `volume` columns (`high`/`low` optional, falling
        back to `close` for swing detection)."""
        return self.compute(ohlcv)["signal"].rename(self.name)
