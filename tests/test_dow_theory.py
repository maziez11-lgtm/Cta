"""Unit tests for the Dow Theory trend-following signal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import generate_synthetic_dax_ohlcv
from src.signals.dow_theory import DowTheoryTrend


def _ramp(start: float, end: float, steps: int) -> np.ndarray:
    return np.linspace(start, end, steps, endpoint=False)


def zigzag_series(order: int = 3) -> pd.Series:
    """A deterministic zigzag with known turning points:

    trough1=90, peak1=115, trough2=100 (HL), peak2=130 (HH),
    trough3=110 (HL), peak3=140 (HH), then a short trailing decline so
    peak3 also has neighbors on both sides.

    Segment lengths are well above `order` so every turning point is a
    strict local extremum that argrelextrema(order=order) can detect.
    """
    segments = [
        _ramp(100, 90, 10),  # -> trough1 = 90
        _ramp(90, 115, 10),  # -> peak1 = 115
        _ramp(115, 100, 10),  # -> trough2 = 100 (HL vs 90)
        _ramp(100, 130, 10),  # -> peak2 = 130 (HH vs 115)
        _ramp(130, 110, 10),  # -> trough3 = 110 (HL vs 100)
        _ramp(110, 140, 10),  # -> peak3 = 140 (HH vs 130)
        _ramp(140, 130, 10),  # trailing decline so peak3 is interior
    ]
    values = np.concatenate(segments)
    idx = pd.bdate_range("2020-01-01", periods=len(values))
    return pd.Series(values, index=idx, name="price")


@pytest.fixture
def signal() -> DowTheoryTrend:
    return DowTheoryTrend(swing_order=3)


# ---------------------------------------------------------------------------
# Swing detection
# ---------------------------------------------------------------------------


def test_swing_points_finds_expected_turning_points(signal):
    prices = zigzag_series(order=3)
    swings = signal.swing_points(prices, prices)

    highs = swings[swings["kind"] == "high"]["price"].tolist()
    lows = swings[swings["kind"] == "low"]["price"].tolist()

    assert highs == pytest.approx([115, 130, 140], abs=1e-6)
    assert lows == pytest.approx([90, 100, 110], abs=1e-6)


def test_swing_points_confirmed_at_is_order_bars_later(signal):
    prices = zigzag_series(order=3)
    swings = signal.swing_points(prices, prices)

    first_high = swings[swings["kind"] == "high"].iloc[0]
    swing_pos = prices.index.get_loc(first_high["index"])
    confirmed_pos = prices.index.get_loc(first_high["confirmed_at"])
    assert confirmed_pos == swing_pos + signal.swing_order


def test_swing_points_empty_on_monotonic_series(signal):
    prices = pd.Series(
        np.arange(1, 51, dtype=float), index=pd.bdate_range("2020-01-01", periods=50)
    )
    swings = signal.swing_points(prices, prices)
    assert swings.empty


def test_classify_swings_labels_hh_hl_sequence(signal):
    prices = zigzag_series(order=3)
    swings = signal.swing_points(prices, prices)
    labeled = signal.classify_swings(swings)

    high_labels = labeled[labeled["kind"] == "high"]["label"].tolist()
    low_labels = labeled[labeled["kind"] == "low"]["label"].tolist()

    assert high_labels == [None, "HH", "HH"]
    assert low_labels == [None, "HL", "HL"]


def test_classify_swings_labels_lh_ll_sequence(signal):
    # Mirror image of the uptrend zigzag: descending peaks and troughs.
    prices = zigzag_series(order=3).iloc[::-1].reset_index(drop=True)
    prices.index = pd.bdate_range("2020-01-01", periods=len(prices))
    swings = signal.swing_points(prices, prices)
    labeled = signal.classify_swings(swings)

    high_labels = labeled[labeled["kind"] == "high"]["label"].tolist()
    low_labels = labeled[labeled["kind"] == "low"]["label"].tolist()

    assert high_labels == [None, "LH", "LH"]
    assert low_labels == [None, "LL", "LL"]


def test_structure_state_reaches_uptrend_after_hh_and_hl(signal):
    prices = zigzag_series(order=3)
    swings = signal.swing_points(prices, prices)
    structure = signal.structure_state(prices.index, swings)

    assert structure["structure"].iloc[-1] == "uptrend"
    # Before any swing highs/lows are confirmed, structure must be "none".
    assert structure["structure"].iloc[0] == "none"


def test_structure_state_no_swings_returns_none_throughout(signal):
    idx = pd.bdate_range("2020-01-01", periods=20)
    empty_swings = pd.DataFrame(columns=["index", "price", "kind", "confirmed_at"])
    structure = signal.structure_state(idx, empty_swings)
    assert (structure["structure"] == "none").all()
    assert structure["last_swing_high"].isna().all()


# ---------------------------------------------------------------------------
# EMA trend classification
# ---------------------------------------------------------------------------


def test_ema_trend_state_uptrend_series(signal):
    idx = pd.bdate_range("2020-01-01", periods=400)
    prices = pd.Series(np.linspace(100, 300, len(idx)), index=idx)
    trend = signal.ema_trend_state(prices)

    tail = trend.iloc[-1]
    assert tail["ema_fast"] > tail["ema_slow"]
    assert tail["cross_state"] == 1.0
    assert tail["primary_trend"] == 1.0


def test_ema_trend_state_downtrend_series(signal):
    idx = pd.bdate_range("2020-01-01", periods=400)
    prices = pd.Series(np.linspace(300, 100, len(idx)), index=idx)
    trend = signal.ema_trend_state(prices)

    tail = trend.iloc[-1]
    assert tail["ema_fast"] < tail["ema_slow"]
    assert tail["cross_state"] == -1.0
    assert tail["primary_trend"] == -1.0


def test_ema_trend_state_flat_series_has_no_slope(signal):
    idx = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.Series(100.0, index=idx)
    trend = signal.ema_trend_state(prices)
    assert trend["primary_trend"].iloc[-1] == 0.0


def test_constructor_rejects_fast_ge_slow():
    with pytest.raises(ValueError):
        DowTheoryTrend(ema_fast=200, ema_slow=50)


# ---------------------------------------------------------------------------
# Volume confirmation
# ---------------------------------------------------------------------------


def test_volume_confirmation_flags_spikes_above_rolling_mean():
    sig = DowTheoryTrend(volume_ma_window=5, volume_multiplier=1.0)
    idx = pd.bdate_range("2020-01-01", periods=15)
    volume = pd.Series(100.0, index=idx)
    volume.iloc[10] = 500.0  # clear spike after the rolling window warms up

    confirmed = sig.volume_confirmation(volume)
    assert confirmed.iloc[10]
    assert not confirmed.iloc[9]
    assert not confirmed.iloc[11]  # back to baseline, no longer above its own trailing mean


def test_volume_confirmation_respects_multiplier():
    idx = pd.bdate_range("2020-01-01", periods=15)
    volume = pd.Series(100.0, index=idx)
    volume.iloc[10] = 120.0  # 1.2x the trailing average

    lenient = DowTheoryTrend(volume_ma_window=5, volume_multiplier=1.0)
    strict = DowTheoryTrend(volume_ma_window=5, volume_multiplier=1.5)

    assert lenient.volume_confirmation(volume).iloc[10]
    assert not strict.volume_confirmation(volume).iloc[10]


def test_volume_confirmation_false_during_warmup():
    sig = DowTheoryTrend(volume_ma_window=10, volume_multiplier=1.0)
    idx = pd.bdate_range("2020-01-01", periods=5)
    volume = pd.Series([100.0, 200.0, 300.0, 50.0, 10.0], index=idx)
    confirmed = sig.volume_confirmation(volume)
    assert not confirmed.any()


def test_constructor_rejects_non_positive_multiplier():
    with pytest.raises(ValueError):
        DowTheoryTrend(volume_multiplier=0.0)


# ---------------------------------------------------------------------------
# Full pipeline (integration)
# ---------------------------------------------------------------------------


def test_generate_from_ohlcv_requires_close_and_volume():
    sig = DowTheoryTrend()
    with pytest.raises(ValueError):
        sig.generate_from_ohlcv(pd.DataFrame({"close": [1.0, 2.0, 3.0]}))


def test_generate_from_ohlcv_signal_values_are_valid_positions():
    sig = DowTheoryTrend(ema_fast=10, ema_slow=40, slope_lookback=5, swing_order=3)
    ohlcv = generate_synthetic_dax_ohlcv(years=2)
    out = sig.generate_from_ohlcv(ohlcv)

    assert set(out.dropna().unique()).issubset({-1.0, 0.0, 1.0})
    assert out.index.equals(ohlcv.index)


def test_generate_raises_not_implemented_for_plain_price_series():
    sig = DowTheoryTrend()
    prices = pd.Series(np.linspace(100, 110, 300), index=pd.bdate_range("2020-01-01", periods=300))
    with pytest.raises((NotImplementedError, TypeError)):
        sig.generate(prices)
