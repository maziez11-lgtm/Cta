"""Load TTF futures settlement data and construct a continuous series.

The real-world flow expects daily settlements for the front 12 contracts
(M1..M12). For development we also generate synthetic data with realistic
seasonality, mean-reverting term structure, and jumpy volatility.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CONTRACT_COLUMNS = [f"M{i}" for i in range(1, 13)]


@dataclass
class ContinuousSeries:
    """Container for adjusted (signal-ready) and unadjusted (P&L-ready) series."""

    adjusted: pd.Series
    unadjusted: pd.Series
    roll_dates: pd.DatetimeIndex
    contract_used: pd.Series  # which contract the front leg points to each day


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def load_ttf_futures(path: str | Path) -> pd.DataFrame:
    """Read daily TTF settlement prices from CSV or parquet.

    Expected schema: a `date` column (or DatetimeIndex) plus columns M1..M12.
    """
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)

    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    missing = [c for c in CONTRACT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing contract columns in input: {missing}")

    return df[CONTRACT_COLUMNS].astype(float)


# ---------------------------------------------------------------------------
# Continuous series construction
# ---------------------------------------------------------------------------


def _month_end_expiries(index: pd.DatetimeIndex, roll_days_before_expiry: int) -> pd.Series:
    """For each date, return the contract slot (1..12) representing the front
    month given a roll `roll_days_before_expiry` business days before month end.

    We treat each calendar month's last business day as the "expiry" of the
    contract that was front during that month, so M1 always points to the
    contract that expires at the end of the current month (until the roll
    date, after which M1 effectively becomes the next month's contract).
    """
    idx = pd.DatetimeIndex(index)
    # Business-day month-end for each day in the index.
    bm_end = idx + pd.offsets.BMonthEnd(0)
    days_to_expiry = np.busday_count(
        idx.values.astype("datetime64[D]"),
        bm_end.values.astype("datetime64[D]"),
    )
    # Before roll: front leg = M1. After roll (incl. roll day): front leg = M2.
    front_slot = np.where(days_to_expiry <= roll_days_before_expiry, 2, 1)
    return pd.Series(front_slot, index=idx, name="front_slot")


def build_continuous(
    prices: pd.DataFrame,
    roll_days_before_expiry: int = 2,
    method: str = "panama",
) -> ContinuousSeries:
    """Build a back-adjusted continuous front-month series.

    Parameters
    ----------
    prices : DataFrame
        Daily settlements with columns M1..M12.
    roll_days_before_expiry : int
        Business days before month-end to switch the front contract.
    method : {"panama", "ratio"}
        Panama applies an additive back-adjustment; ratio multiplies.

    Returns
    -------
    ContinuousSeries
        - `adjusted`: back-adjusted series (use for signals / returns).
        - `unadjusted`: raw front-month price (carries roll P&L gaps).
        - `roll_dates`: dates on which the front contract changed.
        - `contract_used`: column name (M1/M2) that the front leg used.
    """
    if method not in {"panama", "ratio"}:
        raise ValueError(f"Unknown roll method: {method}")

    front_slot = _month_end_expiries(prices.index, roll_days_before_expiry)

    # Pick the front-leg price for each day (M1 most days, M2 in roll window).
    col_for_day = front_slot.map(lambda i: f"M{i}")
    unadjusted = pd.Series(
        prices.values[np.arange(len(prices)), front_slot.values - 1],
        index=prices.index,
        name="ttf_front_unadj",
    )

    # Identify roll boundaries: the day on which the chosen contract changes.
    contract_changed = col_for_day.ne(col_for_day.shift(1))
    roll_dates = prices.index[contract_changed.values & (np.arange(len(prices)) > 0)]

    # Back-adjustment: walk through history and shift older values by the
    # gap between old-front and new-front prices on the roll day.
    adjusted = unadjusted.copy().astype(float)
    for roll in roll_dates:
        # Day before the roll the previous contract was still front; today
        # the new contract is front. Compute the price gap on the roll day.
        loc = adjusted.index.get_loc(roll)
        if loc == 0:
            continue
        prev_contract = col_for_day.iloc[loc - 1]
        new_contract = col_for_day.iloc[loc]
        if prev_contract == new_contract:
            continue
        old_price = prices[prev_contract].iloc[loc]
        new_price = prices[new_contract].iloc[loc]
        if method == "panama":
            shift = new_price - old_price
            adjusted.iloc[:loc] = adjusted.iloc[:loc] + shift
        else:  # ratio
            if old_price == 0:
                continue
            ratio = new_price / old_price
            adjusted.iloc[:loc] = adjusted.iloc[:loc] * ratio

    return ContinuousSeries(
        adjusted=adjusted.rename("ttf_front_adj"),
        unadjusted=unadjusted,
        roll_dates=pd.DatetimeIndex(roll_dates),
        contract_used=col_for_day.rename("contract"),
    )


# ---------------------------------------------------------------------------
# DAX (equity index) OHLCV
# ---------------------------------------------------------------------------

DAX_OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def fetch_dax_yahoo(
    period: str = "5y",
    interval: str = "1d",
    symbol: str = "^GDAXI",
) -> pd.DataFrame:
    """Fetch DAX OHLCV data from Yahoo Finance via `yfinance`.

    Returns a DataFrame indexed by date with lowercase columns
    `open, high, low, close, volume`. Raises `RuntimeError` if the download
    comes back empty, or if the volume column is missing or all-zero/NaN —
    Dow Theory's volume-confirmation logic needs usable volume, so a
    silent fallback to unreliable data would be worse than failing loudly.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is required for fetch_dax_yahoo(); install it with " "`pip install yfinance`."
        ) from exc

    raw = yf.download(symbol, period=period, interval=interval, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no data for {symbol!r}. This can mean the "
            "symbol is wrong, or that this environment has no network access "
            "to query1.finance.yahoo.com (check outbound network policy)."
        )

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [str(c).lower() for c in raw.columns]

    missing = [c for c in DAX_OHLCV_COLUMNS if c not in raw.columns]
    if missing:
        raise RuntimeError(f"Yahoo Finance response is missing columns: {missing}")

    df = raw[DAX_OHLCV_COLUMNS].astype(float)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    if df["volume"].isna().all() or (df["volume"] == 0).all():
        raise RuntimeError(
            f"Yahoo Finance volume for {symbol!r} is missing or all-zero; "
            "volume-confirmation logic cannot run on this data."
        )

    return df.sort_index()


def generate_synthetic_dax_ohlcv(
    years: int = 5,
    start: str = "2019-01-01",
    seed: int = 42,
    base_price: float = 13000.0,
    annual_vol: float = 0.19,
    annual_drift: float = 0.06,
) -> pd.DataFrame:
    """Generate plausible synthetic DAX-like daily OHLCV data.

    Used when live Yahoo Finance data isn't reachable (e.g. a sandboxed
    environment with restricted outbound network access). The close series
    follows a GBM with a slow-moving trend regime (so Dow Theory swing
    structure has something to key off), and volume is drawn to be
    elevated around larger daily moves so volume-confirmation logic has
    real signal to test against.

    Returns a DataFrame indexed by business day with columns
    `open, high, low, close, volume`.
    """
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(start) + pd.DateOffset(years=years) - pd.Timedelta(days=1)
    idx = pd.bdate_range(start=start, end=end)
    n = len(idx)

    daily_vol = annual_vol / np.sqrt(252)
    daily_drift = annual_drift / 252

    # Slow-moving trend regime in {-1, 0, +1}, changes roughly every ~9 months.
    regime = np.zeros(n)
    t = 0
    while t < n:
        run = rng.integers(120, 220)
        regime[t : t + run] = rng.choice([-1.0, 0.0, 1.0], p=[0.35, 0.2, 0.45])
        t += run

    shocks = rng.normal(0, 1, size=n) * daily_vol
    log_returns = daily_drift + regime * daily_vol * 0.35 + shocks
    close = base_price * np.exp(np.cumsum(log_returns))

    intraday_range = np.abs(rng.normal(0, daily_vol * 0.6, size=n)) * close
    high = close + intraday_range * rng.uniform(0.3, 1.0, size=n)
    low = close - intraday_range * rng.uniform(0.3, 1.0, size=n)
    open_ = low + (high - low) * rng.uniform(0.0, 1.0, size=n)
    low = np.minimum.reduce([low, open_, close])
    high = np.maximum.reduce([high, open_, close])

    base_volume = 60_000_000.0
    move_size = np.abs(log_returns)
    volume = base_volume * (1.0 + 6.0 * move_size) * rng.lognormal(mean=0.0, sigma=0.25, size=n)

    df = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=idx,
    )
    df.index.name = "date"
    return df.round(4)


# ---------------------------------------------------------------------------
# Synthetic data for development
# ---------------------------------------------------------------------------


def generate_synthetic_ttf(
    years: int = 5,
    start: str = "2019-01-01",
    seed: int = 42,
    base_price: float = 25.0,
) -> pd.DataFrame:
    """Generate plausible synthetic TTF settlement data for M1..M12.

    The model mixes:
      - a slow stochastic level for the front month with seasonal lift in winter,
      - a contango/backwardation term-structure that drifts over time,
      - per-contract noise, and a few volatility regimes / jumps.

    Returns a DataFrame indexed by business day with columns M1..M12.
    """
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(start) + pd.DateOffset(years=years) - pd.Timedelta(days=1)
    idx = pd.bdate_range(start=start, end=end)
    n = len(idx)

    # --- Front-month level: GBM with seasonality and a couple of vol regimes. ---
    drift = 0.00005
    base_vol = 0.025
    vol_mult = np.ones(n)
    # Inject a higher-vol regime for ~120 days starting around 60% through.
    spike_start = int(n * 0.60)
    vol_mult[spike_start : spike_start + 120] = 2.5
    shocks = rng.normal(0, 1, size=n) * base_vol * vol_mult
    # Add a few jumps.
    jump_idx = rng.choice(n, size=max(1, n // 400), replace=False)
    shocks[jump_idx] += rng.normal(0, 0.10, size=len(jump_idx))

    log_front = np.log(base_price) + np.cumsum(drift + shocks)
    # Seasonality: cold months (Nov-Mar) priced higher.
    month = idx.month.values
    seasonal = 0.15 * np.cos(2 * np.pi * (month - 1) / 12)  # peaks in January
    log_front = log_front + seasonal
    front = np.exp(log_front)

    # --- Term structure: per-day slope evolves slowly. ---
    slope = np.zeros(n)
    slope[0] = 0.005  # mild contango
    for t in range(1, n):
        slope[t] = 0.97 * slope[t - 1] + rng.normal(0, 0.0015)

    # M_k price = front * exp(slope_t * (k-1)) + small idiosyncratic noise.
    contracts = np.zeros((n, 12))
    for k in range(12):
        idio = rng.normal(0, 0.003, size=n)
        contracts[:, k] = front * np.exp(slope * k + idio)

    df = pd.DataFrame(contracts, index=idx, columns=CONTRACT_COLUMNS)
    df.index.name = "date"
    return df.round(4)
