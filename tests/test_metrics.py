"""Sanity tests for the metrics module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import (
    annualized_return,
    annualized_vol,
    avg_win_loss,
    calmar,
    hit_rate,
    max_drawdown,
    sharpe,
    sortino,
    summary,
    turnover,
)


@pytest.fixture
def constant_positive_returns() -> pd.Series:
    """A series of identical positive returns -> infinite-Sharpe-ish edge case."""
    idx = pd.bdate_range("2020-01-01", periods=252)
    return pd.Series(0.001, index=idx)


@pytest.fixture
def random_returns() -> pd.Series:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=252 * 3)
    return pd.Series(rng.normal(0.0005, 0.01, size=len(idx)), index=idx)


# ---------------------------------------------------------------------------
# Sharpe
# ---------------------------------------------------------------------------


def test_sharpe_zero_vol_returns_zero(constant_positive_returns):
    # All-equal returns => stdev 0 => Sharpe defined as 0 by our impl.
    assert sharpe(constant_positive_returns) == 0.0


def test_sharpe_matches_manual(random_returns):
    expected = random_returns.mean() / random_returns.std(ddof=0) * np.sqrt(252)
    assert sharpe(random_returns) == pytest.approx(expected, rel=1e-9)


def test_sharpe_sign_follows_mean():
    idx = pd.bdate_range("2020-01-01", periods=500)
    pos = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, len(idx)), index=idx)
    neg = -pos
    assert sharpe(pos) > 0
    assert sharpe(neg) < 0
    assert sharpe(pos) == pytest.approx(-sharpe(neg), rel=1e-9)


# ---------------------------------------------------------------------------
# Max drawdown
# ---------------------------------------------------------------------------


def test_max_drawdown_monotonic_up_is_zero(constant_positive_returns):
    assert max_drawdown(constant_positive_returns) == pytest.approx(0.0, abs=1e-12)


def test_max_drawdown_known_path():
    # +10%, +0%, -50%, +0% -> peak at 1.10, trough at 0.55 -> DD = 0.55/1.10 - 1 = -0.5
    r = pd.Series([0.10, 0.0, -0.50, 0.0])
    assert max_drawdown(r) == pytest.approx(-0.5, rel=1e-9)


def test_max_drawdown_is_non_positive(random_returns):
    assert max_drawdown(random_returns) <= 0.0


# ---------------------------------------------------------------------------
# Other metrics — light sanity checks
# ---------------------------------------------------------------------------


def test_annualized_vol_matches_formula(random_returns):
    expected = random_returns.std(ddof=0) * np.sqrt(252)
    assert annualized_vol(random_returns) == pytest.approx(expected, rel=1e-9)


def test_hit_rate_in_unit_interval(random_returns):
    h = hit_rate(random_returns)
    assert 0.0 <= h <= 1.0


def test_avg_win_loss_signs(random_returns):
    win, loss = avg_win_loss(random_returns)
    assert win >= 0.0
    assert loss <= 0.0


def test_calmar_zero_when_no_drawdown(constant_positive_returns):
    # Strictly increasing equity -> max_dd == 0 -> calmar defined as 0.
    assert calmar(constant_positive_returns) == 0.0


def test_sortino_zero_when_no_negatives(constant_positive_returns):
    assert sortino(constant_positive_returns) == 0.0


def test_turnover_nonneg_and_zero_for_flat_position():
    idx = pd.bdate_range("2020-01-01", periods=100)
    flat = pd.Series(0.5, index=idx)
    assert turnover(flat) == pytest.approx(0.0, abs=1e-12)
    bouncy = pd.Series(np.where(np.arange(100) % 2 == 0, 1.0, -1.0), index=idx)
    assert turnover(bouncy) > 0


def test_annualized_return_compounds_correctly():
    # 252 days each at 0.1% compounds to (1.001)^252 - 1
    r = pd.Series(0.001, index=pd.bdate_range("2020-01-01", periods=252))
    expected = (1.001) ** 252 - 1
    assert annualized_return(r) == pytest.approx(expected, rel=1e-9)


def test_summary_has_expected_keys(random_returns):
    s = summary(random_returns, positions=pd.Series(1.0, index=random_returns.index))
    expected_keys = {
        "ann_return",
        "ann_vol",
        "sharpe",
        "sortino",
        "calmar",
        "max_drawdown",
        "hit_rate",
        "avg_win",
        "avg_loss",
        "turnover",
    }
    assert expected_keys.issubset(set(s.index))
