# TTF CTA Framework

A clean, extensible CTA / trend-following backtesting framework for **TTF natural gas
futures**. Built around a small, vectorized pandas/numpy core so it stays fast and
easy to reason about.

## Layout

```
ttf_cta/
├── data/
│   ├── raw/              # raw downloaded data (gitignored)
│   └── processed/        # cleaned parquet files
├── src/
│   ├── data_loader.py    # fetch + build continuous futures series
│   ├── signals/
│   │   ├── base.py       # abstract Signal class
│   │   └── momentum.py   # time-series momentum + EWMAC
│   ├── portfolio.py      # vol targeting, position sizing
│   ├── backtest.py       # vectorized backtest engine
│   ├── metrics.py        # Sharpe, Calmar, max DD, hit rate, etc.
│   └── utils.py
├── notebooks/
│   └── 01_first_backtest.ipynb
├── tests/
├── pyproject.toml
├── config.yaml
└── README.md
```

## Setup

```bash
uv venv
uv pip install -e ".[dev]"
```

Or with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

```python
from src.data_loader import generate_synthetic_ttf, build_continuous
from src.signals.momentum import TimeSeriesMomentum
from src.portfolio import vol_target_position
from src.backtest import Backtest

prices = generate_synthetic_ttf(years=5)
adj, unadj = build_continuous(prices)

signal = TimeSeriesMomentum(lookback_days=252).generate(adj)
returns = adj.pct_change().fillna(0.0)
positions = vol_target_position(signal, returns, target_vol=0.15)

bt = Backtest(prices=adj, positions=positions, cost_bps=5.0).run()
print(bt.metrics())
```

The end-to-end demo lives in `notebooks/01_first_backtest.ipynb`.

## Testing & linting

```bash
pytest
ruff check .
black --check .
```
