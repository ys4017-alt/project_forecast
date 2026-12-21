# Forecasting Stock Volatility with Deep Sequence Models

APAN 5910 final project.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
```

## Run

```
uv run data.py    # download prices, build data/dataset.parquet
uv run baselines.py    # persistence, HAR, GARCH(1,1) -> results/baselines_val.csv
uv run train.py    # sequence models -> results/models_val.csv
```

## Data

Daily OHLCV prices from Yahoo Finance (via `yfinance`) for 20 Nasdaq-100 stocks, 2016-2023.
