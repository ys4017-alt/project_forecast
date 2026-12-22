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
uv run experiments.py dropout    # TCN dropout test, 5 seeds -> results/dropout_val.csv
uv run experiments.py windows    # 3 models x 3 window lengths x 5 seeds -> results/windows_val.csv
uv run holdout.py    # final scores on the 2022-2023 hold-out, Diebold-Mariano tests vs HAR -> results/holdout.csv, results/holdout_dm.csv
```

## Data

Daily OHLCV prices from Yahoo Finance (via `yfinance`) for 20 Nasdaq-100 stocks, 2016-2023.
