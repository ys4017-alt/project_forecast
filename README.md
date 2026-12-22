# Forecasting Stock Volatility with Deep Sequence Models

APAN 5910 final project.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
```

## Web interface

```
uv run streamlit run app.py
```

Pick a stock, a date range and the models to compare. The app reads the saved forecasts in `results/`,
so it runs straight after `uv sync` without training anything.

## Reproduce the results

```
uv run sentiment.py              # fine-tune DistilBERT + LoRA, score headlines -> results/news_daily.parquet (optional: the file is in git)
uv run data.py                   # download prices and earnings dates, build data/dataset.parquet
uv run baselines.py              # persistence, HAR, GARCH(1,1) -> results/baselines_val.csv
uv run train.py                  # one training run of each sequence model -> results/models_val.csv
uv run experiments.py dropout    # TCN dropout test, 5 seeds -> results/dropout_val.csv
uv run experiments.py windows    # 3 models x 3 window lengths x 5 seeds (about an hour on CPU) -> results/windows_val.csv
uv run experiments.py earnings   # 3 models x 5 seeds with earnings calendar flags -> results/earnings_val.csv
uv run experiments.py news       # 3 models x 3 news input sets x 5 seeds -> results/news_val.csv
uv run holdout.py                # final scores on the 2022-2023 hold-out, Diebold-Mariano tests
uv run experiments.py forecasts  # collect the forecasts the app shows -> results/forecasts.parquet
uv run figures.py                # report figures -> figures/
```

## Data

Daily OHLCV prices and past earnings announcement dates from Yahoo Finance (via `yfinance`) for 20 Nasdaq-100 stocks, 2016-2023.

News headlines: FNSPID, Nasdaq-100 subset (`benstaf/FNSPID-filtered-nasdaq-100` on Hugging Face). Dong, Fan and Peng (2024), arXiv:2402.06698. CC BY-NC 4.0.

Sentiment training sentences: Financial PhraseBank (`takala/financial_phrasebank`). Malo et al. (2014). CC BY-NC-SA 3.0.
