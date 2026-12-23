# Forecasting Stock Volatility with Deep Sequence Models

APAN 5910 final project. It forecasts the next day's volatility for 20 Nasdaq-100 stocks (2016-2023) and asks three questions.

| Question | Answer on the hold-out period (2022-2023) |
|---|---|
| Do deep sequence models beat the traditional models? | Yes, by a little. LSTM, TCN and Transformer are 3.4% to 4.4% below HAR in MSE, and the difference is significant. |
| How far back do the models use information? | About a month. With a 5-day window they match HAR, with 22 days they beat it, and 66 days does not help. |
| Do the earnings calendar and news help? | Two earnings-day flags lower the error of every model by about 5%. The number of headlines helps by about 1%. Headline sentiment from a fine-tuned DistilBERT adds nothing beyond the number of headlines. |

Hold-out MSE of log volatility (lower is better; 22-day window, mean over 5 seeds). HAR gets the same extra inputs as the sequence models in each column.

| Model | Prices only | + news count | + news count and sentiment | + earnings calendar | + earnings + news |
|---|---|---|---|---|---|
| Persistence | 0.1808 | | | | |
| GARCH(1,1) | 0.1486 | | | | |
| HAR | 0.1170 | 0.1160 | 0.1160 | 0.1103 | 0.1102 |
| LSTM | 0.1119 | 0.1108 | 0.1109 | 0.1058 | 0.1060 |
| TCN | 0.1130 | 0.1120 | 0.1119 | 0.1074 | 0.1077 |
| Transformer | 0.1121 | 0.1118 | 0.1124 | 0.1062 | 0.1068 |

![Hold-out error by input window](figures/window_length.png)

![NVDA in 2023: forecasts with the earnings calendar](figures/example_forecast.png)

How the evaluation was done: the data is split by time (train 2016-2020, validation 2021, hold-out 2022-2023), every
choice was made on the validation year, and the comparisons were written down before the hold-out was scored.
The hold-out was scored three times: for the price-only models, then for the earnings calendar, then for the news inputs.
Each extension was added after the earlier results had been seen, so only the price-only result comes from a hold-out
that was looked at once. Differences are tested with the Diebold-Mariano test (`results/holdout_dm.csv`).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
```

## Web interface

```
uv run streamlit run app.py
```

Pick a stock, tick the extra inputs (earnings calendar, news) and the models to draw, and choose a date range.
The first tab shows each model's forecast against realized volatility and the errors for that stock. The second tab
shows the hold-out results over all 20 stocks with the significance tests. Each chart and table has a short guide
under it. The app reads the saved forecasts in `results/`, so it runs straight after `uv sync` without training anything.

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

The numbers in the report are the files committed in `results/`. Running the pipeline again gives the same data and
the same baselines. The trained models can differ in the third or fourth decimal: `sentiment.py` uses the GPU when one
is available (the committed scores were produced on Apple MPS), and the Transformer's results depend slightly on the
machine and the number of CPU threads. The LSTM and TCN runs reproduced exactly on the same machine.

Each script checks itself when it runs: `data.py` rebuilds the dataset with later prices removed to confirm that no
feature uses future information, `baselines.py` and `models.py` check that forecasts do not change when later days
are removed, and `uv run evaluate.py` checks the metrics and the test.

## Data

Daily OHLCV prices and past earnings announcement dates from Yahoo Finance (via `yfinance`) for 20 Nasdaq-100 stocks, 2016-2023.

News headlines: FNSPID, Nasdaq-100 subset (`benstaf/FNSPID-filtered-nasdaq-100` on Hugging Face). Dong, Fan and Peng (2024), KDD 2024, https://doi.org/10.1145/3637528.3671629. CC BY-NC 4.0.

Sentiment training sentences: Financial PhraseBank (`takala/financial_phrasebank`). Malo et al. (2014). CC BY-NC-SA 3.0.
