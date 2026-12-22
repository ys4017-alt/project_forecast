"""Traditional baselines for next-period volatility.

Run: uv run baselines.py   (after data.py)
Writes results/baselines_val.csv with train and validation scores.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model

from data import INPUT_SETS
from evaluate import HORIZONS, score


def persistence(df):
    """The next h days will be as volatile as the last h days."""
    return {h: df["log_vol"] if h == 1 else df[f"log_vol_{h}d"] for h in HORIZONS}


HAR_INPUTS = ["log_vol", "log_vol_5d", "log_vol_22d"]


def har(df, inputs=HAR_INPUTS):
    """Linear regression on the last day, week and month of volatility, fit per stock on the train split."""
    preds = {h: pd.Series(np.nan, index=df.index) for h in HORIZONS}
    for _, stock in df.groupby("ticker"):
        X = np.column_stack([np.ones(len(stock)), stock[inputs]])
        train = (stock["split"] == "train").to_numpy()
        for h in HORIZONS:
            coef, *_ = np.linalg.lstsq(X[train], stock.loc[train, f"target_{h}d"], rcond=None)
            preds[h].loc[stock.index] = X @ coef
    return preds


def garch_raw(returns, train):
    """Log volatility forecasts for the next 1 and 5 days from a GARCH(1,1) whose parameters come from the train days only."""
    pct = returns * 100  # arch fits more reliably on percent returns
    params = arch_model(pct[train], vol="GARCH", p=1, q=1).fit(disp="off").params
    # Row t holds the variance forecasts for t+1 .. t+5 made with returns up to t.
    var = arch_model(pct, vol="GARCH", p=1, q=1).fix(params).forecast(horizon=max(HORIZONS), start=0).variance
    return {h: 0.5 * np.log(var.iloc[:, :h].mean(axis=1) / 1e4) for h in HORIZONS}


def garch(df):
    """GARCH(1,1) per stock, then a linear map onto the target fit on the train split.

    GARCH forecasts the variance of close-to-close returns, which includes the overnight gap.
    The target is Garman-Klass volatility, which does not, so the raw forecast sits at a different level.
    """
    preds = {h: pd.Series(np.nan, index=df.index) for h in HORIZONS}
    for _, stock in df.groupby("ticker"):
        train = (stock["split"] == "train").to_numpy()
        raw = garch_raw(stock["ret"], train)
        for h in HORIZONS:
            X = np.column_stack([np.ones(len(stock)), raw[h]])
            coef, *_ = np.linalg.lstsq(X[train], stock.loc[train, f"target_{h}d"], rcond=None)
            preds[h].loc[stock.index] = X @ coef
    return preds


BASELINES = {"persistence": persistence, "har": har, "garch": garch}
# HAR with each extra input set (earnings flags, news), so that the sequence models given those inputs
# are compared with a baseline that has the same information: har_earnings, har_count, har_sentiment, har_all.
for _name, _extra in INPUT_SETS.items():
    if _extra:
        BASELINES[f"har_{_name}"] = lambda df, extra=_extra: har(df, HAR_INPUTS + extra)

def add_forecasts(df):
    """Adds a `{baseline}_{h}d` column for every baseline and horizon."""
    for name, predict in BASELINES.items():
        for h, pred in predict(df).items():
            df[f"{name}_{h}d"] = pred
    return df


if __name__ == "__main__":
    df = add_forecasts(pd.read_parquet("data/dataset.parquet"))

    # A GARCH forecast made on day t must not change when later days are removed.
    stock = df[df["ticker"] == df["ticker"].iloc[0]]
    train = (stock["split"] == "train").to_numpy()
    cut = train.sum() + 100
    full, short = garch_raw(stock["ret"], train), garch_raw(stock["ret"].iloc[:cut], train[:cut])
    assert all(np.allclose(full[h].iloc[:cut], short[h]) for h in HORIZONS)

    table = score(df, BASELINES)
    # Persistence is HAR with fixed coefficients, so on the data HAR was fit to it cannot do worse.
    train_mse = table[table["split"] == "train"].set_index(["model", "horizon"])["mse"]
    assert (train_mse["har"] <= train_mse["persistence"]).all()
    for name in BASELINES:  # more inputs cannot fit the train split worse
        assert not name.startswith("har_") or (train_mse[name] <= train_mse["har"] + 1e-9).all(), name
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/baselines_val.csv", index=False, float_format="%.4f")
    print(table.pivot(index=["horizon", "model"], columns="split", values=["mse", "qlike"]).round(4))
