"""Traditional baselines for next-period volatility.

Run: uv run baselines.py   (after data.py)
Writes results/baselines_val.csv with train and validation scores.
"""
from pathlib import Path

import pandas as pd

from evaluate import HORIZONS, score


def persistence(df):
    """The next h days will be as volatile as the last h days."""
    return {h: df["log_vol"] if h == 1 else df[f"log_vol_{h}d"] for h in HORIZONS}


BASELINES = {"persistence": persistence}

if __name__ == "__main__":
    df = pd.read_parquet("data/dataset.parquet")
    for name, predict in BASELINES.items():
        for h, pred in predict(df).items():
            df[f"{name}_{h}d"] = pred

    table = score(df, BASELINES)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/baselines_val.csv", index=False, float_format="%.4f")
    print(table.pivot(index=["horizon", "model"], columns="split", values=["mse", "qlike"]).round(4))
