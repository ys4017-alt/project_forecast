"""Score every baseline and every saved model run on the hold-out split (2022-2023).

Run: uv run holdout.py   (after baselines.py and `experiments.py windows`)
Writes results/holdout.csv and results/holdout_dm.csv. Nothing is trained here: the forecasts were saved before the hold-out was looked at.
This script is meant to be run once. Settings are not changed after seeing its output.
"""
import pandas as pd

from baselines import BASELINES, add_forecasts
from evaluate import LOSSES, diebold_mariano, score
from experiments import SEEDS, WINDOWS
from models import MODELS

if __name__ == "__main__":
    df = add_forecasts(pd.read_parquet("data/dataset.parquet"))
    tables = [score(df, BASELINES, splits=("test",), horizons=(1,))]
    n_rows = (df["split"] == "test").sum()
    test = df[df["split"] == "test"].set_index(["ticker", "date"])
    loss_rows = []  # one row per model run, stock and day
    for window in WINDOWS:
        for seed in SEEDS:
            run = pd.read_parquet(f"data/preds/default_w{window}_s{seed}.parquet")
            assert (run["split"] == "test").sum() == n_rows  # models and baselines are scored on the same rows
            table = score(run, MODELS, splits=("test",), horizons=(1,))
            table["window"], table["seed"] = window, seed
            tables.append(table)
            run = run[run["split"] == "test"].set_index(["ticker", "date"])
            for model in MODELS:
                for loss, fn in LOSSES.items():
                    values = fn(run["target_1d"], run[f"{model}_1d"])
                    loss_rows.append(pd.DataFrame({"model": model, "window": window, "loss": loss, "value": values}).reset_index())
    table = pd.concat(tables)[["model", "window", "seed", "mse", "qlike"]]
    table.to_csv("results/holdout.csv", index=False, float_format="%.4f")

    summary = table.groupby(["model", "window"], dropna=False)[["mse", "qlike"]].agg(["mean", "std"])
    print(f"hold-out rows: {n_rows}")
    print(summary.sort_values(("mse", "mean")).round(4).to_string())

    # Diebold-Mariano: is each model's hold-out loss different from HAR's?
    # A model's loss on a stock-day is its mean over the seeds. Stocks move together, so the losses are first
    # averaged across stocks into one number per day, and the test runs on that daily series.
    model_loss = pd.concat(loss_rows).groupby(["model", "window", "loss", "date"])["value"].mean()
    tests = []
    for loss, fn in LOSSES.items():
        har_loss = fn(test["target_1d"], test["har_1d"]).groupby("date").mean()
        for model in MODELS:
            for window in WINDOWS:
                diff = har_loss - model_loss[model, window, loss]
                stat, p = diebold_mariano(diff)
                tests.append({"model": model, "window": window, "loss": loss, "har_minus_model": diff.mean(),
                              "dm_stat": stat, "p_value": p, "days": len(diff)})
    tests = pd.DataFrame(tests)
    tests.to_csv("results/holdout_dm.csv", index=False, float_format="%.5f")
    print("\nDiebold-Mariano vs HAR (positive statistic: the model has the lower loss)")
    print(tests.round(4).to_string(index=False))
