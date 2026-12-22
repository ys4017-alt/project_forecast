"""Validation experiments: each one trains over several seeds and scores train and validation only.

Run: uv run experiments.py dropout    # TCN with and without dropout
     uv run experiments.py windows    # every model on every window length
     uv run experiments.py forecasts  # collect the forecasts the web app shows (no training)
Writes results/{experiment}_val.csv (one row per run and split) and data/preds/ (forecasts of every run).
`forecasts` writes results/forecasts.parquet, which is kept in git so the app runs straight from a checkout.
"""
import multiprocessing
import os
import sys
from pathlib import Path

import pandas as pd
import torch

from baselines import BASELINES, add_forecasts
from evaluate import score
from models import MODELS
from train import load_dataset, run

SEEDS = range(5)
WINDOWS = (5, 22, 66)
TCN_DROPOUTS = (0.0, 0.2)

# Each job: (label for this variant, window, seed, model names, constructor arguments per model)
EXPERIMENTS = {
    "dropout": [(f"dropout{d}", 22, seed, ["tcn"], {"tcn": {"dropout": d}}) for d in TCN_DROPOUTS for seed in SEEDS],
    "windows": [("default", w, seed, None, None) for w in WINDOWS for seed in SEEDS],
}


def job(spec):
    variant, window, seed, names, model_args = spec
    torch.set_num_threads(1)  # jobs run side by side, one core each
    out, best_epochs = run(load_dataset(), window, seed, names, model_args)
    out.to_parquet(f"data/preds/{variant}_w{window}_s{seed}.parquet", index=False)
    table = score(out, best_epochs, horizons=(1,))
    table["best_epoch"] = table["model"].map(best_epochs)
    for column, value in reversed([("variant", variant), ("window", window), ("seed", seed)]):
        table.insert(0, column, value)
    return table


def collect_forecasts():
    """One table for the app: the target, every baseline, and each model's forecast averaged over the seeds."""
    df = add_forecasts(pd.read_parquet("data/dataset.parquet")).set_index(["ticker", "date"])
    out = df[["split", "target_1d"] + [f"{b}_1d" for b in BASELINES]].rename(columns={f"{b}_1d": b for b in BASELINES})
    for window in WINDOWS:
        runs = [pd.read_parquet(f"data/preds/default_w{window}_s{seed}.parquet").set_index(["ticker", "date"])
                for seed in SEEDS]
        for model in MODELS:
            out[f"{model}_w{window}"] = sum(run[f"{model}_1d"] for run in runs) / len(runs)
    floats = out.select_dtypes("float").columns
    out[floats] = out[floats].astype("float32")
    out.reset_index().to_parquet("results/forecasts.parquet", index=False)
    print(f"results/forecasts.parquet: {len(out)} rows, {len(out.columns)} columns")


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "forecasts":
        collect_forecasts()
        sys.exit()
    Path("data/preds").mkdir(parents=True, exist_ok=True)
    with multiprocessing.get_context("spawn").Pool(max(1, os.cpu_count() - 2)) as pool:
        table = pd.concat(pool.map(job, EXPERIMENTS[name], chunksize=1))
    table = table.sort_values(["split", "model", "variant", "window", "seed"])
    table.to_csv(f"results/{name}_val.csv", index=False, float_format="%.4f")

    summary = table.groupby(["split", "model", "variant", "window"])[["mse", "qlike", "best_epoch"]].agg(["mean", "std"])
    print(summary.loc[["train", "val"]].round(4).to_string())
