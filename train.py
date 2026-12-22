"""Train the sequence models and score them on the train and validation splits.

Run: uv run train.py [--window 22] [--seed 0] [--inputs price|earnings|count|sentiment|all]   (after data.py)
Writes data/preds_{model}.parquet and results/models_val.csv.
"""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from data import FEATURES, INPUT_SETS
from evaluate import score
from models import MODELS

INPUTS = [f + "_z" for f in FEATURES]
TARGET = "target_1d"
MAX_EPOCHS, PATIENCE, BATCH, LR = 60, 8, 256, 1e-3


def make_windows(df, window, inputs=INPUTS):
    """One sample per row that has `window` days of history: inputs end on that row's day.

    Returns inputs (N, window, features), standardized targets (N,), and the dataset row of each sample.
    Rows removed in data.py (split boundaries, halted days) leave small gaps inside a few windows.
    """
    X, y, rows = [], [], []
    for _, stock in df.groupby("ticker"):
        feats = stock[inputs].to_numpy(np.float32)
        wins = np.lib.stride_tricks.sliding_window_view(feats, window, axis=0).transpose(0, 2, 1)
        assert np.array_equal(wins[:, -1], feats[window - 1:])  # the last day of a window is the row's own day
        X.append(wins)
        y.append(stock["target_z"].to_numpy(np.float32)[window - 1:])
        rows.append(stock.index[window - 1:])
    return np.concatenate(X), np.concatenate(y), np.concatenate(rows)


def fit(model, X, y, is_train, is_val, seed):
    """Adam on MSE with early stopping: keeps the weights from the epoch with the lowest validation MSE."""
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    train_idx, val_idx = np.flatnonzero(is_train), np.flatnonzero(is_val)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    shuffle = torch.Generator().manual_seed(seed)
    best, best_state, stale = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for batch in torch.randperm(len(train_idx), generator=shuffle).split(BATCH):
            idx = train_idx[batch]
            loss = loss_fn(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(X[val_idx]), y[val_idx]).item()
        if val < best:
            best, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale == PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(X).numpy(), epoch + 1 - stale


def load_dataset():
    df = pd.read_parquet("data/dataset.parquet")
    # Volatility levels differ by stock, so the target is standardized per stock with train statistics.
    stats = df[df["split"] == "train"].groupby("ticker")[TARGET].agg(["mean", "std"])
    df["target_mean"], df["target_std"] = df["ticker"].map(stats["mean"]), df["ticker"].map(stats["std"])
    df["target_z"] = (df[TARGET] - df["target_mean"]) / df["target_std"]
    return df


def run(df, window, seed, names=None, model_args=None, inputs=INPUTS):
    """Train the named models on one window length and seed.

    Returns the rows that have a full window with a `{model}_1d` forecast column per model, and each model's best epoch.
    """
    X, y, rows = make_windows(df, window, inputs)
    out = df.loc[rows, ["ticker", "date", "split", TARGET, "target_mean", "target_std"]].copy()
    is_train, is_val = (out["split"] == "train").to_numpy(), (out["split"] == "val").to_numpy()
    best_epochs = {}
    for name in names or MODELS:
        args = dict((model_args or {}).get(name, {}))
        if name == "tcn":  # enough levels for the receptive field to cover the whole window
            args.setdefault("levels", math.ceil(math.log2(window)))
        torch.manual_seed(seed)
        model = MODELS[name](d_in=len(inputs), **args)
        pred_z, best_epochs[name] = fit(model, X, y, is_train, is_val, seed)
        out[f"{name}_1d"] = pred_z * out["target_std"] + out["target_mean"]
    return out.drop(columns=["target_mean", "target_std"]), best_epochs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=22)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inputs", choices=list(INPUT_SETS), default="price", help="extra inputs on top of prices")
    args = parser.parse_args()

    inputs = INPUTS + INPUT_SETS[args.inputs]
    out, best_epochs = run(load_dataset(), args.window, args.seed, inputs=inputs)
    for name, epoch in best_epochs.items():
        out[["ticker", "date", f"{name}_1d"]].to_parquet(f"data/preds_{name}.parquet", index=False)
        print(f"{name}: best epoch {epoch}")

    table = score(out, MODELS, horizons=(1,))
    table.insert(1, "window", args.window)
    table.insert(2, "seed", args.seed)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/models_val.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False))
