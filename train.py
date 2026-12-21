"""Train the sequence models and score them on the train and validation splits.

Run: uv run train.py [--window 22] [--seed 0]   (after data.py)
Writes data/preds_{model}.parquet and results/models_val.csv.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from data import FEATURES
from evaluate import score
from models import MODELS

INPUTS = [f + "_z" for f in FEATURES]
TARGET = "target_1d"
MAX_EPOCHS, PATIENCE, BATCH, LR = 60, 8, 256, 1e-3


def make_windows(df, window):
    """One sample per row that has `window` days of history: inputs end on that row's day.

    Returns inputs (N, window, features), standardized targets (N,), and the dataset row of each sample.
    Rows removed in data.py (split boundaries, halted days) leave small gaps inside a few windows.
    """
    X, y, rows = [], [], []
    for _, stock in df.groupby("ticker"):
        feats = stock[INPUTS].to_numpy(np.float32)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=22)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_parquet("data/dataset.parquet")
    # Volatility levels differ by stock, so the target is standardized per stock with train statistics.
    stats = df[df["split"] == "train"].groupby("ticker")[TARGET].agg(["mean", "std"])
    mean, std = df["ticker"].map(stats["mean"]), df["ticker"].map(stats["std"])
    df["target_z"] = (df[TARGET] - mean) / std

    X, y, rows = make_windows(df, args.window)
    split = df.loc[rows, "split"].to_numpy()

    for name, Model in MODELS.items():
        torch.manual_seed(args.seed)
        model = Model(d_in=len(INPUTS))
        pred_z, best_epoch = fit(model, X, y, split == "train", split == "val", args.seed)
        df.loc[rows, f"{name}_1d"] = pred_z * std[rows] + mean[rows]
        df.loc[rows, ["ticker", "date", f"{name}_1d"]].to_parquet(f"data/preds_{name}.parquet", index=False)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{name}: {n_params} parameters, best epoch {best_epoch}")

    table = score(df.loc[rows], MODELS, horizons=(1,))
    table.insert(1, "window", args.window)
    table.insert(2, "seed", args.seed)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/models_val.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False))
