"""Error metrics shared by the baselines and the sequence models.

Targets and predictions are log volatility. Run `uv run evaluate.py` for a self-check.
"""
import numpy as np
import pandas as pd

HORIZONS = (1, 5)


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def qlike(y, pred):
    """QLIKE on variance: zero for a perfect forecast, and under-prediction costs more than over-prediction."""
    ratio = np.exp(2 * (y - pred))
    return float(np.mean(ratio - np.log(ratio) - 1))


def score(df, models, splits=("train", "val"), horizons=HORIZONS):
    """Score columns named `{model}_{h}d` against `target_{h}d`.

    The hold-out split ("test") is left out unless asked for, because it is scored once at the end.
    """
    rows = []
    for split in splits:
        part = df[df["split"] == split]
        for model in models:
            for h in horizons:
                y, pred = part[f"target_{h}d"], part[f"{model}_{h}d"]
                rows.append({"model": model, "horizon": f"{h}d", "split": split,
                             "mse": mse(y, pred), "qlike": qlike(y, pred)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    y = np.log(np.array([0.01, 0.02, 0.015]))
    assert mse(y, y) == 0 and qlike(y, y) == 0
    assert np.isclose(mse(y, y + 0.1), 0.01)
    # Same size of error in log volatility: predicting too low must cost more than too high.
    assert qlike(y, y - 0.5) > qlike(y, y + 0.5) > 0
    print("ok")
