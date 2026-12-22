"""Error metrics shared by the baselines and the sequence models.

Targets and predictions are log volatility. Run `uv run evaluate.py` for a self-check.
"""
import math

import numpy as np
import pandas as pd

HORIZONS = (1, 5)


def squared_error(y, pred):
    return (y - pred) ** 2


def qlike_loss(y, pred):
    """QLIKE on variance: zero for a perfect forecast, and under-prediction costs more than over-prediction."""
    ratio = np.exp(2 * (y - pred))
    return ratio - np.log(ratio) - 1


LOSSES = {"mse": squared_error, "qlike": qlike_loss}


def mse(y, pred):
    return float(np.mean(squared_error(y, pred)))


def qlike(y, pred):
    return float(np.mean(qlike_loss(y, pred)))


def diebold_mariano(diff, lags=None):
    """Diebold-Mariano test that the mean of a daily loss difference is zero.

    `diff` is one number per day: loss of forecast A minus loss of forecast B. A positive statistic means B is better.
    The variance uses Newey-West weights so that autocorrelation in the differences does not overstate significance.
    Returns the statistic and the two-sided p-value from the normal distribution.
    """
    d = np.asarray(diff, dtype=float)
    n = len(d)
    lags = int(n ** (1 / 3)) if lags is None else lags
    centered = d - d.mean()
    variance = centered @ centered / n
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (centered[k:] @ centered[:-k]) / n
    stat = d.mean() / math.sqrt(variance / n)
    return float(stat), math.erfc(abs(stat) / math.sqrt(2))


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

    rng = np.random.default_rng(0)
    noise = rng.normal(size=500)
    # Without lags the statistic is the ordinary t-statistic of the mean.
    stat, _ = diebold_mariano(noise, lags=0)
    assert np.isclose(stat, noise.mean() / (noise.std() / math.sqrt(500)))
    # No real difference: not significant. A real difference: significant, with the right sign.
    assert diebold_mariano(noise)[1] > 0.05
    stat, p = diebold_mariano(noise + 0.5)
    assert stat > 0 and p < 0.001
    # Positively autocorrelated differences carry less information, so the test must be less confident than with lags=0.
    smooth = np.convolve(noise, np.ones(10) / 10, mode="valid") + 0.05
    assert abs(diebold_mariano(smooth)[0]) < abs(diebold_mariano(smooth, lags=0)[0])
    print("ok")
