"""Score every baseline and every saved model run on the hold-out split (2022-2023).

Run: uv run holdout.py   (after baselines.py and `experiments.py windows`, `earnings` and `news`)
Writes results/holdout.csv and results/holdout_dm.csv. Nothing is trained here: the forecasts were saved before
the hold-out was looked at. Settings are not changed after seeing its output.

The hold-out was scored three times, each time with the comparisons fixed beforehand: first for the
price-only models, then for the earnings-calendar extension, then for the news extension. Each extension
was added after the previous results had been seen.
"""
import pandas as pd

from baselines import add_forecasts
from data import INPUT_SETS
from evaluate import LOSSES, diebold_mariano, mse, qlike
from experiments import SEEDS, WINDOWS
from models import MODELS

# (model, inputs, window) -> column in the baseline table. Baselines have no window.
BASELINE_COLUMNS = {
    ("persistence", "price", None): "persistence_1d",
    ("garch", "price", None): "garch_1d",
    ("har", "price", None): "har_1d",
    **{("har", name, None): f"har_{name}_1d" for name in INPUT_SETS if name != "price"},
}
# (inputs, window) -> name of the saved runs in data/preds/
MODEL_RUNS = {**{("price", w): "default" for w in WINDOWS}, **{(name, 22): name for name in INPUT_SETS if name != "price"}}


def daily_loss(frames, column, fn):
    """Loss per day, averaged over stocks (and over seeds when several runs are given)."""
    rows = pd.concat(frames)
    return fn(rows["target_1d"], rows[column]).groupby(rows["date"]).mean()


if __name__ == "__main__":
    df = add_forecasts(pd.read_parquet("data/dataset.parquet"))
    test = df[df["split"] == "test"]
    scores, daily = [], {}  # daily[(model, inputs, window)][loss] = one number per hold-out day

    for (model, inputs, window), column in BASELINE_COLUMNS.items():
        scores.append({"model": model, "inputs": inputs, "window": window, "seed": None,
                       "mse": mse(test["target_1d"], test[column]), "qlike": qlike(test["target_1d"], test[column])})
        daily[model, inputs, window] = {loss: daily_loss([test], column, fn) for loss, fn in LOSSES.items()}

    for (inputs, window), name in MODEL_RUNS.items():
        runs = [pd.read_parquet(f"data/preds/{name}_w{window}_s{seed}.parquet") for seed in SEEDS]
        runs = [run[run["split"] == "test"] for run in runs]
        assert all(len(run) == len(test) for run in runs)  # models and baselines are scored on the same rows
        for model in MODELS:
            for seed, run in zip(SEEDS, runs):
                scores.append({"model": model, "inputs": inputs, "window": window, "seed": seed,
                               "mse": mse(run["target_1d"], run[f"{model}_1d"]),
                               "qlike": qlike(run["target_1d"], run[f"{model}_1d"])})
            daily[model, inputs, window] = {loss: daily_loss(runs, f"{model}_1d", fn) for loss, fn in LOSSES.items()}

    scores = pd.DataFrame(scores)
    scores.to_csv("results/holdout.csv", index=False, float_format="%.6f")
    summary = scores.groupby(["model", "inputs", "window"], dropna=False)[["mse", "qlike"]].agg(["mean", "std"])
    print(f"hold-out rows: {len(test)}")
    print(summary.sort_values(("mse", "mean")).round(4).to_string())

    # Diebold-Mariano on the daily loss difference: `against` minus `model`, so positive means the model is better.
    har, har_e = ("har", "price", None), ("har", "earnings", None)
    pairs = [((m, "price", w), har) for m in MODELS for w in WINDOWS]      # price-only models vs HAR
    pairs += [((m, "earnings", 22), har_e) for m in MODELS]                # same information on both sides
    pairs += [((m, "earnings", 22), (m, "price", 22)) for m in MODELS]     # do the flags help a model?
    pairs += [(har_e, har)]                                                # do the flags help HAR?
    # News extension. Does the number of headlines help, does sentiment add to the number,
    # and does news add anything once the earnings flags are in?
    families = [(m, 22) for m in MODELS] + [("har", None)]
    pairs += [((m, "count", w), (m, "price", w)) for m, w in families]
    pairs += [((m, "sentiment", w), (m, "count", w)) for m, w in families]
    pairs += [((m, "all", w), (m, "earnings", w)) for m, w in families]
    tests = []
    for model, against in pairs:
        for loss in LOSSES:
            diff = daily[against][loss] - daily[model][loss]
            stat, p = diebold_mariano(diff)
            tests.append({"model": model[0], "inputs": model[1], "window": model[2],
                          "against": f"{against[0]} ({against[1]})", "loss": loss,
                          "against_minus_model": diff.mean(), "dm_stat": stat, "p_value": p, "days": len(diff)})
    tests = pd.DataFrame(tests)
    tests.to_csv("results/holdout_dm.csv", index=False, float_format="%.6g")  # keeps very small p-values
    print("\nDiebold-Mariano (positive statistic: the model has the lower loss than `against`)")
    print(tests[tests["loss"] == "mse"].round(4).to_string(index=False))
