"""Figures for the report, drawn from the saved results.

Run: uv run figures.py
Reads results/holdout.csv and results/forecasts.parquet, writes figures/*.png.
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {"har": "HAR", "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer",
          "garch": "GARCH(1,1)", "persistence": "Persistence"}
# Same color per model as in the web app.
COLORS = {"har": "#257de0", "lstm": "#f47230", "tcn": "#00b894", "transformer": "#f2a600",
          "garch": "#ee7fac", "persistence": "#008a17"}
INPUT_LABELS = {"price": "Prices\nonly", "count": "+ news\ncount", "sentiment": "+ news count\nand sentiment",
                "earnings": "+ earnings\ncalendar", "all": "+ earnings\n+ news"}
SEQUENCE_MODELS = ["lstm", "tcn", "transformer"]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
OUT = Path("figures")

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c2c2c2",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 200,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


def holdout_models(scores):
    """Hold-out MSE of the three baselines and the three price-only models (22-day window), one dot per seed."""
    rows = scores[(scores["inputs"] == "price") & (scores["window"].isna() | (scores["window"] == 22))]
    order = rows.groupby("model")["mse"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for y, model in enumerate(order):
        values = rows.loc[rows["model"] == model, "mse"]
        ax.scatter(values, [y] * len(values), s=42, color=COLORS[model], edgecolor="white", linewidth=1, zorder=3)
        ax.annotate(f"{values.mean():.4f}", (values.max(), y), xytext=(8, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yticks(range(len(order)), [LABELS[m] for m in order], color=INK)
    ax.set_xlabel("Hold-out MSE of log volatility (lower is better)")
    ax.set_title("Hold-out error by model, prices only")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12, y=0.15)
    save(fig, "holdout_models.png")


def window_length(scores):
    """Hold-out MSE against the input window length, mean and standard deviation over seeds."""
    rows = scores[(scores["inputs"] == "price") & scores["window"].notna()]
    stats = rows.groupby(["model", "window"])["mse"].agg(["mean", "std"])
    har = scores.loc[(scores["model"] == "har") & (scores["inputs"] == "price"), "mse"].iloc[0]
    windows = sorted(rows["window"].unique())
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.axhline(har, color=COLORS["har"], linewidth=1.5, linestyle=(0, (4, 3)))
    ax.annotate("HAR", (0, har), xytext=(-30, 6), textcoords="offset points", color=INK)
    ends = {}
    for offset, model in zip((-0.06, 0, 0.06), SEQUENCE_MODELS):  # small shifts keep the error bars apart
        mean, std = stats.loc[model, "mean"], stats.loc[model, "std"]
        ax.errorbar(np.arange(len(windows)) + offset, mean, yerr=std, color=COLORS[model], linewidth=2, marker="o",
                    markersize=6, markeredgecolor="white", capsize=3, zorder=3)
        ends[model] = mean.iloc[-1]
    # Line-end labels, nudged apart where two lines finish close together.
    placed = []
    for model, y in sorted(ends.items(), key=lambda item: item[1]):
        y_label = y if not placed or y - placed[-1] > 0.0007 else placed[-1] + 0.0007
        placed.append(y_label)
        ax.annotate(LABELS[model], (len(windows) - 1 + 0.06, y_label), xytext=(10, 0), textcoords="offset points", va="center", color=INK)
    ax.set_xticks(range(len(windows)), [f"{int(w)} days" for w in windows])
    ax.set_xlabel("Input window of the sequence models")
    ax.set_ylabel("Hold-out MSE of log volatility")
    ax.set_title("Hold-out error by input window")
    ax.grid(axis="x", visible=False)
    ax.margins(x=0.25)
    save(fig, "window_length.png")


def input_sets(scores):
    """Hold-out MSE of HAR and the sequence models for each set of inputs (22-day window, mean over seeds)."""
    rows = scores[scores["window"].isna() | (scores["window"] == 22)]
    mean = rows.groupby(["model", "inputs"])["mse"].mean()
    models = ["har"] + SEQUENCE_MODELS
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    offsets = np.linspace(-0.24, 0.24, len(models))
    for offset, model in zip(offsets, models):
        ax.scatter(np.arange(len(INPUT_LABELS)) + offset, [mean[model, name] for name in INPUT_LABELS], s=46,
                   color=COLORS[model], edgecolor="white", linewidth=1, label=LABELS[model], zorder=3)
    ax.set_xticks(range(len(INPUT_LABELS)), INPUT_LABELS.values(), color=INK)
    ax.set_ylabel("Hold-out MSE of log volatility")
    ax.set_title("Hold-out error by model inputs")
    ax.grid(axis="x", visible=False)
    for x in np.arange(len(INPUT_LABELS) - 1) + 0.5:
        ax.axvline(x, color=GRID, linewidth=0.8)
    ax.legend(ncol=2, loc="upper right", handletextpad=0.2, columnspacing=1.2)
    save(fig, "input_sets.png")


def example_forecast(forecasts, ticker="NVDA", start="2023-01-01", end="2023-12-31"):
    """Realized volatility against HAR and LSTM forecasts, both with the earnings calendar."""
    stock = forecasts[(forecasts["ticker"] == ticker) & forecasts["date"].between(start, end)]
    percent = lambda log_vol: np.exp(log_vol) * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for day in stock.loc[stock["earn_today"].shift(-1) == 1, "date"]:
        ax.axvline(day, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    ax.plot(stock["date"], percent(stock["target_1d"]), color=INK, linewidth=1, alpha=0.45, label="Realized")
    ax.plot(stock["date"], percent(stock["har_earnings"]), color=COLORS["har"], linewidth=1.8, label="HAR")
    ax.plot(stock["date"], percent(stock["lstm_earnings"]), color=COLORS["lstm"], linewidth=1.8, label="LSTM")
    ax.set_ylabel("Daily volatility (%)")
    ax.set_title(f"{ticker}, 2023: next-day forecasts with the earnings calendar", pad=22)
    ax.set_ylim(0)
    ax.grid(axis="x", visible=False)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.4, columnspacing=1.2, borderaxespad=0)
    ax.annotate("Dashed lines: first session after an earnings announcement", (0, -0.17), xycoords="axes fraction", color=MUTED, fontsize=8.5)
    save(fig, "example_forecast.png")


if __name__ == "__main__":
    scores = pd.read_csv("results/holdout.csv")
    holdout_models(scores)
    window_length(scores)
    input_sets(scores)
    example_forecast(pd.read_parquet("results/forecasts.parquet"))
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
