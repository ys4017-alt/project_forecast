"""Download daily prices and build features, targets and the chronological split.

Run: uv run data.py
Reads results/news_daily.parquet (headline counts and sentiment per stock and day, written by sentiment.py).
Writes data/prices.parquet and data/earnings.parquet (raw downloads, cached) and data/dataset.parquet.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = [
    "SBUX", "GILD", "CMCSA", "COST", "PYPL", "AMD", "MU", "QCOM", "INTC", "PEP",
    "ADBE", "TXN", "AMGN", "GOOG", "TMUS", "VRTX", "PANW", "EBAY", "BIIB", "NVDA",
]
# Download starts before FIRST_DAY so early 2016 rows have a full history for later lookback windows.
DOWNLOAD_START, DOWNLOAD_END = "2015-10-01", "2024-01-01"
FIRST_DAY = "2016-01-01"
TRAIN_END, VAL_END = "2020-12-31", "2021-12-31"
HORIZONS = (1, 5)
FEATURES = ["ret", "log_vol", "range", "log_volume"]
# Trailing windows (days, ending today) for the weekly and monthly volatility used by persistence and HAR.
TRAILING = (5, 22)
# Earnings calendar flags: was today / is the next trading day the first session after an earnings announcement.
EARNINGS = ["earn_today", "earn_next"]
# News per trading day: log(1 + number of headlines) and their mean sentiment (0 on days without news).
NEWS = ["news_count", "news_sent"]
# Extra model inputs on top of the price features, by name of the input set.
INPUT_SETS = {
    "price": [],
    "earnings": EARNINGS,
    "count": ["news_count_z"],
    "sentiment": ["news_count_z", "news_sent_z"],
    "all": EARNINGS + ["news_count_z", "news_sent_z"],
}
DATA = Path("data")


def load_prices():
    path = DATA / "prices.parquet"
    if path.exists():
        return pd.read_parquet(path)
    raw = yf.download(TICKERS, start=DOWNLOAD_START, end=DOWNLOAD_END, auto_adjust=True, progress=False)
    prices = raw.stack("Ticker").reset_index()
    prices.columns = [c.lower() for c in prices.columns]
    # A failed ticker adds all-empty columns, so drop rows on the price columns only.
    prices = prices[["date", "ticker", "open", "high", "low", "close", "volume"]].dropna()
    missing = sorted(set(TICKERS) - set(prices["ticker"]))
    if missing:
        raise SystemExit(f"no price data for {missing}")
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    DATA.mkdir(exist_ok=True)
    prices.to_parquet(path, index=False)
    return prices


def load_earnings():
    """Announcement timestamps (New York time) of past quarterly earnings, per stock."""
    path = DATA / "earnings.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frames = []
    for ticker in TICKERS:
        announced = yf.Ticker(ticker).get_earnings_dates(limit=60).index.tz_localize(None)
        frames.append(pd.DataFrame({"ticker": ticker, "announced": announced}))
    earnings = pd.concat(frames).sort_values(["ticker", "announced"]).reset_index(drop=True)
    earnings.to_parquet(path, index=False)
    return earnings


def reaction_days(dates, announced):
    """The first trading session that can react to each announcement: the same day if it came out
    before the close, otherwise the next trading day."""
    earliest = announced.dt.normalize() + pd.to_timedelta((announced.dt.hour >= 16).astype(int), unit="D")
    position = np.searchsorted(dates.to_numpy(), earliest.to_numpy())
    return dates.to_numpy()[position[position < len(dates)]]


def split_of(dates):
    return np.where(dates <= TRAIN_END, "train", np.where(dates <= VAL_END, "val", "test"))


def build(prices, earnings, news):
    # A bar with high == low is a day the stock was halted (BIIB on 2020-11-06 and 2023-06-09).
    # It would read as zero volatility, so the day is removed.
    df = prices[prices["high"] > prices["low"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    by_ticker = df["ticker"]

    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    # Garman-Klass daily variance from OHLC. It ignores the overnight gap, so it
    # understates volatility on days that open far from the previous close.
    var = (0.5 * hl**2 - (2 * np.log(2) - 1) * co**2).clip(lower=1e-8)

    df["ret"] = np.log(df["close"]).groupby(by_ticker).diff()
    df["log_vol"] = 0.5 * np.log(var)
    df["range"] = hl
    df["log_volume"] = np.log(df["volume"].clip(lower=1))

    # Earnings dates are scheduled and published weeks ahead, so "the next session follows an
    # announcement" is known on the day the forecast is made.
    df["earn_today"] = 0.0
    for ticker, stock in df.groupby("ticker"):
        days = reaction_days(stock["date"], earnings.loc[earnings["ticker"] == ticker, "announced"])
        df.loc[stock.index[stock["date"].isin(days)], "earn_today"] = 1.0
    df["earn_next"] = df.groupby("ticker")["earn_today"].shift(-1)

    # Headlines carry a date but no time. A headline dated d goes to the first trading day on or after d,
    # so a forecast for day t+1 uses headlines dated up to day t and none from t+1.
    df["news_count"], df["news_sent"] = 0.0, 0.0
    for ticker, stock in df.groupby("ticker"):
        daily = news[news["ticker"] == ticker]
        position = np.searchsorted(stock["date"].to_numpy(), daily["date"].to_numpy())
        known = position < len(stock)
        rows = stock.index[position[known]]
        headlines = pd.Series(daily["headlines"].to_numpy()[known], index=rows).groupby(level=0).sum()
        total = pd.Series((daily["headlines"] * daily["sentiment"]).to_numpy()[known], index=rows).groupby(level=0).sum()
        df.loc[headlines.index, "news_count"] = np.log1p(headlines)
        df.loc[headlines.index, "news_sent"] = total / headlines

    for k in TRAILING:
        past = var.groupby(by_ticker).transform(lambda s, k=k: s.rolling(k).mean())
        df[f"log_vol_{k}d"] = 0.5 * np.log(past)

    # Target: log of realized volatility over the next h days (t+1 .. t+h).
    for h in HORIZONS:
        fwd = var.groupby(by_ticker).transform(lambda s, h=h: s.rolling(h).mean().shift(-h))
        df[f"target_{h}d"] = 0.5 * np.log(fwd)

    # A row is kept only if its whole target window falls in the same split,
    # so no label mixes days from two splits.
    window_end = df.groupby("ticker")["date"].shift(-max(HORIZONS))
    df = df[(df["date"] >= FIRST_DAY) & window_end.notna()].copy()
    df["split"] = split_of(df["date"])
    df = df[df["split"] == split_of(window_end[df.index])].reset_index(drop=True)

    # Standardize per ticker with train-period statistics only.
    stats = df[df["split"] == "train"].groupby("ticker")[FEATURES + NEWS].agg(["mean", "std"])
    for f in FEATURES + NEWS:
        df[f + "_z"] = (df[f] - df["ticker"].map(stats[f]["mean"])) / df["ticker"].map(stats[f]["std"])
    return df


def check(prices, earnings, news, df):
    """Fails if a feature or target uses information it should not have."""
    assert not df.isna().any().any()
    assert df.loc[df["split"] == "train", "date"].max() < df.loc[df["split"] == "val", "date"].min()
    assert df.loc[df["split"] == "val", "date"].max() < df.loc[df["split"] == "test", "date"].min()

    # Rebuild with every price after a cutoff removed. Rows that survive must be
    # identical, and rows whose target window needs the removed days must be gone.
    cutoff = pd.Timestamp("2022-06-30")
    cut = build(prices[prices["date"] <= cutoff], earnings, news)
    full = df.merge(cut[["ticker", "date"]], on=["ticker", "date"])
    cols = (FEATURES + NEWS + [f + "_z" for f in FEATURES + NEWS] + EARNINGS + [f"log_vol_{k}d" for k in TRAILING]
            + [f"target_{h}d" for h in HORIZONS])
    assert np.allclose(full[cols], cut[cols])
    days_after = prices[(prices["ticker"] == TICKERS[0]) & (prices["date"] <= cutoff)]["date"].iloc[-max(HORIZONS):]
    assert cut["date"].max() < days_after.min()

    # Four announcements a year: every stock should have about 32 flagged days in 2016-2023.
    flagged = df.groupby("ticker")["earn_today"].sum()
    assert flagged.between(28, 34).all(), flagged[~flagged.between(28, 34)]


if __name__ == "__main__":
    prices, earnings = load_prices(), load_earnings()
    news = pd.read_parquet("results/news_daily.parquet")
    df = build(prices, earnings, news)
    check(prices, earnings, news, df)
    df.to_parquet(DATA / "dataset.parquet", index=False)

    print(df.groupby("split")["date"].agg(["min", "max", "count"]).loc[["train", "val", "test"]])
    print("rows per ticker:", df.groupby("ticker").size().agg(["min", "max"]).to_dict())
    print(df.groupby("split")[[f"target_{h}d" for h in HORIZONS]].agg(["mean", "std"]).round(3).loc[["train", "val", "test"]])
    train = df[df["split"] == "train"]
    print("share of stock-days with news:", df.groupby("split")["news_count"].agg(lambda s: (s > 0).mean()).round(3).to_dict())
    print("train: correlation with next-day log volatility:", train[NEWS].corrwith(train["target_1d"]).round(3).to_dict())
    print("train: mean next-day log volatility by earn_next:", train.groupby("earn_next")["target_1d"].mean().round(3).to_dict())
