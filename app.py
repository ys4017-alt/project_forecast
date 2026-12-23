"""Web interface: compare each model's next-day volatility forecasts with what happened.

Run: uv run streamlit run app.py
Reads results/forecasts.parquet, results/holdout.csv and results/holdout_dm.csv. Nothing is trained here.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from evaluate import mse, qlike

WINDOWS = (5, 22, 66)
INPUTS = {"price": "Prices only", "earnings": "Prices + earnings calendar", "count": "Prices + news count",
          "sentiment": "Prices + news count and sentiment", "all": "Prices + earnings calendar + news"}
# The sidebar offers two extra inputs. Each combination maps to one trained input set.
# (News count without sentiment was also trained and is in the result files, but is not offered here.)
EXTRA_INPUTS = {
    "Earnings calendar": "Two flags: today was, or the next session is, the first session after an earnings announcement.",
    "News": "The number of headlines about the stock that day and their mean sentiment from a fine-tuned DistilBERT.",
}
INPUT_SET_OF = {frozenset(): "price", frozenset({"Earnings calendar"}): "earnings",
                frozenset({"News"}): "sentiment", frozenset(EXTRA_INPUTS): "all"}
SEQUENCE_MODELS = ("lstm", "tcn", "transformer")
LABELS = {"har": "HAR", "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer",
          "garch": "GARCH(1,1)", "persistence": "Persistence"}
# One fixed color per model, so a model keeps its color whatever else is selected.
COLORS = {"HAR": "#257de0", "LSTM": "#f47230", "TCN": "#00b894", "Transformer": "#f2a600",
          "GARCH(1,1)": "#ee7fac", "Persistence": "#008a17"}
REALIZED = "Realized"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SPLIT_NAMES = {"train": "Train (2016-2020)", "val": "Validation (2021)", "test": "Hold-out (2022-2023)"}


RESULT_FILES = ("results/forecasts.parquet", "results/holdout.csv", "results/holdout_dm.csv")


@st.cache_data
def load(modified):
    """`modified` is the files' modification times: when a result file is rewritten, the cache is skipped."""
    return pd.read_parquet(RESULT_FILES[0]), pd.read_csv(RESULT_FILES[1]), pd.read_csv(RESULT_FILES[2])


def column_of(model, window, inputs):
    """Column of results/forecasts.parquet. Persistence and GARCH only ever use prices."""
    if model in SEQUENCE_MODELS:
        return f"{model}_w{window}" if inputs == "price" else f"{model}_{inputs}"
    return f"har_{inputs}" if model == "har" and inputs != "price" else model


def to_percent(log_vol):
    return np.exp(log_vol) * 100


def style(chart):
    return (chart.configure(background="#ffffff")
            .configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domainColor="#c2c2c2", tickColor="#c2c2c2",
                            labelColor=MUTED, titleColor=MUTED, labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=INK, titleColor=MUTED, labelFontSize=12, orient="top"))


def forecast_chart(stock, models, window, inputs):
    wide = pd.DataFrame({"date": stock["date"], REALIZED: to_percent(stock["target_1d"])})
    for model in models:
        wide[LABELS[model]] = to_percent(stock[column_of(model, window, inputs)])
    names = [REALIZED] + [LABELS[m] for m in models]
    long = wide.melt("date", var_name="series", value_name="volatility")
    color = alt.Color("series:N", title=None,
                      scale=alt.Scale(domain=names, range=[INK] + [COLORS[LABELS[m]] for m in models]))
    lines = alt.Chart(long).mark_line(strokeWidth=2, strokeJoin="round").encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("volatility:Q", title="Daily volatility (%)"),
        color=color,
        strokeWidth=alt.condition(alt.datum.series == REALIZED, alt.value(1.2), alt.value(2)),
        opacity=alt.condition(alt.datum.series == REALIZED, alt.value(0.55), alt.value(1)),
    )
    # Crosshair: one tooltip per day listing every series.
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["date"], empty=False)
    crosshair = alt.Chart(wide).mark_rule(color="#c2c2c2").encode(
        x="date:T",
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", title="Date")] + [alt.Tooltip(f"{n}:Q", format=".2f", title=f"{n} (%)") for n in names],
    ).add_params(nearest)
    # The forecast in a row is for the next session, so the session after an announcement is flagged on the row before it.
    after_earnings = stock.loc[stock["earn_today"].shift(-1) == 1, ["date"]]
    marks = alt.Chart(after_earnings).mark_rule(color=MUTED, strokeDash=[3, 3], strokeWidth=1, opacity=0.7).encode(x="date:T")
    return style((marks + lines + crosshair).properties(height=380))


def error_table(stock, window, inputs):
    rows = []
    for model, label in LABELS.items():
        pred = stock[column_of(model, window, inputs)]
        rows.append({"Model": label, "MSE": mse(stock["target_1d"], pred), "QLIKE": qlike(stock["target_1d"], pred)})
    return pd.DataFrame(rows).sort_values("MSE").reset_index(drop=True)


def holdout_runs(holdout, window, inputs):
    """Hold-out scores: one row per baseline, and one row per seed for each sequence model with these inputs."""
    has_version = holdout["model"].isin(SEQUENCE_MODELS + ("har",))
    keep = (holdout["inputs"] == inputs) | ~has_version
    keep &= holdout["window"].isna() | (holdout["window"] == window)
    runs = holdout[keep].copy()
    runs["Model"] = runs["model"].map(LABELS)
    return runs


def holdout_chart(runs):
    order = runs.groupby("Model")["mse"].mean().sort_values().index.tolist()
    dots = alt.Chart(runs).mark_circle(size=90, opacity=0.8, stroke="#ffffff", strokeWidth=2).encode(
        x=alt.X("mse:Q", title="Hold-out MSE of log volatility (lower is better)", scale=alt.Scale(zero=False, nice=True)),
        y=alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelColor=INK, labelFontSize=13)),
        color=alt.Color("Model:N", legend=None, scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values()))),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("seed:Q", title="Seed"),
                 alt.Tooltip("mse:Q", format=".4f", title="MSE"), alt.Tooltip("qlike:Q", format=".4f", title="QLIKE")],
    )
    return style(dots.properties(height=260))


# The note has its own dark background on both themes, so the light sky-blue key terms always have contrast.
KEY_TERM = "color:#8fd0ff; font-weight:700; text-shadow:0 0 6px rgba(143,208,255,0.7), 0 0 14px rgba(110,190,255,0.45)"
REALIZED_NOTE = f"""
<div style="background:#12233a; color:#f2f6fb; border-left:4px solid #5aa8ff; border-radius:8px; padding:14px 18px; margin:4px 0 16px">
<b>What <span style="{KEY_TERM}">realized volatility</span> means here.</b>
It is the <span style="{KEY_TERM}">Garman-Klass</span> estimate: one number per day, computed from that day's open, high,
low and close, because only daily prices are available. It measures how much the price moved during the session and
leaves out the overnight gap from the previous close.
</div>
"""


def guide(title, text):
    """A guide box. All three guides on the page use this, so they share one look:
    sidebar controls and tabs in the theme color, options and table columns in violet."""
    with st.expander(title, expanded=True):
        st.markdown(text)


def pick(title, options, default=(), fixed=(), hints=None, note=None, columns=1, help=None):
    """A checkbox for every option, with the current selection shown as chips above the boxes.

    `options` maps each value to its label. `fixed` are chips that are always shown and cannot be unticked.
    """
    st.markdown(title, help=help)
    chips = st.empty()
    if note:
        st.caption(note)
    cols = st.columns(columns)
    chosen = [value for i, (value, label) in enumerate(options.items())
              if cols[i % columns].checkbox(label, value=value in default, key=f"{title}: {value}", help=(hints or {}).get(value))]
    badges = [f":gray-badge[{name}]" for name in fixed] + [f":red-badge[{options[value]}]" for value in chosen]
    chips.markdown(" ".join(badges) if badges else ":gray-badge[None selected]")
    return chosen


st.set_page_config(page_title="Volatility forecasts", layout="wide")
forecasts, holdout, tests = load(tuple(Path(f).stat().st_mtime for f in RESULT_FILES))

st.title("Forecasting stock volatility with deep sequence models")
st.caption("Next-day volatility for 20 Nasdaq-100 stocks. Sequence models (LSTM, TCN, Transformer) against "
           "traditional baselines (persistence, GARCH, HAR).")

guide("How to use this page", """
1. :primary[**Stock.**] Choose one of the 20 stocks.
2. :primary[**Extra model inputs.**] Prices are always included. Tick a box to also give the models that input.
   Extra inputs were trained with the 22-day window only, so ticking one fixes the window at 22 days.
    - :violet[**Earnings calendar**]: tells the models whether the next session is the first one after an earnings
      announcement. Those sessions are about twice as volatile as other days.
    - :violet[**News**]: the number of headlines about the stock that day and how positive or negative they were on average.
3. :primary[**Input window of the sequence models (days).**] How many past trading days the LSTM, TCN and Transformer look at:
   5 (a week), 22 (a month) or 66 (a quarter). The choice is offered only while no extra input is ticked.
4. :primary[**Models on the chart.**] Tick the forecasts to draw against realized volatility.
    - :violet[**HAR**]: linear regression on the volatility of the last day, week and month. The strongest traditional
      baseline. It always uses those three spans (1, 5 and 22 days), whatever the input window.
    - :violet[**LSTM**]: recurrent network that reads the window one day at a time.
    - :violet[**TCN**]: convolutional network that looks back with widening gaps between days.
    - :violet[**Transformer**]: attention model that picks which past days to look at.
    - :violet[**GARCH(1,1)**]: classic statistical model that updates volatility from yesterday's return.
    - :violet[**Persistence**]: tomorrow will be as volatile as today.
5. :primary[**Dates.**] Starts on the hold-out period (2022-2023), the only period the models were never fit or tuned on.

The :primary[**One stock**] tab shows the chart and the errors for your selection. The :primary[**Hold-out results, all stocks**] tab
shows the final scores over all 20 stocks.
""")

with st.sidebar:
    ticker = st.selectbox("Stock", sorted(forecasts["ticker"].unique()))
    extras = pick("Extra model inputs", {name: name for name in EXTRA_INPUTS}, fixed=["Prices"], hints=EXTRA_INPUTS,
                  note="Prices are always included. Extra inputs were trained with the 22-day window only, "
                       "so ticking one fixes the window at 22 days.",
                  help="Tick a box to also give HAR and the sequence models that input. "
                       "Persistence and GARCH only ever use prices.")
    inputs = INPUT_SET_OF[frozenset(extras)]
    if inputs != "price":
        window = 22
        st.caption("Input window: 22 days (fixed while an extra input is ticked).")
    else:
        window = st.radio("Input window of the sequence models (days)", WINDOWS, index=1, horizontal=True)
    models = pick("Models on the chart", LABELS, default=["har", "lstm"], columns=2)
    first, last = forecasts["date"].min().date(), forecasts["date"].max().date()
    holdout_start = forecasts.loc[forecasts["split"] == "test", "date"].min().date()
    dates = st.date_input("Dates", (holdout_start, last), min_value=first, max_value=last)

by_stock, overall = st.tabs(["One stock", "Hold-out results, all stocks"])

with by_stock:
    if len(dates) != 2:
        st.info("Pick an end date.")
        st.stop()
    stock = forecasts[(forecasts["ticker"] == ticker) & forecasts["date"].between(str(dates[0]), str(dates[1]))]
    stock = stock.dropna(subset=[column_of(m, window, inputs) for m in LABELS])
    if stock.empty:
        st.info("No trading days with forecasts in this range.")
        st.stop()

    st.subheader(f"{ticker}: forecast and realized daily volatility")
    st.altair_chart(forecast_chart(stock, models, window, inputs), width="stretch")
    st.markdown(REALIZED_NOTE, unsafe_allow_html=True)
    guide("How to read this chart", """
- The gray line is realized volatility. Each colored line is a model's forecast, made the day before from data up to
  that day. The closer a colored line stays to the gray line, the better.
- Dashed vertical lines mark the first session after an earnings announcement.
- Move the pointer over the chart to see every value for that day.
- The lines of :violet[**LSTM**], :violet[**TCN**] and :violet[**Transformer**] are the average of 5 training seeds.
- This chart follows every choice in the sidebar: :primary[**Stock**], :primary[**Extra model inputs**],
  :primary[**Input window**], :primary[**Models on the chart**] and :primary[**Dates**].
""")

    seen = [SPLIT_NAMES[s] for s in ("train", "val") if s in set(stock["split"])]
    if seen:
        st.warning(f"This range includes {' and '.join(seen)} days. The models were fit or selected on those days, "
                   "so errors there are not a fair test. Only the hold-out period is.")

    st.subheader(f"Errors for {ticker} over {len(stock)} trading days")
    st.dataframe(error_table(stock, window, inputs), hide_index=True, width="content",
                 column_config={"MSE": st.column_config.NumberColumn(format="%.4f"),
                                "QLIKE": st.column_config.NumberColumn(format="%.4f")})
    guide("How to read this table", """
- Each row is a model's error for the stock and dates you chose. Rows are sorted by MSE, so the best model is on top.
- :violet[**MSE**] is the squared error of log volatility. :violet[**QLIKE**] penalizes forecasts that are too low
  more than ones that are too high. Lower is better for both.
- The table always lists all six models, whatever is ticked in :primary[**Models on the chart**].
- It follows :primary[**Stock**], :primary[**Extra model inputs**], :primary[**Input window**] and :primary[**Dates**].
- One stock is a small sample, so these numbers move around more than the scores over all 20 stocks.
  For the final comparison, see the :primary[**Hold-out results, all stocks**] tab.
""")

with overall:
    runs = holdout_runs(holdout, window, inputs)
    st.subheader(f"Hold-out error by model, all 20 stocks, {window}-day window, {INPUTS[inputs].lower()}")
    st.altair_chart(holdout_chart(runs), width="stretch")
    guide("How to read this chart", """
- One row per model. The further left a dot is, the smaller the error (MSE), so left is better.
- The axis does not start at zero, so the gaps between dots look larger than the differences really are.
- :violet[**LSTM**], :violet[**TCN**] and :violet[**Transformer**] have 5 dots each: the same model trained 5 times
  with a different random seed. Dots close together mean the result depends little on luck.
- :violet[**HAR**], :violet[**GARCH(1,1)**] and :violet[**Persistence**] involve no randomness, so they have one dot each.
- This chart follows two choices in the sidebar: :primary[**Extra model inputs**] and :primary[**Input window**].
  :primary[**Stock**], :primary[**Models on the chart**] and :primary[**Dates**] do not change it.
- Which dots move: LSTM, TCN and Transformer move with both choices. HAR moves with the extra inputs but not with the
  input window, because it always uses the last 1, 5 and 22 days, which is how the model is defined.
  Persistence and GARCH only use prices and never move.
""")
    st.caption("Hold-out period 2022-2023, 9,919 stock-days. The price-only models were scored first. The earnings "
               "calendar and then the news inputs were added afterwards, each scored with its comparisons fixed beforehand.")

    summary = runs.groupby("Model")[["mse", "qlike"]].agg(["mean", "std"])
    summary.columns = ["MSE", "MSE std over seeds", "QLIKE", "QLIKE std over seeds"]
    st.dataframe(summary.sort_values("MSE").reset_index(), hide_index=True, width="content",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in summary.columns})

    st.subheader("Are the differences more than chance?")
    dm = tests[(tests["inputs"] == inputs) & (tests["loss"] == "mse") & (tests["window"].isna() | (tests["window"] == window))]
    names = dm["against"].str.extract(r"(\w+) \((\w+)\)")
    dm = pd.DataFrame({"Model": dm["model"].map(LABELS) + ", " + INPUTS[inputs].lower(),
                       "Compared with": names[0].map(LABELS) + ", " + names[1].map(INPUTS).str.lower(),
                       "MSE difference": dm["against_minus_model"],
                       "Diebold-Mariano statistic": dm["dm_stat"],
                       # Four decimals, or two significant digits when that would round to 0.0000.
                       "p-value (significant if below 0.05)": [
                           f"{p:.4f}" if p >= 0.0001 else np.format_float_positional(p, precision=2, fractional=False)
                           for p in dm["p_value"]]})
    st.dataframe(dm, hide_index=True, width="content",
                 column_config={"MSE difference": st.column_config.NumberColumn(format="%.4f"),
                                "Diebold-Mariano statistic": st.column_config.NumberColumn(format="%.2f")})
    guide("How to read this table", """
- Each row compares two forecasts on the hold-out period. :violet[**MSE difference**] is the error of the model in
  "Compared with" minus the error of the model in "Model". A positive number means the model in the first column
  has the smaller error.
- :violet[**Diebold-Mariano statistic**] tells whether that difference is steady or could be luck. Above about 2, the
  difference is hard to explain by chance. A negative value means the model in "Compared with" did better.
- :violet[**p-value**] is the chance of seeing a difference this large if the two forecasts were really equally good.
  Below 0.05 is the usual line for a real difference.
- The rows change with :primary[**Extra model inputs**] and :primary[**Input window**] in the sidebar, like the chart above.
""")
    st.caption("Every comparison was chosen before the hold-out was scored. With prices only, the planned comparison "
               "was the 22-day window, and the 5-day and 66-day rows are exploratory.")
