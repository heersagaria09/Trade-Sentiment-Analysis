"""
Streamlit dashboard for exploring Trader Performance vs Market Sentiment.

Run with:
    streamlit run app.py
"""

import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Trader Performance vs Market Sentiment", layout="wide")

# Make relative paths work regardless of the folder Streamlit is launched from
if os.path.basename(os.getcwd()) not in ("project",):
    # try to locate the project root (folder containing "data" and "outputs")
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)

TAB = "outputs/tables"

st.title("📊 Trader Performance vs Market Sentiment (Hyperliquid)")
st.caption("Primetrade.ai Data Science Intern Assignment — interactive exploration")

daily_market = pd.read_csv(f"{TAB}/daily_market_metrics.csv", parse_dates=["date"])
daily_acct = pd.read_csv(f"{TAB}/daily_account_metrics.csv", parse_dates=["date"])
perf_class = pd.read_csv(f"{TAB}/performance_by_sentiment_class.csv")
behavior = pd.read_csv(f"{TAB}/behavior_by_sentiment.csv")
acct_segments = pd.read_csv(f"{TAB}/account_segments.csv")
seg_sentiment = pd.read_csv(f"{TAB}/segment_pnl_by_sentiment.csv")

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")
min_date, max_date = daily_market["date"].min(), daily_market["date"].max()
date_range = st.sidebar.date_input("Date range", (min_date, max_date), min_value=min_date, max_value=max_date)

sentiment_options = ["Fear", "Neutral", "Greed"]
selected_sentiments = st.sidebar.multiselect("Sentiment bucket", sentiment_options, default=sentiment_options)

if len(date_range) == 2:
    mask = (daily_market["date"] >= pd.Timestamp(date_range[0])) & (daily_market["date"] <= pd.Timestamp(date_range[1]))
    daily_market_f = daily_market.loc[mask]
else:
    daily_market_f = daily_market

daily_market_f = daily_market_f[daily_market_f["sentiment_bucket"].isin(selected_sentiments)]

# ---------------------------------------------------------------------------
# Top-line KPIs
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total PnL (filtered)", f"${daily_market_f['total_pnl'].sum():,.0f}")
col2.metric("Avg daily PnL", f"${daily_market_f['total_pnl'].mean():,.0f}")
col3.metric("Avg win rate", f"{daily_market_f['win_rate'].mean() * 100:,.1f}%")
col4.metric("Trading days", f"{len(daily_market_f):,}")

st.divider()

# ---------------------------------------------------------------------------
# Part B1: performance by sentiment
# ---------------------------------------------------------------------------
st.header("Performance by Market Sentiment")
c1, c2 = st.columns(2)
with c1:
    st.subheader("Avg daily PnL by sentiment class")
    st.bar_chart(perf_class.set_index("sentiment")["avg_daily_pnl"])
with c2:
    st.subheader("Avg win rate by sentiment class")
    st.bar_chart(perf_class.set_index("sentiment")["avg_win_rate"])

st.subheader("Daily market PnL over time (filtered)")
st.line_chart(daily_market_f.set_index("date")["total_pnl"])

st.dataframe(perf_class, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Part B2: behavior by sentiment
# ---------------------------------------------------------------------------
st.header("Trader Behavior by Sentiment")
c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Trades / day")
    st.bar_chart(behavior.set_index("sentiment_bucket")["trades_per_day"])
with c2:
    st.subheader("Avg trade size (USD)")
    st.bar_chart(behavior.set_index("sentiment_bucket")["avg_trade_size"])
with c3:
    st.subheader("% Long vs % Short")
    st.bar_chart(behavior.set_index("sentiment_bucket")[["pct_long", "pct_short"]])

st.divider()

# ---------------------------------------------------------------------------
# Part B3: segmentation explorer
# ---------------------------------------------------------------------------
st.header("Trader Segmentation Explorer")

seg_type = st.selectbox("Segment by", ["size_segment", "freq_segment", "consistency_segment"])
seg_view = acct_segments.groupby(seg_type)[["total_pnl", "avg_win_rate", "avg_trades_per_day", "avg_trade_size"]].mean()
st.bar_chart(seg_view["total_pnl"])
st.dataframe(seg_view, use_container_width=True)

st.subheader("High vs Low trade-size segment: avg daily PnL per account, by sentiment")
pivot = seg_sentiment.pivot(index="sentiment_bucket", columns="size_segment", values="daily_pnl")
pivot = pivot.reindex(["Fear", "Neutral", "Greed"])
st.bar_chart(pivot)

st.divider()

# ---------------------------------------------------------------------------
# Account explorer
# ---------------------------------------------------------------------------
st.header("Individual Account Explorer")
accounts = sorted(daily_acct["Account"].unique())
selected_account = st.selectbox("Choose an account", accounts)

acct_df = daily_acct[daily_acct["Account"] == selected_account].sort_values("date")
st.line_chart(acct_df.set_index("date")["daily_pnl"])
st.dataframe(
    acct_df[["date", "daily_pnl", "n_trades", "avg_trade_size", "win_rate", "sentiment_bucket"]],
    use_container_width=True,
)

st.caption(
    "Data: Hyperliquid trade history + Bitcoin Fear/Greed index, joined at daily granularity. "
    "See README.md and WRITEUP.md for full methodology and findings."
)
