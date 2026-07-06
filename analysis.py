"""
Trader Performance vs Market Sentiment — Analysis Script
Primetrade.ai Data Science Intern Assignment

Run: python3 analysis.py
Generates all tables (outputs/tables/*.csv) and figures (outputs/figures/*.png)
used in the notebook and write-up.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 140)
plt.rcParams["figure.dpi"] = 110
plt.style.use("seaborn-v0_8-whitegrid")

FIG = "outputs/figures"
TAB = "outputs/tables"

# ---------------------------------------------------------------------------
# PART A — DATA PREPARATION
# ---------------------------------------------------------------------------

print("=" * 70)
print("PART A: DATA PREPARATION")
print("=" * 70)

fg = pd.read_csv("data/fear_greed_index.csv")
hd = pd.read_csv("data/historical_data.csv")

print(f"\nFear/Greed index      : {fg.shape[0]:,} rows x {fg.shape[1]} cols")
print(f"Historical trade data : {hd.shape[0]:,} rows x {hd.shape[1]} cols")

print("\n--- Missing values ---")
print("Fear/Greed:\n", fg.isna().sum().to_string())
print("\nHistorical:\n", hd.isna().sum().to_string())

print("\n--- Duplicates ---")
print("Fear/Greed duplicate rows   :", fg.duplicated().sum())
print("Historical duplicate rows  :", hd.duplicated().sum())

# Clean / standardize -------------------------------------------------------
fg["date"] = pd.to_datetime(fg["date"])
fg = fg.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)

hd["dt"] = pd.to_datetime(hd["Timestamp IST"], format="%d-%m-%Y %H:%M")
hd["date"] = hd["dt"].dt.normalize()

# Basic sanity: drop rows with non-trade "events" that are not economically
# meaningful trades (keep everything for volume stats but flag actual fills)
hd["is_close"] = hd["Direction"].isin(["Close Long", "Close Short"])
hd["is_open"] = hd["Direction"].isin(["Open Long", "Open Short"])

print(f"\nTrade data date range : {hd['date'].min().date()} -> {hd['date'].max().date()}")
print(f"Sentiment data date range : {fg['date'].min().date()} -> {fg['date'].max().date()}")
print(f"Unique accounts : {hd['Account'].nunique()}")
print(f"Unique coins    : {hd['Coin'].nunique()}")

# Merge sentiment onto every trade row (daily alignment) ---------------------
sent = fg[["date", "value", "classification"]].rename(
    columns={"value": "fg_value", "classification": "sentiment"}
)
# collapse 5-class into simple Fear/Greed/Neutral bucket too
def bucket(c):
    if "Fear" in c:
        return "Fear"
    if "Greed" in c:
        return "Greed"
    return "Neutral"

sent["sentiment_bucket"] = sent["sentiment"].apply(bucket)

hd = hd.merge(sent, on="date", how="left")
print(f"\nTrades with no matching sentiment date: {hd['sentiment'].isna().sum()}")
hd = hd.dropna(subset=["sentiment"]).copy()

# ---------------------------------------------------------------------------
# Key metrics
# ---------------------------------------------------------------------------

# 1) Daily PnL per account
daily_acct = (
    hd.groupby(["date", "Account"])
    .agg(
        daily_pnl=("Closed PnL", "sum"),
        n_trades=("Closed PnL", "count"),
        gross_volume=("Size USD", "sum"),
        avg_trade_size=("Size USD", "mean"),
        avg_leverage_proxy=("Size USD", "sum"),  # placeholder replaced below
    )
    .reset_index()
)

# win rate per account/day (win = closed trade with PnL>0, only count rows that actually closed a position)
closed_trades = hd[hd["Closed PnL"] != 0].copy()
closed_trades["win"] = closed_trades["Closed PnL"] > 0

win_daily = (
    closed_trades.groupby(["date", "Account"])["win"]
    .mean()
    .reset_index()
    .rename(columns={"win": "win_rate"})
)

daily_acct = daily_acct.merge(win_daily, on=["date", "Account"], how="left")
daily_acct = daily_acct.merge(sent, on="date", how="left")

# long/short ratio per account/day
ls = (
    hd.assign(is_long=hd["Direction"].str.contains("Long"), is_short=hd["Direction"].str.contains("Short"))
    .groupby(["date", "Account"])[["is_long", "is_short"]]
    .sum()
    .reset_index()
)
ls["long_short_ratio"] = ls["is_long"] / ls["is_short"].replace(0, np.nan)
daily_acct = daily_acct.merge(ls[["date", "Account", "is_long", "is_short", "long_short_ratio"]],
                               on=["date", "Account"], how="left")

daily_acct.to_csv(f"{TAB}/daily_account_metrics.csv", index=False)
print(f"\nSaved: {TAB}/daily_account_metrics.csv  ({len(daily_acct):,} rows)")

# 2) Overall daily market metrics (all accounts combined) -------------------
daily_market = (
    hd.groupby("date")
    .agg(
        total_pnl=("Closed PnL", "sum"),
        n_trades=("Closed PnL", "count"),
        n_active_accounts=("Account", "nunique"),
        avg_trade_size=("Size USD", "mean"),
        total_volume=("Size USD", "sum"),
    )
    .reset_index()
)
win_daily_mkt = closed_trades.groupby("date")["win"].mean().reset_index().rename(columns={"win": "win_rate"})
daily_market = daily_market.merge(win_daily_mkt, on="date", how="left")
daily_market = daily_market.merge(sent, on="date", how="left")

# simple drawdown proxy: cumulative PnL running peak-to-trough drop, per day
daily_market = daily_market.sort_values("date")
daily_market["cum_pnl"] = daily_market["total_pnl"].cumsum()
daily_market["running_peak"] = daily_market["cum_pnl"].cummax()
daily_market["drawdown"] = daily_market["cum_pnl"] - daily_market["running_peak"]

daily_market.to_csv(f"{TAB}/daily_market_metrics.csv", index=False)
print(f"Saved: {TAB}/daily_market_metrics.csv  ({len(daily_market):,} rows)")

# ---------------------------------------------------------------------------
# PART B — ANALYSIS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PART B: ANALYSIS")
print("=" * 70)

# B1. Performance by sentiment bucket ---------------------------------------
perf_by_sentiment = (
    daily_market.groupby("sentiment_bucket")
    .agg(
        avg_daily_pnl=("total_pnl", "mean"),
        median_daily_pnl=("total_pnl", "median"),
        avg_win_rate=("win_rate", "mean"),
        avg_drawdown=("drawdown", "mean"),
        n_days=("date", "count"),
    )
    .reset_index()
)
perf_by_sentiment.to_csv(f"{TAB}/performance_by_sentiment_bucket.csv", index=False)
print("\nPerformance by sentiment bucket:\n", perf_by_sentiment)

# Statistical significance: Fear vs Greed daily PnL (Welch's t-test)
from scipy import stats as _stats
_a = daily_market.loc[daily_market["sentiment_bucket"] == "Fear", "total_pnl"].dropna()
_b = daily_market.loc[daily_market["sentiment_bucket"] == "Greed", "total_pnl"].dropna()
_t, _p = _stats.ttest_ind(_a, _b, equal_var=False)
ttest_result = pd.DataFrame([{
    "group_a": "Fear", "group_b": "Greed",
    "mean_a": _a.mean(), "mean_b": _b.mean(),
    "n_a": len(_a), "n_b": len(_b),
    "t_stat": _t, "p_value": _p, "significant_at_0.05": _p < 0.05,
}])
ttest_result.to_csv(f"{TAB}/ttest_fear_vs_greed_pnl.csv", index=False)
print(f"\nWelch's t-test (Fear vs Greed daily PnL): t={_t:.3f}, p={_p:.4f}, significant={_p < 0.05}")

perf_by_class = (
    daily_market.groupby("sentiment")
    .agg(
        avg_daily_pnl=("total_pnl", "mean"),
        avg_win_rate=("win_rate", "mean"),
        avg_drawdown=("drawdown", "mean"),
        n_days=("date", "count"),
    )
    .reindex(["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"])
    .reset_index()
)
perf_by_class.to_csv(f"{TAB}/performance_by_sentiment_class.csv", index=False)
print("\nPerformance by 5-class sentiment:\n", perf_by_class)

# Chart B1a: avg daily PnL by sentiment class
fig, ax = plt.subplots(figsize=(7, 4.5))
colors = ["#8b0000", "#e74c3c", "#95a5a6", "#2ecc71", "#145a32"]
ax.bar(perf_by_class["sentiment"], perf_by_class["avg_daily_pnl"], color=colors)
ax.set_title("Average Daily Total PnL by Market Sentiment")
ax.set_ylabel("Avg Daily PnL (USD)")
ax.axhline(0, color="black", linewidth=0.8)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f"{FIG}/b1_avg_pnl_by_sentiment.png")
plt.close()

# Chart B1b: win rate by sentiment class
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(perf_by_class["sentiment"], perf_by_class["avg_win_rate"] * 100, color=colors)
ax.set_title("Average Win Rate by Market Sentiment")
ax.set_ylabel("Win Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f"{FIG}/b1_winrate_by_sentiment.png")
plt.close()

# Chart B1c: drawdown by sentiment class
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(perf_by_class["sentiment"], perf_by_class["avg_drawdown"], color=colors)
ax.set_title("Average Drawdown Proxy by Market Sentiment")
ax.set_ylabel("Avg Drawdown (cumulative PnL vs running peak, USD)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f"{FIG}/b1_drawdown_by_sentiment.png")
plt.close()

# B2. Behavior change by sentiment ------------------------------------------
behavior = (
    hd.groupby("sentiment_bucket")
    .agg(
        n_trades=("Closed PnL", "count"),
        avg_trade_size=("Size USD", "mean"),
        pct_long=("Direction", lambda x: x.str.contains("Long").mean() * 100),
        pct_short=("Direction", lambda x: x.str.contains("Short").mean() * 100),
    )
    .reset_index()
)
n_days_per_bucket = sent.groupby("sentiment_bucket")["date"].nunique()
behavior["trades_per_day"] = behavior.apply(
    lambda r: r["n_trades"] / n_days_per_bucket.get(r["sentiment_bucket"], np.nan), axis=1
)
behavior.to_csv(f"{TAB}/behavior_by_sentiment.csv", index=False)
print("\nBehavior by sentiment bucket:\n", behavior)

# Chart B2a: trade frequency (trades/day) by sentiment
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.bar(behavior["sentiment_bucket"], behavior["trades_per_day"], color=["#c0392b", "#2ecc71", "#7f8c8d"])
ax.set_title("Trades per Day by Sentiment")
ax.set_ylabel("Trades / day (market-wide)")
plt.tight_layout()
plt.savefig(f"{FIG}/b2_trades_per_day.png")
plt.close()

# Chart B2b: long/short bias by sentiment
fig, ax = plt.subplots(figsize=(6, 4.5))
width = 0.35
x = np.arange(len(behavior))
ax.bar(x - width / 2, behavior["pct_long"], width, label="% Long", color="#2ecc71")
ax.bar(x + width / 2, behavior["pct_short"], width, label="% Short", color="#e74c3c")
ax.set_xticks(x)
ax.set_xticklabels(behavior["sentiment_bucket"])
ax.set_ylabel("% of directional trades")
ax.set_title("Long vs Short Bias by Sentiment")
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIG}/b2_long_short_bias.png")
plt.close()

# Chart B2c: avg trade size by sentiment
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.bar(behavior["sentiment_bucket"], behavior["avg_trade_size"], color=["#c0392b", "#2ecc71", "#7f8c8d"])
ax.set_title("Average Trade Size (USD) by Sentiment")
ax.set_ylabel("Avg Trade Size (USD)")
plt.tight_layout()
plt.savefig(f"{FIG}/b2_avg_trade_size.png")
plt.close()

# B3. Segmentation ------------------------------------------------------------
# Per-account overall stats to build segments
acct_stats = (
    daily_acct.groupby("Account")
    .agg(
        total_pnl=("daily_pnl", "sum"),
        avg_daily_pnl=("daily_pnl", "mean"),
        std_daily_pnl=("daily_pnl", "std"),
        avg_trade_size=("avg_trade_size", "mean"),
        active_days=("date", "nunique"),
        avg_trades_per_day=("n_trades", "mean"),
        avg_win_rate=("win_rate", "mean"),
    )
    .reset_index()
)
acct_stats["consistency_score"] = acct_stats["avg_daily_pnl"] / acct_stats["std_daily_pnl"].replace(0, np.nan)

# Segment 1: trade size proxy for leverage/exposure (high vs low)
median_size = acct_stats["avg_trade_size"].median()
acct_stats["size_segment"] = np.where(acct_stats["avg_trade_size"] >= median_size, "High Size", "Low Size")

# Segment 2: frequent vs infrequent traders
median_freq = acct_stats["avg_trades_per_day"].median()
acct_stats["freq_segment"] = np.where(acct_stats["avg_trades_per_day"] >= median_freq, "Frequent", "Infrequent")

# Segment 3: consistent winners vs inconsistent
acct_stats["consistency_segment"] = np.where(
    acct_stats["consistency_score"] >= acct_stats["consistency_score"].median(skipna=True),
    "Consistent", "Inconsistent"
)

acct_stats.to_csv(f"{TAB}/account_segments.csv", index=False)
print("\nAccount segment summary (head):\n", acct_stats.head())

seg_summary = acct_stats.groupby("size_segment")[["total_pnl", "avg_win_rate", "avg_trades_per_day"]].mean()
seg_summary.to_csv(f"{TAB}/segment_summary_by_size.csv")
print("\nSegment summary by trade size:\n", seg_summary)

freq_summary = acct_stats.groupby("freq_segment")[["total_pnl", "avg_win_rate", "avg_trade_size"]].mean()
freq_summary.to_csv(f"{TAB}/segment_summary_by_frequency.csv")
print("\nSegment summary by frequency:\n", freq_summary)

# Chart B3: segment PnL comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
seg_summary["total_pnl"].plot(kind="bar", ax=axes[0], color=["#e74c3c", "#2ecc71"])
axes[0].set_title("Total PnL: High vs Low Trade-Size Segment")
axes[0].set_ylabel("Total PnL (USD)")
axes[0].tick_params(axis='x', rotation=0)

freq_summary["total_pnl"].plot(kind="bar", ax=axes[1], color=["#3498db", "#f39c12"])
axes[1].set_title("Total PnL: Frequent vs Infrequent Traders")
axes[1].set_ylabel("Total PnL (USD)")
axes[1].tick_params(axis='x', rotation=0)
plt.tight_layout()
plt.savefig(f"{FIG}/b3_segment_pnl_comparison.png")
plt.close()

# Segment behavior across sentiment: does high-size segment behave differently in Fear vs Greed?
seg_daily = daily_acct.merge(acct_stats[["Account", "size_segment", "freq_segment", "consistency_segment"]],
                              on="Account", how="left")
seg_sentiment = (
    seg_daily.groupby(["size_segment", "sentiment_bucket"])["daily_pnl"]
    .mean()
    .reset_index()
)
seg_sentiment.to_csv(f"{TAB}/segment_pnl_by_sentiment.csv", index=False)
print("\nSegment PnL by sentiment:\n", seg_sentiment)

fig, ax = plt.subplots(figsize=(7, 4.5))
pivot = seg_sentiment.pivot(index="sentiment_bucket", columns="size_segment", values="daily_pnl")
pivot = pivot.reindex(["Fear", "Neutral", "Greed"])
pivot.plot(kind="bar", ax=ax, color=["#e74c3c", "#2ecc71"])
ax.set_title("Avg Daily PnL per Account: High vs Low Trade-Size Segment,\nby Sentiment")
ax.set_ylabel("Avg Daily PnL per Account (USD)")
ax.axhline(0, color="black", linewidth=0.8)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{FIG}/b3_segment_pnl_by_sentiment.png")
plt.close()

# ---------------------------------------------------------------------------
# Bonus: simple predictive model — next-day profitability bucket
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("BONUS: SIMPLE PREDICTIVE MODEL")
print("=" * 70)

try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, accuracy_score

    model_df = daily_market.copy().sort_values("date").reset_index(drop=True)
    model_df["profitable"] = (model_df["total_pnl"] > 0).astype(int)
    model_df["next_day_profitable"] = model_df["profitable"].shift(-1)
    model_df["fg_value_lag0"] = model_df["fg_value"]
    model_df["pnl_lag0"] = model_df["total_pnl"]
    model_df["trades_lag0"] = model_df["n_trades"]
    model_df["winrate_lag0"] = model_df["win_rate"]
    model_df = model_df.dropna(subset=["next_day_profitable", "winrate_lag0"])

    features = ["fg_value_lag0", "pnl_lag0", "trades_lag0", "winrate_lag0"]
    X = model_df[features]
    y = model_df["next_day_profitable"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False)
    clf = RandomForestClassifier(n_estimators=200, max_depth=4, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)

    print(f"Test accuracy predicting next-day market profitability: {acc:.3f}")
    pd.DataFrame(report).T.to_csv(f"{TAB}/bonus_model_report.csv")

    importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    importances.to_csv(f"{TAB}/bonus_feature_importance.csv")
    print("\nFeature importances:\n", importances)

    fig, ax = plt.subplots(figsize=(6, 4))
    importances.plot(kind="barh", ax=ax, color="#2980b9")
    ax.set_title("Feature Importance: Predicting Next-Day Market Profitability")
    plt.tight_layout()
    plt.savefig(f"{FIG}/bonus_feature_importance.png")
    plt.close()
except ImportError:
    print("scikit-learn not available; skipping bonus model.")

print("\nDONE. All tables in outputs/tables/, all figures in outputs/figures/")
