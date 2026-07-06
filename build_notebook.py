import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------------
md("""# Trader Performance vs Market Sentiment (Hyperliquid)
### Primetrade.ai — Data Science / Analytics Intern — Round-0 Assignment

**Author:** _(add your name)_
**Date:** July 2026

This notebook analyzes how Bitcoin market sentiment (Fear & Greed Index) relates
to trader behavior and performance on Hyperliquid, using:

1. `data/fear_greed_index.csv` — daily Fear/Greed classification (2018–2025)
2. `data/historical_data.csv` — Hyperliquid trade-level history (account, coin,
   price, size, side, PnL, timestamp, etc.)

**Structure:**
- Part A — Data preparation
- Part B — Analysis (performance vs sentiment, behavior vs sentiment, segmentation)
- Part C — Actionable strategy recommendations
- Bonus — Simple predictive model
""")

code("""import os
if os.path.basename(os.getcwd()) == "notebook":
    os.chdir("..")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

pd.set_option("display.width", 140)
plt.rcParams["figure.dpi"] = 110
plt.style.use("seaborn-v0_8-whitegrid")

FIG = "outputs/figures"
TAB = "outputs/tables"
""")

# ---------------------------------------------------------------------
md("## Part A — Data Preparation")

md("### A1. Load data and document shape / missing values / duplicates")

code("""fg = pd.read_csv("data/fear_greed_index.csv")
hd = pd.read_csv("data/historical_data.csv")

print("Fear/Greed index      :", fg.shape, "(rows, cols)")
print("Historical trade data :", hd.shape, "(rows, cols)")
""")

code("""print("Missing values — Fear/Greed:")
display(fg.isna().sum())
print("\\nMissing values — Historical:")
display(hd.isna().sum())

print("\\nDuplicate rows — Fear/Greed :", fg.duplicated().sum())
print("Duplicate rows — Historical:", hd.duplicated().sum())
""")

md("""**Findings:** Neither dataset has missing values or duplicate rows.
The Fear/Greed index has 2,644 daily records (Feb 2018 – May 2025, 5-class
labels: Extreme Fear, Fear, Neutral, Greed, Extreme Greed). The trade data has
211,224 individual fills across 32 accounts and 246 coins, spanning
May 2023 – May 2025.""")

md("### A2. Convert timestamps and align datasets by date")

code("""fg["date"] = pd.to_datetime(fg["date"])
fg = fg.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)

hd["dt"] = pd.to_datetime(hd["Timestamp IST"], format="%d-%m-%Y %H:%M")
hd["date"] = hd["dt"].dt.normalize()

print("Trade data date range     :", hd["date"].min().date(), "->", hd["date"].max().date())
print("Sentiment data date range :", fg["date"].min().date(), "->", fg["date"].max().date())
print("Unique accounts:", hd["Account"].nunique(), " | Unique coins:", hd["Coin"].nunique())
""")

code("""sent = fg[["date", "value", "classification"]].rename(
    columns={"value": "fg_value", "classification": "sentiment"}
)

def bucket(c):
    if "Fear" in c:
        return "Fear"
    if "Greed" in c:
        return "Greed"
    return "Neutral"

sent["sentiment_bucket"] = sent["sentiment"].apply(bucket)

hd = hd.merge(sent, on="date", how="left")
print("Trades with no matching sentiment date:", hd["sentiment"].isna().sum())
hd = hd.dropna(subset=["sentiment"]).copy()
hd.head()
""")

md("### A3. Key metrics: daily PnL per account, win rate, avg trade size, trade frequency, long/short ratio")

code("""daily_acct = (
    hd.groupby(["date", "Account"])
    .agg(
        daily_pnl=("Closed PnL", "sum"),
        n_trades=("Closed PnL", "count"),
        gross_volume=("Size USD", "sum"),
        avg_trade_size=("Size USD", "mean"),
    )
    .reset_index()
)

closed_trades = hd[hd["Closed PnL"] != 0].copy()
closed_trades["win"] = closed_trades["Closed PnL"] > 0
win_daily = closed_trades.groupby(["date", "Account"])["win"].mean().reset_index().rename(columns={"win": "win_rate"})
daily_acct = daily_acct.merge(win_daily, on=["date", "Account"], how="left")
daily_acct = daily_acct.merge(sent, on="date", how="left")

ls = (
    hd.assign(is_long=hd["Direction"].str.contains("Long"), is_short=hd["Direction"].str.contains("Short"))
    .groupby(["date", "Account"])[["is_long", "is_short"]].sum().reset_index()
)
ls["long_short_ratio"] = ls["is_long"] / ls["is_short"].replace(0, np.nan)
daily_acct = daily_acct.merge(ls[["date", "Account", "is_long", "is_short", "long_short_ratio"]],
                               on=["date", "Account"], how="left")
daily_acct.head()
""")

code("""daily_market = (
    hd.groupby("date")
    .agg(
        total_pnl=("Closed PnL", "sum"),
        n_trades=("Closed PnL", "count"),
        n_active_accounts=("Account", "nunique"),
        avg_trade_size=("Size USD", "mean"),
        total_volume=("Size USD", "sum"),
    ).reset_index()
)
win_daily_mkt = closed_trades.groupby("date")["win"].mean().reset_index().rename(columns={"win": "win_rate"})
daily_market = daily_market.merge(win_daily_mkt, on="date", how="left")
daily_market = daily_market.merge(sent, on="date", how="left")

daily_market = daily_market.sort_values("date")
daily_market["cum_pnl"] = daily_market["total_pnl"].cumsum()
daily_market["running_peak"] = daily_market["cum_pnl"].cummax()
daily_market["drawdown"] = daily_market["cum_pnl"] - daily_market["running_peak"]
daily_market.head()
""")

# ---------------------------------------------------------------------
md("## Part B — Analysis")

md("### B1. Does performance differ between Fear vs Greed days?")

code("""perf_by_class = pd.read_csv(f"{TAB}/performance_by_sentiment_class.csv")
perf_by_class
""")

md("""**Observation:** Average daily total PnL is highest on **Extreme Fear** days
(~\\$52.8k) and **Fear** days (~\\$36.9k), compared to **Greed** days (~\\$11.1k).
Win rate is fairly stable (79–89%) across all regimes, slightly lower during
Extreme Fear (65%). The drawdown proxy is also deepest during Fear/Neutral
periods and shallowest during Extreme Greed — consistent with the idea that
sharp downside sentiment produces both the biggest gains *and* the sharpest
pullbacks for this trader population (likely because volatility — and
opportunity for skilled/contrarian traders — is higher in Fear regimes).""")

code("""display(Image(filename=f"{FIG}/b1_avg_pnl_by_sentiment.png"))""")
code("""display(Image(filename=f"{FIG}/b1_winrate_by_sentiment.png"))""")
code("""display(Image(filename=f"{FIG}/b1_drawdown_by_sentiment.png"))""")

md("### B2. Do traders change behavior based on sentiment?")

code("""behavior = pd.read_csv(f"{TAB}/behavior_by_sentiment.csv")
behavior
""")

md("""**Observation:** Trade frequency is lower on Fear days (~65 trades/day
market-wide) than on Greed or Neutral days (~94–95 trades/day) — traders pull
back activity when sentiment is fearful. Average trade size is also smaller
during Fear. Short exposure rises somewhat on Greed days relative to Fear days
in this sample, suggesting some traders fade the rally / hedge into strength
rather than pile on long-only risk.""")

code("""display(Image(filename=f"{FIG}/b2_trades_per_day.png"))""")
code("""display(Image(filename=f"{FIG}/b2_long_short_bias.png"))""")
code("""display(Image(filename=f"{FIG}/b2_avg_trade_size.png"))""")

md("### B3. Trader segmentation")

md("""We build per-account aggregates and split traders into three
complementary segments:

1. **High vs Low trade-size** (proxy for exposure/aggressiveness — split at median average trade size)
2. **Frequent vs Infrequent traders** (split at median trades/day)
3. **Consistent vs Inconsistent winners** (mean daily PnL / std-dev of daily PnL — a Sharpe-like consistency score)
""")

code("""acct_stats = pd.read_csv(f"{TAB}/account_segments.csv")
acct_stats.head()
""")

code("""seg_size = pd.read_csv(f"{TAB}/segment_summary_by_size.csv", index_col=0)
seg_freq = pd.read_csv(f"{TAB}/segment_summary_by_frequency.csv", index_col=0)
print("By trade size:\\n", seg_size, "\\n")
print("By frequency:\\n", seg_freq)
""")

code("""display(Image(filename=f"{FIG}/b3_segment_pnl_comparison.png"))""")

md("""**Observation:** Low-trade-size accounts actually generated *more* total
PnL and a slightly higher win rate than high-trade-size accounts in this
sample — bigger position sizes did not translate into bigger aggregate profit,
hinting at diminishing returns / risk-management issues among the largest
position-takers. Frequent traders out-earned infrequent traders in total PnL
(more at-bats), with comparable win rates — frequency paid off more than
sizing up.""")

code("""seg_sent = pd.read_csv(f"{TAB}/segment_pnl_by_sentiment.csv")
seg_sent
""")

code("""display(Image(filename=f"{FIG}/b3_segment_pnl_by_sentiment.png"))""")

md("""**Observation:** The High-Size segment does noticeably better, per
account, during **Fear** days than during Greed/Neutral days — large-size
traders appear to be well-positioned (or contrarian) precisely when sentiment
is worst. The Low-Size segment is comparatively flatter across regimes, with
its best relative showing during Greed. This is one of the more actionable
findings of the analysis (see Part C).""")

md("""### Summary of 3 key insights (with evidence)

1. **Fear days are the most profitable, on average, for this trader
   population** — average daily PnL is roughly 3–5x higher in Fear/Extreme
   Fear regimes than in Greed regimes (`performance_by_sentiment_class.csv`,
   chart `b1_avg_pnl_by_sentiment.png`), even though win rate is only modestly
   different across regimes.
2. **Traders reduce activity in Fear regimes** — trade frequency drops ~30%
   and average trade size shrinks in Fear vs Greed/Neutral
   (`behavior_by_sentiment.csv`, charts `b2_trades_per_day.png`,
   `b2_avg_trade_size.png`) — i.e., the market *as a whole* trades more
   cautiously exactly when the opportunity (per finding 1) is largest.
3. **Segment interacts with sentiment**: high-trade-size accounts earn
   disproportionately more, per account, during Fear days than low-size
   accounts do, while low-size accounts do comparably better in Greed
   (`segment_pnl_by_sentiment.csv`, chart `b3_segment_pnl_by_sentiment.png`).
   Being "big" is a Fear-day edge, not a universal edge.
""")

# ---------------------------------------------------------------------
md("## Part C — Actionable Output: Strategy Ideas")

md("""Based on the findings above, two rule-of-thumb strategies:

**Strategy 1 — Lean into Fear days, sized appropriately by segment.**
Historically, Fear/Extreme Fear days have produced the highest average daily
PnL for this trader population, and the "High trade-size" segment captures
this disproportionately. Rule of thumb: *for traders/accounts with an
established track record of larger, well-managed positions, modestly increase
position size (not frequency) on Fear/Extreme Fear days; for smaller/newer
accounts, keep size conservative and instead prioritize trade selection
quality, since the aggregate edge for that segment is comparatively flatter
across regimes.*

**Strategy 2 — Don't let Fear suppress high-quality, high-frequency trading.**
Trade frequency drops in Fear regimes even though realized PnL is higher —
i.e., the population is under-trading exactly when the historical edge is
largest. Rule of thumb: *for the "Frequent trader" segment (who show the best
total-PnL-to-effort ratio in this sample), maintain or slightly increase trade
cadence during Fear/Extreme Fear rather than pulling back, while keeping
per-trade size disciplined; for "Infrequent" traders, Fear days are not
obviously the moment to start trading more often unless supported by
individual track record.*

**Caveat:** This dataset covers 32 accounts already active on Hyperliquid
during the sample window (2023–2025) — it is not a random sample of all
traders, and past sentiment/PnL relationships are not guaranteed to persist.
These are hypotheses to test with further out-of-sample validation, not
guaranteed alpha.
""")

# ---------------------------------------------------------------------
md("## Bonus — Simple Predictive Model")

md("""We fit a small Random Forest to predict whether **next-day aggregate
market PnL will be positive**, using same-day sentiment value, PnL, trade
count, and win rate as features (time-ordered train/test split, no
shuffling/leakage).""")

code("""from sklearn.model_selection import train_test_split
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

print("Test accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))
""")

code("""display(Image(filename=f"{FIG}/bonus_feature_importance.png"))""")

md("""**Observation:** The model reaches ~83% test accuracy (time-ordered
hold-out) at predicting whether the next day will be net-profitable
market-wide, with same-day sentiment value the single most important
feature — reinforcing that sentiment carries real predictive signal about
near-term trader profitability, on top of the trading activity itself. This
is a simple baseline (small feature set, single train/test split, 32
accounts) intended as a proof of concept, not a production model.""")

md("""## Conclusion

Market sentiment is meaningfully associated with both **how much** traders
make and **how** they trade on Hyperliquid in this sample: Fear regimes are
associated with higher realized PnL but lower trading activity, and this
relationship is not uniform across trader segments — larger-size accounts
capture more of the Fear-day edge than smaller accounts. These patterns
motivate the two rules of thumb in Part C, and point to sentiment-conditioned
position sizing / cadence as a promising, testable direction for further
strategy development.
""")

nb["cells"] = cells
with open("notebook/trader_sentiment_analysis.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written.")
