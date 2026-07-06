# Write-up: Trader Performance vs Market Sentiment

## Methodology

Two datasets were joined on calendar date: the Bitcoin Fear/Greed index
(2,644 daily rows, Feb 2018–May 2025, no missing values/duplicates) and
Hyperliquid trade-level history (211,224 fills, 32 accounts, 246 coins,
May 2023–May 2025, no missing values/duplicates). Timestamps were parsed and
normalized to a daily grain; trades were merged onto same-day sentiment
labels (both the original 5-class label and a collapsed 3-bucket
Fear/Neutral/Greed grouping). Only 6 trades fell outside the sentiment
index's coverage and were dropped.

From the merged data we built: (1) **daily PnL per account** and
**market-wide daily PnL**, (2) **win rate** (share of non-zero-PnL closed
trades that were profitable), (3) **average trade size** (USD notional),
(4) **trade frequency** (trades/day), (5) **long/short ratio**, and (6) a
**drawdown proxy** (cumulative market PnL vs its running peak). Traders were
then segmented three ways: **high vs low average trade size**, **frequent vs
infrequent** (trades/day), and **consistent vs inconsistent** (mean daily PnL
divided by its standard deviation, a Sharpe-like score) — each split at the
cross-account median.

## Key insights

1. **Fear days are the most profitable, on average.** Average daily
   market-wide PnL is ~\$52.8k on Extreme Fear days and ~\$36.9k on Fear days,
   versus ~\$11.1k on Greed days and ~\$23.8k on Extreme Greed days — a
   3–5x gap between the worst-sentiment and best-sentiment regimes. Win rate,
   by contrast, is fairly stable (79–89%) across regimes, so the PnL gap is
   driven more by trade *quality/sizing during volatility* than by a higher
   hit rate. A Welch's t-test on daily market PnL, Fear vs Greed days, gives t=2.27, p=0.025 -- significant at the 5% level despite day-to-day noise.
2. **Traders pull back activity exactly when Fear regimes offer the largest
   average payoff.** Market-wide trade frequency drops from ~94–95
   trades/day on Greed/Neutral days to ~65 trades/day on Fear days, and
   average trade size shrinks too. This is a mismatch between historical
   opportunity and actual behavior.
3. **The Fear-day edge is concentrated in the high-trade-size segment.**
   Splitting accounts by trade size, the High-Size segment earns a much
   higher average daily PnL per account on Fear days (~\$9.5k) than on
   Greed/Neutral days (~\$3.3–4.8k), while the Low-Size segment is comparatively
   flat across regimes and does *relatively* better in Greed than the
   High-Size segment does. Separately, frequent traders out-earned infrequent
   traders in total PnL with a comparable win rate — trading more often, not
   sizing up, was the stronger lever for that segment.

## Strategy recommendations

**1. Lean into Fear days, but size by segment, not blanket exposure.**
Accounts with an established track record of larger, well-managed positions
should consider modestly increasing size specifically on Fear/Extreme Fear
days, where the historical edge for that segment is largest. Smaller/newer
accounts should keep size conservative in Fear regimes and instead focus on
trade selection, since their edge is not obviously sentiment-dependent.

**2. Don't let Fear suppress frequency for traders who already have an edge
from trading often.** Since frequency (not size) was the stronger driver of
total PnL for the "Frequent" segment, and trade activity market-wide drops in
Fear regimes even as realized PnL rises, frequent-trading accounts should aim
to maintain (not cut) their normal cadence through Fear/Extreme Fear periods,
while keeping per-trade size disciplined. Infrequent traders should not treat
Fear as an automatic cue to trade more unless their own track record supports
it.

**Caveat:** the sample is 32 accounts already active on Hyperliquid during
2023–2025, not a random sample of all traders; correlational, historical
patterns like these should be validated out-of-sample before being used for
live position sizing.

## Bonus model

A Random Forest predicting next-day market-wide profitability (positive vs
non-positive aggregate PnL) from same-day sentiment value, PnL, trade count,
and win rate reached **~83% test accuracy** on a time-ordered (no-shuffle)
hold-out split, with the sentiment value the single most important feature —
a simple proof of concept that sentiment carries predictive signal beyond
trading activity alone, not a production-ready model.

*Full evidence — every table and chart cited above — is in
`outputs/tables/` and `outputs/figures/`, and walked through step-by-step in
`notebook/trader_sentiment_analysis.ipynb`.*
