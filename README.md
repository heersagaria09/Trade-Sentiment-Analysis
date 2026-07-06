# Trader Performance vs Market Sentiment (Hyperliquid)

Primetrade.ai — Data Science / Analytics Intern — Round-0 Assignment

Analysis of how Bitcoin market sentiment (Fear/Greed Index) relates to trader
behavior and performance on Hyperliquid.

## Repository structure

```
.
├── README.md                     <- this file
├── WRITEUP.md                    <- 1-page methodology / insights / strategy summary
├── requirements.txt
├── analysis.py                   <- standalone script: regenerates every table & chart
├── build_notebook.py             <- script used to programmatically build the notebook
├── app.py                        <- Streamlit dashboard (bonus)
├── src/                          <- reusable modules (import these from your own scripts/notebooks)
│   ├── data_loader.py             <- load + profile + merge the two raw datasets
│   ├── feature_engineering.py     <- build daily account/market metrics + segments
│   └── analysis_utils.py          <- significance tests + generic plotting helper
├── notebook/
│   └── trader_sentiment_analysis.ipynb   <- main deliverable notebook (pre-executed, with outputs)
├── data/
│   ├── fear_greed_index.csv      <- Bitcoin Fear/Greed index (Date, Classification)
│   └── historical_data.csv       <- Hyperliquid trade history (account, coin, price, size, PnL, etc.)
└── outputs/
    ├── figures/                  <- all PNG charts referenced in the notebook / write-up
    └── tables/                   <- all CSV tables referenced in the notebook / write-up (incl. a Welch's t-test)
```

## Data coverage

The Bitcoin Fear/Greed index spans **Feb 2018–May 2025**, but the historical 
trader data covers **May 2023–May 2025**. All analysis is scoped to the trading 
period available in the Hyperliquid dataset (May 2023–May 2025), which is the 
ground truth for this study. Earlier Fear/Greed index data is available but 
not included due to lack of corresponding trade activity.

## How to run

1. Create an environment and install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter nbformat nbconvert
   ```
2. Reproduce everything (tables + figures) from scratch:
   ```bash
   python3 analysis.py
   ```
   This reads `data/*.csv` and writes all tables to `outputs/tables/` and all
   charts to `outputs/figures/`.
3. Open the notebook (already executed, but you can re-run it):
   ```bash
   jupyter notebook notebook/trader_sentiment_analysis.ipynb
   ```
   or, to re-execute headlessly:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace \
       notebook/trader_sentiment_analysis.ipynb
   ```
   The notebook automatically `chdir`s to the project root if launched from
   inside `notebook/`, so relative paths to `data/` and `outputs/` resolve
   correctly either way.
4. (Bonus) Launch the interactive dashboard:
   ```bash
   streamlit run app.py
   ```
   Lets you filter by date range / sentiment, drill into any of the 32
   accounts, and flip between the three segment types (size / frequency /
   consistency) live.
5. (Optional) Use the reusable modules directly in your own script or notebook:
   ```python
   from src.data_loader import load_fear_greed, load_trades, merge_trades_with_sentiment
   from src.feature_engineering import build_daily_account_metrics, build_daily_market_metrics
   from src.analysis_utils import compare_groups_ttest

   fg, hd = load_fear_greed(), load_trades()
   merged, _ = merge_trades_with_sentiment(hd, fg)
   daily_market = build_daily_market_metrics(merged)
   print(compare_groups_ttest(daily_market))  # Welch's t-test, Fear vs Greed PnL
   ```

## What's inside the notebook

- **Part A — Data preparation**: shape/missing-value/duplicate audit for both
  datasets, timestamp parsing, daily alignment of trade data with the
  Fear/Greed index, and construction of key metrics (daily PnL per account,
  win rate, average trade size, trade frequency, long/short ratio).
- **Part B — Analysis**: performance (PnL, win rate, drawdown proxy) by
  sentiment regime; behavioral changes (frequency, size, long/short bias) by
  sentiment; three trader segmentations (trade size, frequency, consistency)
  and how they interact with sentiment; three headline insights with
  supporting charts/tables.
- **Part C — Actionable output**: two sentiment-conditioned rules of thumb
  derived directly from the segment/sentiment interaction findings.
- **Bonus**: a lightweight Random Forest predicting next-day aggregate market
  profitability from same-day sentiment + trading-activity features, with a
  time-ordered (no-shuffle) train/test split and a feature-importance chart.

## Key Outputs & Findings

### Performance by Sentiment Regime
- **Fear days are most profitable**: ~$52.8k avg daily PnL on Extreme Fear vs ~$11.1k on Greed
- **Welch's t-test**: t=2.27, p=0.025 (statistically significant at 5% level)
- Win rate stable across regimes (79-89%), suggesting PnL gaps driven by trade *quality/sizing*, not hit rate

### Generated Figures (outputs/figures/)

#### Part B1: Performance by Sentiment
**Average Daily PnL by Sentiment Class** — Fear days 3–5× more profitable than Greed
![Average Daily PnL by Sentiment](outputs/figures/b1_avg_pnl_by_sentiment.png)

**Win Rate by Sentiment** — Stable across regimes (79–89%), not the driver of PnL gaps
![Win Rate by Sentiment](outputs/figures/b1_winrate_by_sentiment.png)

**Drawdown Proxy by Sentiment** — Larger drawdowns in Greed/Extreme Greed regimes
![Drawdown by Sentiment](outputs/figures/b1_drawdown_by_sentiment.png)

#### Part B2: Behavior Changes by Sentiment
**Trade Frequency (Trades/Day)** — Market-wide pullback during Fear (~65 vs ~95 trades/day)
![Trades per Day](outputs/figures/b2_trades_per_day.png)

**Average Trade Size (USD)** — Traders size down in Fear regimes
![Average Trade Size](outputs/figures/b2_avg_trade_size.png)

**Long vs Short Bias** — Long positioning bias increases in Greed
![Long/Short Bias](outputs/figures/b2_long_short_bias.png)

#### Part B3: Segment × Sentiment Interaction
**High vs Low Trade-Size Segment by Sentiment** — High-size traders dominate Fear-day edge
![Segment PnL by Sentiment](outputs/figures/b3_segment_pnl_by_sentiment.png)

**Segment Performance Comparison** — Segment profitability across regimes
![Segment PnL Comparison](outputs/figures/b3_segment_pnl_comparison.png)

#### Bonus: Predictive Model Feature Importance
**Random Forest: Sentiment is #1 predictor** — 83% test accuracy predicting next-day profitability
![Feature Importance](outputs/figures/bonus_feature_importance.png)

### Generated Tables (outputs/tables/)
- `daily_account_metrics.csv` — Per-account daily PnL, win rate, trade counts, sentiment alignment
- `daily_market_metrics.csv` — Market-wide daily metrics (total PnL, win rate, drawdown, volume)
- `performance_by_sentiment_bucket.csv` — Aggregated stats (Fear/Neutral/Greed)
- `performance_by_sentiment_class.csv` — Aggregated stats (5-class: Extreme Fear → Extreme Greed)
- `behavior_by_sentiment.csv` — Trade frequency, size, long/short ratio by sentiment
- `account_segments.csv` — 32 accounts segmented by size, frequency, consistency
- `segment_summary_by_size.csv`, `segment_summary_by_frequency.csv` — Segment-level aggregates
- `segment_pnl_by_sentiment.csv` — Segment × sentiment interaction analysis
- `bonus_model_report.csv` — Random Forest cross-validation scores (83% test accuracy)
- `ttest_fear_vs_greed_pnl.csv` — Statistical test output (Fear vs Greed)

### Key Insights
1. **Fear-day edge is concentrated in high-trade-size segment** (~$9.5k/day on Fear vs ~$3.3–4.8k on Greed/Neutral)
2. **Trade frequency, not size, drives total PnL for frequent traders** — they out-earned infrequent traders despite comparable win rates
3. **Market-wide pullback during highest-opportunity regime** — traders reduce activity exactly when Fear days offer largest payoff (behavioral mismatch)

### Strategy Recommendations
See `WRITEUP.md` for actionable trading rules, including:
- Lean into Fear days with larger positions (for high-size segment)
- Maintain trade frequency through Fear regimes (for frequent traders)
- Adjust sizing/frequency by segment, not blanket exposure

## Data notes

- `fear_greed_index.csv`: 2,644 daily rows (2018-02-01 → 2025-05-02), no
  missing values, no duplicates. 5-class label (`Extreme Fear`, `Fear`,
  `Neutral`, `Greed`, `Extreme Greed`), also collapsed into a 3-bucket
  `Fear` / `Neutral` / `Greed` grouping for cleaner comparisons.
- `historical_data.csv`: 211,224 trade-level rows (2023-05-01 → 2025-05-01),
  32 unique accounts, 246 unique coins, no missing values, no duplicate rows.
  Only 6 trade rows fell outside the sentiment index's date coverage and were
  dropped after the merge.
- Datasets are joined on calendar date (`date`, normalized to midnight IST),
  i.e. daily-level alignment as specified in the assignment.

## Methodology summary

See `WRITEUP.md` for the 1-page summary of methodology, insights, and
strategy recommendations.
