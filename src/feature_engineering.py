"""
feature_engineering.py
Build the key per-account and market-wide daily metrics used throughout the analysis.
"""

import numpy as np
import pandas as pd


def build_daily_account_metrics(merged):
    """Daily PnL, trade count, avg trade size, win rate, and long/short ratio per account."""
    daily_acct = (
        merged.groupby(["date", "Account"])
        .agg(
            daily_pnl=("Closed PnL", "sum"),
            n_trades=("Closed PnL", "count"),
            gross_volume=("Size USD", "sum"),
            avg_trade_size=("Size USD", "mean"),
        )
        .reset_index()
    )

    closed_trades = merged[merged["Closed PnL"] != 0].copy()
    closed_trades["win"] = closed_trades["Closed PnL"] > 0
    win_daily = (
        closed_trades.groupby(["date", "Account"])["win"]
        .mean()
        .reset_index()
        .rename(columns={"win": "win_rate"})
    )
    daily_acct = daily_acct.merge(win_daily, on=["date", "Account"], how="left")

    sent_cols = ["date", "fg_value", "sentiment", "sentiment_bucket"]
    sent_lookup = merged[sent_cols].drop_duplicates(subset="date")
    daily_acct = daily_acct.merge(sent_lookup, on="date", how="left")

    ls = (
        merged.assign(
            is_long=merged["Direction"].str.contains("Long"),
            is_short=merged["Direction"].str.contains("Short"),
        )
        .groupby(["date", "Account"])[["is_long", "is_short"]]
        .sum()
        .reset_index()
    )
    ls["long_short_ratio"] = ls["is_long"] / ls["is_short"].replace(0, np.nan)
    daily_acct = daily_acct.merge(
        ls[["date", "Account", "is_long", "is_short", "long_short_ratio"]],
        on=["date", "Account"],
        how="left",
    )
    return daily_acct


def build_daily_market_metrics(merged):
    """Market-wide (all accounts combined) daily PnL, win rate, and a drawdown proxy."""
    daily_market = (
        merged.groupby("date")
        .agg(
            total_pnl=("Closed PnL", "sum"),
            n_trades=("Closed PnL", "count"),
            n_active_accounts=("Account", "nunique"),
            avg_trade_size=("Size USD", "mean"),
            total_volume=("Size USD", "sum"),
        )
        .reset_index()
    )

    closed_trades = merged[merged["Closed PnL"] != 0].copy()
    closed_trades["win"] = closed_trades["Closed PnL"] > 0
    win_daily_mkt = (
        closed_trades.groupby("date")["win"].mean().reset_index().rename(columns={"win": "win_rate"})
    )
    daily_market = daily_market.merge(win_daily_mkt, on="date", how="left")

    sent_cols = ["date", "fg_value", "sentiment", "sentiment_bucket"]
    sent_lookup = merged[sent_cols].drop_duplicates(subset="date")
    daily_market = daily_market.merge(sent_lookup, on="date", how="left")

    daily_market = daily_market.sort_values("date")
    daily_market["cum_pnl"] = daily_market["total_pnl"].cumsum()
    daily_market["running_peak"] = daily_market["cum_pnl"].cummax()
    daily_market["drawdown"] = daily_market["cum_pnl"] - daily_market["running_peak"]
    return daily_market


def build_account_segments(daily_acct):
    """Per-account aggregates + three segment labels: size, frequency, consistency."""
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

    median_size = acct_stats["avg_trade_size"].median()
    acct_stats["size_segment"] = np.where(acct_stats["avg_trade_size"] >= median_size, "High Size", "Low Size")

    median_freq = acct_stats["avg_trades_per_day"].median()
    acct_stats["freq_segment"] = np.where(acct_stats["avg_trades_per_day"] >= median_freq, "Frequent", "Infrequent")

    acct_stats["consistency_segment"] = np.where(
        acct_stats["consistency_score"] >= acct_stats["consistency_score"].median(skipna=True),
        "Consistent",
        "Inconsistent",
    )
    return acct_stats
