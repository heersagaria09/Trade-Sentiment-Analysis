"""
analysis_utils.py
Statistical comparisons and reusable plotting helpers for the sentiment/PnL analysis.
"""

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


def compare_groups_ttest(daily_market, group_col="sentiment_bucket", value_col="total_pnl",
                          group_a="Fear", group_b="Greed"):
    """Welch's t-test comparing a metric between two sentiment groups."""
    a = daily_market.loc[daily_market[group_col] == group_a, value_col].dropna()
    b = daily_market.loc[daily_market[group_col] == group_b, value_col].dropna()
    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)
    return {
        "group_a": group_a,
        "group_b": group_b,
        "mean_a": a.mean(),
        "mean_b": b.mean(),
        "n_a": len(a),
        "n_b": len(b),
        "t_stat": t_stat,
        "p_value": p_value,
        "significant_at_0.05": p_value < 0.05,
    }


def performance_by_sentiment(daily_market, group_col="sentiment"):
    """Aggregate PnL / win rate / drawdown by sentiment class or bucket."""
    return (
        daily_market.groupby(group_col)
        .agg(
            avg_daily_pnl=("total_pnl", "mean"),
            median_daily_pnl=("total_pnl", "median"),
            avg_win_rate=("win_rate", "mean"),
            avg_drawdown=("drawdown", "mean"),
            n_days=("date", "count"),
        )
        .reset_index()
    )


def bar_chart(categories, values, title, ylabel, colors=None, savepath=None):
    """Generic bar chart helper used across the analysis."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(categories, values, color=colors)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="black", linewidth=0.8)
    plt.xticks(rotation=20)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath)
    return fig, ax
