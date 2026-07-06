"""
data_loader.py
Load and profile the two raw datasets, and merge them on daily date.
"""

import pandas as pd


def load_fear_greed(path="data/fear_greed_index.csv"):
    """Load the Fear/Greed index CSV and add a 3-bucket sentiment grouping."""
    fg = pd.read_csv(path)
    fg["date"] = pd.to_datetime(fg["date"])
    fg = fg.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)

    def bucket(c):
        if "Fear" in c:
            return "Fear"
        if "Greed" in c:
            return "Greed"
        return "Neutral"

    fg["sentiment_bucket"] = fg["classification"].apply(bucket)
    return fg


def load_trades(path="data/historical_data.csv"):
    """Load the Hyperliquid trade history CSV and parse timestamps."""
    hd = pd.read_csv(path)
    hd["dt"] = pd.to_datetime(hd["Timestamp IST"], format="%d-%m-%Y %H:%M")
    hd["date"] = hd["dt"].dt.normalize()
    hd["is_close"] = hd["Direction"].isin(["Close Long", "Close Short"])
    hd["is_open"] = hd["Direction"].isin(["Open Long", "Open Short"])
    return hd


def profile_dataframe(df, name="dataframe"):
    """Return a small dict summary: shape, missing values, duplicates."""
    return {
        "name": name,
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def merge_trades_with_sentiment(hd, fg):
    """Left-join trade rows onto same-day sentiment; drop unmatched rows."""
    sent = fg[["date", "value", "classification", "sentiment_bucket"]].rename(
        columns={"value": "fg_value", "classification": "sentiment"}
    )
    merged = hd.merge(sent, on="date", how="left")
    unmatched = merged["sentiment"].isna().sum()
    merged = merged.dropna(subset=["sentiment"]).copy()
    return merged, unmatched


if __name__ == "__main__":
    fg = load_fear_greed()
    hd = load_trades()
    print(profile_dataframe(fg, "fear_greed_index"))
    print(profile_dataframe(hd, "historical_data"))
    merged, unmatched = merge_trades_with_sentiment(hd, fg)
    print(f"Merged rows: {len(merged):,}  |  Unmatched dropped: {unmatched}")
