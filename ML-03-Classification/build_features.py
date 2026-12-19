#!/usr/bin/env python3
"""Build the classification dataset: engineered features + weekend label.

What it does:
    Predict whether a day is a Weekend (1) or a Weekday (0) from that
    day's electricity consumption alone.

    - Label: `is_weekend`, derived from `Date` only (day_of_week >= 5).
      The calendar itself is NOT used as a feature, so there is no leakage:
      the tree must infer day type from consumption behaviour.
    - Features: the 12 daily-period Wh features from preprocess.py, plus
        * `total_Wh`            - sum of the 12 features (a tree cannot add
                                  features itself, so this helps it a lot)
        * `<meter>_share`       - each meter's share of total_Wh (3 cols)
        * `<period>_share`      - each period's share of total_Wh (4 cols)
      Shares give the tree ratio splits that single-feature thresholds
      cannot express.

Input:
    results/daily_features.csv
        Date + 12 daily-period features (Wh).

Output:
    results/features.csv
        Date, is_weekend, <12 Wh features>, total_Wh, <3 meter shares>,
        <4 period shares>.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "results" / "daily_features.csv"
OUTPUT_FILE = HERE / "results" / "features.csv"

METERS = ["Kitchen", "Laundry_Room", "HVAC_WaterHeater"]
PERIODS = ["Night", "Morning", "Afternoon", "Evening"]
LABEL_COL = "is_weekend"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def make_split(df: pd.DataFrame):
    """Single source of truth for the train/test split (stratified, same
    seed in tuning and training so both steps use the identical split)."""
    X = df[feature_columns(df)]
    y = df[LABEL_COL]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def feature_columns(df: pd.DataFrame) -> list:
    """All modelling features: everything except Date and the label."""
    return [c for c in df.columns if c not in ("Date", LABEL_COL)]


def main():
    df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
    base_cols = [f"{m}_{p}" for m in METERS for p in PERIODS]
    df["total_Wh"] = df[base_cols].sum(axis=1)

    for meter in METERS:
        cols = [f"{meter}_{p}" for p in PERIODS]
        df[f"{meter}_share"] = df[cols].sum(axis=1) / df["total_Wh"]
    for period in PERIODS:
        cols = [f"{m}_{period}" for m in METERS]
        df[f"{period}_share"] = df[cols].sum(axis=1) / df["total_Wh"]

    df[LABEL_COL] = (df["Date"].dt.day_of_week >= 5).astype(int)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    share_cols = [f"{m}_share" for m in METERS] + [f"{p}_share" for p in PERIODS]
    out_cols = ["Date", LABEL_COL] + base_cols + ["total_Wh"] + share_cols
    out = df[out_cols].sort_values("Date").reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_FILE, index=False)

    counts = out[LABEL_COL].value_counts().sort_index()
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {len(out)}  Features: {len(feature_columns(out))}")
    print(f"Weekday (0): {counts.get(0, 0)} ({counts.get(0, 0) / len(out):.1%})")
    print(f"Weekend (1): {counts.get(1, 0)} ({counts.get(1, 0) / len(out):.1%})")


if __name__ == "__main__":
    main()
