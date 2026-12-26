#!/usr/bin/env python3
"""Shared definitions: target encoding and the train/test split.

Target: the exact string labels from the CSV, encoded as
    NEGATIVE=0, NEUTRAL=1, POSITIVE=2

Only a random stratified split is used: this file has no subject/session
column (the source study recorded just 2 people), so a grouped split
cannot be constructed. Rows in the file are also shuffled, so recording
order cannot be reconstructed either. Both are stated limitations.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

TEST_SIZE = 0.20
RANDOM_STATE = 42
TARGET_COL = "target"
LABEL_ORDER = ["NEGATIVE", "NEUTRAL", "POSITIVE"]


def feature_columns(df: pd.DataFrame) -> list:
    """All modelling features: everything except the target."""
    return [c for c in df.columns if c != TARGET_COL]


def make_random_split(df: pd.DataFrame):
    """Single source of truth for the split (stratified, seed 42)."""
    X, y = df[feature_columns(df)], df[TARGET_COL]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
