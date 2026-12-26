#!/usr/bin/env python3
"""Load the raw EEG emotion dataset (one large CSV, kept verbatim).

Dataset: "EEG Brainwave Dataset: Feeling Emotions" (Kaggle, birdy654).
Real Muse-headband recordings from 2 subjects watching emotion-evoking
film clips; each row is one short slice of EEG summarised into 2,548
statistical/FFT features, labelled POSITIVE / NEUTRAL / NEGATIVE.

Input:
    datasets/emotions.csv

Output:
    results/raw.csv       identical copy, so later steps never touch datasets/
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "datasets" / "emotions.csv"
OUTPUT_FILE = HERE / "results" / "raw.csv"

LABEL_COL = "label"


def main():
    df = pd.read_csv(INPUT_FILE)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {len(df):,}  Columns: {len(df.columns)}")
    print("Missing cells:\n" + str(int(df.isna().sum().sum())))
    print("Label counts:\n" + df[LABEL_COL].value_counts().to_string())
    print(f"Feature columns: {len(df.columns) - 1}")


if __name__ == "__main__":
    main()
