#!/usr/bin/env python3
"""Turn the raw EEG slices into a model-ready feature table.

What it does:
    1. Drops exact duplicate rows (none expected; counted either way).
    2. Keeps all 2,548 numeric EEG features as-is. Their scales differ
       wildly (e.g. -970..661), which is handled later by the scaler
       inside the modelling Pipeline, not here.
    3. Encodes the exact string label to an integer target:
       NEGATIVE=0, NEUTRAL=1, POSITIVE=2 (see splits.LABEL_ORDER).
       The CSV already uses these exact names, unlike the previous
       dataset where 0/1/2 had to be guessed from the description.

Input:
    results/raw.csv

Output:
    results/features.csv
        target (0/1/2), <2,548 numeric features>
"""

from pathlib import Path

import pandas as pd

from splits import LABEL_ORDER, TARGET_COL

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "results" / "raw.csv"
OUTPUT_FILE = HERE / "results" / "features.csv"


def main():
    df = pd.read_csv(INPUT_FILE)
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    unknown = set(df["label"].unique()) - set(LABEL_ORDER)
    if unknown:
        raise ValueError(f"Unexpected label values: {unknown}")

    code = {name: i for i, name in enumerate(LABEL_ORDER)}
    out = df.drop(columns=["label"]).copy()
    out.insert(0, TARGET_COL, df["label"].map(code).astype(int))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_FILE, index=False)

    counts = out[TARGET_COL].value_counts().sort_index()
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {len(out)} (dropped {n_before - len(out)} exact duplicates)")
    print(f"Feature columns: {len(out.columns) - 1}")
    for lab in sorted(counts.index):
        print(f"{LABEL_ORDER[lab]} ({lab}): {counts[lab]} ({counts[lab] / len(out):.1%})")


if __name__ == "__main__":
    main()
