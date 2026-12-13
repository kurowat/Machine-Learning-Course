#!/usr/bin/env python3
"""Evaluate the candidate K-Means clusterings (k=2 and k=3).

What it does:
    Merges the daily features with the candidate labels from cluster_result.csv,
    then reports internal quality metrics, cluster sizes, centroid profiles,
    calendar profiles and weekday/weekend/season crosstabs per clustering.

Input:
    results/daily_features.csv
        Date + 12 daily-period features.
    results/cluster_result.csv
        Date, k2, k3, pc1, pc2 (candidate labels).

Output:
    results/evaluation.csv
        Long format: section, k, cluster, item, value. Sections:
            internal_metric  : silhouette, davies_bouldin, calinski_harabasz
            cluster_size     : n_days per cluster
            centroid         : mean Wh per feature per cluster
            calendar_month   : days per month (01..12) per cluster
            calendar_weekday : days per weekday (Monday..Sunday) per cluster
            crosstab         : days per Weekday/Weekend/season per cluster
    results/crosstab_k2.csv
    results/crosstab_k3.csv
        Wide crosstabs: cluster x Weekday, Weekend, Autumn, Spring, Summer, Winter.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
FEATURES_FILE = HERE / "results" / "daily_features.csv"
CLUSTER_FILE = HERE / "results" / "cluster_result.csv"
OUTPUT_FILE = HERE / "results" / "evaluation.csv"

CANDIDATES = [("k2", 2), ("k3", 3)]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CATEGORIES = ["Weekday", "Weekend", "Autumn", "Spring", "Summer", "Winter"]


def season_of_month(month: pd.Series) -> np.ndarray:
    """Spring: Mar-May, Summer: Jun-Aug, Autumn: Sep-Nov, Winter: Dec-Feb."""
    conditions = [
        month.isin([3, 4, 5]),
        month.isin([6, 7, 8]),
        month.isin([9, 10, 11]),
        month.isin([12, 1, 2]),
    ]
    return np.select(conditions, ["Spring", "Summer", "Autumn", "Winter"], default="")


def main() -> None:
    features = pd.read_csv(FEATURES_FILE)
    clusters = pd.read_csv(CLUSTER_FILE)

    # Align by Date so labels always match the feature rows
    df = features.merge(clusters, on="Date", how="inner")
    df["datetime"] = pd.to_datetime(df["Date"], errors="coerce")

    feature_cols = [c for c in features.columns if c != "Date"]
    X = df[feature_cols].to_numpy()
    X_scaled = StandardScaler().fit_transform(X)

    month = df["datetime"].dt.month
    weekday = df["datetime"].dt.day_name()
    is_weekend = (df["datetime"].dt.day_of_week >= 5).to_numpy()
    seasons = season_of_month(month)

    rows = []
    for label_col, k in CANDIDATES:
        labels = df[label_col].to_numpy()

        # Internal metrics (scaled feature space)
        rows.append({"section": "internal_metric", "k": k, "cluster": "", "item": "silhouette",
                     "value": round(float(silhouette_score(X_scaled, labels)), 4)})
        rows.append({"section": "internal_metric", "k": k, "cluster": "", "item": "davies_bouldin",
                     "value": round(float(davies_bouldin_score(X_scaled, labels)), 4)})
        rows.append({"section": "internal_metric", "k": k, "cluster": "", "item": "calinski_harabasz",
                     "value": round(float(calinski_harabasz_score(X_scaled, labels)), 4)})

        crosstab_rows = []
        for cid in sorted(pd.unique(labels)):
            mask = labels == cid

            # Cluster size
            rows.append({"section": "cluster_size", "k": k, "cluster": int(cid),
                         "item": "n_days", "value": int(mask.sum())})

            # Centroid profile in original units
            centroid = df.loc[mask, feature_cols].mean()
            for feat in feature_cols:
                rows.append({"section": "centroid", "k": k, "cluster": int(cid),
                             "item": feat, "value": round(float(centroid[feat]), 3)})

            # Calendar profile: month counts
            month_counts = month[mask].value_counts()
            for m in range(1, 13):
                rows.append({"section": "calendar_month", "k": k, "cluster": int(cid),
                             "item": f"{m:02d}", "value": int(month_counts.get(m, 0))})

            # Calendar profile: weekday counts
            weekday_counts = weekday[mask].value_counts()
            for wd in WEEKDAYS:
                rows.append({"section": "calendar_weekday", "k": k, "cluster": int(cid),
                             "item": wd, "value": int(weekday_counts.get(wd, 0))})

            # Calendar crosstab (weekday/weekend + season)
            row = {
                "cluster": int(cid),
                "Weekday": int((~is_weekend[mask]).sum()),
                "Weekend": int(is_weekend[mask].sum()),
                "Autumn": int((seasons[mask] == "Autumn").sum()),
                "Spring": int((seasons[mask] == "Spring").sum()),
                "Summer": int((seasons[mask] == "Summer").sum()),
                "Winter": int((seasons[mask] == "Winter").sum()),
            }
            crosstab_rows.append(row)
            for category in CATEGORIES:
                rows.append({"section": "crosstab", "k": k, "cluster": int(cid),
                             "item": category, "value": row[category]})

        # Wide crosstab per candidate: crosstab_k2.csv, crosstab_k3.csv
        crosstab = pd.DataFrame(crosstab_rows)[["cluster", *CATEGORIES]]
        crosstab_path = HERE / "results" / f"crosstab_k{k}.csv"
        crosstab.to_csv(crosstab_path, index=False)
        print(f"Saved: {crosstab_path}")

    out = pd.DataFrame(rows, columns=["section", "k", "cluster", "item", "value"])
    out.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved: {OUTPUT_FILE}")
    for _, row in out[out["section"] == "internal_metric"].iterrows():
        print(f"  k={int(row['k'])} {row['item']}={row['value']}")


if __name__ == "__main__":
    main()
