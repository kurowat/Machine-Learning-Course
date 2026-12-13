#!/usr/bin/env python3
"""K-Means clustering on the daily period features.

What it does:
    1. Loads results/daily_features.csv and standard-scales the 12 features.
    2. Fits K-Means for k = 2..10 and records inertia (elbow) and silhouette.
    3. Fits candidate clusterings for k = 2 and k = 3 and projects the data
       to 2D with PCA (for plotting).

Input:
    results/daily_features.csv
        Date + 12 daily-period features.

Output:
    results/elbow_result.csv
        Columns: k, elbow, silhouette (one row per k = 2..10).
    results/cluster_result.csv
        Columns: Date, k2, k3, pc1, pc2 (candidate labels + PCA coordinates).
"""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "results" / "daily_features.csv"
ELBOW_FILE = HERE / "results" / "elbow_result.csv"
CLUSTER_FILE = HERE / "results" / "cluster_result.csv"

K_VALUES = range(2, 11)  # 2..10
CANDIDATE_KS = [2, 3]
RANDOM_STATE = 42


def fit_kmeans(X, k: int) -> KMeans:
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    model.fit(X)
    return model


def main() -> None:
    df = pd.read_csv(INPUT_FILE)
    feature_cols = [c for c in df.columns if c != "Date"]
    X = df[feature_cols].to_numpy()

    # 1. Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Elbow + silhouette for k = 2..10
    rows = []
    for k in K_VALUES:
        model = fit_kmeans(X_scaled, k)
        silhouette = silhouette_score(X_scaled, model.labels_)
        rows.append({"k": k, "elbow": model.inertia_, "silhouette": silhouette})
        print(f"k={k}: elbow={model.inertia_:,.2f} silhouette={silhouette:.4f}")

    elbow_df = pd.DataFrame(rows)
    elbow_df.to_csv(ELBOW_FILE, index=False)
    print(f"Saved: {ELBOW_FILE}")

    best_row = elbow_df.loc[elbow_df["silhouette"].idxmax()]
    print(f"Best silhouette: k={int(best_row['k'])} (score={best_row['silhouette']:.4f})")

    # 3. Candidate clusterings k=2 and k=3 + PCA 2D
    labels = {}
    for k in CANDIDATE_KS:
        labels[f"k{k}"] = fit_kmeans(X_scaled, k).labels_

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(X_scaled)

    cluster_df = pd.DataFrame(
        {
            "Date": df["Date"],
            "k2": labels["k2"],
            "k3": labels["k3"],
            "pc1": components[:, 0],
            "pc2": components[:, 1],
        }
    )
    cluster_df.to_csv(CLUSTER_FILE, index=False)
    print(f"Saved: {CLUSTER_FILE}")
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum() * 100:.1f}%")


if __name__ == "__main__":
    main()
