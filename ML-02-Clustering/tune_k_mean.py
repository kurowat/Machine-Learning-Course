#!/usr/bin/env python3
"""Grid-search and stability test for K-Means, then pick the tuned clustering.

What it does:
    - Grid: scaler (standard, minmax, robust) x k = 2..10, each with 10
      different random seeds (0..9).
    - Summaries per (scaler, k) are written for the scaler/k comparison and
      the stability test; one row per run is written for the KMeans config.
    - Adds validity flags per run. False positives (e.g. robust scaling
      inflating its own silhouette) stay visible; the final tuned model is
      chosen only from rows where valid is True.

Input:
    results/daily_features.csv
        Date + 12 daily-period features.

Output:
    results/tuning_scaler_k.csv
        One row per (scaler, k): scaler, k, n_seeds, silhouette_mean,
        silhouette_std, silhouette_ref_mean, inertia_mean,
        davies_bouldin_mean, calinski_harabasz_mean, min_cluster_pct_mean,
        valid_count.
    results/tuning_params.csv
        One row per run: scaler, k, seed, init, n_init, max_iter, tol,
        algorithm, n_iter, converged, silhouette, silhouette_ref,
        min_cluster_pct, min_ok, comparable, valid.
    results/tuning_stability.csv
        One row per (scaler, k): scaler, k, n_seeds, stability_ari, stable_ok.
    results/tuning_best_per_k.csv
        One row per k: highest-silhouette run with min_cluster_pct >= 5% across
        all scalers, selected without the validity flags so the false positive
        still shows here.
    results/cluster_result_tuned.csv
        Columns: Date, scaler, k, cluster, pc1, pc2. Chosen from valid rows.
    results/crosstab_tuned.csv
        Columns: cluster, Weekday, Weekend, Autumn, Spring, Summer, Winter.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "results" / "daily_features.csv"
SCALER_K_FILE = HERE / "results" / "tuning_scaler_k.csv"
PARAMS_FILE = HERE / "results" / "tuning_params.csv"
STABILITY_FILE = HERE / "results" / "tuning_stability.csv"
BEST_FILE = HERE / "results" / "tuning_best_per_k.csv"
CLUSTER_FILE = HERE / "results" / "cluster_result_tuned.csv"
CROSSTAB_FILE = HERE / "results" / "crosstab_tuned.csv"
LEGACY_FILE = HERE / "results" / "tuning_result.csv"

K_VALUES = range(2, 11)
SEEDS = list(range(10))  # 10 different random seeds
MIN_CLUSTER_PCT = 5.0
MIN_STABILITY = 0.80
COMPARABILITY_TOL = 0.15
SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}
SCALER_ORDER = list(SCALERS)

# KMeans configuration recorded in results/tuning_params.csv
KMEANS_INIT = "k-means++"
KMEANS_N_INIT = 10
KMEANS_MAX_ITER = 300
KMEANS_TOL = 1e-4
KMEANS_ALGORITHM = "lloyd"

# Columns kept in the false-positive best-per-k file
BASE_COLUMNS = [
    "scaler",
    "k",
    "seed",
    "inertia",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "min_cluster_pct",
    "stability_ari",
]


def season_of_month(month: pd.Series) -> pd.Series:
    """Spring: Mar-May, Summer: Jun-Aug, Autumn: Sep-Nov, Winter: Dec-Feb."""
    conditions = [
        month.isin([3, 4, 5]),
        month.isin([6, 7, 8]),
        month.isin([9, 10, 11]),
        month.isin([12, 1, 2]),
    ]
    return pd.Series(
        np.select(conditions, ["Spring", "Summer", "Autumn", "Winter"], default=""),
        index=month.index,
    )


def sort_by_scaler_k(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort a table by the preferred scaler order, then k."""
    order = {name: i for i, name in enumerate(SCALER_ORDER)}
    return (
        frame.assign(_order=frame["scaler"].map(order).fillna(99))
        .sort_values(["_order", "k"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def main() -> None:
    # The old combined tuning table is replaced by the three split files
    if LEGACY_FILE.exists():
        LEGACY_FILE.unlink()
        print(f"Removed legacy: {LEGACY_FILE}")

    df = pd.read_csv(INPUT_FILE)
    feature_cols = [c for c in df.columns if c != "Date"]
    X_raw = df[feature_cols].to_numpy()
    n = len(df)

    # Common reference space: every candidate is also scored here so that
    # silhouettes are comparable across scalers.
    X_ref = StandardScaler().fit_transform(X_raw)

    dates = pd.to_datetime(df["Date"], errors="coerce")
    is_weekend = (dates.dt.day_of_week >= 5).to_numpy()
    seasons = season_of_month(dates.dt.month).to_numpy()

    # 1. Grid search over scaler x k x seeds + stability per (scaler, k)
    rows = []
    scaled_cache = {}
    for scaler_name, scaler_cls in SCALERS.items():
        X_scaled = scaler_cls().fit_transform(X_raw)
        scaled_cache[scaler_name] = X_scaled

        for k in K_VALUES:
            seed_labels = []
            k_rows = []
            for seed in SEEDS:
                model = KMeans(
                    n_clusters=k,
                    init=KMEANS_INIT,
                    n_init=KMEANS_N_INIT,
                    max_iter=KMEANS_MAX_ITER,
                    tol=KMEANS_TOL,
                    algorithm=KMEANS_ALGORITHM,
                    random_state=seed,
                )
                labels = model.fit_predict(X_scaled)
                seed_labels.append(labels)

                sizes = np.bincount(labels, minlength=k)
                silhouette = float(silhouette_score(X_scaled, labels))
                silhouette_ref = float(silhouette_score(X_ref, labels))
                k_rows.append(
                    {
                        "scaler": scaler_name,
                        "k": k,
                        "seed": seed,
                        "inertia": round(float(model.inertia_), 2),
                        "silhouette": round(silhouette, 4),
                        "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
                        "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 4),
                        "min_cluster_pct": round(float(sizes.min() / n * 100), 2),
                        "n_iter": int(model.n_iter_),
                        "converged": bool(model.n_iter_ < model.max_iter),
                        "silhouette_ref": round(silhouette_ref, 4),
                    }
                )

            # Stability: mean pairwise ARI between the 10 seed runs
            aris = [
                adjusted_rand_score(seed_labels[i], seed_labels[j])
                for i in range(len(seed_labels))
                for j in range(i + 1, len(seed_labels))
            ]
            stability = round(float(np.mean(aris)), 4)
            for row in k_rows:
                row["stability_ari"] = stability
                # Validity flags (the false positive is kept, only flagged)
                row["min_ok"] = bool(row["min_cluster_pct"] >= MIN_CLUSTER_PCT)
                row["stable_ok"] = bool(stability >= MIN_STABILITY)
                row["comparable"] = bool(
                    abs(row["silhouette"] - row["silhouette_ref"]) <= COMPARABILITY_TOL
                )
                row["valid"] = bool(
                    row["converged"]
                    and row["min_ok"]
                    and row["stable_ok"]
                    and row["comparable"]
                )
            rows.extend(k_rows)
            print(f"{scaler_name:<8} k={k}: stability(ARI)={stability:.4f}")

    runs = pd.DataFrame(rows)

    # 2a. Scaler x k summary
    scaler_k = (
        runs.groupby(["scaler", "k"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            silhouette_ref_mean=("silhouette_ref", "mean"),
            inertia_mean=("inertia", "mean"),
            davies_bouldin_mean=("davies_bouldin", "mean"),
            calinski_harabasz_mean=("calinski_harabasz", "mean"),
            min_cluster_pct_mean=("min_cluster_pct", "mean"),
            valid_count=("valid", "sum"),
        )
    )
    scaler_k = sort_by_scaler_k(scaler_k)
    for col in ["silhouette_mean", "silhouette_std", "silhouette_ref_mean"]:
        scaler_k[col] = scaler_k[col].round(4)
    for col in ["inertia_mean", "davies_bouldin_mean", "calinski_harabasz_mean"]:
        scaler_k[col] = scaler_k[col].round(2)
    scaler_k["min_cluster_pct_mean"] = scaler_k["min_cluster_pct_mean"].round(2)
    scaler_k["valid_count"] = scaler_k["valid_count"].astype(int)
    scaler_k.to_csv(SCALER_K_FILE, index=False)
    print(f"Saved: {SCALER_K_FILE}")

    # 2b. Per-run KMeans config + validity
    params = runs.assign(
        init=KMEANS_INIT,
        n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER,
        tol=KMEANS_TOL,
        algorithm=KMEANS_ALGORITHM,
    )[
        [
            "scaler",
            "k",
            "seed",
            "init",
            "n_init",
            "max_iter",
            "tol",
            "algorithm",
            "n_iter",
            "converged",
            "silhouette",
            "silhouette_ref",
            "min_cluster_pct",
            "min_ok",
            "comparable",
            "valid",
        ]
    ]
    params = sort_by_scaler_k(params)
    params.to_csv(PARAMS_FILE, index=False)
    print(f"Saved: {PARAMS_FILE}")

    # 2c. Stability per (scaler, k)
    stability_df = (
        runs.groupby(["scaler", "k"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            stability_ari=("stability_ari", "first"),
            stable_ok=("stable_ok", "first"),
        )
    )
    stability_df = sort_by_scaler_k(stability_df)
    stability_df["stability_ari"] = stability_df["stability_ari"].round(4)
    stability_df.to_csv(STABILITY_FILE, index=False)
    print(f"Saved: {STABILITY_FILE}")
    print(
        "Valid runs per scaler: "
        + str(runs.groupby("scaler")["valid"].sum().to_dict())
    )

    # 3. Best candidate per k across scalers (unfiltered: false positive stays)
    candidates = runs[runs["min_cluster_pct"] >= MIN_CLUSTER_PCT]
    best = (
        candidates.sort_values(
            ["k", "silhouette", "stability_ari"], ascending=[True, False, False]
        )
        .groupby("k", as_index=False)
        .first()
        .sort_values("k")
    )
    best[BASE_COLUMNS].to_csv(BEST_FILE, index=False)
    print(
        f"Saved: {BEST_FILE} ({len(best)} k values pass "
        f"min_cluster_pct >= {MIN_CLUSTER_PCT}%)"
    )

    # 4. Final tuned clustering: chosen ONLY from valid rows
    valid = runs[runs["valid"]]
    if valid.empty:
        print("No candidate passed the validity checks; nothing to fit.")
        return

    best_valid = (
        valid.sort_values(
            ["k", "silhouette_ref", "stability_ari"], ascending=[True, False, False]
        )
        .groupby("k", as_index=False)
        .first()
        .sort_values("k")
    )
    chosen = best_valid.sort_values(
        ["silhouette_ref", "stability_ari"], ascending=False
    ).iloc[0]
    scaler_best = str(chosen["scaler"])
    k_best = int(chosen["k"])
    seed_best = int(chosen["seed"])
    print(
        f"Tuned (valid only) scaler={scaler_best} k={k_best} "
        f"(seed={seed_best}, silhouette_ref={chosen['silhouette_ref']:.4f})"
    )

    X_scaled = scaled_cache[scaler_best]
    model = KMeans(
        n_clusters=k_best,
        init=KMEANS_INIT,
        n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER,
        tol=KMEANS_TOL,
        algorithm=KMEANS_ALGORITHM,
        random_state=seed_best,
    )
    labels = model.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(X_scaled)

    cluster_df = pd.DataFrame(
        {
            "Date": df["Date"],
            "scaler": scaler_best,
            "k": k_best,
            "cluster": labels,
            "pc1": components[:, 0],
            "pc2": components[:, 1],
        }
    )
    cluster_df.to_csv(CLUSTER_FILE, index=False)
    print(f"Saved: {CLUSTER_FILE}")

    # 5. Crosstab of tuned clusters vs calendar categories
    rows = []
    for cid in sorted(np.unique(labels)):
        mask = labels == cid
        rows.append(
            {
                "cluster": int(cid),
                "Weekday": int((~is_weekend[mask]).sum()),
                "Weekend": int(is_weekend[mask].sum()),
                "Autumn": int((seasons[mask] == "Autumn").sum()),
                "Spring": int((seasons[mask] == "Spring").sum()),
                "Summer": int((seasons[mask] == "Summer").sum()),
                "Winter": int((seasons[mask] == "Winter").sum()),
            }
        )
    crosstab = pd.DataFrame(rows)[
        ["cluster", "Weekday", "Weekend", "Autumn", "Spring", "Summer", "Winter"]
    ]
    crosstab.to_csv(CROSSTAB_FILE, index=False)
    print(f"Saved: {CROSSTAB_FILE}")
    print(crosstab.to_string(index=False))


if __name__ == "__main__":
    main()
