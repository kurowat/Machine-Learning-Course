#!/usr/bin/env python3
"""Grid-search KNN on the training rows only (5-fold CV).

What it does:
    Searches scaler x PCA-components x k x weights x p inside a Pipeline
    (scaler/PCA refit on each training fold, so no leakage). PCA is in the
    grid because 2,548 raw features make distances noisy for KNN;
    "passthrough" keeps all features. Odd k only, to avoid tie-breaking
    toward the smallest class label. Scored by balanced accuracy.

    Grid size: 2 scalers x 5 PCA settings x 7 k x 2 weights x 2 p = 280.

Input:
    results/features.csv (via splits.make_random_split)

Output:
    results/tuning_results.csv   one row per configuration, ranked
    results/best_params.csv      winning params (+ params_json for train_knn.py)
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from splits import RANDOM_STATE, feature_columns, make_random_split

HERE = Path(__file__).resolve().parent
FEATURES_FILE = HERE / "results" / "features.csv"
TUNING_FILE = HERE / "results" / "tuning_results.csv"
BEST_FILE = HERE / "results" / "best_params.csv"

PARAM_GRID = {
    "scaler": [StandardScaler(), RobustScaler()],
    "pca": [
        PCA(n_components=10, random_state=RANDOM_STATE),
        PCA(n_components=30, random_state=RANDOM_STATE),
        PCA(n_components=50, random_state=RANDOM_STATE),
        PCA(n_components=100, random_state=RANDOM_STATE),
        "passthrough",
    ],
    "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2],
}


def make_pipeline():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=50, random_state=RANDOM_STATE)),
            ("knn", KNeighborsClassifier()),
        ]
    )


def describe_params(params: dict) -> dict:
    """JSON/CSV-friendly view of a param dict (PCA objects -> component count)."""
    out = {}
    for key, val in params.items():
        if key == "scaler":
            out[key] = type(val).__name__
        elif key == "pca":
            out[key] = "passthrough" if val == "passthrough" else val.n_components
        else:
            out[key] = val
    return out


def main():
    df = pd.read_csv(FEATURES_FILE)
    X_train, _, y_train, _ = make_random_split(df)
    print(f"Train rows: {len(X_train)}  Features: {len(feature_columns(df))}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        make_pipeline(),
        PARAM_GRID,
        scoring={"balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy"},
        refit="balanced_accuracy",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    results = pd.DataFrame(search.cv_results_)
    keep = [c for c in results.columns if c.startswith("param_") or c.startswith("mean_test_") or c.startswith("std_test_")]
    keep += ["rank_test_balanced_accuracy"]
    out = results[keep].sort_values("rank_test_balanced_accuracy").reset_index(drop=True)
    out.columns = [c.replace("param_", "") for c in out.columns]
    out["scaler"] = out["scaler"].astype(str).str.replace("()", "", regex=False)
    out["pca"] = out["pca"].astype(str).str.extract(r"n_components=(\d+)", expand=False).fillna("passthrough")

    TUNING_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(TUNING_FILE, index=False)
    print(f"Saved: {TUNING_FILE} ({len(out)} configurations)")

    best = describe_params(search.best_params_)
    row = {**best, "params_json": json.dumps(best)}
    pd.DataFrame([row]).to_csv(BEST_FILE, index=False)
    print(f"Saved: {BEST_FILE}")
    print(f"Best params: {best}  CV balanced_accuracy={search.best_score_:.4f}")


if __name__ == "__main__":
    main()
