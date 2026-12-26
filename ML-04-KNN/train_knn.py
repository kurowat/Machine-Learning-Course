#!/usr/bin/env python3
"""Fit the tuned KNN (and baselines) and predict the held-out test set.

Models:
    tuned              - best params from tune_knn.py (scaler/PCA/k/...),
                         refit on the training rows
    baseline_defaults  - StandardScaler + KNeighborsClassifier() (k=5,
                         all 2,548 raw features, no PCA)
    majority_class     - always predict the training majority class

Input:
    results/features.csv, results/best_params.csv

Output:
    results/test_predictions.csv
        target (true code), y_pred, y_pred_baseline, y_pred_majority
    results/model.pkl
"""

import json
import pickle
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from splits import RANDOM_STATE, make_random_split

HERE = Path(__file__).resolve().parent
FEATURES_FILE = HERE / "results" / "features.csv"
BEST_FILE = HERE / "results" / "best_params.csv"
PREDICTIONS_FILE = HERE / "results" / "test_predictions.csv"

SCALERS = {"StandardScaler": StandardScaler, "RobustScaler": RobustScaler}


def tuned_pipeline(best: dict) -> Pipeline:
    pca = (
        "passthrough"
        if best["pca"] == "passthrough"
        else PCA(n_components=int(best["pca"]), random_state=RANDOM_STATE)
    )
    return Pipeline(
        [
            ("scaler", SCALERS[best["scaler"]]()),
            ("pca", pca),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=best["knn__n_neighbors"],
                    weights=best["knn__weights"],
                    p=best["knn__p"],
                ),
            ),
        ]
    )


def default_pipeline() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])


def main():
    df = pd.read_csv(FEATURES_FILE)
    best = json.loads(pd.read_csv(BEST_FILE).iloc[0]["params_json"])
    print(f"Tuned params: {best}")

    X_train, X_test, y_train, y_test = make_random_split(df)
    tuned = tuned_pipeline(best).fit(X_train, y_train)
    baseline = default_pipeline().fit(X_train, y_train)
    majority = Counter(y_train).most_common(1)[0][0]

    with open(HERE / "results" / "model.pkl", "wb") as f:
        pickle.dump(tuned, f)

    out = pd.DataFrame(
        {
            "target": y_test.to_numpy(),
            "y_pred": tuned.predict(X_test),
            "y_pred_baseline": baseline.predict(X_test),
            "y_pred_majority": majority,
        }
    )
    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(PREDICTIONS_FILE, index=False)
    print(f"Saved: {PREDICTIONS_FILE} ({len(out)} predictions)")


if __name__ == "__main__":
    main()
