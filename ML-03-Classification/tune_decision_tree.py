#!/usr/bin/env python3
"""Grid-search the Decision Tree on the training split only (5-fold CV).

What it does:
    Searches PARAM_GRID (below) with 5-fold stratified CV on the training
    rows only, scored by balanced accuracy (accuracy alone rewards always
    predicting "weekday" in this 72/28 split). No scaler is needed: tree
    splits are order-based, so monotonic rescaling cannot change them.

Input:
    results/features.csv (from build_features.py)

Output:
    results/tuning_results.csv
        One row per configuration: params + mean CV balanced_accuracy and
        accuracy (+ std), ranked by balanced_accuracy.
    results/best_params.csv
        One row: the winning parameter set, read by train_decision_tree.py.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from build_features import HERE, RANDOM_STATE, feature_columns, make_split

FEATURES_FILE = HERE / "results" / "features.csv"
TUNING_FILE = HERE / "results" / "tuning_results.csv"
BEST_FILE = HERE / "results" / "best_params.csv"

PARAM_GRID = {
    "criterion": ["gini", "entropy", "log_loss"],
    "max_depth": [3, 4, 5, 6, 8, 10, None],
    "min_samples_leaf": [1, 5, 10, 20],
    "class_weight": [None, "balanced"],
    "ccp_alpha": [0.0, 0.001],
}


def main():
    df = pd.read_csv(FEATURES_FILE)
    X_train, _, y_train, _ = make_split(df)
    print(f"Train rows: {len(X_train)}  Features: {len(feature_columns(df))}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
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
    # None / balanced class_weight are not CSV-friendly as-is; normalise names
    out.columns = [c.replace("param_", "") for c in out.columns]
    for col in ("max_depth", "class_weight"):
        out[col] = out[col].astype(str)

    TUNING_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(TUNING_FILE, index=False)
    print(f"Saved: {TUNING_FILE} ({len(out)} configurations)")

    best = {k: ("" if v is None else v) for k, v in search.best_params_.items()}
    best_row = pd.DataFrame([best])
    # Keep exact JSON for train_decision_tree.py (None must survive the CSV)
    best_row["params_json"] = json.dumps(search.best_params_)
    best_row.to_csv(BEST_FILE, index=False)
    print(f"Saved: {BEST_FILE}")
    print(f"Best params: {search.best_params_}")
    print(
        f"CV balanced_accuracy={search.best_score_:.4f}  "
        f"top config mean accuracy="
        f"{out.iloc[0]['mean_test_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
