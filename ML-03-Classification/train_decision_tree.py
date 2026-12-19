#!/usr/bin/env python3
"""Train the final Decision Tree with the tuned parameters and predict.

What it does:
    - Uses build_features.make_split (the same split as tuning).
    - Fits a DecisionTreeClassifier with the parameters chosen by
      tune_decision_tree.py (results/best_params.csv, params_json column).
    - Also fits an untuned baseline (all defaults) on the same split, so
      evaluation.py can show what tuning bought over the majority-class
      and default-tree baselines.
    - Saves the tuned model, test predictions/probabilities and feature
      importances for evaluation.py and plot_result.py.

Input:
    results/features.csv
    results/best_params.csv

Output:
    results/decision_tree_model.pkl   tuned model (pickle)
    results/baseline_model.pkl        default DecisionTreeClassifier
    results/test_predictions.csv      Date, is_weekend, y_pred, prob_weekend
                                      (tuned) + y_pred_baseline
    results/feature_importance.csv    feature, importance (tuned)
"""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier

from build_features import HERE, RANDOM_STATE, feature_columns, make_split

FEATURES_FILE = HERE / "results" / "features.csv"
BEST_FILE = HERE / "results" / "best_params.csv"
RESULTS = HERE / "results"


def main():
    df = pd.read_csv(FEATURES_FILE)
    feats = feature_columns(df)
    X_train, X_test, y_train, y_test = make_split(df)
    test_dates = df.loc[X_test.index, "Date"].values

    best_params = json.loads(pd.read_csv(BEST_FILE)["params_json"].iloc[0])
    print(f"Tuned params: {best_params}")

    model = DecisionTreeClassifier(random_state=RANDOM_STATE, **best_params)
    model.fit(X_train, y_train)

    baseline = DecisionTreeClassifier(random_state=RANDOM_STATE)
    baseline.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    y_pred_base = baseline.predict(X_test)

    for name, pred in (("tuned", y_pred), ("baseline(defaults)", y_pred_base)):
        print(
            f"{name:<20} test accuracy={accuracy_score(y_test, pred):.4f} "
            f"balanced_accuracy={balanced_accuracy_score(y_test, pred):.4f}"
        )
    majority = accuracy_score(y_test, [y_train.mode().iloc[0]] * len(y_test))
    print(f"{'majority class':<20} test accuracy={majority:.4f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "decision_tree_model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    with open(RESULTS / "baseline_model.pkl", "wb") as fh:
        pickle.dump(baseline, fh)
    print(f"Saved: {RESULTS / 'decision_tree_model.pkl'}")

    preds = pd.DataFrame(
        {
            "Date": test_dates,
            "is_weekend": y_test.values,
            "y_pred": y_pred,
            "prob_weekend": prob.round(4),
            "y_pred_baseline": y_pred_base,
        }
    ).sort_values("Date").reset_index(drop=True)
    preds.to_csv(RESULTS / "test_predictions.csv", index=False)
    print(f"Saved: {RESULTS / 'test_predictions.csv'} ({len(preds)} rows)")

    imp = pd.DataFrame({"feature": feats, "importance": model.feature_importances_})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    imp.to_csv(RESULTS / "feature_importance.csv", index=False)
    print(f"Saved: {RESULTS / 'feature_importance.csv'}")
    print(imp.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
