#!/usr/bin/env python3
"""Evaluate the tuned tree (and baselines) on the held-out test split.

What it does:
    Reads results/test_predictions.csv and reports, for the tuned model,
    the default-parameter baseline and the majority-class baseline:
    accuracy, balanced accuracy, per-class precision/recall/F1.

Input:
    results/test_predictions.csv  (Date, is_weekend, y_pred, prob_weekend,
                                   y_pred_baseline)

Output:
    results/evaluation.csv        long format: model, item, value
                                  (accuracy, balanced_accuracy,
                                   precision_weekday/weekend,
                                   recall_weekday/weekend, f1_weekday/weekend)
    results/confusion_matrix.csv  tuned model: rows=true, cols=predicted
    results/classification_report.csv  sklearn classification_report (tuned)
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "results" / "test_predictions.csv"
RESULTS = HERE / "results"
LABELS = [0, 1]
NAMES = {0: "weekday", 1: "weekend"}


def score_model(name, y_true, y_pred):
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    rows = [
        {"model": name, "item": "accuracy", "value": round(float(accuracy_score(y_true, y_pred)), 4)},
        {"model": name, "item": "balanced_accuracy", "value": round(float(balanced_accuracy_score(y_true, y_pred)), 4)},
    ]
    for i, lab in enumerate(LABELS):
        for metric, vals in (("precision", prec), ("recall", rec), ("f1", f1)):
            rows.append(
                {"model": name, "item": f"{metric}_{NAMES[lab]}", "value": round(float(vals[i]), 4)}
            )
    return rows


def main():
    df = pd.read_csv(INPUT_FILE)
    y_true = df["is_weekend"]
    majority = pd.Series([0] * len(df))

    rows = []
    rows += score_model("tuned", y_true, df["y_pred"])
    rows += score_model("baseline_defaults", y_true, df["y_pred_baseline"])
    rows += score_model("majority_class", y_true, majority)
    out = pd.DataFrame(rows, columns=["model", "item", "value"])
    out.to_csv(RESULTS / "evaluation.csv", index=False)
    print(f"Saved: {RESULTS / 'evaluation.csv'}")

    cm = confusion_matrix(y_true, df["y_pred"], labels=LABELS)
    cm_df = pd.DataFrame(cm, index=["true_weekday", "true_weekend"],
                         columns=["pred_weekday", "pred_weekend"])
    cm_df.to_csv(RESULTS / "confusion_matrix.csv", index_label="true\\pred")
    print(f"Saved: {RESULTS / 'confusion_matrix.csv'}")

    report = classification_report(
        y_true, df["y_pred"], target_names=["weekday", "weekend"], output_dict=True, zero_division=0
    )
    rep_df = pd.DataFrame(report).T
    rep_df.to_csv(RESULTS / "classification_report.csv", index_label="class")

    print("\n--- Tuned model: classification report (test split) ---")
    print(classification_report(y_true, df["y_pred"], target_names=["weekday", "weekend"], zero_division=0))
    print("Confusion matrix (rows=true, cols=predicted):")
    print(cm_df.to_string())
    print("\nHeadline metrics:")
    print(out[out["item"].isin(["accuracy", "balanced_accuracy", "recall_weekend", "f1_weekend"])].to_string(index=False))


if __name__ == "__main__":
    main()
