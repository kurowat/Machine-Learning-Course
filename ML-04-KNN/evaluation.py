#!/usr/bin/env python3
"""Score tuned KNN vs baselines on the held-out test set.

Input:
    results/test_predictions.csv

Output:
    results/evaluation.csv            long format: model, item, value
    results/confusion_matrix.csv      tuned model: rows=true_<label>, cols=pred_<label>
    results/classification_report.csv sklearn classification_report (tuned)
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

from splits import LABEL_ORDER

HERE = Path(__file__).resolve().parent
INPUT_FILE = HERE / "results" / "test_predictions.csv"
RESULTS = HERE / "results"
LABELS = [0, 1, 2]
NAMES = {i: name.lower() for i, name in enumerate(LABEL_ORDER)}


def score_model(name, y_true, y_pred):
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    rows = [
        {"model": name, "item": "accuracy",
         "value": round(float(accuracy_score(y_true, y_pred)), 4)},
        {"model": name, "item": "balanced_accuracy",
         "value": round(float(balanced_accuracy_score(y_true, y_pred)), 4)},
    ]
    for i, lab in enumerate(LABELS):
        for metric, vals in (("precision", prec), ("recall", rec), ("f1", f1)):
            rows.append(
                {"model": name, "item": f"{metric}_{NAMES[lab]}",
                 "value": round(float(vals[i]), 4)}
            )
    return rows


def main():
    df = pd.read_csv(INPUT_FILE)
    y_true = df["target"]

    rows = []
    rows += score_model("tuned", y_true, df["y_pred"])
    rows += score_model("baseline_defaults", y_true, df["y_pred_baseline"])
    rows += score_model("majority_class", y_true, df["y_pred_majority"])
    out = pd.DataFrame(rows, columns=["model", "item", "value"])
    out.to_csv(RESULTS / "evaluation.csv", index=False)
    print(f"Saved: {RESULTS / 'evaluation.csv'}")

    cm = confusion_matrix(y_true, df["y_pred"], labels=LABELS)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{LABEL_ORDER[v]}" for v in LABELS],
        columns=[f"pred_{LABEL_ORDER[v]}" for v in LABELS],
    )
    cm_df.to_csv(RESULTS / "confusion_matrix.csv", index_label="true\\pred")
    print("\n--- Tuned model: confusion matrix (rows=true, cols=predicted) ---")
    print(cm_df.to_string())

    report = classification_report(
        y_true, df["y_pred"], target_names=LABEL_ORDER, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.to_csv(RESULTS / "classification_report.csv", index_label="class")
    print("\n--- Tuned model: classification report (test split) ---")
    print(classification_report(y_true, df["y_pred"], target_names=LABEL_ORDER, zero_division=0))

    headline = out[out["item"].isin(["accuracy", "balanced_accuracy"])]
    print("Headline metrics:")
    print(headline.to_string(index=False))


if __name__ == "__main__":
    main()
