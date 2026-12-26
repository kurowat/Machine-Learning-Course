#!/usr/bin/env python3
"""Make the five result figures from results/*.csv.

Outputs (figures/):
    01_class_distribution.png      label counts (NEGATIVE/NEUTRAL/POSITIVE)
    02_pca_scatter.png             scaled features -> PCA 2D, coloured by label
    03_tuning_vs_k.png             best CV balanced accuracy per k (and all configs)
    04_confusion_matrix.png        tuned model confusion matrix
    05_baseline_vs_tuned.png       accuracy / balanced accuracy by model
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from splits import LABEL_ORDER, TARGET_COL, feature_columns

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(RESULTS / "features.csv")
    tuning = pd.read_csv(RESULTS / "tuning_results.csv")
    evaluation = pd.read_csv(RESULTS / "evaluation.csv")

    # 01 class distribution
    counts = features[TARGET_COL].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([LABEL_ORDER[int(i)] for i in counts.index], counts.values)
    ax.set_ylabel("Samples"); ax.set_xlabel("emotion (target)"); ax.set_title("Class distribution of emotion")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 8, str(v), ha="center")
    fig.tight_layout(); fig.savefig(FIGURES / "01_class_distribution.png", dpi=150); plt.close(fig)

    # 02 PCA scatter (visualisation only; scaling fit on all rows is fine here)
    X = StandardScaler().fit_transform(features[feature_columns(features)])
    coords = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 5))
    for lab, name in enumerate(LABEL_ORDER):
        m = features[TARGET_COL].to_numpy() == lab
        ax.scatter(coords[m, 0], coords[m, 1], s=8, alpha=0.55, label=name)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend()
    ax.set_title("EEG slices in PCA space, coloured by emotion")
    fig.tight_layout(); fig.savefig(FIGURES / "02_pca_scatter.png", dpi=150); plt.close(fig)

    # 03 tuning vs k
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(tuning["knn__n_neighbors"], tuning["mean_test_balanced_accuracy"], s=14, alpha=0.45, label="all configurations")
    best_per_k = tuning.groupby("knn__n_neighbors")["mean_test_balanced_accuracy"].max()
    ax.plot(best_per_k.index, best_per_k.values, color="black", marker="o", label="best per k")
    ax.axhline(1 / 3, linestyle="--", color="grey", label="chance (1/3)")
    ax.set_xlabel("k (n_neighbors)"); ax.set_ylabel("CV balanced accuracy")
    ax.set_title("Tuning: KNN score vs k (5-fold CV, train split)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "03_tuning_vs_k.png", dpi=150); plt.close(fig)

    # 04 confusion matrix
    cm_df = pd.read_csv(RESULTS / "confusion_matrix.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm_df.to_numpy(), cmap="Blues")
    ax.set_xticks(range(3), cm_df.columns); ax.set_yticks(range(3), cm_df.index)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion matrix (tuned KNN)")
    thresh = cm_df.to_numpy().max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm_df.iloc[i, j]), ha="center", va="center",
                    color="white" if cm_df.iloc[i, j] > thresh else "black")
    fig.tight_layout(); fig.savefig(FIGURES / "04_confusion_matrix.png", dpi=150); plt.close(fig)

    # 05 baseline vs tuned
    head = evaluation[evaluation["item"].isin(["accuracy", "balanced_accuracy"])]
    metrics = head.pivot_table(index="model", columns="item", values="value")
    names = {"tuned": "tuned", "baseline_defaults": "baseline (k=5)", "y_pred_majority": "majority",
             "majority_class": "majority"}
    labels = [names[m] for m in metrics.index]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(metrics)); w = 0.35
    ax.bar([i - w / 2 for i in x], metrics["accuracy"], width=w, label="accuracy")
    ax.bar([i + w / 2 for i in x], metrics["balanced_accuracy"], width=w, label="balanced accuracy")
    ax.axhline(1 / 3, linestyle="--", color="grey", label="chance (1/3)")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("score"); ax.set_title("Tuned KNN vs baselines"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "05_baseline_vs_tuned.png", dpi=150); plt.close(fig)

    print(f"Saved 5 figures to {FIGURES}")


if __name__ == "__main__":
    main()
