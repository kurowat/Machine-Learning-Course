#!/usr/bin/env python3
"""Turn the pipeline outputs in results/ into numbered PNGs in figures/.

What it does:
    Plots each results/ file with a dedicated style (see the plot_*
    functions below; the tree is shown truncated to depth 3 for
    legibility). Old figures are deleted first, then images are
    numbered in plotting order with zero padding (01_, 02_, ...).

Input:
    results/*.csv and results/decision_tree_model.pkl

Output:
    figures/NN_<name>.png
        01_daily_features, 02_label_distribution, 03_tuning_results,
        04_confusion_matrix, 05_feature_importance, 06_decision_tree,
        07_features_by_label, 08_baseline_vs_tuned
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree

from build_features import feature_columns

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
FIGURES_DIR = HERE / "figures"
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_daily_features(df, png_path):
    cols = [c for c in df.columns if c != "Date"]
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle("daily_features.csv - boxplots (outliers hidden)", fontsize=14)
    bp = ax.boxplot(
        [df[c].dropna() for c in cols], tick_labels=cols,
        patch_artist=True, showfliers=False,
    )
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(COLORS[i % len(COLORS)])
        patch.set_alpha(0.6)
    ax.set_ylabel("Wh")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


def plot_label_distribution(df, png_path):
    df = df.copy()
    df["year"] = pd.to_datetime(df["Date"]).dt.year
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 2]})
    fig.suptitle("features.csv - label balance (is_weekend)", fontsize=14)

    counts = df["is_weekend"].value_counts().sort_index()
    labels = ["Weekday (0)", "Weekend (1)"]
    bars = ax1.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=COLORS[:2])
    ax1.set_title("Overall")
    ax1.set_ylabel("Days")
    for bar, v in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}\n({v / len(df):.1%})",
                 ha="center", va="bottom", fontsize=9)

    per_year = pd.crosstab(df["year"], df["is_weekend"])
    per_year.plot(kind="bar", stacked=True, ax=ax2, color=COLORS[:2])
    ax2.set_title("By year")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Days")
    ax2.legend(["Weekday", "Weekend"], fontsize=8)
    ax2.tick_params(axis="x", rotation=0)
    for ax in (ax1, ax2):
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


def plot_tuning_results(df, png_path):
    top = df.sort_values("mean_test_balanced_accuracy", ascending=False).head(15).iloc[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.4, 1]})
    fig.suptitle("tuning_results.csv - Decision Tree grid (5-fold CV, train split)", fontsize=14)

    def depth_label(v):
        return "None" if pd.isna(v) else f"{int(v)}"

    names = [
        f"d={depth_label(r.max_depth)}, leaf={int(r.min_samples_leaf)}, cw={r.class_weight}, "
        f"a={r.ccp_alpha}, {r.criterion}"
        for r in top.itertuples()
    ]
    ax1.barh(names, top["mean_test_balanced_accuracy"], color="tab:blue", alpha=0.8)
    ax1.set_xlabel("CV balanced accuracy (mean)")
    ax1.set_title("Top 15 configurations")
    for y, v in enumerate(top["mean_test_balanced_accuracy"]):
        ax1.text(v, y, f" {v:.3f}", va="center", fontsize=8)
    ax1.set_xlim(0, 1.0)
    ax1.grid(True, axis="x", alpha=0.3)

    best_per_depth = (
        df.groupby("max_depth")["mean_test_balanced_accuracy"].max()
        .reset_index().sort_values("max_depth")
    )
    depth_labels = [depth_label(v) for v in best_per_depth["max_depth"]]
    ax2.plot(depth_labels, best_per_depth["mean_test_balanced_accuracy"],
             marker="o", color="tab:orange")
    ax2.set_xlabel("max_depth")
    ax2.set_ylabel("Best CV balanced accuracy")
    ax2.set_title("Best score per max_depth")
    ax2.set_ylim(0.5, 1.0)
    ax2.grid(True, alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


def plot_confusion_matrix(df, png_path):
    vals = df.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("confusion_matrix.csv - tuned model (test split)", fontsize=13)
    im = ax.imshow(vals, cmap="viridis")
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels([c.replace("pred_", "") for c in df.columns])
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels([i.replace("true_", "") for i in df.index])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    vmax = vals.max() if vals.size else 1
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{int(vals[i, j]):,}", ha="center", va="center", fontsize=12,
                    color="white" if vals[i, j] / vmax < 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Days")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


def plot_feature_importance(df, png_path):
    top = df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle("feature_importance.csv - tuned Decision Tree", fontsize=14)
    ax.barh(top["feature"], top["importance"], color="tab:green", alpha=0.85)
    ax.set_xlabel("Importance (total impurity decrease)")
    ax.grid(True, axis="x", alpha=0.3)
    for y, v in enumerate(top["importance"]):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, max(top["importance"]) * 1.15)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


def plot_decision_tree(features_df, png_path):
    with open(RESULTS_DIR / "decision_tree_model.pkl", "rb") as fh:
        model = pickle.load(fh)
    feats = feature_columns(features_df)
    fig, ax = plt.subplots(figsize=(28, 14))
    fig.suptitle(
        "decision_tree_model.pkl - tuned tree (shown truncated to depth 3; "
        f"full depth={model.get_depth()}, leaves={model.get_n_leaves()})",
        fontsize=13,
    )
    plot_tree(
        model, max_depth=3, feature_names=feats,
        class_names=["weekday", "weekend"], filled=True, rounded=True,
        fontsize=8, ax=ax,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


def plot_features_by_label(df, png_path):
    cols = ["total_Wh", "Kitchen_share", "Laundry_Room_share", "HVAC_WaterHeater_share",
            "Night_share", "Morning_share", "Afternoon_share", "Evening_share"]
    cols = [c for c in cols if c in df.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(3 * len(cols), 5), sharey=False)
    fig.suptitle("features.csv - engineered features by label", fontsize=13)
    for ax, col in zip(np.atleast_1d(axes), cols):
        groups = [df.loc[df["is_weekend"] == 0, col], df.loc[df["is_weekend"] == 1, col]]
        bp = ax.boxplot(groups, tick_labels=["Weekday", "Weekend"],
                        patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], COLORS[:2]):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(col, fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


def plot_baseline_vs_tuned(df, png_path):
    """Grouped bars per metric group: tuned vs default vs majority class."""
    models = [("tuned", "Tuned tree", "tab:blue"),
              ("baseline_defaults", "Default tree", "tab:orange"),
              ("majority_class", "Majority class", "tab:gray")]
    groups = [
        ("Overall", ["accuracy", "balanced_accuracy"]),
        ("Weekend class", ["precision_weekend", "recall_weekend", "f1_weekend"]),
        ("Weekday class", ["precision_weekday", "recall_weekday", "f1_weekday"]),
    ]
    pivot = df.pivot(index="item", columns="model", values="value")

    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 5.5), sharey=True)
    fig.suptitle("evaluation.csv - tuned vs baseline scores (test split)", fontsize=14)
    for ax, (title, metrics) in zip(axes, groups):
        metrics = [m for m in metrics if m in pivot.index]
        x = np.arange(len(metrics))
        width = 0.8 / len(models)
        for i, (key, label, color) in enumerate(models):
            vals = pivot[key].reindex(metrics).fillna(0).to_numpy()
            bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width,
                          label=label, color=color, alpha=0.9)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_weekend", "").replace("_weekday", "") for m in metrics],
                           rotation=20, ha="right", fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, 1.15)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=9, loc="upper left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in FIGURES_DIR.glob("*.png"):
        old_png.unlink()

    features = pd.read_csv(RESULTS_DIR / "features.csv")
    jobs = [
        ("daily_features",
         lambda p: plot_daily_features(pd.read_csv(RESULTS_DIR / "daily_features.csv"), p)),
        (None, lambda p: plot_label_distribution(features, p)),
        (None, lambda p: plot_tuning_results(pd.read_csv(RESULTS_DIR / "tuning_results.csv"), p)),
        (None, lambda p: plot_confusion_matrix(
            pd.read_csv(RESULTS_DIR / "confusion_matrix.csv", index_col=0), p)),
        (None, lambda p: plot_feature_importance(
            pd.read_csv(RESULTS_DIR / "feature_importance.csv"), p)),
        (None, lambda p: plot_decision_tree(features, p)),
        (None, lambda p: plot_features_by_label(features, p)),
        (None, lambda p: plot_baseline_vs_tuned(
            pd.read_csv(RESULTS_DIR / "evaluation.csv"), p)),
    ]
    stems = ["daily_features", "label_distribution", "tuning_results",
             "confusion_matrix", "feature_importance", "decision_tree",
             "features_by_label", "baseline_vs_tuned"]
    numbered = 0
    for (stem_given, plotter), stem in zip(jobs, stems):
        if stem_given is not None and not (RESULTS_DIR / f"{stem_given}.csv").exists():
            continue
        numbered += 1
        plotter(FIGURES_DIR / f"{numbered:02d}_{stem}.png")


if __name__ == "__main__":
    main()
