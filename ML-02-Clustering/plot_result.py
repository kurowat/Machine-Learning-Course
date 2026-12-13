#!/usr/bin/env python3
"""Turn every CSV in results/ into a numbered PNG in figures/.

What it does:
    Reads each pipeline CSV in results/ and plots it with its dedicated style:
        - raw minute data (has Date + Time)  -> line plots, one subplot per
          sub-metering meter, in a single image (large files are subsampled).
        - daily_features.csv                 -> boxplots of all daily features.
        - elbow_result.csv                   -> inertia (elbow) and silhouette
          on the same axes with dual y-scales.
        - cluster_result.csv                 -> one PCA 2D scatter per
          candidate (k2 and k3).
        - crosstab_*.csv                     -> two side-by-side heatmaps of exact
          day counts: day type (Weekday/Weekend) and season
          (Winter/Spring/Summer/Autumn).
        - evaluation.csv                     -> metric bars, centroid heatmap
          with the Wh value written in each cell, and monthly profiles.
        - tuning_scaler_k.csv               -> aggregated silhouette (native vs
          reference) and valid-run counts per scaler x k.
        - tuning_params.csv                 -> per-run silhouette and iteration
          counts, with the KMeans config in the title.
        - tuning_stability.csv              -> stability ARI per scaler x k with
          the 0.80 threshold.
        - tuning_best_per_k.csv              -> best silhouette + stability bars,
          colored by the winning scaler; false positives (native silhouette
          inflated vs the reference space) are hatched.
        - cluster_result_tuned.csv           -> PCA 2D scatter of the tuned
          (valid-only) model; title names the winning scaler.
    Old figures are deleted first, then images are numbered in plotting order
    with zero padding (01_, 02_, ...).

Input:
    results/*.csv
        All pipeline outputs (raw.csv, daily_features.csv, elbow_result.csv,
        cluster_result.csv, crosstab_k2/k3.csv, evaluation.csv,
        tuning_scaler_k.csv, tuning_params.csv, tuning_stability.csv,
        tuning_best_per_k.csv, cluster_result_tuned.csv, crosstab_tuned.csv).

Output:
    figures/NN_<name>.png
        01_raw, 02_daily_features, 03_elbow_result, 04_cluster_pca_k2,
        05_cluster_pca_k3, 06_crosstab_k2, 07_crosstab_k3, 08_evaluation,
        09_tuning_scaler_k, 10_tuning_params, 11_tuning_stability,
        12_tuning_best_per_k, 13_cluster_result_tuned, 14_crosstab_tuned
        (plus any extra results/*.csv, appended alphabetically).
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
FIGURES_DIR = HERE / "figures"

MAX_POINTS = 100_000  # subsample larger files before plotting
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
          "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"]
SCALER_ORDER = ["standard", "minmax", "robust"]


def ordered_scalers(values) -> list:
    """Return scaler names in a stable, preferred order."""
    present = list(dict.fromkeys(values))
    known = [s for s in SCALER_ORDER if s in present]
    return known + [s for s in present if s not in known]


def read_csv(csv_path: Path) -> tuple[pd.DataFrame, int, str]:
    """Read a CSV, subsampling large files. Returns (df, total_rows, note)."""
    df = pd.read_csv(csv_path, na_values=["?", ""], low_memory=False)
    total_rows = len(df)

    note = ""
    if total_rows > MAX_POINTS:
        step = math.ceil(total_rows / MAX_POINTS)
        df = df.iloc[::step].copy()
        note = f" (sampled every {step}th row: {len(df):,} of {total_rows:,})"
    return df, total_rows, note


def build_x(df: pd.DataFrame, numeric: pd.DataFrame) -> tuple[pd.Series, str]:
    """Build the x axis from Date/Time columns, or fall back to row index."""
    if "Date" in df.columns and "Time" in df.columns:
        x = pd.to_datetime(
            df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
        )
        return x, "Time"
    if "Date" in df.columns:
        return pd.to_datetime(df["Date"], errors="coerce"), "Date"
    return pd.Series(range(len(numeric))), "Row"


def plot_raw(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Line plot of each sub-metering column, one subplot per column."""
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        print(f"Skipping {csv_path.name}: no numeric columns")
        return

    x, xlabel = build_x(df, numeric)
    cols = list(numeric.columns)
    fig, axes = plt.subplots(
        len(cols), 1, figsize=(16, 3.2 * len(cols)), sharex=True, squeeze=False
    )
    fig.suptitle(f"{csv_path.name} - line plots{note}", fontsize=14)

    for i, (ax, col) in enumerate(zip(axes[:, 0], cols)):
        ax.plot(
            x,
            numeric[col],
            color=COLORS[i % len(COLORS)],
            linewidth=0.5,
            rasterized=True,
        )
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("Wh")
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel(xlabel)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (line plots, {len(cols)} subplots{note})")


def plot_preprocessed(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Boxplots of all numeric daily features."""
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        print(f"Skipping {csv_path.name}: no numeric columns")
        return

    cols = list(numeric.columns)
    fig, ax_box = plt.subplots(figsize=(12, 7))
    fig.suptitle(f"{csv_path.name} - boxplots{note}", fontsize=14)

    bp = ax_box.boxplot(
        [numeric[col].dropna() for col in cols],
        tick_labels=cols,
        patch_artist=True,
        showfliers=False,
    )
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(COLORS[i % len(COLORS)])
        patch.set_alpha(0.6)
    ax_box.set_title("Boxplots (outliers hidden)")
    ax_box.set_ylabel("Wh")
    ax_box.tick_params(axis="x", rotation=45, labelsize=7)
    ax_box.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (boxplots, {len(cols)} features{note})")


def plot_clusters(
    csv_path: Path, df: pd.DataFrame, note: str, png_path: Path, label_col: str = "k2"
) -> None:
    """PCA 2D scatter of one candidate clustering (e.g. k2 or k3)."""
    if not {"pc1", "pc2"} <= set(df.columns):
        print(f"Skipping {csv_path.name}: missing pc1/pc2 columns")
        return
    if label_col not in df.columns:
        print(f"Skipping {csv_path.name}: missing {label_col} column")
        return

    labels = df[label_col].astype(int)
    k = labels.nunique()

    fig, ax = plt.subplots(figsize=(10, 7))
    for cid in sorted(labels.unique()):
        mask = labels == cid
        ax.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            s=14,
            alpha=0.65,
            color=COLORS[int(cid) % len(COLORS)],
            label=f"cluster {cid}",
        )

    ax.set_title(f"{csv_path.name} - {label_col} clustering on PCA 2D (k={k}){note}")
    ax.set_xlabel("pc1")
    ax.set_ylabel("pc2")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (PCA 2D scatter, {label_col}, k={k}{note})")


def plot_elbow(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Elbow (inertia) and silhouette score vs k."""
    if not {"k", "elbow", "silhouette"} <= set(df.columns):
        print(f"Skipping {csv_path.name}: missing k/elbow/silhouette columns")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(f"{csv_path.name} - Elbow & Silhouette{note}", fontsize=14)

    # Elbow (inertia) on the left y-axis
    line1, = ax.plot(df["k"], df["elbow"], marker="o", color="tab:blue", label="Elbow (inertia)")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_xticks(df["k"])
    ax.grid(True, alpha=0.3)

    # Silhouette on the right y-axis
    ax2 = ax.twinx()
    line2, = ax2.plot(df["k"], df["silhouette"], marker="s", color="tab:orange", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    ax.legend(handles=[line1, line2], loc="upper right", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (elbow + silhouette, same plot{note})")


def plot_evaluation(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Internal metrics + centroid & calendar profiles from evaluation.csv (long format)."""
    required = {"section", "k", "cluster", "item", "value"}
    if not required <= set(df.columns):
        print(f"Skipping {csv_path.name}: missing long-format columns {required}")
        return

    metrics = df[df["section"] == "internal_metric"]
    centroids = df[df["section"] == "centroid"]
    months = df[df["section"] == "calendar_month"]

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1.5, 1])
    fig.suptitle(f"{csv_path.name} - Evaluation{note}", fontsize=14)

    # Row 1: one bar chart per internal metric
    for name, c0, c1 in [("silhouette", 0, 2), ("davies_bouldin", 2, 4), ("calinski_harabasz", 4, 6)]:
        ax = fig.add_subplot(gs[0, c0:c1])
        sub = metrics[metrics["item"] == name].sort_values("k")
        ax.bar(sub["k"].astype(int).astype(str), sub["value"], color="tab:blue")
        ax.set_title(name)
        ax.set_xlabel("k")
        for x, v in zip(sub["k"], sub["value"]):
            ax.text(str(int(x)), v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    # Row 2: centroid heatmap
    ax = fig.add_subplot(gs[1, :])
    cent = centroids.copy()
    cent["col"] = cent.apply(lambda r: f"k{int(r['k'])}:c{int(r['cluster'])}", axis=1)
    mat = cent.pivot_table(index="item", columns="col", values="value")
    feature_order = cent["item"].drop_duplicates().tolist()
    mat = mat.reindex(feature_order)
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, fontsize=9)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index, fontsize=8)
    ax.set_title("Centroid profiles (mean Wh per feature)")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="Wh")

    # Write the numeric Wh value inside every heatmap cell
    values = mat.to_numpy()
    vmin, vmax = np.nanmin(values), np.nanmax(values)
    span = vmax - vmin if vmax > vmin else 1.0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if np.isnan(value):
                continue
            # Light text on dark (low) cells, dark text on bright (high) cells
            text_color = "white" if (value - vmin) / span < 0.5 else "black"
            ax.text(
                j, i, f"{value:,.0f}",
                ha="center", va="center", fontsize=7.5, color=text_color,
            )

    # Row 3: month distribution per k
    for i, k in enumerate(sorted(months["k"].unique())[:2]):
        ax = fig.add_subplot(gs[2, i * 3:(i + 1) * 3])
        sub = months[months["k"] == k]
        for cid in sorted(sub["cluster"].unique()):
            csub = sub[sub["cluster"] == cid].sort_values("item")
            ax.plot(csub["item"], csub["value"], marker="o", label=f"cluster {int(cid)}")
        ax.set_title(f"Calendar profile (month) - k={int(k)}")
        ax.set_xlabel("Month")
        ax.set_ylabel("Days")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (metrics + centroid & calendar profiles{note})")


def plot_tuned_clusters(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """PCA 2D scatter of the tuned clustering."""
    if not {"cluster", "pc1", "pc2"} <= set(df.columns):
        print(f"Skipping {csv_path.name}: missing cluster/pc1/pc2 columns")
        return

    k = int(df["k"].iloc[0]) if "k" in df.columns else df["cluster"].nunique()
    scaler = str(df["scaler"].iloc[0]) if "scaler" in df.columns else ""
    scaler_txt = f", scaler={scaler}" if scaler else ""
    fig, ax = plt.subplots(figsize=(10, 7))
    for cid in sorted(df["cluster"].unique()):
        mask = df["cluster"] == cid
        ax.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            s=14,
            alpha=0.65,
            color=COLORS[int(cid) % len(COLORS)],
            label=f"cluster {int(cid)}",
        )
    ax.set_title(f"{csv_path.name} - tuned clustering (k={k}{scaler_txt}){note}")
    ax.set_xlabel("pc1")
    ax.set_ylabel("pc2")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (tuned PCA 2D scatter, k={k}{scaler_txt}{note})")


def plot_tuning_scaler_k(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Aggregated silhouette (native vs reference space) and valid counts per scaler x k."""
    required = {
        "scaler",
        "k",
        "silhouette_mean",
        "silhouette_std",
        "silhouette_ref_mean",
        "valid_count",
    }
    if not required <= set(df.columns):
        print(f"Skipping {csv_path.name}: missing scaler/k summary columns")
        return

    ks = sorted(df["k"].unique())
    scalers = ordered_scalers(df["scaler"])
    n_seeds = int(df["n_seeds"].max()) if "n_seeds" in df.columns else 0

    fig, (ax_sil, ax_valid) = plt.subplots(1, 2, figsize=(16, 5.5))
    fig.suptitle(f"{csv_path.name} - scaler x k summary{note}", fontsize=14)

    for i, scaler in enumerate(scalers):
        sub = df[df["scaler"] == scaler].sort_values("k")
        color = COLORS[i % len(COLORS)]

        ref = sub["silhouette_ref_mean"]
        std = sub["silhouette_std"].fillna(0)
        ax_sil.plot(sub["k"], ref, marker="o", color=color, label=f"{scaler} (ref)")
        ax_sil.fill_between(sub["k"], ref - std, ref + std, alpha=0.12, color=color)
        ax_sil.plot(sub["k"], sub["silhouette_mean"], linestyle="--", color=color,
                    alpha=0.6, label=f"{scaler} (native)")

        ax_valid.plot(sub["k"], sub["valid_count"], marker="o", color=color, label=scaler)

    ax_sil.set_title("Silhouette (solid = reference space, dashed = native)")
    ax_sil.set_xlabel("k")
    ax_sil.set_ylabel("Silhouette")

    ax_valid.set_title("Valid runs per (scaler, k)")
    ax_valid.set_xlabel("k")
    ax_valid.set_ylabel("Valid runs")
    if n_seeds:
        ax_valid.set_ylim(0, n_seeds)

    for ax in (ax_sil, ax_valid):
        ax.set_xticks(ks)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (scaler x k summary{note})")


def plot_tuning_params(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Per-run silhouette and iteration count, showing the KMeans config used."""
    required = {"scaler", "k", "seed", "n_iter", "silhouette_ref", "valid"}
    if not required <= set(df.columns):
        print(f"Skipping {csv_path.name}: missing per-run columns")
        return

    ks = sorted(df["k"].unique())
    scalers = ordered_scalers(df["scaler"])

    config_bits = []
    for col in ["init", "n_init", "max_iter", "algorithm"]:
        if col in df.columns and df[col].notna().any():
            config_bits.append(f"{col}={df[col].iloc[0]}")
    config_txt = f" ({', '.join(config_bits)})" if config_bits else ""

    fig, (ax_sil, ax_iter) = plt.subplots(1, 2, figsize=(16, 5.5))
    fig.suptitle(f"{csv_path.name} - per-run KMeans results{config_txt}{note}", fontsize=14)

    for i, scaler in enumerate(scalers):
        sub = df[df["scaler"] == scaler]
        color = COLORS[i % len(COLORS)]
        valid = sub[sub["valid"]]
        invalid = sub[~sub["valid"]]

        ax_sil.scatter(valid["k"], valid["silhouette_ref"], s=24, color=color,
                       alpha=0.8, label=f"{scaler} (valid)")
        if not invalid.empty:
            ax_sil.scatter(invalid["k"], invalid["silhouette_ref"], s=34, color=color,
                           marker="x", alpha=0.5, label=f"{scaler} (invalid)")
        ax_iter.scatter(sub["k"], sub["n_iter"], s=20, color=color, alpha=0.6, label=scaler)

    ax_sil.set_title("Silhouette (ref space) per run: filled = valid, x = invalid")
    ax_sil.set_xlabel("k")
    ax_sil.set_ylabel("Silhouette (ref)")
    ax_sil.legend(fontsize=7, ncol=2)

    ax_iter.set_title("Iterations to converge")
    ax_iter.set_xlabel("k")
    ax_iter.set_ylabel("n_iter")
    if "max_iter" in df.columns and df["max_iter"].notna().any():
        ax_iter.axhline(int(df["max_iter"].iloc[0]), color="tab:red", linestyle="--",
                        linewidth=1, label="max_iter")
    ax_iter.legend(fontsize=8)

    for ax in (ax_sil, ax_iter):
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (per-run params & validity{note})")


def plot_tuning_stability(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Stability (mean pairwise ARI) per scaler x k, with the 0.80 threshold."""
    required = {"scaler", "k", "stability_ari"}
    if not required <= set(df.columns):
        print(f"Skipping {csv_path.name}: missing stability columns")
        return

    ks = sorted(df["k"].unique())
    scalers = ordered_scalers(df["scaler"])
    x = np.arange(len(ks))
    width = 0.8 / max(len(scalers), 1)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(f"{csv_path.name} - stability{note}", fontsize=14)

    for i, scaler in enumerate(scalers):
        sub = df[df["scaler"] == scaler].set_index("k").reindex(ks)
        offset = (i - (len(scalers) - 1) / 2) * width
        bars = ax.bar(x + offset, sub["stability_ari"], width=width,
                      color=COLORS[i % len(COLORS)], label=scaler)
        if "stable_ok" in sub.columns:
            for bar, ok in zip(bars, sub["stable_ok"]):
                if not bool(ok):
                    bar.set_hatch("//")
                    bar.set_alpha(0.5)

    ax.axhline(0.80, color="tab:red", linestyle="--", linewidth=1, label="0.80 threshold")
    ax.set_title("Stability (mean pairwise ARI); hatched = below threshold")
    ax.set_xlabel("k")
    ax.set_ylabel("ARI")
    ax.set_xticks(x)
    ax.set_xticklabels(ks)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (stability per scaler x k{note})")


def plot_tuning_best(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Best silhouette and stability per k (filtered candidates), colored by scaler."""
    if not {"k", "silhouette", "stability_ari"} <= set(df.columns):
        print(f"Skipping {csv_path.name}: missing tuning columns")
        return

    data = df.sort_values("k")
    has_scaler = "scaler" in data.columns
    scalers = ordered_scalers(data["scaler"]) if has_scaler else [None]
    scaler_color = {s: COLORS[i % len(COLORS)] for i, s in enumerate(scalers)}

    # The best-per-k CSV keeps the false positive unmarked, so look up its
    # validity from the per-run params table to hatch it.
    if "valid" not in data.columns and has_scaler:
        params_path = RESULTS_DIR / "tuning_params.csv"
        keys = ["scaler", "k", "seed"]
        if params_path.exists():
            params = pd.read_csv(params_path)
            lookup = [c for c in ["valid", "comparable"] if c in params.columns]
            if set(keys) <= set(params.columns) and lookup:
                data = data.merge(params[keys + lookup], on=keys, how="left")
    # A false positive = the native silhouette disagrees with the reference
    # space (cross-scaler inflation). Fall back to the valid flag if needed.
    if "comparable" in data.columns:
        false_positive = ~data["comparable"].fillna(True).astype(bool).to_numpy()
    elif "valid" in data.columns:
        false_positive = ~data["valid"].fillna(True).astype(bool).to_numpy()
    else:
        false_positive = None

    def bar_colors(scaler_values):
        if not has_scaler:
            return "tab:blue"
        return [scaler_color[s] for s in scaler_values]

    def hatch_false_positives(bars):
        if false_positive is None:
            return
        for bar, is_fp in zip(bars, false_positive):
            if is_fp:
                bar.set_hatch("//")
                bar.set_edgecolor("black")
                bar.set_linewidth(1)
                bar.set_alpha(0.55)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(f"{csv_path.name} - best per k (min_cluster_pct >= 5%){note}", fontsize=14)

    labels = data["k"].astype(int).astype(str)
    bars = ax1.bar(labels, data["silhouette"], color=bar_colors(data["scaler"]))
    hatch_false_positives(bars)
    ax1.set_title("Best silhouette per k")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Silhouette")
    for bar, value, row in zip(bars, data["silhouette"], data.itertuples(index=False)):
        scaler_txt = f"{row.scaler}\n" if has_scaler else ""
        ax1.text(bar.get_x() + bar.get_width() / 2, value,
                 f"{value:.3f}\n{scaler_txt}seed {row.seed}",
                 ha="center", va="bottom", fontsize=7)

    bars2 = ax2.bar(labels, data["stability_ari"], color=bar_colors(data["scaler"]))
    hatch_false_positives(bars2)
    ax2.set_title("Stability per k")
    ax2.set_xlabel("k")
    ax2.set_ylabel("ARI")
    for x, value in zip(labels, data["stability_ari"]):
        ax2.text(x, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    has_fp = false_positive is not None and bool(false_positive.any())
    if has_scaler or has_fp:
        handles = [Patch(color=scaler_color[s], label=str(s)) for s in scalers]
        if has_fp:
            handles.append(Patch(facecolor="white", edgecolor="black",
                                 hatch="//", label="false positive"))
        for ax in (ax1, ax2):
            ax.legend(handles=handles, title="scaler", fontsize=8)

    # Headroom so the value/scaler/seed labels above each bar are not clipped
    sil_max = float(data["silhouette"].max())
    ax1.set_ylim(0, sil_max * 1.35 if sil_max > 0 else 1.0)
    stab_max = float(data["stability_ari"].max())
    ax2.set_ylim(0, min(stab_max * 1.18, 1.2) if stab_max > 0 else 1.0)

    for ax in (ax1, ax2):
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (best silhouette + stability per k by scaler{note})")


def plot_crosstab(csv_path: Path, df: pd.DataFrame, note: str, png_path: Path) -> None:
    """Cluster x calendar profile as two side-by-side heatmaps of exact day counts."""
    groups = [
        ("Day type", [c for c in ["Weekday", "Weekend"] if c in df.columns]),
        ("Season", [c for c in ["Winter", "Spring", "Summer", "Autumn"] if c in df.columns]),
    ]
    groups = [(title, cols) for title, cols in groups if cols]
    if "cluster" not in df.columns or not groups:
        print(f"Skipping {csv_path.name}: missing cluster/calendar columns")
        return

    counts = (
        df.set_index("cluster")
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    clusters = [int(c) for c in counts.index]

    fig, axes = plt.subplots(
        1,
        len(groups),
        figsize=(5.5 * len(groups) + 2, 1.2 * len(clusters) + 3),
        squeeze=False,
    )
    axes = axes[0]
    fig.suptitle(
        f"{csv_path.name} - calendar profile (days per cluster per group){note}",
        fontsize=13,
    )

    for ax, (title, cols) in zip(axes, groups):
        values = counts[cols].to_numpy()  # exact day counts

        vmax = values.max() if values.size else 1
        im = ax.imshow(values, aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols)
        ax.set_yticks(range(len(clusters)))
        ax.set_yticklabels([f"cluster {c}" for c in clusters])
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="Days")

        # Write the exact day count inside every cell, adapting text color
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = values[i, j]
                if np.isnan(value):
                    continue
                text_color = "white" if value / vmax < 0.5 else "black"
                ax.text(j, i, f"{int(value):,}", ha="center", va="center",
                        fontsize=9, color=text_color)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path} (crosstab heatmaps, days, {len(clusters)} clusters{note})")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Remove previously generated figures so numbering stays clean
    for old_png in FIGURES_DIR.glob("*.png"):
        old_png.unlink()

    if not any(RESULTS_DIR.glob("*.csv")):
        print(f"No CSV files found in {RESULTS_DIR}")
        return

    # Explicit plotting order: (output stem, source csv, plotter, extra kwargs)
    # cluster_result.csv is split into one scatter per candidate (k2, k3).
    jobs = [
        ("raw", "raw.csv", plot_raw, {}),
        ("daily_features", "daily_features.csv", plot_preprocessed, {}),
        ("elbow_result", "elbow_result.csv", plot_elbow, {}),
        ("cluster_pca_k2", "cluster_result.csv", plot_clusters, {"label_col": "k2"}),
        ("cluster_pca_k3", "cluster_result.csv", plot_clusters, {"label_col": "k3"}),
        ("crosstab_k2", "crosstab_k2.csv", plot_crosstab, {}),
        ("crosstab_k3", "crosstab_k3.csv", plot_crosstab, {}),
        ("evaluation", "evaluation.csv", plot_evaluation, {}),
        ("tuning_scaler_k", "tuning_scaler_k.csv", plot_tuning_scaler_k, {}),
        ("tuning_params", "tuning_params.csv", plot_tuning_params, {}),
        ("tuning_stability", "tuning_stability.csv", plot_tuning_stability, {}),
        ("tuning_best_per_k", "tuning_best_per_k.csv", plot_tuning_best, {}),
        ("cluster_result_tuned", "cluster_result_tuned.csv", plot_tuned_clusters, {}),
        ("crosstab_tuned", "crosstab_tuned.csv", plot_crosstab, {}),
    ]

    scheduled = {src for _, src, _, _ in jobs}
    cache: dict[str, tuple[pd.DataFrame, str]] = {}

    def load(name: str) -> tuple[pd.DataFrame, str]:
        if name not in cache:
            df, _, note = read_csv(RESULTS_DIR / name)
            cache[name] = (df, note)
        return cache[name]

    numbered = 0
    for stem, src, plotter, kwargs in jobs:
        csv_path = RESULTS_DIR / src
        if not csv_path.exists():
            continue
        numbered += 1
        df, note = load(src)
        plotter(csv_path, df, note, FIGURES_DIR / f"{numbered:02d}_{stem}.png", **kwargs)

    # Any remaining CSVs (not covered above) are plotted alphabetically
    for csv_path in sorted(RESULTS_DIR.glob("*.csv")):
        if csv_path.name in scheduled:
            continue
        numbered += 1
        df, _, note = read_csv(csv_path)
        plot_preprocessed(
            csv_path, df, note, FIGURES_DIR / f"{numbered:02d}_{csv_path.stem}.png"
        )


if __name__ == "__main__":
    main()
