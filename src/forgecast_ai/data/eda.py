"""Exploratory data analysis summaries and visualizations for AI4I 2020."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from forgecast_ai.data.loader import (
    FAILURE_MODE_COLUMNS,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structured EDA statistics from the AI4I 2020 dataset.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary with class distribution, type breakdown, group comparisons,
        and correlation matrix.
    """
    target_counts = df[TARGET_COLUMN].value_counts().sort_index()
    n_total = len(df)
    n_neg = int(target_counts.get(0, 0))
    n_pos = int(target_counts.get(1, 0))
    imbalance_ratio = round(n_neg / n_pos, 2) if n_pos > 0 else None

    type_stats = (
        df.groupby("Type")[TARGET_COLUMN]
        .agg(count="count", failures="sum", failure_rate="mean")
        .round(4)
        .to_dict(orient="index")
    )

    failure_comparison = (
        df.groupby(TARGET_COLUMN)[NUMERICAL_FEATURES]
        .agg(["mean", "median", "std"])
        .round(4)
    )
    failure_comparison_dict = {
        int(target_val): {
            f"{col}_{stat}": float(failure_comparison.loc[target_val, (col, stat)])
            for col in NUMERICAL_FEATURES
            for stat in ["mean", "median", "std"]
        }
        for target_val in failure_comparison.index
    }

    corr_cols = [*NUMERICAL_FEATURES, TARGET_COLUMN, *FAILURE_MODE_COLUMNS]
    corr_matrix = df[corr_cols].corr(numeric_only=True).round(4).to_dict()

    return {
        "total_rows": n_total,
        "non_failure_count": n_neg,
        "failure_count": n_pos,
        "failure_rate_pct": round(100.0 * n_pos / n_total, 2) if n_total else 0.0,
        "imbalance_ratio_neg_to_pos": imbalance_ratio,
        "failure_by_type": type_stats,
        "numerical_by_failure": failure_comparison_dict,
        "correlation_matrix": corr_matrix,
    }


def generate_eda_figures(df: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Generate and save V1 EDA visualizations to ``output_dir``.

    Args:
        df: Input DataFrame.
        output_dir: Directory where PNG figures will be saved.

    Returns:
        List of Paths to the generated figure files.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    saved_files: list[Path] = []

    # 1. Target and Failure Modes
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    target_counts = df[TARGET_COLUMN].value_counts().sort_index()
    bars = axes[0].bar(
        ["No Failure (0)", "Failure (1)"],
        [target_counts.get(0, 0), target_counts.get(1, 0)],
        color=["#4C72B0", "#C44E52"],
    )
    axes[0].set_title("Machine Failure Distribution")
    axes[0].set_ylabel("Count")
    total = len(df)
    for bar in bars:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + total * 0.01,
            f"{int(h):,} ({100 * h / total:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, total * 1.12)

    mode_counts = df[FAILURE_MODE_COLUMNS].sum().sort_values(ascending=False)
    bars2 = axes[1].bar(mode_counts.index, mode_counts.values, color="#55A868")
    axes[1].set_title("Individual Failure Mode Counts")
    axes[1].set_ylabel("Count")
    for bar in bars2:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 2,
            f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_ylim(0, max(mode_counts.values) * 1.15)
    fig.tight_layout()
    p1 = out_path / "01_target_and_failure_modes.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_files.append(p1)

    # 2. Numerical Feature Distributions
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    for idx, col in enumerate(NUMERICAL_FEATURES):
        sns.histplot(df[col], kde=True, ax=axes_flat[idx], color="#4C72B0", bins=30)
        axes_flat[idx].set_title(col)
        axes_flat[idx].set_xlabel("")
    axes_flat[-1].axis("off")
    fig.suptitle("Numerical Feature Distributions", fontsize=13, y=1.01)
    fig.tight_layout()
    p2 = out_path / "02_numerical_distributions.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p2)

    # 3. Categorical Type Analysis
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    order = ["L", "M", "H"]
    type_counts = df["Type"].value_counts().reindex(order)
    bars_t = axes[0].bar(type_counts.index, type_counts.values, color=["#4C72B0", "#DD8452", "#55A868"])
    axes[0].set_title("Product Quality Type Distribution")
    axes[0].set_xlabel("Type")
    axes[0].set_ylabel("Count")
    for bar in bars_t:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 80, f"{int(h):,}", ha="center", fontsize=9)
    axes[0].set_ylim(0, max(type_counts.values) * 1.12)

    type_rate = df.groupby("Type")[TARGET_COLUMN].mean().reindex(order) * 100
    bars_r = axes[1].bar(type_rate.index, type_rate.values, color=["#C44E52", "#DD8452", "#4C72B0"])
    axes[1].set_title("Machine Failure Rate by Product Type")
    axes[1].set_xlabel("Type")
    axes[1].set_ylabel("Failure Rate (%)")
    for bar in bars_r:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}%", ha="center", fontsize=9)
    axes[1].set_ylim(0, max(type_rate.values) * 1.2)
    fig.tight_layout()
    p3 = out_path / "03_categorical_type_analysis.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_files.append(p3)

    # 4. Correlation Heatmap
    corr_cols = [*NUMERICAL_FEATURES, TARGET_COLUMN, *FAILURE_MODE_COLUMNS]
    corr = df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix (Numerical Features, Target & Failure Modes)")
    fig.tight_layout()
    p4 = out_path / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_files.append(p4)

    # 5. Failure vs Non-Failure Boxplots
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    for idx, col in enumerate(NUMERICAL_FEATURES):
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            hue=TARGET_COLUMN,
            palette={0: "#4C72B0", 1: "#C44E52"},
            legend=False,
            ax=axes_flat[idx],
        )
        axes_flat[idx].set_title(f"{col} by Machine Failure")
        axes_flat[idx].set_xticks([0, 1])
        axes_flat[idx].set_xticklabels(["No Failure (0)", "Failure (1)"])
        axes_flat[idx].set_xlabel("")
    axes_flat[-1].axis("off")
    fig.suptitle("Failure vs Non-Failure Feature Comparisons", fontsize=13, y=1.01)
    fig.tight_layout()
    p5 = out_path / "05_failure_vs_nonfailure_boxplots.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p5)

    # 6. Key Feature Relationships
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    palette = {0: "#4C72B0", 1: "#C44E52"}
    sns.scatterplot(
        data=df,
        x="Rotational speed [rpm]",
        y="Torque [Nm]",
        hue=TARGET_COLUMN,
        palette=palette,
        alpha=0.55,
        s=22,
        ax=axes[0],
    )
    axes[0].set_title("Torque vs Rotational Speed")

    sns.scatterplot(
        data=df,
        x="Air temperature [K]",
        y="Process temperature [K]",
        hue=TARGET_COLUMN,
        palette=palette,
        alpha=0.55,
        s=22,
        ax=axes[1],
    )
    axes[1].set_title("Process Temperature vs Air Temperature")
    fig.tight_layout()
    p6 = out_path / "06_feature_relationships.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_files.append(p6)

    return saved_files
