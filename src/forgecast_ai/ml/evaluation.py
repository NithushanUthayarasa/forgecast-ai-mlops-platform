"""Model evaluation metrics, comparison reporting, and V2 visualization plots."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from forgecast_ai.ml.training import TrainedCandidate, predict_failure_probabilities


def evaluate_binary_classifier(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics, confusion matrix, and report.

    Args:
        y_true: Ground truth binary target labels.
        y_proba: Predicted probabilities for the positive class (1).
        threshold: Decision threshold applied to probabilities.

    Returns:
        Dictionary of evaluation metrics and confusion matrix details.
    """
    y_arr = np.asarray(y_true, dtype=int)
    proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (proba_arr >= threshold).astype(int)

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    report_dict = classification_report(
        y_arr,
        y_pred,
        labels=[0, 1],
        target_names=["No Failure (0)", "Failure (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_arr,
        y_pred,
        labels=[0, 1],
        target_names=["No Failure (0)", "Failure (1)"],
        zero_division=0,
    )

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 6),
        "pr_auc": round(float(average_precision_score(y_arr, proba_arr)), 6),
        "roc_auc": round(float(roc_auc_score(y_arr, proba_arr)), 6),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }


def compare_models_on_validation(
    candidates: dict[str, TrainedCandidate],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Evaluate all trained candidates on validation data and build comparison table.

    Args:
        candidates: Mapping of model name to ``TrainedCandidate``.
        X_val: Validation features.
        y_val: Validation binary target.
        threshold: Decision threshold for classification metrics.

    Returns:
        Tuple of ``(comparison_df, validation_results_by_model, val_probas_by_model)``.
    """
    rows: list[dict[str, Any]] = []
    results_by_model: dict[str, dict[str, Any]] = {}
    probas_by_model: dict[str, np.ndarray] = {}

    for name, candidate in candidates.items():
        proba = predict_failure_probabilities(candidate, X_val)
        metrics = evaluate_binary_classifier(y_val, proba, threshold=threshold)
        probas_by_model[name] = proba
        results_by_model[name] = metrics

        rows.append(
            {
                "model": name,
                "display_name": candidate.display_name,
                "imbalance_strategy": candidate.imbalance_strategy,
                "threshold": metrics["threshold"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tn": metrics["tn"],
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["pr_auc", "f1", "roc_auc"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return comparison_df, results_by_model, probas_by_model


def select_best_model(
    candidates: dict[str, TrainedCandidate],
    comparison_df: pd.DataFrame,
) -> TrainedCandidate:
    """Select the top candidate based on validation ranking (PR-AUC primary)."""
    best_name = str(comparison_df.iloc[0]["model"])
    return candidates[best_name]


def save_comparison_results(
    comparison_df: pd.DataFrame,
    validation_results: dict[str, dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save validation comparison results to CSV and JSON files.

    Args:
        comparison_df: Comparison summary DataFrame.
        validation_results: Full per-model validation evaluation dictionary.
        output_dir: Directory where CSV and JSON files will be written.

    Returns:
        Dictionary mapping output type to written file Path.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_path = out_path / "model_comparison.csv"
    json_path = out_path / "model_comparison.json"

    comparison_df.to_csv(csv_path, index=False)
    payload = {
        "ranking_metric": "pr_auc",
        "comparison_table": comparison_df.to_dict(orient="records"),
        "detailed_validation_results": validation_results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {"csv": csv_path, "json": json_path}


def generate_ml_plots(
    candidates: dict[str, TrainedCandidate],
    comparison_df: pd.DataFrame,
    val_probas: dict[str, np.ndarray],
    y_val: pd.Series,
    selected_name: str,
    threshold_df: pd.DataFrame,
    selected_threshold: float,
    val_eval_selected: dict[str, Any],
    test_eval_selected: dict[str, Any],
    figures_dir: str | Path,
) -> list[Path]:
    """Generate and save V2 model comparison, threshold, and evaluation plots.

    Args:
        candidates: Trained candidate bundles.
        comparison_df: Validation model comparison table.
        val_probas: Validation predicted probabilities per model.
        y_val: Validation target labels.
        selected_name: Key of the selected best model.
        threshold_df: Validation threshold sweep DataFrame for the selected model.
        selected_threshold: Chosen optimal validation threshold.
        val_eval_selected: Validation evaluation dict for selected model at selected threshold.
        test_eval_selected: Test evaluation dict for selected model at selected threshold.
        figures_dir: Output directory for PNG figures.

    Returns:
        List of Paths to generated plot files.
    """
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    saved_paths: list[Path] = []

    # 1. Model Metric Comparison (Validation @ 0.50)
    metric_cols = ["pr_auc", "roc_auc", "precision", "recall", "f1"]
    melted = comparison_df.melt(
        id_vars=["display_name"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
    }
    melted["Metric"] = melted["Metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    sns.barplot(data=melted, x="Metric", y="Score", hue="display_name", ax=ax)
    ax.set_title("Validation Model Metric Comparison (Threshold = 0.50)", pad=28)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.legend(
        title=None,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
        frameon=True,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    p1 = out_dir / "01_model_metric_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Precision vs Recall across Thresholds (Validation)
    selected_display = candidates[selected_name].display_name
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision", linewidth=2, color="#4C72B0")
    ax.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall", linewidth=2, color="#55A868")
    ax.plot(threshold_df["threshold"], threshold_df["f1"], label="F1-score", linewidth=2, linestyle="--", color="#DD8452")
    ax.axvline(selected_threshold, color="#C44E52", linestyle="-.", linewidth=1.8, label=f"Selected Threshold ({selected_threshold:.2f})")
    ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.4, label="Default Threshold (0.50)")
    ax.set_title(f"{selected_display}: Precision, Recall & F1 vs. Decision Threshold (Validation)")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    fig.tight_layout()
    p2 = out_dir / "02_threshold_precision_recall.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Confusion Matrix for Selected Model (Validation vs Test at Selected Threshold)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, title_prefix, eval_dict in [
        (axes[0], "Validation", val_eval_selected),
        (axes[1], "Held-Out Test", test_eval_selected),
    ]:
        cm = np.asarray(eval_dict["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: 0", "Pred: 1"],
            yticklabels=["True: 0", "True: 1"],
            ax=ax,
        )
        ax.set_title(
            f"{selected_display} — {title_prefix}\n"
            f"(thr={selected_threshold:.2f}, P={eval_dict['precision']:.3f}, R={eval_dict['recall']:.3f}, F1={eval_dict['f1']:.3f})"
        )
    fig.tight_layout()
    p3 = out_dir / "03_selected_model_confusion_matrix.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Precision-Recall Curves (Validation)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, candidate in candidates.items():
        proba = val_probas[name]
        prec_curve, rec_curve, _ = precision_recall_curve(y_val, proba)
        ap = average_precision_score(y_val, proba)
        ax.plot(rec_curve, prec_curve, linewidth=2, label=f"{candidate.display_name} (PR-AUC = {ap:.4f})")
    baseline_rate = float(np.mean(y_val))
    ax.axhline(baseline_rate, color="gray", linestyle="--", linewidth=1.2, label=f"No-Skill Baseline ({baseline_rate:.4f})")
    ax.set_title("Validation Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    fig.tight_layout()
    p4 = out_dir / "04_precision_recall_curves.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. ROC Curves (Validation)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, candidate in candidates.items():
        proba = val_probas[name]
        fpr, tpr, _ = roc_curve(y_val, proba)
        auc = roc_auc_score(y_val, proba)
        ax.plot(fpr, tpr, linewidth=2, label=f"{candidate.display_name} (ROC-AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random Baseline (0.5000)")
    ax.set_title("Validation ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p5 = out_dir / "05_roc_curves.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths
