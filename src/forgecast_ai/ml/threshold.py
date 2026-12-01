"""Decision threshold analysis and validation-only threshold selection."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def analyze_thresholds(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    thresholds: np.ndarray | list[float] | None = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, and confusion counts across decision thresholds.

    Args:
        y_true: True binary target labels (validation data only during selection).
        y_proba: Predicted failure probabilities.
        thresholds: Optional sequence of thresholds in (0, 1). Defaults to 0.05..0.95 step 0.01.

    Returns:
        DataFrame with one row per evaluated threshold.
    """
    y_arr = np.asarray(y_true, dtype=int)
    proba_arr = np.asarray(y_proba, dtype=float)
    grid = (
        np.round(np.arange(0.05, 0.96, 0.01), 2)
        if thresholds is None
        else np.asarray(list(thresholds), dtype=float)
    )

    rows: list[dict[str, Any]] = []
    n_total = len(y_arr)
    for thr in grid:
        y_pred = (proba_arr >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        prec = float(precision_score(y_arr, y_pred, zero_division=0))
        rec = float(recall_score(y_arr, y_pred, zero_division=0))
        f1 = float(f1_score(y_arr, y_pred, zero_division=0))
        rows.append(
            {
                "threshold": round(float(thr), 4),
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "predicted_positives": int(tp + fp),
                "positive_prediction_rate": round(float((tp + fp) / n_total), 6) if n_total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def select_optimal_threshold(
    threshold_df: pd.DataFrame,
    strategy: str = "max_f1",
    min_recall: float | None = None,
) -> dict[str, Any]:
    """Select an optimal decision threshold from validation threshold sweep results.

    Args:
        threshold_df: Output DataFrame from ``analyze_thresholds``.
        strategy: Objective name (currently supports ``"max_f1"``).
        min_recall: Optional minimum recall constraint when selecting threshold.

    Returns:
        Dictionary containing the selected threshold, strategy details, comparison
        against default 0.50, and a summary across representative candidate thresholds.

    Raises:
        ValueError: If ``threshold_df`` is empty or ``strategy`` is unsupported.
    """
    if threshold_df.empty:
        raise ValueError("threshold_df must not be empty.")
    if strategy != "max_f1":
        raise ValueError(f"Unsupported threshold selection strategy: {strategy}")

    candidates = threshold_df.copy()
    if min_recall is not None:
        filtered = candidates[candidates["recall"] >= min_recall]
        if not filtered.empty:
            candidates = filtered

    # Tie-break: highest F1 -> highest recall -> threshold closest to 0.50
    candidates = candidates.assign(
        dist_from_half=(candidates["threshold"] - 0.50).abs()
    ).sort_values(
        by=["f1", "recall", "dist_from_half"],
        ascending=[False, False, True],
    )
    best_row = candidates.iloc[0].drop(labels=["dist_from_half"]).to_dict()

    default_rows = threshold_df.loc[(threshold_df["threshold"] - 0.50).abs() < 1e-6]
    default_row = (
        default_rows.iloc[0].to_dict()
        if not default_rows.empty
        else None
    )

    sample_points = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    sample_summary = (
        threshold_df[threshold_df["threshold"].isin(sample_points)]
        .to_dict(orient="records")
    )

    return {
        "selected_threshold": float(best_row["threshold"]),
        "strategy": strategy,
        "min_recall_constraint": min_recall,
        "validation_metrics_at_selected": {
            k: (int(v) if k in {"tp", "fp", "fn", "tn", "predicted_positives"} else float(v))
            for k, v in best_row.items()
        },
        "validation_metrics_at_default_0_50": (
            {
                k: (int(v) if k in {"tp", "fp", "fn", "tn", "predicted_positives"} else float(v))
                for k, v in default_row.items()
            }
            if default_row is not None
            else None
        ),
        "sample_thresholds": sample_summary,
    }
