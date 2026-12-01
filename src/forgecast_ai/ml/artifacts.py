"""Reproducible saving and loading of selected V2 model artifacts."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from forgecast_ai.ml.training import TrainedCandidate


def save_model_artifacts(
    candidate: TrainedCandidate,
    selected_threshold: float,
    raw_feature_names: list[str],
    transformed_feature_names: list[str],
    split_summary: dict[str, Any],
    threshold_decision: dict[str, Any],
    validation_results: dict[str, Any],
    test_results: dict[str, Any],
    artifact_dir: str | Path,
) -> dict[str, Path]:
    """Persist selected model, fitted preprocessor, threshold, and metadata cleanly.

    Args:
        candidate: Selected ``TrainedCandidate`` instance.
        selected_threshold: Decision threshold optimized on validation data.
        raw_feature_names: Input feature column names prior to preprocessing.
        transformed_feature_names: Feature names produced after preprocessing.
        split_summary: Train/validation/test split statistics.
        threshold_decision: Validation threshold selection summary.
        validation_results: Validation evaluation metrics for all/selected models.
        test_results: Final held-out test set evaluation metrics.
        artifact_dir: Target directory for saved artifacts.

    Returns:
        Dictionary mapping artifact keys to saved file Paths.
    """
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "model.joblib"
    preprocessor_path = out_dir / "preprocessor.joblib"
    threshold_path = out_dir / "threshold.json"
    features_path = out_dir / "feature_names.json"
    metadata_path = out_dir / "model_metadata.json"
    eval_path = out_dir / "evaluation_results.json"

    joblib.dump(candidate.estimator, model_path)
    joblib.dump(candidate.preprocessor, preprocessor_path)

    threshold_payload = {
        "selected_threshold": float(selected_threshold),
        "strategy": threshold_decision.get("strategy"),
        "min_recall_constraint": threshold_decision.get("min_recall_constraint"),
        "validation_metrics_at_selected": threshold_decision.get("validation_metrics_at_selected"),
        "validation_metrics_at_default_0_50": threshold_decision.get("validation_metrics_at_default_0_50"),
    }
    threshold_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    features_payload = {
        "raw_features": list(raw_feature_names),
        "transformed_features": list(transformed_feature_names),
    }
    features_path.write_text(json.dumps(features_payload, indent=2), encoding="utf-8")

    metadata_payload = {
        "project": "ForgeCast AI",
        "version": "V2",
        "selected_model_name": candidate.name,
        "selected_model_display_name": candidate.display_name,
        "imbalance_strategy": candidate.imbalance_strategy,
        "model_params": {
            k: (list(v) if isinstance(v, (list, tuple)) else v)
            for k, v in candidate.params.items()
        },
        "split_summary": split_summary,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    eval_payload = {
        "validation_results": validation_results,
        "test_results_selected_model": test_results,
    }
    eval_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    return {
        "model": model_path,
        "preprocessor": preprocessor_path,
        "threshold": threshold_path,
        "feature_names": features_path,
        "model_metadata": metadata_path,
        "evaluation_results": eval_path,
    }


def load_model_artifacts(artifact_dir: str | Path) -> dict[str, Any]:
    """Load saved model, preprocessor, threshold, and metadata from ``artifact_dir``.

    Args:
        artifact_dir: Directory containing V2 saved artifacts.

    Returns:
        Dictionary containing loaded model, preprocessor, threshold, feature names,
        metadata, and evaluation results.

    Raises:
        FileNotFoundError: If any expected artifact file is missing.
    """
    in_dir = Path(artifact_dir)
    required = [
        "model.joblib",
        "preprocessor.joblib",
        "threshold.json",
        "feature_names.json",
        "model_metadata.json",
        "evaluation_results.json",
    ]
    for fname in required:
        if not (in_dir / fname).exists():
            raise FileNotFoundError(f"Missing artifact file: {in_dir / fname}")

    threshold_data = json.loads((in_dir / "threshold.json").read_text(encoding="utf-8"))
    feature_data = json.loads((in_dir / "feature_names.json").read_text(encoding="utf-8"))
    metadata = json.loads((in_dir / "model_metadata.json").read_text(encoding="utf-8"))
    eval_results = json.loads((in_dir / "evaluation_results.json").read_text(encoding="utf-8"))

    return {
        "model": joblib.load(in_dir / "model.joblib"),
        "preprocessor": joblib.load(in_dir / "preprocessor.joblib"),
        "threshold": float(threshold_data["selected_threshold"]),
        "threshold_details": threshold_data,
        "feature_names": feature_data,
        "model_metadata": metadata,
        "evaluation_results": eval_results,
    }


def predict_with_artifacts(
    artifact_dir: str | Path,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Load saved artifacts and generate binary predictions and probabilities.

    Args:
        artifact_dir: Directory containing saved artifacts.
        X: Input DataFrame containing raw predictive features.

    Returns:
        Tuple of ``(predicted_labels, failure_probabilities)``.
    """
    bundle = load_model_artifacts(artifact_dir)
    raw_features: list[str] = bundle["feature_names"]["raw_features"]
    X_ordered = X[raw_features].copy()
    X_transformed = bundle["preprocessor"].transform(X_ordered)
    probas = np.asarray(bundle["model"].predict_proba(X_transformed)[:, 1], dtype=float)
    preds = (probas >= bundle["threshold"]).astype(int)
    return preds, probas
