"""MLflow experiment tracking, PyFunc model logging, and run comparison for V3."""

import json
from pathlib import Path
import tempfile
from typing import Any

import joblib
import mlflow
import mlflow.pyfunc
from mlflow.models import ModelSignature
from mlflow.types.schema import ColSpec, DataType, Schema
import pandas as pd

from forgecast_ai.ml.training import TrainedCandidate
from forgecast_ai.tracking.config import MLflowConfig, ensure_mlflow_directories
from forgecast_ai.tracking.pyfunc_model import ForgeCastMaintenanceModel

CANDIDATE_RUN_NAMES: dict[str, str] = {
    "logistic_regression": "logistic-regression",
    "random_forest": "random-forest",
    "catboost": "catboost",
}


def configure_mlflow(config: MLflowConfig) -> str:
    """Configure MLflow tracking URI and create or reuse the target experiment.

    Args:
        config: Resolved ``MLflowConfig`` with Windows-safe SQLite and artifact URIs.

    Returns:
        The active MLflow experiment ID string.
    """
    ensure_mlflow_directories(config)
    mlflow.set_tracking_uri(config.tracking_uri)

    existing = mlflow.get_experiment_by_name(config.experiment_name)
    if existing is None:
        experiment_id = mlflow.create_experiment(
            name=config.experiment_name,
            artifact_location=config.artifact_uri,
        )
    else:
        experiment_id = str(existing.experiment_id)

    mlflow.set_experiment(config.experiment_name)
    return str(experiment_id)


def build_maintenance_signature(
    X_sample: pd.DataFrame,
    feature_names: list[str],
) -> ModelSignature:
    """Construct an explicit MLflow ModelSignature matching raw input DataFrame dtypes.

    Args:
        X_sample: Representative raw feature DataFrame.
        feature_names: Ordered list of raw feature names.

    Returns:
        ``ModelSignature`` covering raw features and PyFunc prediction outputs.
    """
    input_specs: list[ColSpec] = []
    for col in feature_names:
        series = X_sample[col]
        if pd.api.types.is_integer_dtype(series):
            dtype = DataType.long
        elif pd.api.types.is_float_dtype(series):
            dtype = DataType.double
        elif pd.api.types.is_bool_dtype(series):
            dtype = DataType.boolean
        else:
            dtype = DataType.string
        input_specs.append(ColSpec(dtype, col))

    output_specs = [
        ColSpec(DataType.double, "failure_probability"),
        ColSpec(DataType.long, "failure_prediction"),
    ]
    return ModelSignature(inputs=Schema(input_specs), outputs=Schema(output_specs))


def _serialize_param_value(value: Any) -> str | int | float | bool:
    """Format parameter values safely for MLflow parameter logging."""
    if isinstance(value, (list, tuple, set)):
        return ",".join(str(v) for v in value)
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def log_candidate_run(
    config: MLflowConfig,
    candidate: TrainedCandidate,
    raw_feature_names: list[str],
    X_train_sample: pd.DataFrame,
    train_metrics: dict[str, Any],
    val_metrics_050: dict[str, Any],
    split_summary: dict[str, Any],
    decision_threshold: float,
    is_selected: bool,
    val_metrics_selected: dict[str, Any] | None = None,
    test_metrics_selected: dict[str, Any] | None = None,
    test_metrics_default_050: dict[str, Any] | None = None,
    threshold_strategy: str | None = None,
    shared_artifact_paths: list[Path] | None = None,
) -> str:
    """Log a trained candidate model, parameters, metrics, and artifacts to MLflow.

    Args:
        config: MLflow configuration pointing to the SQLite backend and artifact root.
        candidate: Trained V2 candidate bundle.
        raw_feature_names: Ordered raw input feature names expected before preprocessing.
        X_train_sample: Small training DataFrame sample used for signature and input example.
        train_metrics: Evaluation metrics dictionary on training data at 0.50 threshold.
        val_metrics_050: Evaluation metrics dictionary on validation data at 0.50 threshold.
        split_summary: Dataset split metadata from V2.
        decision_threshold: Threshold packaged inside the logged PyFunc wrapper.
        is_selected: Whether this candidate won validation selection.
        val_metrics_selected: Validation metrics at ``decision_threshold`` (for selected model).
        test_metrics_selected: Final held-out test metrics at ``decision_threshold`` (for selected model).
        test_metrics_default_050: Held-out test metrics at 0.50 reference (for selected model).
        threshold_strategy: Threshold selection method name if threshold optimization was applied.
        shared_artifact_paths: Optional existing V2 report/plot file paths to attach as artifacts.

    Returns:
        The created MLflow ``run_id``.
    """
    configure_mlflow(config)
    run_name = CANDIDATE_RUN_NAMES.get(candidate.name, candidate.name)

    if mlflow.active_run() is not None:
        mlflow.end_run()

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        tags = {
            "project": "ForgeCast AI",
            "version": "V3",
            "dataset": "ai4i2020",
            "model_key": candidate.name,
            "model_display_name": candidate.display_name,
            "imbalance_strategy": candidate.imbalance_strategy,
            "is_selected_candidate": str(is_selected).lower(),
            "selection_metric": "val_pr_auc",
            "excluded_identifiers": "UDI,Product ID",
            "excluded_leakage_columns": "TWF,HDF,PWF,OSF,RNF",
        }
        mlflow.set_tags(tags)

        params: dict[str, Any] = {
            f"model__{k}": _serialize_param_value(v)
            for k, v in candidate.params.items()
        }
        params.update(
            {
                "model_key": candidate.name,
                "model_display_name": candidate.display_name,
                "imbalance_strategy": candidate.imbalance_strategy,
                "raw_feature_count": len(raw_feature_names),
                "raw_features": ",".join(raw_feature_names),
                "transformed_feature_count": len(candidate.feature_names),
                "default_threshold": 0.50,
                "selected_threshold": round(float(decision_threshold), 4),
                "threshold_strategy": threshold_strategy if is_selected and threshold_strategy else "default_0.50",
                "split_random_state": split_summary["random_state"],
                "train_rows": split_summary["train"]["rows"],
                "val_rows": split_summary["val"]["rows"],
                "test_rows": split_summary["test"]["rows"],
            }
        )
        mlflow.log_params(params)

        metrics: dict[str, float] = {
            # Training metrics (@ 0.50)
            "train_pr_auc": float(train_metrics["pr_auc"]),
            "train_roc_auc": float(train_metrics["roc_auc"]),
            "train_precision": float(train_metrics["precision"]),
            "train_recall": float(train_metrics["recall"]),
            "train_f1": float(train_metrics["f1"]),
            "train_accuracy": float(train_metrics["classification_report_dict"]["accuracy"]),
            # Validation metrics (@ 0.50)
            "val_pr_auc": float(val_metrics_050["pr_auc"]),
            "val_roc_auc": float(val_metrics_050["roc_auc"]),
            "val_precision": float(val_metrics_050["precision"]),
            "val_recall": float(val_metrics_050["recall"]),
            "val_f1": float(val_metrics_050["f1"]),
            "val_accuracy": float(val_metrics_050["classification_report_dict"]["accuracy"]),
            "val_tp": float(val_metrics_050["tp"]),
            "val_fp": float(val_metrics_050["fp"]),
            "val_fn": float(val_metrics_050["fn"]),
            "val_tn": float(val_metrics_050["tn"]),
            "selected_threshold": float(decision_threshold),
        }

        if is_selected and val_metrics_selected is not None:
            metrics.update(
                {
                    "val_selected_precision": float(val_metrics_selected["precision"]),
                    "val_selected_recall": float(val_metrics_selected["recall"]),
                    "val_selected_f1": float(val_metrics_selected["f1"]),
                    "val_selected_accuracy": float(
                        val_metrics_selected["classification_report_dict"]["accuracy"]
                    ),
                    "val_selected_tp": float(val_metrics_selected["tp"]),
                    "val_selected_fp": float(val_metrics_selected["fp"]),
                    "val_selected_fn": float(val_metrics_selected["fn"]),
                    "val_selected_tn": float(val_metrics_selected["tn"]),
                }
            )

        if is_selected and test_metrics_selected is not None:
            metrics.update(
                {
                    "test_selected_pr_auc": float(test_metrics_selected["pr_auc"]),
                    "test_selected_roc_auc": float(test_metrics_selected["roc_auc"]),
                    "test_selected_precision": float(test_metrics_selected["precision"]),
                    "test_selected_recall": float(test_metrics_selected["recall"]),
                    "test_selected_f1": float(test_metrics_selected["f1"]),
                    "test_selected_accuracy": float(
                        test_metrics_selected["classification_report_dict"]["accuracy"]
                    ),
                }
            )

        if is_selected and test_metrics_default_050 is not None:
            metrics.update(
                {
                    "test_default_050_precision": float(test_metrics_default_050["precision"]),
                    "test_default_050_recall": float(test_metrics_default_050["recall"]),
                    "test_default_050_f1": float(test_metrics_default_050["f1"]),
                }
            )

        mlflow.log_metrics(metrics)

        # Log threshold-aware PyFunc model bundling preprocessor + estimator + threshold
        pyfunc_wrapper = ForgeCastMaintenanceModel(
            preprocessor=candidate.preprocessor,
            estimator=candidate.estimator,
            threshold=float(decision_threshold),
            feature_names=raw_feature_names,
        )
        input_example = X_train_sample[raw_feature_names].iloc[:3].copy()
        signature = build_maintenance_signature(input_example, raw_feature_names)

        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=pyfunc_wrapper,
            signature=signature,
            input_example=input_example,
        )
        mlflow.set_tags(
            {
                "logged_model_id": model_info.model_id,
                "logged_model_uri": model_info.model_uri,
            }
        )

        # Stage and log candidate-specific + shared evaluation artifacts
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            joblib.dump(candidate.preprocessor, tmp_path / "preprocessor.joblib")
            (tmp_path / "feature_names.json").write_text(
                json.dumps(
                    {
                        "raw_features": list(raw_feature_names),
                        "transformed_features": list(candidate.feature_names),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (tmp_path / "model_metadata.json").write_text(
                json.dumps(
                    {
                        "model_key": candidate.name,
                        "display_name": candidate.display_name,
                        "imbalance_strategy": candidate.imbalance_strategy,
                        "params": {
                            k: (list(v) if isinstance(v, (list, tuple)) else v)
                            for k, v in candidate.params.items()
                        },
                        "selected_threshold": float(decision_threshold),
                        "is_selected_candidate": is_selected,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (tmp_path / "evaluation_results.json").write_text(
                json.dumps(
                    {
                        "train_metrics_050": train_metrics,
                        "validation_metrics_050": val_metrics_050,
                        "validation_metrics_selected": val_metrics_selected,
                        "test_metrics_selected": test_metrics_selected,
                        "test_metrics_default_050": test_metrics_default_050,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            mlflow.log_artifacts(str(tmp_path), artifact_path="candidate_bundle")

        if shared_artifact_paths:
            for artifact_file in shared_artifact_paths:
                p = Path(artifact_file)
                if p.exists():
                    sub_dir = "figures" if p.suffix.lower() == ".png" else "reports"
                    mlflow.log_artifact(str(p), artifact_path=sub_dir)

        return run_id


def compare_candidate_runs(
    config: MLflowConfig,
    run_ids: list[str] | None = None,
    output_csv_path: str | Path | None = None,
) -> pd.DataFrame:
    """Query MLflow runs and build a validation-PR-AUC-sorted comparison DataFrame.

    Never uses test metrics for ranking or candidate selection.

    Args:
        config: MLflow configuration pointing to the tracking store.
        run_ids: Optional list of specific MLflow run IDs to compare.
        output_csv_path: Optional CSV output path for persisting the comparison table.

    Returns:
        DataFrame sorted descending by ``val_pr_auc`` (tie-broken by ``val_f1``,
        ``val_roc_auc``, and ascending ``run_name``).
    """
    experiment_id = configure_mlflow(config)
    runs_df = mlflow.search_runs(experiment_ids=[experiment_id])

    if runs_df.empty:
        return pd.DataFrame()

    if run_ids is not None:
        runs_df = runs_df[runs_df["run_id"].isin(run_ids)].copy()

    if runs_df.empty:
        return pd.DataFrame()

    def _col(df: pd.DataFrame, name: str, default: Any = None) -> pd.Series:
        return df[name] if name in df.columns else pd.Series([default] * len(df), index=df.index)

    comparison = pd.DataFrame(
        {
            "run_id": runs_df["run_id"],
            "run_name": _col(runs_df, "tags.mlflow.runName"),
            "model_key": _col(runs_df, "tags.model_key"),
            "model_display_name": _col(runs_df, "tags.model_display_name"),
            "imbalance_strategy": _col(runs_df, "tags.imbalance_strategy"),
            "is_selected_candidate": _col(runs_df, "tags.is_selected_candidate"),
            "val_pr_auc": pd.to_numeric(_col(runs_df, "metrics.val_pr_auc"), errors="coerce"),
            "val_roc_auc": pd.to_numeric(_col(runs_df, "metrics.val_roc_auc"), errors="coerce"),
            "val_f1": pd.to_numeric(_col(runs_df, "metrics.val_f1"), errors="coerce"),
            "val_precision": pd.to_numeric(_col(runs_df, "metrics.val_precision"), errors="coerce"),
            "val_recall": pd.to_numeric(_col(runs_df, "metrics.val_recall"), errors="coerce"),
            "val_accuracy": pd.to_numeric(_col(runs_df, "metrics.val_accuracy"), errors="coerce"),
            "train_pr_auc": pd.to_numeric(_col(runs_df, "metrics.train_pr_auc"), errors="coerce"),
            "train_roc_auc": pd.to_numeric(_col(runs_df, "metrics.train_roc_auc"), errors="coerce"),
            "selected_threshold": pd.to_numeric(_col(runs_df, "metrics.selected_threshold"), errors="coerce"),
            "val_selected_f1": pd.to_numeric(_col(runs_df, "metrics.val_selected_f1"), errors="coerce"),
            "val_selected_precision": pd.to_numeric(_col(runs_df, "metrics.val_selected_precision"), errors="coerce"),
            "val_selected_recall": pd.to_numeric(_col(runs_df, "metrics.val_selected_recall"), errors="coerce"),
            "model_uri": [f"runs:/{rid}/model" for rid in runs_df["run_id"]],
        }
    )

    comparison = comparison.sort_values(
        by=["val_pr_auc", "val_f1", "val_roc_auc", "run_name"],
        ascending=[False, False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(out_path, index=False)

    return comparison
