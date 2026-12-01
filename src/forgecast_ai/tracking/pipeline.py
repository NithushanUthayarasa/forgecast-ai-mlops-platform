"""Integrated V3 pipeline combining V2 training/evaluation with MLflow tracking."""

import json
from pathlib import Path
from typing import Any

from forgecast_ai.data.loader import PROJECT_ROOT, load_raw_dataset
from forgecast_ai.ml.artifacts import save_model_artifacts
from forgecast_ai.ml.evaluation import (
    compare_models_on_validation,
    evaluate_binary_classifier,
    generate_ml_plots,
    save_comparison_results,
    select_best_model,
)
from forgecast_ai.ml.pipeline import DEFAULT_ARTIFACT_DIR, DEFAULT_REPORTS_DIR
from forgecast_ai.ml.preparation import prepare_features_and_target, split_dataset
from forgecast_ai.ml.threshold import analyze_thresholds, select_optimal_threshold
from forgecast_ai.ml.training import predict_failure_probabilities, train_candidate_models
from forgecast_ai.tracking.config import MLflowConfig, get_mlflow_config
from forgecast_ai.tracking.tracker import (
    compare_candidate_runs,
    configure_mlflow,
    log_candidate_run,
)

DEFAULT_MLFLOW_COMPARISON_CSV = PROJECT_ROOT / "docs" / "ml" / "mlflow_run_comparison.csv"


def run_v3_tracking_pipeline(
    raw_data_path: str | Path | None = None,
    config: MLflowConfig | None = None,
    artifact_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    comparison_csv_path: str | Path | None = None,
    random_state: int = 42,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Execute V2 training/evaluation logic and log all candidate runs to MLflow.

    Reuses V2 preparation, stratified splitting, training, validation selection,
    threshold optimization, plots, and artifact saving without altering V2 behavior.
    Identifies the top validation candidate without registering or promoting it.

    Args:
        raw_data_path: Optional path to the raw AI4I 2020 CSV dataset.
        config: Optional ``MLflowConfig`` override (e.g., isolated ``tmp_path`` for tests).
        artifact_dir: Optional directory for V2 model artifacts (defaults to ``artifacts/v2``).
        reports_dir: Optional directory for V2 comparison tables/plots (defaults to ``docs/ml``).
        comparison_csv_path: Optional path for MLflow run comparison CSV export.
        random_state: Deterministic random seed.
        fast_mode: Smaller tree/iteration counts for fast automated testing.

    Returns:
        Structured summary dictionary containing experiment ID, candidate run IDs,
        validation-ranked comparison table, best candidate details, and file paths.
    """
    resolved_config = config or get_mlflow_config(ensure_dirs=True)
    resolved_artifact_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
    resolved_reports_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    resolved_comparison_csv = (
        Path(comparison_csv_path)
        if comparison_csv_path is not None
        else DEFAULT_MLFLOW_COMPARISON_CSV
    )
    figures_dir = resolved_reports_dir / "figures"

    # 1. Reuse V2 leak-free feature preparation and stratified 70/15/15 split
    df = load_raw_dataset(raw_data_path)
    X, y, feature_report = prepare_features_and_target(df)
    split = split_dataset(
        X,
        y,
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_state=random_state,
    )

    # 2. Reuse V2 candidate training (strictly on training split)
    candidates = train_candidate_models(
        split.X_train,
        split.y_train,
        random_state=random_state,
        fast_mode=fast_mode,
    )

    # 3. Reuse V2 validation evaluation and validation-only selection
    comparison_df, val_results_050, val_probas = compare_models_on_validation(
        candidates,
        split.X_val,
        split.y_val,
        threshold=0.50,
    )
    selected = select_best_model(candidates, comparison_df)

    # Compute training-set metrics (at 0.50) for MLflow logging
    train_results_050 = {
        name: evaluate_binary_classifier(
            split.y_train,
            predict_failure_probabilities(cand, split.X_train),
            threshold=0.50,
        )
        for name, cand in candidates.items()
    }

    # 4. Reuse V2 validation-only threshold optimization on selected candidate
    selected_val_proba = val_probas[selected.name]
    threshold_df = analyze_thresholds(split.y_val, selected_val_proba)
    threshold_decision = select_optimal_threshold(threshold_df, strategy="max_f1")
    selected_threshold = float(threshold_decision["selected_threshold"])

    val_eval_at_selected = evaluate_binary_classifier(
        split.y_val,
        selected_val_proba,
        threshold=selected_threshold,
    )

    # 5. Reuse V2 single held-out test evaluation (never used for selection)
    selected_test_proba = predict_failure_probabilities(selected, split.X_test)
    test_eval_at_selected = evaluate_binary_classifier(
        split.y_test,
        selected_test_proba,
        threshold=selected_threshold,
    )
    test_eval_at_default = evaluate_binary_classifier(
        split.y_test,
        selected_test_proba,
        threshold=0.50,
    )

    # 6. Reuse V2 comparison outputs, plots, and artifact persistence
    comparison_paths = save_comparison_results(
        comparison_df,
        val_results_050,
        resolved_reports_dir,
    )
    threshold_csv_path = resolved_reports_dir / "threshold_analysis.csv"
    threshold_df.to_csv(threshold_csv_path, index=False)

    plot_paths = generate_ml_plots(
        candidates=candidates,
        comparison_df=comparison_df,
        val_probas=val_probas,
        y_val=split.y_val,
        selected_name=selected.name,
        threshold_df=threshold_df,
        selected_threshold=selected_threshold,
        val_eval_selected=val_eval_at_selected,
        test_eval_selected=test_eval_at_selected,
        figures_dir=figures_dir,
    )

    test_summary = {
        "at_selected_threshold": test_eval_at_selected,
        "at_default_0_50_reference": test_eval_at_default,
    }
    save_model_artifacts(
        candidate=selected,
        selected_threshold=selected_threshold,
        raw_feature_names=feature_report["selected_features"],
        transformed_feature_names=selected.feature_names,
        split_summary=split.split_summary,
        threshold_decision=threshold_decision,
        validation_results={
            "comparison_at_0_50": val_results_050,
            "selected_model_at_selected_threshold": val_eval_at_selected,
        },
        test_results=test_summary,
        artifact_dir=resolved_artifact_dir,
    )

    summary_json_path = resolved_reports_dir / "selected_model_summary.json"
    summary_payload = {
        "feature_selection": feature_report,
        "split_summary": split.split_summary,
        "validation_comparison": comparison_df.to_dict(orient="records"),
        "selected_model": selected.name,
        "selected_model_display_name": selected.display_name,
        "threshold_decision": threshold_decision,
        "validation_at_selected_threshold": val_eval_at_selected,
        "test_evaluation": test_summary,
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    shared_artifacts = [
        comparison_paths["csv"],
        comparison_paths["json"],
        threshold_csv_path,
        summary_json_path,
        *plot_paths,
    ]

    # 7. Log all candidate runs to MLflow (without registering or promoting)
    experiment_id = configure_mlflow(resolved_config)
    candidate_run_ids: dict[str, str] = {}
    for name, candidate in candidates.items():
        is_selected = name == selected.name
        candidate_threshold = selected_threshold if is_selected else 0.50
        run_id = log_candidate_run(
            config=resolved_config,
            candidate=candidate,
            raw_feature_names=feature_report["selected_features"],
            X_train_sample=split.X_train,
            train_metrics=train_results_050[name],
            val_metrics_050=val_results_050[name],
            split_summary=split.split_summary,
            decision_threshold=candidate_threshold,
            is_selected=is_selected,
            val_metrics_selected=val_eval_at_selected if is_selected else None,
            test_metrics_selected=test_eval_at_selected if is_selected else None,
            test_metrics_default_050=test_eval_at_default if is_selected else None,
            threshold_strategy=threshold_decision["strategy"] if is_selected else None,
            shared_artifact_paths=shared_artifacts if is_selected else None,
        )
        candidate_run_ids[name] = run_id

    # 8. Query and sort candidate runs strictly by validation PR-AUC
    mlflow_comparison_df = compare_candidate_runs(
        config=resolved_config,
        run_ids=list(candidate_run_ids.values()),
        output_csv_path=resolved_comparison_csv,
    )

    best_row = mlflow_comparison_df.iloc[0].to_dict() if not mlflow_comparison_df.empty else {}

    return {
        "experiment_name": resolved_config.experiment_name,
        "experiment_id": experiment_id,
        "tracking_uri": resolved_config.tracking_uri,
        "artifact_uri": resolved_config.artifact_uri,
        "candidate_run_ids": candidate_run_ids,
        "mlflow_comparison": mlflow_comparison_df.to_dict(orient="records"),
        "mlflow_comparison_csv": str(resolved_comparison_csv),
        "best_validation_candidate": {
            "model_key": best_row.get("model_key"),
            "run_id": best_row.get("run_id"),
            "run_name": best_row.get("run_name"),
            "val_pr_auc": best_row.get("val_pr_auc"),
            "val_roc_auc": best_row.get("val_roc_auc"),
            "val_f1": best_row.get("val_f1"),
            "selected_threshold": best_row.get("selected_threshold"),
            "model_uri": best_row.get("model_uri"),
            "promoted": False,
        },
        "test_evaluation_reference": test_summary,
    }


def _print_summary(result: dict[str, Any]) -> None:
    """Print a concise summary of logged MLflow candidate runs."""
    print(f"MLflow Experiment : {result['experiment_name']} (ID: {result['experiment_id']})")
    print(f"Tracking URI      : {result['tracking_uri']}")
    print("\nCandidate Comparison (sorted by Validation PR-AUC):")
    for row in result["mlflow_comparison"]:
        print(
            f"  - {row['run_name']:20s} | "
            f"val_pr_auc={row['val_pr_auc']:.6f} | "
            f"val_roc_auc={row['val_roc_auc']:.6f} | "
            f"val_f1={row['val_f1']:.6f} | "
            f"thr={row['selected_threshold']:.2f} | "
            f"run_id={row['run_id']}"
        )
    best = result["best_validation_candidate"]
    print(
        f"\nBest Validation Candidate: {best['run_name']} "
        f"(val_pr_auc={best['val_pr_auc']:.6f}, threshold={best['selected_threshold']:.2f}, "
        f"promoted={best['promoted']})"
    )


def main() -> None:
    """CLI entrypoint for ForgeCast AI V3 MLflow experiment tracking pipeline."""
    result = run_v3_tracking_pipeline()
    _print_summary(result)


if __name__ == "__main__":
    main()
