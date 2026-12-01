"""End-to-end ForgeCast AI V2 ML training, evaluation, and artifact pipeline."""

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
from forgecast_ai.ml.preparation import prepare_features_and_target, split_dataset
from forgecast_ai.ml.threshold import analyze_thresholds, select_optimal_threshold
from forgecast_ai.ml.training import predict_failure_probabilities, train_candidate_models

DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "v2"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "docs" / "ml"


def run_v2_training_pipeline(
    raw_data_path: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    random_state: int = 42,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Run the complete V2 ML training pipeline end-to-end.

    Steps:
        1. Load raw AI4I 2020 dataset without modifying it.
        2. Select leak-free features and target (excluding identifiers & failure sub-labels).
        3. Create deterministic stratified 70/15/15 train/val/test split.
        4. Train Logistic Regression, Random Forest, and CatBoost on training split only.
        5. Evaluate all candidate models on validation split at threshold 0.50.
        6. Select best model based on validation PR-AUC (tie-broken by F1, ROC-AUC).
        7. Perform validation-only decision threshold sweep and choose optimal threshold.
        8. Perform single final evaluation of selected model + threshold on held-out test split.
        9. Save comparison CSV/JSON, plots, and reproducible model artifacts.

    Args:
        raw_data_path: Optional override path to raw CSV dataset.
        artifact_dir: Optional directory for saved model artifacts.
        reports_dir: Optional directory for comparison tables and plots.
        random_state: Deterministic random seed.
        fast_mode: Reduced trees/iterations for fast unit testing.

    Returns:
        Structured summary dictionary of split stats, validation comparison,
        threshold optimization, final test evaluation, and saved paths.
    """
    resolved_artifact_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
    resolved_reports_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    figures_dir = resolved_reports_dir / "figures"

    # 1. Load & prepare leak-free features/target
    df = load_raw_dataset(raw_data_path)
    X, y, feature_report = prepare_features_and_target(df)

    # 2. Stratified 70 / 15 / 15 split
    split = split_dataset(
        X,
        y,
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_state=random_state,
    )

    # 3. Train candidate models strictly on training split
    candidates = train_candidate_models(
        split.X_train,
        split.y_train,
        random_state=random_state,
        fast_mode=fast_mode,
    )

    # 4. Evaluate candidates on validation split (threshold = 0.50)
    comparison_df, val_results_050, val_probas = compare_models_on_validation(
        candidates,
        split.X_val,
        split.y_val,
        threshold=0.50,
    )
    selected = select_best_model(candidates, comparison_df)

    # 5. Threshold optimization strictly on validation probabilities of selected model
    selected_val_proba = val_probas[selected.name]
    threshold_df = analyze_thresholds(split.y_val, selected_val_proba)
    threshold_decision = select_optimal_threshold(threshold_df, strategy="max_f1")
    selected_threshold = threshold_decision["selected_threshold"]

    val_eval_at_selected = evaluate_binary_classifier(
        split.y_val,
        selected_val_proba,
        threshold=selected_threshold,
    )

    # 6. Final unbiased evaluation on held-out test set (done ONCE)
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

    # 7. Save comparison CSV/JSON, threshold sweep CSV, and V2 plots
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

    # 8. Save reproducible model artifacts
    artifact_paths = save_model_artifacts(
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

    return {
        "feature_selection": feature_report,
        "split_summary": split.split_summary,
        "validation_comparison": comparison_df.to_dict(orient="records"),
        "selected_model": selected.name,
        "selected_model_display_name": selected.display_name,
        "selected_threshold": selected_threshold,
        "threshold_decision": threshold_decision,
        "validation_at_selected_threshold": val_eval_at_selected,
        "test_evaluation": test_summary,
        "comparison_paths": {k: str(v) for k, v in comparison_paths.items()},
        "threshold_csv_path": str(threshold_csv_path),
        "summary_json_path": str(summary_json_path),
        "plot_paths": [str(p) for p in plot_paths],
        "artifact_paths": {k: str(v) for k, v in artifact_paths.items()},
    }


def main() -> None:
    """CLI entrypoint for running the ForgeCast AI V2 ML training pipeline."""
    result = run_v2_training_pipeline()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
