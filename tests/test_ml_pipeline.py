"""Automated tests for ForgeCast AI V2 ML training pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from forgecast_ai.data.loader import load_raw_dataset
from forgecast_ai.ml.artifacts import (
    load_model_artifacts,
    predict_with_artifacts,
    save_model_artifacts,
)
from forgecast_ai.ml.evaluation import (
    compare_models_on_validation,
    evaluate_binary_classifier,
    select_best_model,
)
from forgecast_ai.ml.pipeline import run_v2_training_pipeline
from forgecast_ai.ml.preparation import (
    EXCLUDED_IDENTIFIER_COLUMNS,
    EXCLUDED_LEAKAGE_COLUMNS,
    SELECTED_FEATURE_COLUMNS,
    prepare_features_and_target,
    split_dataset,
)
from forgecast_ai.ml.preprocessing import (
    build_catboost_preprocessor,
    build_tabular_preprocessor,
    get_transformed_feature_names,
)
from forgecast_ai.ml.threshold import analyze_thresholds, select_optimal_threshold
from forgecast_ai.ml.training import predict_failure_probabilities, train_candidate_models


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    """Load the raw AI4I 2020 dataset once for module tests."""
    return load_raw_dataset()


@pytest.fixture(scope="module")
def small_sample_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create a deterministic stratified-like sample with both classes for fast model tests."""
    pos = raw_df[raw_df["Machine failure"] == 1].head(40)
    neg = raw_df[raw_df["Machine failure"] == 0].head(260)
    return pd.concat([pos, neg], axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)


def test_prepare_features_and_target_excludes_leakage_and_identifiers(raw_df: pd.DataFrame) -> None:
    """Verify identifiers and failure mode sub-labels are strictly excluded from X."""
    X, y, report = prepare_features_and_target(raw_df)

    assert list(X.columns) == SELECTED_FEATURE_COLUMNS
    assert len(X) == 10000
    assert len(y) == 10000
    assert set(y.unique()) == {0, 1}
    assert int(y.sum()) == 339

    for col in EXCLUDED_IDENTIFIER_COLUMNS + EXCLUDED_LEAKAGE_COLUMNS + ["Machine failure"]:
        assert col not in X.columns

    assert report["excluded_identifiers"] == EXCLUDED_IDENTIFIER_COLUMNS
    assert report["excluded_leakage_columns"] == EXCLUDED_LEAKAGE_COLUMNS


def test_prepare_features_missing_column_raises(raw_df: pd.DataFrame) -> None:
    """Verify ValueError is raised when required feature or target columns are absent."""
    broken = raw_df.drop(columns=["Torque [Nm]"])
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_features_and_target(broken)


def test_stratified_split_proportions_and_class_balance(raw_df: pd.DataFrame) -> None:
    """Verify 70/15/15 split preserves sizes, non-overlap, and stratified class rates."""
    X, y, _ = prepare_features_and_target(raw_df)
    split = split_dataset(X, y, train_size=0.70, val_size=0.15, test_size=0.15, random_state=42)

    assert len(split.X_train) == 7000
    assert len(split.X_val) == 1500
    assert len(split.X_test) == 1500
    assert len(split.y_train) == 7000
    assert len(split.y_val) == 1500
    assert len(split.y_test) == 1500

    full_rate = y.mean()
    assert abs(split.y_train.mean() - full_rate) < 0.002
    assert abs(split.y_val.mean() - full_rate) < 0.002
    assert abs(split.y_test.mean() - full_rate) < 0.002


def test_preprocessing_pipelines_fit_on_train_only(small_sample_df: pd.DataFrame) -> None:
    """Verify tabular and CatBoost preprocessors transform train/val cleanly without leakage."""
    X, y, _ = prepare_features_and_target(small_sample_df)
    split = split_dataset(X, y, random_state=42)

    tab_pre = build_tabular_preprocessor()
    X_tr_tab = tab_pre.fit_transform(split.X_train)
    X_val_tab = tab_pre.transform(split.X_val)
    tab_names = get_transformed_feature_names(tab_pre)

    assert X_tr_tab.shape[0] == len(split.X_train)
    assert X_val_tab.shape[0] == len(split.X_val)
    assert X_tr_tab.shape[1] == len(tab_names)
    assert any(name.startswith("Type_") for name in tab_names)

    # Confirm scaler statistics come solely from X_train
    expected_air_mean = split.X_train["Air temperature [K]"].mean()
    fitted_air_mean = float(tab_pre.named_transformers_["num"].named_steps["scaler"].mean_[0])
    assert pytest.approx(fitted_air_mean, rel=1e-6) == expected_air_mean

    cb_pre = build_catboost_preprocessor()
    X_tr_cb = cb_pre.fit_transform(split.X_train)
    X_val_cb = cb_pre.transform(split.X_val)
    assert isinstance(X_tr_cb, pd.DataFrame)
    assert isinstance(X_val_cb, pd.DataFrame)
    assert "Type" in X_tr_cb.columns
    assert set(X_tr_cb["Type"].unique()).issubset({"L", "M", "H"})


def test_model_training_evaluation_threshold_and_artifacts(
    small_sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify candidate training, evaluation, threshold selection, and artifact round-trip."""
    X, y, feature_report = prepare_features_and_target(small_sample_df)
    split = split_dataset(X, y, random_state=42)

    candidates = train_candidate_models(split.X_train, split.y_train, random_state=42, fast_mode=True)
    assert set(candidates.keys()) == {"logistic_regression", "random_forest", "catboost"}

    comparison_df, val_results, val_probas = compare_models_on_validation(
        candidates, split.X_val, split.y_val, threshold=0.50
    )
    assert len(comparison_df) == 3
    for metric in ["precision", "recall", "f1", "pr_auc", "roc_auc"]:
        assert metric in comparison_df.columns
        assert ((comparison_df[metric] >= 0.0) & (comparison_df[metric] <= 1.0)).all()

    selected = select_best_model(candidates, comparison_df)
    threshold_df = analyze_thresholds(split.y_val, val_probas[selected.name])
    assert not threshold_df.empty
    assert set(["threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn"]).issubset(threshold_df.columns)

    decision = select_optimal_threshold(threshold_df, strategy="max_f1")
    chosen_thr = decision["selected_threshold"]
    assert 0.05 <= chosen_thr <= 0.95

    test_probas = predict_failure_probabilities(selected, split.X_test)
    test_eval = evaluate_binary_classifier(split.y_test, test_probas, threshold=chosen_thr)
    assert np.asarray(test_eval["confusion_matrix"]).shape == (2, 2)
    assert "classification_report_text" in test_eval

    artifact_dir = tmp_path / "artifacts"
    save_model_artifacts(
        candidate=selected,
        selected_threshold=chosen_thr,
        raw_feature_names=feature_report["selected_features"],
        transformed_feature_names=selected.feature_names,
        split_summary=split.split_summary,
        threshold_decision=decision,
        validation_results=val_results,
        test_results=test_eval,
        artifact_dir=artifact_dir,
    )

    loaded = load_model_artifacts(artifact_dir)
    assert loaded["threshold"] == pytest.approx(chosen_thr)
    assert loaded["model_metadata"]["selected_model_name"] == selected.name

    preds_loaded, probas_loaded = predict_with_artifacts(artifact_dir, split.X_test)
    assert np.allclose(probas_loaded, test_probas, atol=1e-7)
    assert np.array_equal(preds_loaded, (test_probas >= chosen_thr).astype(int))


def test_end_to_end_pipeline_on_sample_csv(
    small_sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify full run_v2_training_pipeline creates reports, plots, and artifacts."""
    sample_csv = tmp_path / "sample_ai4i2020.csv"
    small_sample_df.to_csv(sample_csv, index=False)

    artifact_dir = tmp_path / "artifacts"
    reports_dir = tmp_path / "reports"

    summary = run_v2_training_pipeline(
        raw_data_path=sample_csv,
        artifact_dir=artifact_dir,
        reports_dir=reports_dir,
        random_state=42,
        fast_mode=True,
    )

    assert Path(summary["comparison_paths"]["csv"]).exists()
    assert Path(summary["comparison_paths"]["json"]).exists()
    assert Path(summary["threshold_csv_path"]).exists()
    assert Path(summary["summary_json_path"]).exists()
    assert len(summary["plot_paths"]) == 5
    for plot_file in summary["plot_paths"]:
        assert Path(plot_file).exists()
        assert Path(plot_file).stat().st_size > 0
    for art_file in summary["artifact_paths"].values():
        assert Path(art_file).exists()
