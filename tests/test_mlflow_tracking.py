"""Tests for ForgeCast AI V3 Phase 2: MLflow configuration and PyFunc model wrapper."""

from pathlib import Path
from unittest.mock import MagicMock

import mlflow
from mlflow import MlflowClient
import mlflow.exceptions
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest

from forgecast_ai.data.loader import PROJECT_ROOT, load_raw_dataset
from forgecast_ai.ml.artifacts import load_model_artifacts, predict_with_artifacts
from forgecast_ai.ml.preparation import prepare_features_and_target, split_dataset
from forgecast_ai.ml.training import train_catboost
from forgecast_ai.tracking import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_MLFLOW_DIR,
    DEFAULT_TRACKING_DB_PATH,
    ForgeCastMaintenanceModel,
    build_artifact_uri,
    build_sqlite_tracking_uri,
    compare_candidate_runs,
    configure_mlflow,
    get_mlflow_config,
)
from forgecast_ai.tracking.pipeline import run_v3_tracking_pipeline


@pytest.fixture(autouse=True)
def restore_mlflow_state():
    """Ensure global MLflow tracking URI and active runs do not leak between tests."""
    original_uri = mlflow.get_tracking_uri()
    try:
        yield
    finally:
        if mlflow.active_run() is not None:
            mlflow.end_run()
        mlflow.set_tracking_uri(original_uri)


@pytest.fixture(scope="module")
def sample_eval_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return raw sample rows and split test rows from AI4I 2020 without modifying raw data."""
    df = load_raw_dataset()
    X, y, _ = prepare_features_and_target(df)
    split = split_dataset(X, y, random_state=42)
    raw_sample = df.iloc[:25].copy()
    test_sample = split.X_test.iloc[:50].copy()
    return raw_sample, test_sample


@pytest.fixture(scope="module")
def fitted_catboost_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Provide fitted CatBoost preprocessor, estimator, threshold, and feature order."""
    v2_artifact_dir = PROJECT_ROOT / "artifacts" / "v2"
    if (v2_artifact_dir / "model.joblib").exists():
        bundle = load_model_artifacts(v2_artifact_dir)
        return {
            "artifact_dir": v2_artifact_dir,
            "preprocessor": bundle["preprocessor"],
            "estimator": bundle["model"],
            "threshold": bundle["threshold"],
            "feature_names": bundle["feature_names"]["raw_features"],
        }

    # Fallback when running in a clean environment without prebuilt artifacts/v2
    df = load_raw_dataset()
    pos = df[df["Machine failure"] == 1].head(30)
    neg = df[df["Machine failure"] == 0].head(170)
    small = pd.concat([pos, neg], axis=0).reset_index(drop=True)
    X, y, report = prepare_features_and_target(small)
    candidate = train_catboost(X, y, random_state=42, iterations=30)
    return {
        "artifact_dir": None,
        "preprocessor": candidate.preprocessor,
        "estimator": candidate.estimator,
        "threshold": 0.76,
        "feature_names": report["selected_features"],
    }


def test_config_default_paths_and_windows_safe_uris() -> None:
    """Verify default MLflow paths reside under artifacts/mlflow and URIs use forward slashes."""
    cfg = get_mlflow_config(ensure_dirs=False)

    assert cfg.mlflow_dir == DEFAULT_MLFLOW_DIR.resolve()
    assert cfg.tracking_db_path == DEFAULT_TRACKING_DB_PATH.resolve()
    assert cfg.artifact_root == DEFAULT_ARTIFACT_ROOT.resolve()
    assert cfg.tracking_uri.startswith("sqlite:///")
    assert cfg.artifact_uri.startswith("file:///")
    assert "\\" not in cfg.tracking_uri
    assert "\\" not in cfg.artifact_uri
    assert cfg.tracking_uri.endswith("/artifacts/mlflow/mlflow.db")


def test_config_path_overrides_with_tmp_path(tmp_path: Path) -> None:
    """Verify tmp_path overrides isolate directories and avoid touching default MLflow DB."""
    db_override = tmp_path / "nested" / "custom_mlflow.db"
    artifact_override = tmp_path / "custom_mlruns"

    cfg_no_create = get_mlflow_config(
        tracking_db_path=db_override,
        artifact_root=artifact_override,
        ensure_dirs=False,
    )
    assert cfg_no_create.tracking_db_path == db_override.resolve()
    assert cfg_no_create.artifact_root == artifact_override.resolve()
    assert not db_override.parent.exists()
    assert not artifact_override.exists()

    cfg_created = get_mlflow_config(
        tracking_db_path=db_override,
        artifact_root=artifact_override,
        ensure_dirs=True,
    )
    assert cfg_created.tracking_db_path.parent.exists()
    assert cfg_created.artifact_root.exists()
    assert cfg_created.tracking_uri == build_sqlite_tracking_uri(db_override)
    assert cfg_created.artifact_uri == build_artifact_uri(artifact_override)


def test_pyfunc_wrapper_prediction_schema_and_types(
    fitted_catboost_bundle: dict,
    sample_eval_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify wrapper accepts raw DataFrame and outputs expected columns, dtypes, and index."""
    raw_sample, _ = sample_eval_data
    wrapper = ForgeCastMaintenanceModel(
        preprocessor=fitted_catboost_bundle["preprocessor"],
        estimator=fitted_catboost_bundle["estimator"],
        threshold=fitted_catboost_bundle["threshold"],
        feature_names=fitted_catboost_bundle["feature_names"],
    )

    custom_index = [f"row_{i}" for i in range(len(raw_sample))]
    raw_indexed = raw_sample.copy()
    raw_indexed.index = custom_index

    output = wrapper.predict(None, raw_indexed)
    assert isinstance(output, pd.DataFrame)
    assert list(output.columns) == ["failure_probability", "failure_prediction"]
    assert list(output.index) == custom_index
    assert pd.api.types.is_float_dtype(output["failure_probability"])
    assert pd.api.types.is_integer_dtype(output["failure_prediction"])
    assert ((output["failure_probability"] >= 0.0) & (output["failure_probability"] <= 1.0)).all()
    assert set(output["failure_prediction"].unique()).issubset({0, 1})


def test_pyfunc_wrapper_reorders_shuffled_features(
    fitted_catboost_bundle: dict,
    sample_eval_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify shuffled feature column order produces identical predictions."""
    _, test_sample = sample_eval_data
    feature_names = fitted_catboost_bundle["feature_names"]
    wrapper = ForgeCastMaintenanceModel(
        preprocessor=fitted_catboost_bundle["preprocessor"],
        estimator=fitted_catboost_bundle["estimator"],
        threshold=fitted_catboost_bundle["threshold"],
        feature_names=feature_names,
    )

    reversed_cols = list(reversed(feature_names))
    shuffled_df = test_sample[reversed_cols].copy()
    shuffled_df["UDI"] = range(1, len(shuffled_df) + 1)

    out_canonical = wrapper.predict(None, test_sample)
    out_shuffled = wrapper.predict(None, shuffled_df)

    assert np.allclose(
        out_canonical["failure_probability"].to_numpy(),
        out_shuffled["failure_probability"].to_numpy(),
        atol=1e-12,
    )
    assert np.array_equal(
        out_canonical["failure_prediction"].to_numpy(),
        out_shuffled["failure_prediction"].to_numpy(),
    )


def test_pyfunc_wrapper_rejects_missing_features_and_invalid_inputs(
    fitted_catboost_bundle: dict,
    sample_eval_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify wrapper rejects missing features, empty DataFrames, and non-DataFrames."""
    _, test_sample = sample_eval_data
    wrapper = ForgeCastMaintenanceModel(
        preprocessor=fitted_catboost_bundle["preprocessor"],
        estimator=fitted_catboost_bundle["estimator"],
        threshold=fitted_catboost_bundle["threshold"],
        feature_names=fitted_catboost_bundle["feature_names"],
    )

    missing_torque = test_sample.drop(columns=["Torque [Nm]"])
    with pytest.raises(ValueError, match="Missing required feature columns.*Torque"):
        wrapper.predict(None, missing_torque)

    missing_type = test_sample.drop(columns=["Type"])
    with pytest.raises(ValueError, match="Missing required feature columns.*Type"):
        wrapper.predict(None, missing_type)

    with pytest.raises(ValueError, match="at least one row"):
        wrapper.predict(None, test_sample.iloc[0:0])

    with pytest.raises((TypeError, mlflow.exceptions.MlflowException)):
        wrapper.predict(None, "invalid_input")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        ForgeCastMaintenanceModel(
            preprocessor=fitted_catboost_bundle["preprocessor"],
            estimator=fitted_catboost_bundle["estimator"],
            threshold=1.5,
            feature_names=fitted_catboost_bundle["feature_names"],
        )


def test_pyfunc_wrapper_uses_supplied_threshold_and_never_refits(
    fitted_catboost_bundle: dict,
    sample_eval_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify threshold is applied dynamically and preprocessor.fit is never called."""
    _, test_sample = sample_eval_data

    # Use a low and high threshold to observe threshold sensitivity on the same probabilities
    low_thr_model = ForgeCastMaintenanceModel(
        preprocessor=fitted_catboost_bundle["preprocessor"],
        estimator=fitted_catboost_bundle["estimator"],
        threshold=0.05,
        feature_names=fitted_catboost_bundle["feature_names"],
    )
    high_thr_model = ForgeCastMaintenanceModel(
        preprocessor=fitted_catboost_bundle["preprocessor"],
        estimator=fitted_catboost_bundle["estimator"],
        threshold=0.95,
        feature_names=fitted_catboost_bundle["feature_names"],
    )

    out_low = low_thr_model.predict(None, test_sample)
    out_high = high_thr_model.predict(None, test_sample)

    assert np.allclose(out_low["failure_probability"], out_high["failure_probability"], atol=1e-12)
    assert int(out_low["failure_prediction"].sum()) >= int(out_high["failure_prediction"].sum())
    assert np.array_equal(
        out_low["failure_prediction"].to_numpy(),
        (out_low["failure_probability"].to_numpy() >= 0.05).astype(int),
    )
    assert np.array_equal(
        out_high["failure_prediction"].to_numpy(),
        (out_high["failure_probability"].to_numpy() >= 0.95).astype(int),
    )

    # Confirm predict() calls transform() only and never fit() or fit_transform()
    spy_preprocessor = MagicMock()
    spy_preprocessor.transform.side_effect = fitted_catboost_bundle["preprocessor"].transform
    spy_wrapper = ForgeCastMaintenanceModel(
        preprocessor=spy_preprocessor,
        estimator=fitted_catboost_bundle["estimator"],
        threshold=0.76,
        feature_names=fitted_catboost_bundle["feature_names"],
    )
    spy_wrapper.predict(None, test_sample.iloc[:5])
    assert spy_preprocessor.transform.call_count == 1
    assert spy_preprocessor.fit.call_count == 0
    assert spy_preprocessor.fit_transform.call_count == 0


def test_pyfunc_wrapper_matches_v2_predictions_and_roundtrips_via_mlflow(
    fitted_catboost_bundle: dict,
    sample_eval_data: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Verify exact consistency with V2 artifacts and MLflow pyfunc save/load without DB."""
    _, test_sample = sample_eval_data
    artifact_dir = fitted_catboost_bundle["artifact_dir"]
    if artifact_dir is None:
        pytest.skip("Prebuilt V2 artifacts/v2 directory not present for V2 consistency comparison.")

    v2_preds, v2_probas = predict_with_artifacts(artifact_dir, test_sample)

    wrapper = ForgeCastMaintenanceModel.from_artifacts(artifact_dir)
    assert wrapper.threshold == pytest.approx(0.76)

    wrapper_out = wrapper.predict(None, test_sample)
    assert np.allclose(wrapper_out["failure_probability"].to_numpy(), v2_probas, atol=1e-12)
    assert np.array_equal(wrapper_out["failure_prediction"].to_numpy(), v2_preds)

    # Save and reload purely to a temporary folder (no MLflow experiment, run, or DB)
    local_pyfunc_path = tmp_path / "pyfunc_model"
    mlflow.pyfunc.save_model(
        path=str(local_pyfunc_path),
        python_model=wrapper,
        input_example=test_sample.iloc[:3],
    )
    loaded = mlflow.pyfunc.load_model(str(local_pyfunc_path))
    loaded_out = loaded.predict(test_sample)

    assert list(loaded_out.columns) == ["failure_probability", "failure_prediction"]
    assert np.allclose(loaded_out["failure_probability"].to_numpy(), v2_probas, atol=1e-12)
    assert np.array_equal(loaded_out["failure_prediction"].to_numpy(), v2_preds)


def test_configure_mlflow_creates_and_reuses_experiment(tmp_path: Path) -> None:
    """Verify configure_mlflow creates a SQLite experiment once and reuses it cleanly."""
    cfg = get_mlflow_config(
        tracking_db_path=tmp_path / "mlflow.db",
        artifact_root=tmp_path / "mlruns",
        experiment_name="forgecast-test-exp",
        ensure_dirs=True,
    )

    exp_id_1 = configure_mlflow(cfg)
    exp_id_2 = configure_mlflow(cfg)

    assert exp_id_1 == exp_id_2
    assert cfg.tracking_db_path.exists()
    exp = MlflowClient(tracking_uri=cfg.tracking_uri).get_experiment(exp_id_1)
    assert exp.name == "forgecast-test-exp"
    assert exp.artifact_location == cfg.artifact_uri


def test_v3_tracking_pipeline_logs_runs_artifacts_and_pyfunc_models(tmp_path: Path) -> None:
    """Verify full Phase 3 V3 pipeline in isolated tmp_path MLflow DB and artifact store."""
    df = load_raw_dataset()
    pos = df[df["Machine failure"] == 1].head(45)
    neg = df[df["Machine failure"] == 0].head(255)
    sample_df = pd.concat([pos, neg], axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)
    sample_csv = tmp_path / "sample_ai4i2020.csv"
    sample_df.to_csv(sample_csv, index=False)

    cfg = get_mlflow_config(
        tracking_db_path=tmp_path / "mlflow.db",
        artifact_root=tmp_path / "mlruns",
        experiment_name="forgecast-phase3-test",
        ensure_dirs=True,
    )
    artifact_dir = tmp_path / "artifacts_v2"
    reports_dir = tmp_path / "reports"
    comparison_csv = reports_dir / "mlflow_run_comparison.csv"

    result = run_v3_tracking_pipeline(
        raw_data_path=sample_csv,
        config=cfg,
        artifact_dir=artifact_dir,
        reports_dir=reports_dir,
        comparison_csv_path=comparison_csv,
        random_state=42,
        fast_mode=True,
    )

    # Confirm all 3 candidates logged with descriptive names and no model registry entries
    assert set(result["candidate_run_ids"].keys()) == {
        "logistic_regression",
        "random_forest",
        "catboost",
    }
    assert result["best_validation_candidate"]["promoted"] is False
    assert comparison_csv.exists()

    client = MlflowClient(tracking_uri=cfg.tracking_uri)
    assert client.search_registered_models() == []

    runs = client.search_runs(experiment_ids=[result["experiment_id"]])
    assert len(runs) == 3
    run_names = {r.info.run_name for r in runs}
    assert run_names == {"logistic-regression", "random-forest", "catboost"}

    # Check params, train/val metrics, and artifacts on each run
    for run in runs:
        assert "model_key" in run.data.params
        assert "selected_threshold" in run.data.params
        for metric_name in [
            "train_pr_auc",
            "train_roc_auc",
            "val_pr_auc",
            "val_roc_auc",
            "val_precision",
            "val_recall",
            "val_f1",
            "val_accuracy",
            "selected_threshold",
        ]:
            assert metric_name in run.data.metrics

        top_artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
        assert "candidate_bundle" in top_artifacts
        assert len(run.outputs.model_outputs) == 1
        assert "logged_model_id" in run.data.tags
        assert run.data.tags["logged_model_uri"].startswith("models:/")

        bundle_items = {a.path for a in client.list_artifacts(run.info.run_id, "candidate_bundle")}
        assert {
            "candidate_bundle/preprocessor.joblib",
            "candidate_bundle/feature_names.json",
            "candidate_bundle/model_metadata.json",
            "candidate_bundle/evaluation_results.json",
        }.issubset(bundle_items)

        # Load each candidate model independently via MLflow PyFunc and score raw features
        loaded = mlflow.pyfunc.load_model(f"runs:/{run.info.run_id}/model")
        preds_df = loaded.predict(sample_df.iloc[:10])
        assert list(preds_df.columns) == ["failure_probability", "failure_prediction"]
        assert len(preds_df) == 10

    # Selected run must also include shared reports/plots and match V2 saved artifact predictions
    best_run_id = result["best_validation_candidate"]["run_id"]
    best_top_artifacts = {a.path for a in client.list_artifacts(best_run_id)}
    assert "reports" in best_top_artifacts
    assert "figures" in best_top_artifacts

    X, y, _ = prepare_features_and_target(sample_df)
    split = split_dataset(X, y, random_state=42)
    v2_preds, v2_probas = predict_with_artifacts(artifact_dir, split.X_test)
    best_loaded = mlflow.pyfunc.load_model(f"runs:/{best_run_id}/model")
    mlflow_out = best_loaded.predict(split.X_test)
    assert np.allclose(mlflow_out["failure_probability"].to_numpy(), v2_probas, atol=1e-12)
    assert np.array_equal(mlflow_out["failure_prediction"].to_numpy(), v2_preds)

    # Reproducibility & validation-only sorting check
    comp_1 = compare_candidate_runs(cfg, run_ids=list(result["candidate_run_ids"].values()))
    comp_2 = compare_candidate_runs(cfg, run_ids=list(result["candidate_run_ids"].values()))
    assert comp_1["val_pr_auc"].is_monotonic_decreasing
    pd.testing.assert_frame_equal(comp_1, comp_2)


def test_compare_candidate_runs_ranks_by_validation_pr_auc_ignoring_test_metrics(
    tmp_path: Path,
) -> None:
    """Verify candidate comparison strictly orders by val_pr_auc and never uses test metrics."""
    cfg = get_mlflow_config(
        tracking_db_path=tmp_path / "mlflow.db",
        artifact_root=tmp_path / "mlruns",
        experiment_name="forgecast-ranking-test",
        ensure_dirs=True,
    )
    configure_mlflow(cfg)

    runs_spec = [
        ("logistic-regression", "logistic_regression", 0.45, 0.99),
        ("catboost", "catboost", 0.82, 0.60),
        ("random-forest", "random_forest", 0.71, 0.88),
    ]
    created_ids: list[str] = []
    for run_name, model_key, val_pr, test_pr in runs_spec:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags({"model_key": model_key, "model_display_name": model_key})
            mlflow.log_metrics(
                {
                    "val_pr_auc": val_pr,
                    "val_roc_auc": 0.90,
                    "val_f1": val_pr,
                    "val_precision": val_pr,
                    "val_recall": val_pr,
                    "val_accuracy": 0.95,
                    "selected_threshold": 0.50,
                    "test_selected_pr_auc": test_pr,
                }
            )
            created_ids.append(run.info.run_id)

    ranked = compare_candidate_runs(cfg, run_ids=created_ids)
    assert list(ranked["run_name"]) == ["catboost", "random-forest", "logistic-regression"]
    assert list(ranked["val_pr_auc"]) == [0.82, 0.71, 0.45]
