"""Tests for ForgeCast AI V3 Phase 4: MLflow Model Registry, Aliases, Promotion & Rollback."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

import mlflow
from mlflow import MlflowClient

from forgecast_ai.data.loader import load_raw_dataset
from forgecast_ai.ml.preparation import prepare_features_and_target, split_dataset
from forgecast_ai.tracking import (
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
    DEFAULT_REGISTERED_MODEL_NAME,
    assign_candidate_alias,
    get_alias_info,
    get_mlflow_config,
    get_model_version_details,
    list_registered_versions,
    load_registered_model,
    promote_to_champion,
    register_candidate_run,
    rollback_champion,
)
from forgecast_ai.tracking.pipeline import run_v3_tracking_pipeline
from forgecast_ai.tracking.registry_cli import main as registry_cli_main


@pytest.fixture(autouse=True)
def restore_mlflow_state():
    """Ensure global MLflow tracking URI and active runs do not leak across tests."""
    original_uri = mlflow.get_tracking_uri()
    try:
        yield
    finally:
        if mlflow.active_run() is not None:
            mlflow.end_run()
        mlflow.set_tracking_uri(original_uri)


@pytest.fixture
def isolated_tracked_runs(tmp_path: Path) -> dict:
    """Run the V3 tracking pipeline in an isolated tmp_path SQLite MLflow DB."""
    df = load_raw_dataset()
    pos = df[df["Machine failure"] == 1].head(45)
    neg = df[df["Machine failure"] == 0].head(255)
    sample_df = (
        pd.concat([pos, neg], axis=0)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    sample_csv = tmp_path / "sample_ai4i2020.csv"
    sample_df.to_csv(sample_csv, index=False)

    cfg = get_mlflow_config(
        tracking_db_path=tmp_path / "mlflow.db",
        artifact_root=tmp_path / "mlruns",
        experiment_name="forgecast-phase4-registry-test",
        registered_model_name=DEFAULT_REGISTERED_MODEL_NAME,
        ensure_dirs=True,
    )
    reports_dir = tmp_path / "reports"
    result = run_v3_tracking_pipeline(
        raw_data_path=sample_csv,
        config=cfg,
        artifact_dir=tmp_path / "artifacts_v2",
        reports_dir=reports_dir,
        comparison_csv_path=reports_dir / "mlflow_run_comparison.csv",
        random_state=42,
        fast_mode=True,
    )

    X, y, _ = prepare_features_and_target(sample_df)
    split = split_dataset(X, y, random_state=42)
    return {
        "config": cfg,
        "result": result,
        "X_test": split.X_test,
    }


def test_register_model_metadata_and_no_auto_promotion(isolated_tracked_runs: dict) -> None:
    """Verify registration populates metadata/descriptions without promoting to champion."""
    cfg = isolated_tracked_runs["config"]
    result = isolated_tracked_runs["result"]
    catboost_run_id = result["candidate_run_ids"]["catboost"]

    # Candidate selection itself must not register or promote anything
    assert result["best_validation_candidate"]["promoted"] is False
    assert MlflowClient(tracking_uri=cfg.tracking_uri).search_registered_models() == []

    v1 = register_candidate_run(cfg, run_id=catboost_run_id, assign_candidate_alias=False)
    assert v1["model_name"] == DEFAULT_REGISTERED_MODEL_NAME
    assert v1["version"] == "1"
    assert v1["run_id"] == catboost_run_id
    assert v1["tags"]["model_key"] == "catboost"
    assert v1["tags"]["source_run_id"] == catboost_run_id
    assert "val_pr_auc" in v1["tags"]
    assert "val_roc_auc" in v1["tags"]
    assert "val_f1" in v1["tags"]
    assert "selected_threshold" in v1["tags"]
    assert "registered_at_utc" in v1["tags"]
    assert "CatBoost" in v1["description"]
    assert v1["aliases"] == []

    # Neither candidate nor champion alias is assigned automatically
    assert get_alias_info(cfg, CANDIDATE_ALIAS) is None
    assert get_alias_info(cfg, CHAMPION_ALIAS) is None


def test_candidate_alias_and_explicit_approval_for_champion(isolated_tracked_runs: dict) -> None:
    """Verify candidate alias assignment and explicit approval requirement for champion."""
    cfg = isolated_tracked_runs["config"]
    result = isolated_tracked_runs["result"]
    catboost_run_id = result["candidate_run_ids"]["catboost"]

    v1 = register_candidate_run(cfg, run_id=catboost_run_id, assign_candidate_alias=False)
    v1_with_candidate = assign_candidate_alias(cfg, version=v1["version"])
    assert CANDIDATE_ALIAS in v1_with_candidate["aliases"]
    assert get_alias_info(cfg, CANDIDATE_ALIAS)["version"] == "1"
    assert get_alias_info(cfg, CHAMPION_ALIAS) is None

    # Attempting to promote without explicit approval must fail
    with pytest.raises(PermissionError, match="Explicit approval"):
        promote_to_champion(cfg, version="1", approved=False)
    assert get_alias_info(cfg, CHAMPION_ALIAS) is None

    # Explicit approval assigns champion alias and loads matching PyFunc model
    promo = promote_to_champion(
        cfg,
        version="1",
        approved=True,
        approval_note="Approved CatBoost V3 Phase 4 champion",
    )
    assert promo["promoted_version"] == "1"
    assert promo["previous_champion_version"] is None
    assert get_alias_info(cfg, CHAMPION_ALIAS)["version"] == "1"

    X_test = isolated_tracked_runs["X_test"]
    loaded_by_alias = load_registered_model(cfg, alias=CHAMPION_ALIAS)
    loaded_by_run = mlflow.pyfunc.load_model(f"runs:/{catboost_run_id}/model")

    out_alias = loaded_by_alias.predict(X_test)
    out_run = loaded_by_run.predict(X_test)
    assert np.allclose(out_alias["failure_probability"], out_run["failure_probability"], atol=1e-12)
    assert np.array_equal(out_alias["failure_prediction"], out_run["failure_prediction"])


def test_champion_replacement_records_previous_and_supports_rollback(
    isolated_tracked_runs: dict,
) -> None:
    """Verify champion replacement tracks previous version and rollback restores alias cleanly."""
    cfg = isolated_tracked_runs["config"]
    result = isolated_tracked_runs["result"]
    catboost_run_id = result["candidate_run_ids"]["catboost"]
    rf_run_id = result["candidate_run_ids"]["random_forest"]

    v1 = register_candidate_run(cfg, run_id=catboost_run_id, assign_candidate_alias=True)
    promote_to_champion(cfg, version=v1["version"], approved=True)

    v2 = register_candidate_run(cfg, run_id=rf_run_id, assign_candidate_alias=True)
    assert v2["version"] == "2"
    assert get_alias_info(cfg, CANDIDATE_ALIAS)["version"] == "2"
    # Registering/assigning candidate must NOT replace champion v1
    assert get_alias_info(cfg, CHAMPION_ALIAS)["version"] == "1"

    promo_v2 = promote_to_champion(cfg, version="2", approved=True)
    assert promo_v2["promoted_version"] == "2"
    assert promo_v2["previous_champion_version"] == "1"
    assert get_alias_info(cfg, CHAMPION_ALIAS)["version"] == "2"

    v1_after = get_model_version_details(cfg, "1")
    v2_after = get_model_version_details(cfg, "2")
    assert v1_after["tags"]["lifecycle_status"] == "previous_champion"
    assert v1_after["tags"]["superseded_by_version"] == "2"
    assert v2_after["tags"]["previous_champion_version"] == "1"

    # Rollback requires explicit approval
    with pytest.raises(PermissionError, match="Explicit approval"):
        rollback_champion(cfg, target_version="1", approved=False)
    assert get_alias_info(cfg, CHAMPION_ALIAS)["version"] == "2"

    rb = rollback_champion(
        cfg,
        target_version="1",
        approved=True,
        reason="Restore CatBoost v1 champion",
    )
    assert rb["restored_version"] == "1"
    assert rb["rolled_back_from_version"] == "2"
    assert get_alias_info(cfg, CHAMPION_ALIAS)["version"] == "1"

    v1_restored = get_model_version_details(cfg, "1")
    v2_rolled = get_model_version_details(cfg, "2")
    assert v1_restored["tags"]["rollback_from_version"] == "2"
    assert v1_restored["tags"]["rollback_reason"] == "Restore CatBoost v1 champion"
    assert v2_rolled["tags"]["lifecycle_status"] == "rolled_back"
    assert v2_rolled["tags"]["rolled_back_to_version"] == "1"

    versions = list_registered_versions(cfg)
    assert [v["version"] for v in versions] == ["1", "2"]


def test_invalid_versions_and_registry_cli_workflow(isolated_tracked_runs: dict) -> None:
    """Verify invalid version/run errors and end-to-end registry CLI approval enforcement."""
    cfg = isolated_tracked_runs["config"]
    run_id = isolated_tracked_runs["result"]["candidate_run_ids"]["catboost"]

    with pytest.raises(ValueError, match="was not found"):
        register_candidate_run(cfg, run_id="nonexistent_run_id")

    for bad_ver in ("0", "-1", "abc", "999"):
        with pytest.raises(ValueError):
            get_model_version_details(cfg, bad_ver)
        with pytest.raises(ValueError):
            assign_candidate_alias(cfg, bad_ver)
        with pytest.raises(ValueError):
            promote_to_champion(cfg, bad_ver, approved=True)

    db_arg = str(cfg.tracking_db_path)
    art_arg = str(cfg.artifact_root)

    # CLI register + assign-candidate
    assert (
        registry_cli_main(
            [
                "--tracking-db",
                db_arg,
                "--artifact-root",
                art_arg,
                "register",
                "--run-id",
                run_id,
                "--assign-candidate",
            ]
        )
        == 0
    )
    assert get_alias_info(cfg, CANDIDATE_ALIAS)["version"] == "1"

    # CLI promote without --approve must return non-zero and leave champion unset
    assert (
        registry_cli_main(
            ["--tracking-db", db_arg, "--artifact-root", art_arg, "promote", "--version", "1"]
        )
        == 1
    )
    assert get_alias_info(cfg, CHAMPION_ALIAS) is None

    # CLI promote with --approve succeeds
    assert (
        registry_cli_main(
            [
                "--tracking-db",
                db_arg,
                "--artifact-root",
                art_arg,
                "promote",
                "--version",
                "1",
                "--approve",
            ]
        )
        == 0
    )
    assert get_alias_info(cfg, CHAMPION_ALIAS)["version"] == "1"
    assert (
        registry_cli_main(
            ["--tracking-db", db_arg, "--artifact-root", art_arg, "list-versions"]
        )
        == 0
    )
    assert (
        registry_cli_main(
            ["--tracking-db", db_arg, "--artifact-root", art_arg, "alias-info", "--alias", "champion"]
        )
        == 0
    )


def test_real_local_mlflow_db_has_no_accidental_registrations() -> None:
    """Verify running isolated tests never registers models in the real local MLflow DB."""
    default_cfg = get_mlflow_config(ensure_dirs=False)
    if not default_cfg.tracking_db_path.exists():
        pytest.skip("Real local artifacts/mlflow/mlflow.db does not exist yet.")
    client = MlflowClient(tracking_uri=default_cfg.tracking_uri)
    assert client.search_registered_models() == []
