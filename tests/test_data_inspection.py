"""Unit and integration tests for ForgeCast AI V1 data inspection and EDA."""

from pathlib import Path
import pandas as pd
import pytest

from forgecast_ai.data import (
    FAILURE_MODE_COLUMNS,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    check_quality_issues,
    check_target_consistency,
    compute_eda_summary,
    generate_eda_figures,
    inspect_dataset,
    load_raw_dataset,
)


def test_load_raw_dataset_shape_and_columns() -> None:
    """Verify raw AI4I 2020 dataset loads with expected shape and columns."""
    df = load_raw_dataset()
    assert df.shape == (10000, 14)
    expected_cols = {
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    }
    assert set(df.columns) == expected_cols


def test_load_raw_dataset_missing_file(tmp_path: Path) -> None:
    """Verify FileNotFoundError is raised for a missing dataset path."""
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(tmp_path / "nonexistent.csv")


def test_check_quality_issues_on_raw_data() -> None:
    """Verify data quality checks run and detect zero missing/duplicate rows on raw data."""
    df = load_raw_dataset()
    quality = check_quality_issues(df)
    assert quality["total_missing"] == 0
    assert quality["exact_duplicate_rows"] == 0
    assert quality["identifier_checks"]["udi_unique"] is True
    assert quality["identifier_checks"]["product_id_unique"] is True
    assert quality["identifier_checks"]["product_id_type_prefix_mismatch_count"] == 0


def test_check_quality_issues_catches_synthetic_anomalies() -> None:
    """Verify quality checks detect missing values, duplicates, and domain anomalies."""
    sample = pd.DataFrame(
        {
            "UDI": [1, 1],
            "Product ID": ["L001", "M002"],
            "Type": ["M", "M"],
            "Air temperature [K]": [300.0, 300.0],
            "Process temperature [K]": [299.0, 310.0],
            "Rotational speed [rpm]": [1500, 0],
            "Torque [Nm]": [40.0, -5.0],
            "Tool wear [min]": [10, 20],
            "Machine failure": [0, 1],
            "TWF": [0, 0],
            "HDF": [0, 0],
            "PWF": [0, 0],
            "OSF": [0, 0],
            "RNF": [0, 0],
        }
    )
    quality = check_quality_issues(sample)
    assert quality["identifier_checks"]["udi_unique"] is False
    assert quality["identifier_checks"]["product_id_type_prefix_mismatch_count"] == 1
    assert quality["domain_anomalies"]["Process temp <= Air temp"] == 1
    assert quality["domain_anomalies"]["Rotational speed [rpm] <= 0"] == 1
    assert quality["domain_anomalies"]["Torque [Nm] < 0"] == 1


def test_check_target_consistency() -> None:
    """Verify target consistency check returns valid structure and counts."""
    df = load_raw_dataset()
    consistency = check_target_consistency(df)
    assert sum(consistency["target_counts"].values()) == 10000
    assert set(consistency["failure_mode_counts"].keys()) == set(FAILURE_MODE_COLUMNS)
    assert consistency["failure_without_mode_count"] >= 0
    assert consistency["mode_without_failure_count"] >= 0


def test_inspect_and_eda_summary() -> None:
    """Verify inspect_dataset and compute_eda_summary return expected keys."""
    df = load_raw_dataset()
    inspection = inspect_dataset(df)
    assert inspection["shape"] == {"rows": 10000, "columns": 14}
    assert inspection["target_column"] == TARGET_COLUMN
    assert inspection["numerical_columns"] == NUMERICAL_FEATURES

    eda = compute_eda_summary(df)
    assert eda["total_rows"] == 10000
    assert eda["non_failure_count"] + eda["failure_count"] == 10000
    assert set(eda["failure_by_type"].keys()) == {"L", "M", "H"}


def test_generate_eda_figures(tmp_path: Path) -> None:
    """Verify EDA figure generation writes expected PNG files."""
    df = load_raw_dataset().head(200)
    saved = generate_eda_figures(df, tmp_path)
    assert len(saved) == 6
    for fig_path in saved:
        assert fig_path.exists()
        assert fig_path.stat().st_size > 0
