"""Dataset inspection and data quality analysis for AI4I 2020."""

from typing import Any
import pandas as pd

from forgecast_ai.data.loader import (
    CATEGORICAL_FEATURES,
    FAILURE_MODE_COLUMNS,
    IDENTIFIER_COLUMNS,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)


def check_target_consistency(df: pd.DataFrame) -> dict[str, Any]:
    """Check consistency between ``Machine failure`` and the five failure mode flags.

    Args:
        df: Input DataFrame containing target and failure mode columns.

    Returns:
        Dictionary summarizing target counts, failure mode counts, and discrepancies.
    """
    present_modes = [col for col in FAILURE_MODE_COLUMNS if col in df.columns]
    if TARGET_COLUMN not in df.columns or not present_modes:
        return {"error": "Missing target or failure mode columns."}

    mode_sum = df[present_modes].sum(axis=1)
    machine_failure = df[TARGET_COLUMN]

    failure_without_mode = int(((machine_failure == 1) & (mode_sum == 0)).sum())
    mode_without_failure = int(((machine_failure == 0) & (mode_sum > 0)).sum())
    multi_mode_failures = int((mode_sum > 1).sum())

    mode_counts = {col: int(df[col].sum()) for col in present_modes}
    target_counts = {int(k): int(v) for k, v in machine_failure.value_counts().sort_index().items()}

    return {
        "target_counts": target_counts,
        "failure_rate": float(machine_failure.mean()),
        "failure_mode_counts": mode_counts,
        "failure_without_mode_count": failure_without_mode,
        "mode_without_failure_count": mode_without_failure,
        "multi_mode_row_count": multi_mode_failures,
    }


def check_quality_issues(df: pd.DataFrame) -> dict[str, Any]:
    """Run data quality checks on identifiers, missingness, duplicates, and ranges.

    Args:
        df: Input DataFrame to validate.

    Returns:
        Dictionary of quality check results.
    """
    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(df.isna().sum().sum())
    exact_duplicates = int(df.duplicated().sum())

    id_checks: dict[str, Any] = {}
    if "UDI" in df.columns:
        id_checks["udi_unique"] = bool(df["UDI"].is_unique)
        id_checks["udi_monotonic_increasing"] = bool(df["UDI"].is_monotonic_increasing)
    if "Product ID" in df.columns:
        id_checks["product_id_unique"] = bool(df["Product ID"].is_unique)
        if "Type" in df.columns:
            prefix_mismatch = int((df["Product ID"].astype(str).str[0] != df["Type"].astype(str)).sum())
            id_checks["product_id_type_prefix_mismatch_count"] = prefix_mismatch

    domain_anomalies: dict[str, int] = {}
    positive_cols = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]"]
    for col in positive_cols:
        if col in df.columns:
            domain_anomalies[f"{col} <= 0"] = int((df[col] <= 0).sum())

    non_negative_cols = ["Torque [Nm]", "Tool wear [min]"]
    for col in non_negative_cols:
        if col in df.columns:
            domain_anomalies[f"{col} < 0"] = int((df[col] < 0).sum())

    if "Process temperature [K]" in df.columns and "Air temperature [K]" in df.columns:
        domain_anomalies["Process temp <= Air temp"] = int(
            (df["Process temperature [K]"] <= df["Air temperature [K]"]).sum()
        )

    binary_cols = [col for col in [TARGET_COLUMN, *FAILURE_MODE_COLUMNS] if col in df.columns]
    non_binary_counts = {
        col: int((~df[col].isin([0, 1])).sum()) for col in binary_cols
    }

    return {
        "total_missing": total_missing,
        "missing_by_column": missing_by_col,
        "exact_duplicate_rows": exact_duplicates,
        "identifier_checks": id_checks,
        "domain_anomalies": domain_anomalies,
        "non_binary_flag_counts": non_binary_counts,
    }


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Produce a comprehensive structural and statistical inspection summary.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary containing shape, schema, summary statistics, quality, and target checks.
    """
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    present_num = [col for col in NUMERICAL_FEATURES if col in df.columns]
    num_summary = df[present_num].describe().round(4).to_dict() if present_num else {}

    categorical_summary: dict[str, dict[str, int]] = {}
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            categorical_summary[col] = {
                str(k): int(v) for k, v in df[col].value_counts(dropna=False).items()
            }

    return {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": dtypes,
        "identifier_columns": [c for c in IDENTIFIER_COLUMNS if c in df.columns],
        "categorical_columns": [c for c in CATEGORICAL_FEATURES if c in df.columns],
        "numerical_columns": present_num,
        "target_column": TARGET_COLUMN if TARGET_COLUMN in df.columns else None,
        "failure_mode_columns": [c for c in FAILURE_MODE_COLUMNS if c in df.columns],
        "numerical_summary": num_summary,
        "categorical_summary": categorical_summary,
        "quality": check_quality_issues(df),
        "target_consistency": check_target_consistency(df),
    }
