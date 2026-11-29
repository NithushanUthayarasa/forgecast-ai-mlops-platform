"""Data loading, inspection, quality analysis, and EDA utilities."""

from forgecast_ai.data.eda import compute_eda_summary, generate_eda_figures
from forgecast_ai.data.inspection import (
    check_quality_issues,
    check_target_consistency,
    inspect_dataset,
)
from forgecast_ai.data.loader import (
    CATEGORICAL_FEATURES,
    DEFAULT_RAW_DATA_PATH,
    FAILURE_MODE_COLUMNS,
    IDENTIFIER_COLUMNS,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    load_raw_dataset,
)

__all__ = [
    "DEFAULT_RAW_DATA_PATH",
    "IDENTIFIER_COLUMNS",
    "CATEGORICAL_FEATURES",
    "NUMERICAL_FEATURES",
    "TARGET_COLUMN",
    "FAILURE_MODE_COLUMNS",
    "load_raw_dataset",
    "inspect_dataset",
    "check_target_consistency",
    "check_quality_issues",
    "compute_eda_summary",
    "generate_eda_figures",
]
