"""Data preparation, leakage prevention, and stratified splitting for V2 ML."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from forgecast_ai.data.loader import (
    CATEGORICAL_FEATURES,
    FAILURE_MODE_COLUMNS,
    IDENTIFIER_COLUMNS,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)

EXCLUDED_IDENTIFIER_COLUMNS = list(IDENTIFIER_COLUMNS)
EXCLUDED_LEAKAGE_COLUMNS = list(FAILURE_MODE_COLUMNS)
SELECTED_CATEGORICAL_FEATURES = list(CATEGORICAL_FEATURES)
SELECTED_NUMERICAL_FEATURES = list(NUMERICAL_FEATURES)
SELECTED_FEATURE_COLUMNS = SELECTED_CATEGORICAL_FEATURES + SELECTED_NUMERICAL_FEATURES


@dataclass
class DatasetSplit:
    """Container for stratified train, validation, and test splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    split_summary: dict[str, Any]


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Select leak-free predictive features and binary target from raw dataset.

    Explicitly excludes identifier columns (``UDI``, ``Product ID``) and
    post-failure sub-labels (``TWF``, ``HDF``, ``PWF``, ``OSF``, ``RNF``).

    Args:
        df: Raw AI4I 2020 DataFrame.

    Returns:
        Tuple of ``(X, y, feature_selection_report)``.

    Raises:
        ValueError: If required feature or target columns are missing.
    """
    required_cols = set(SELECTED_FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    X = df[SELECTED_FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    # Defense-in-depth check: ensure no excluded column leaked into X
    forbidden = set(EXCLUDED_IDENTIFIER_COLUMNS) | set(EXCLUDED_LEAKAGE_COLUMNS) | {TARGET_COLUMN}
    leaked = sorted(set(X.columns) & forbidden)
    if leaked:
        raise ValueError(f"Forbidden leakage/identifier columns found in features: {leaked}")

    report: dict[str, Any] = {
        "target_column": TARGET_COLUMN,
        "selected_features": list(X.columns),
        "categorical_features": list(SELECTED_CATEGORICAL_FEATURES),
        "numerical_features": list(SELECTED_NUMERICAL_FEATURES),
        "excluded_identifiers": [c for c in EXCLUDED_IDENTIFIER_COLUMNS if c in df.columns],
        "excluded_leakage_columns": [c for c in EXCLUDED_LEAKAGE_COLUMNS if c in df.columns],
        "row_count": int(len(X)),
        "positive_count": int(y.sum()),
        "positive_rate": round(float(y.mean()), 6),
    }
    return X, y, report


def _summarize_split(name: str, y_split: pd.Series) -> dict[str, Any]:
    return {
        "rows": int(len(y_split)),
        "positives": int(y_split.sum()),
        "negatives": int((y_split == 0).sum()),
        "positive_rate": round(float(y_split.mean()), 6),
    }


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> DatasetSplit:
    """Create a reproducible stratified train/validation/test split.

    Args:
        X: Feature DataFrame.
        y: Binary target Series.
        train_size: Fraction for training split.
        val_size: Fraction for validation split.
        test_size: Fraction for held-out test split.
        random_state: Random seed for deterministic splitting.

    Returns:
        DatasetSplit containing feature/target splits and class-balance metadata.

    Raises:
        ValueError: If split fractions do not sum to 1.0 or are non-positive.
    """
    if min(train_size, val_size, test_size) <= 0:
        raise ValueError("All split proportions must be positive.")
    if abs((train_size + val_size + test_size) - 1.0) > 1e-6:
        raise ValueError("train_size + val_size + test_size must equal 1.0.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=train_size,
        stratify=y,
        random_state=random_state,
    )

    relative_test_size = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=random_state,
    )

    split_summary: dict[str, Any] = {
        "random_state": random_state,
        "proportions": {"train": train_size, "val": val_size, "test": test_size},
        "train": _summarize_split("train", y_train),
        "val": _summarize_split("val", y_val),
        "test": _summarize_split("test", y_test),
    }

    return DatasetSplit(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        split_summary=split_summary,
    )
