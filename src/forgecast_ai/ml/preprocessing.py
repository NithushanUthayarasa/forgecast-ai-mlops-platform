"""Leak-free scikit-learn preprocessing pipelines for tabular and CatBoost models."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from forgecast_ai.ml.preparation import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)


def build_tabular_preprocessor(
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build a ColumnTransformer for scikit-learn models (LogisticRegression, RandomForest).

    Applies median imputation + standard scaling to numerical features and
    most-frequent imputation + one-hot encoding to categorical features.

    Args:
        numerical_features: List of numerical column names.
        categorical_features: List of categorical column names.

    Returns:
        Unfitted scikit-learn ColumnTransformer.
    """
    num_cols = list(numerical_features or SELECTED_NUMERICAL_FEATURES)
    cat_cols = list(categorical_features or SELECTED_CATEGORICAL_FEATURES)

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_catboost_preprocessor(
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build a ColumnTransformer tailored for CatBoost native categorical handling.

    Applies median imputation on numerical features and most-frequent imputation
    on categorical features while outputting a DataFrame so column names and string
    categories (e.g., ``Type``) are preserved cleanly for ``cat_features``.

    Args:
        numerical_features: List of numerical column names.
        categorical_features: List of categorical column names.

    Returns:
        Unfitted scikit-learn ColumnTransformer configured for pandas DataFrame output.
    """
    num_cols = list(numerical_features or SELECTED_NUMERICAL_FEATURES)
    cat_cols = list(categorical_features or SELECTED_CATEGORICAL_FEATURES)

    num_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    cat_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    transformer.set_output(transform="pandas")
    return transformer


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract output feature names from a fitted ColumnTransformer.

    Args:
        preprocessor: A fitted ColumnTransformer.

    Returns:
        List of output feature names.
    """
    return [str(name) for name in preprocessor.get_feature_names_out()]
