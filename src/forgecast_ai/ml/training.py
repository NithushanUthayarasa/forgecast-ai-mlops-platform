"""Candidate model definitions and training routines for ForgeCast AI V2."""

from dataclasses import dataclass
from typing import Any

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from forgecast_ai.ml.preparation import SELECTED_CATEGORICAL_FEATURES
from forgecast_ai.ml.preprocessing import (
    build_catboost_preprocessor,
    build_tabular_preprocessor,
    get_transformed_feature_names,
)


@dataclass
class TrainedCandidate:
    """Bundle holding a trained candidate model and its training-fitted preprocessor."""

    name: str
    display_name: str
    estimator: Any
    preprocessor: ColumnTransformer
    feature_names: list[str]
    imbalance_strategy: str
    params: dict[str, Any]


def predict_failure_probabilities(candidate: TrainedCandidate, X: pd.DataFrame) -> np.ndarray:
    """Transform features with the candidate's fitted preprocessor and predict failure probabilities.

    Args:
        candidate: Trained candidate bundle.
        X: Raw feature DataFrame (containing selected predictive columns).

    Returns:
        1D NumPy array of predicted probabilities for ``Machine failure == 1``.
    """
    X_transformed = candidate.preprocessor.transform(X)
    return np.asarray(candidate.estimator.predict_proba(X_transformed)[:, 1], dtype=float)


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> TrainedCandidate:
    """Train balanced Logistic Regression baseline model using only training data."""
    preprocessor = build_tabular_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)

    params = {
        "class_weight": "balanced",
        "max_iter": 1000,
        "random_state": random_state,
    }
    model = LogisticRegression(**params)
    model.fit(X_train_t, y_train)

    return TrainedCandidate(
        name="logistic_regression",
        display_name="Logistic Regression",
        estimator=model,
        preprocessor=preprocessor,
        feature_names=get_transformed_feature_names(preprocessor),
        imbalance_strategy="class_weight='balanced'",
        params=params,
    )


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    n_estimators: int = 300,
) -> TrainedCandidate:
    """Train balanced Random Forest Classifier using only training data."""
    preprocessor = build_tabular_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)

    params = {
        "n_estimators": n_estimators,
        "class_weight": "balanced",
        "random_state": random_state,
        "n_jobs": -1,
    }
    model = RandomForestClassifier(**params)
    model.fit(X_train_t, y_train)

    return TrainedCandidate(
        name="random_forest",
        display_name="Random Forest",
        estimator=model,
        preprocessor=preprocessor,
        feature_names=get_transformed_feature_names(preprocessor),
        imbalance_strategy="class_weight='balanced'",
        params=params,
    )


def train_catboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    iterations: int = 500,
) -> TrainedCandidate:
    """Train CatBoost Classifier with native categorical handling and balanced class weights."""
    preprocessor = build_catboost_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)

    params = {
        "iterations": iterations,
        "learning_rate": 0.05,
        "depth": 6,
        "auto_class_weights": "Balanced",
        "cat_features": list(SELECTED_CATEGORICAL_FEATURES),
        "eval_metric": "PRAUC",
        "random_seed": random_state,
        "verbose": 0,
        "allow_writing_files": False,
    }
    model = CatBoostClassifier(**params)
    model.fit(X_train_t, y_train)

    return TrainedCandidate(
        name="catboost",
        display_name="CatBoost",
        estimator=model,
        preprocessor=preprocessor,
        feature_names=get_transformed_feature_names(preprocessor),
        imbalance_strategy="auto_class_weights='Balanced'",
        params=params,
    )


def train_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    fast_mode: bool = False,
) -> dict[str, TrainedCandidate]:
    """Train all V2 candidate models strictly on the training split.

    Args:
        X_train: Training feature DataFrame.
        y_train: Training binary target Series.
        random_state: Deterministic random seed.
        fast_mode: Use smaller tree counts/iterations (intended for fast unit tests).

    Returns:
        Dictionary mapping candidate model name to ``TrainedCandidate``.
    """
    rf_trees = 30 if fast_mode else 300
    cb_iters = 40 if fast_mode else 500

    candidates = [
        train_logistic_regression(X_train, y_train, random_state=random_state),
        train_random_forest(X_train, y_train, random_state=random_state, n_estimators=rf_trees),
        train_catboost(X_train, y_train, random_state=random_state, iterations=cb_iters),
    ]
    return {c.name: c for c in candidates}
