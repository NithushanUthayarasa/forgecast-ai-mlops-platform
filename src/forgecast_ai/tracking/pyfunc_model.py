"""Threshold-aware MLflow PythonModel wrapper for ForgeCast AI."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd

from forgecast_ai.ml.artifacts import load_model_artifacts


class ForgeCastMaintenanceModel(mlflow.pyfunc.PythonModel):
    """MLflow PyFunc wrapper bundling preprocessing, estimator, feature order, and threshold.

    Attributes:
        preprocessor: Fitted preprocessing transformer (e.g., ``ColumnTransformer``).
        estimator: Trained binary classifier implementing ``predict_proba``.
        threshold: Decision threshold in ``[0.0, 1.0]`` applied to failure probability.
        feature_names: Ordered list of expected raw input feature names.
    """

    def __init__(
        self,
        preprocessor: Any,
        estimator: Any,
        threshold: float,
        feature_names: Sequence[str],
    ) -> None:
        """Initialize the threshold-aware MLflow PythonModel wrapper.

        Args:
            preprocessor: Fitted preprocessing pipeline implementing ``transform``.
            estimator: Trained binary classifier implementing ``predict_proba``.
            threshold: Decision threshold in ``[0.0, 1.0]``.
            feature_names: Expected input feature column names in exact order.

        Raises:
            ValueError: If ``threshold`` is outside ``[0.0, 1.0]`` or ``feature_names`` is empty.
            TypeError: If ``preprocessor`` lacks ``transform`` or ``estimator`` lacks ``predict_proba``.
        """
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise TypeError(f"threshold must be numeric, got {type(threshold).__name__}")
        numeric_threshold = float(threshold)
        if not (0.0 <= numeric_threshold <= 1.0):
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}")

        ordered_features = [str(col) for col in feature_names]
        if not ordered_features or len(set(ordered_features)) != len(ordered_features):
            raise ValueError("feature_names must be non-empty and contain unique column names.")

        if not hasattr(preprocessor, "transform"):
            raise TypeError("preprocessor must be a fitted transformer with a transform() method.")
        if not hasattr(estimator, "predict_proba"):
            raise TypeError("estimator must implement predict_proba().")

        self.preprocessor = preprocessor
        self.estimator = estimator
        self.threshold = numeric_threshold
        self.feature_names = ordered_features

    @classmethod
    def from_artifacts(cls, artifact_dir: str | Path) -> "ForgeCastMaintenanceModel":
        """Construct ``ForgeCastMaintenanceModel`` from a saved V2 artifact directory.

        Args:
            artifact_dir: Directory containing saved V2 artifacts (``model.joblib``,
                ``preprocessor.joblib``, ``threshold.json``, ``feature_names.json``).

        Returns:
            Initialized ``ForgeCastMaintenanceModel`` instance.
        """
        bundle = load_model_artifacts(artifact_dir)
        return cls(
            preprocessor=bundle["preprocessor"],
            estimator=bundle["model"],
            threshold=bundle["threshold"],
            feature_names=bundle["feature_names"]["raw_features"],
        )

    def _validate_and_order_input(self, model_input: Any) -> pd.DataFrame:
        """Validate raw DataFrame input and reorder columns to the expected feature order."""
        if not isinstance(model_input, pd.DataFrame):
            raise TypeError(
                f"Expected pandas DataFrame input, got {type(model_input).__name__}."
            )
        if model_input.empty:
            raise ValueError("Input DataFrame must contain at least one row.")

        missing_cols = [col for col in self.feature_names if col not in model_input.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")

        return model_input[self.feature_names].copy()

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Predict failure probabilities and binary failure flags from raw features.

        Applies the encapsulated fitted preprocessor without refitting, scores positive-class
        probabilities via ``predict_proba``, and applies ``self.threshold``.

        Args:
            context: MLflow ``PythonModelContext`` (unused; kept for PyFunc interface).
            model_input: Raw input DataFrame containing all required feature columns.
            params: Optional inference parameters (unused in V3).

        Returns:
            DataFrame with ``failure_probability`` (float64) and
            ``failure_prediction`` (int64) columns, indexed like ``model_input``.
        """
        X_ordered = self._validate_and_order_input(model_input)
        X_transformed = self.preprocessor.transform(X_ordered)

        probas = np.asarray(self.estimator.predict_proba(X_transformed)[:, 1], dtype=np.float64)
        predictions = (probas >= self.threshold).astype(np.int64)

        return pd.DataFrame(
            {
                "failure_probability": probas,
                "failure_prediction": predictions,
            },
            index=model_input.index,
        )
