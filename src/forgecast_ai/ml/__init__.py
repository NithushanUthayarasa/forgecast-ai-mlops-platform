"""ForgeCast AI V2 Machine Learning Training Pipeline package."""

from forgecast_ai.ml.artifacts import (
    load_model_artifacts,
    predict_with_artifacts,
    save_model_artifacts,
)
from forgecast_ai.ml.evaluation import (
    compare_models_on_validation,
    evaluate_binary_classifier,
    generate_ml_plots,
    save_comparison_results,
    select_best_model,
)
from forgecast_ai.ml.preparation import (
    EXCLUDED_IDENTIFIER_COLUMNS,
    EXCLUDED_LEAKAGE_COLUMNS,
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_FEATURE_COLUMNS,
    SELECTED_NUMERICAL_FEATURES,
    DatasetSplit,
    prepare_features_and_target,
    split_dataset,
)
from forgecast_ai.ml.preprocessing import (
    build_catboost_preprocessor,
    build_tabular_preprocessor,
    get_transformed_feature_names,
)
from forgecast_ai.ml.threshold import analyze_thresholds, select_optimal_threshold
from forgecast_ai.ml.training import (
    TrainedCandidate,
    predict_failure_probabilities,
    train_candidate_models,
    train_catboost,
    train_logistic_regression,
    train_random_forest,
)

__all__ = [
    "EXCLUDED_IDENTIFIER_COLUMNS",
    "EXCLUDED_LEAKAGE_COLUMNS",
    "SELECTED_CATEGORICAL_FEATURES",
    "SELECTED_NUMERICAL_FEATURES",
    "SELECTED_FEATURE_COLUMNS",
    "DatasetSplit",
    "prepare_features_and_target",
    "split_dataset",
    "build_tabular_preprocessor",
    "build_catboost_preprocessor",
    "get_transformed_feature_names",
    "TrainedCandidate",
    "predict_failure_probabilities",
    "train_logistic_regression",
    "train_random_forest",
    "train_catboost",
    "train_candidate_models",
    "evaluate_binary_classifier",
    "compare_models_on_validation",
    "select_best_model",
    "save_comparison_results",
    "generate_ml_plots",
    "analyze_thresholds",
    "select_optimal_threshold",
    "save_model_artifacts",
    "load_model_artifacts",
    "predict_with_artifacts",
]
