"""Windows-safe local MLflow configuration helpers for ForgeCast AI V3."""

from dataclasses import dataclass
from pathlib import Path

from forgecast_ai.data.loader import PROJECT_ROOT

DEFAULT_MLFLOW_DIR = PROJECT_ROOT / "artifacts" / "mlflow"
DEFAULT_TRACKING_DB_PATH = DEFAULT_MLFLOW_DIR / "mlflow.db"
DEFAULT_ARTIFACT_ROOT = DEFAULT_MLFLOW_DIR / "mlruns"
DEFAULT_EXPERIMENT_NAME = "forgecast-ai-predictive-maintenance"
DEFAULT_REGISTERED_MODEL_NAME = "forgecast-ai-failure-predictor"


@dataclass(frozen=True)
class MLflowConfig:
    """Resolved local MLflow tracking and artifact configuration."""

    mlflow_dir: Path
    tracking_db_path: Path
    artifact_root: Path
    tracking_uri: str
    artifact_uri: str
    experiment_name: str
    registered_model_name: str


def build_sqlite_tracking_uri(db_path: str | Path) -> str:
    """Build a Windows-safe SQLite tracking URI using forward slashes.

    Args:
        db_path: Filesystem path to the SQLite database file.

    Returns:
        SQLAlchemy-compatible ``sqlite:///...`` URI string.
    """
    resolved = Path(db_path).resolve()
    return f"sqlite:///{resolved.as_posix()}"


def build_artifact_uri(artifact_dir: str | Path) -> str:
    """Build a Windows-safe ``file:///`` URI for local MLflow artifact storage.

    Args:
        artifact_dir: Filesystem path to the artifact storage root directory.

    Returns:
        RFC-compliant ``file:///...`` URI string.
    """
    resolved = Path(artifact_dir).resolve()
    return resolved.as_uri()


def ensure_mlflow_directories(config: MLflowConfig) -> MLflowConfig:
    """Create local MLflow database parent and artifact directories if missing.

    Does not start any server or initialize MLflow experiments/runs.

    Args:
        config: MLflow configuration object.

    Returns:
        The same ``MLflowConfig`` instance after ensuring directories exist.
    """
    config.tracking_db_path.parent.mkdir(parents=True, exist_ok=True)
    config.artifact_root.mkdir(parents=True, exist_ok=True)
    return config


def get_mlflow_config(
    tracking_db_path: str | Path | None = None,
    artifact_root: str | Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
    ensure_dirs: bool = False,
) -> MLflowConfig:
    """Resolve local MLflow configuration with optional path overrides for tests.

    Args:
        tracking_db_path: Optional override path for the SQLite tracking database.
        artifact_root: Optional override path for local MLflow artifact storage.
        experiment_name: Name of the MLflow experiment.
        registered_model_name: Name of the registered model in the MLflow Registry.
        ensure_dirs: If True, create the tracking DB parent and artifact directories.

    Returns:
        Configured ``MLflowConfig`` instance with Windows-safe URIs.
    """
    resolved_db = (
        Path(tracking_db_path).resolve()
        if tracking_db_path is not None
        else DEFAULT_TRACKING_DB_PATH.resolve()
    )
    resolved_artifact_root = (
        Path(artifact_root).resolve()
        if artifact_root is not None
        else DEFAULT_ARTIFACT_ROOT.resolve()
    )

    config = MLflowConfig(
        mlflow_dir=resolved_db.parent,
        tracking_db_path=resolved_db,
        artifact_root=resolved_artifact_root,
        tracking_uri=build_sqlite_tracking_uri(resolved_db),
        artifact_uri=build_artifact_uri(resolved_artifact_root),
        experiment_name=experiment_name,
        registered_model_name=registered_model_name,
    )
    if ensure_dirs:
        ensure_mlflow_directories(config)
    return config
