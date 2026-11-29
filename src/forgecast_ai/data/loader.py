"""Read-only loader for the raw AI4I 2020 Predictive Maintenance dataset."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"

IDENTIFIER_COLUMNS = ["UDI", "Product ID"]
CATEGORICAL_FEATURES = ["Type"]
NUMERICAL_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def load_raw_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw AI4I 2020 CSV dataset without modifying the source file.

    Args:
        path: Optional path to the CSV file. Defaults to ``data/raw/ai4i2020.csv``.

    Returns:
        A pandas DataFrame containing the raw dataset.

    Raises:
        FileNotFoundError: If the dataset file does not exist at the resolved path.
    """
    resolved_path = Path(path) if path is not None else DEFAULT_RAW_DATA_PATH
    if not resolved_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {resolved_path}")
    return pd.read_csv(resolved_path)
