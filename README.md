# ForgeCast AI

**ForgeCast AI** is a Machine Learning Engineering project for industrial predictive maintenance, built iteratively across versions V1–V10.

## Project Overview & Objective

The objective of **ForgeCast AI** is to build a reliable, production-grade predictive maintenance system using the **AI4I 2020 Predictive Maintenance Dataset**.

### V1 Scope (Completed)
**V1: Data Foundation & Exploratory Data Analysis** establishes the project foundation without training machine learning models:
- Clean, modular Python package layout (`src/forgecast_ai/data/`)
- Read-only raw dataset management (`data/raw/ai4i2020.csv`)
- Reusable dataset inspection, data quality validation, and EDA utilities
- Exploratory Jupyter notebook (`notebooks/01_eda_ai4i2020.ipynb`)
- Publication-ready EDA visualizations (`docs/eda/figures/`)
- Automated Pytest suite for data loading, quality checks, and EDA generation
- Comprehensive V1 documentation ([docs/v1_data_and_eda_report.md](docs/v1_data_and_eda_report.md))

### V2 Scope (Completed)
**V2: Machine Learning Training Pipeline** adds a modular, leak-free, reproducible ML training pipeline (`src/forgecast_ai/ml/`):
- Explicit feature selection and target-leakage prevention (`UDI`, `Product ID`, and `TWF`/`HDF`/`PWF`/`OSF`/`RNF` excluded)
- Deterministic stratified 70% / 15% / 15% train/validation/test splitting (`random_state=42`)
- Leak-free scikit-learn `ColumnTransformer` preprocessing fitted strictly on training data
- Class-imbalance-aware candidate training: **Logistic Regression**, **Random Forest**, and **CatBoost**
- Validation-only model comparison (`Precision`, `Recall`, `F1-score`, `PR-AUC`, `ROC-AUC`) and threshold optimization (`0.05`–`0.95`)
- Single unbiased evaluation on the held-out test set
- Reproducible model artifact persistence (`artifacts/v2/`), comparison tables (`docs/ml/`), diagnostic plots (`docs/ml/figures/`), and automated ML tests
- Comprehensive V2 documentation ([docs/v2_ml_training_report.md](docs/v2_ml_training_report.md))

### V3 Scope (Completed)
**V3: MLflow Experiment Tracking & Model Versioning** integrates local SQLite MLflow tracking and Model Registry (`src/forgecast_ai/tracking/`) while keeping V1 and V2 fully standalone:
- Windows-safe SQLite backend (`artifacts/mlflow/mlflow.db`) and local artifact store (`artifacts/mlflow/mlruns/`)
- Threshold-aware `ForgeCastMaintenanceModel` (`mlflow.pyfunc.PythonModel`) bundling preprocessing, estimator, feature order, and decision threshold
- Separate MLflow candidate runs (`logistic-regression`, `random-forest`, `catboost`) logging params, train/validation metrics, PyFunc models, and V2 reports/plots
- Validation-PR-AUC-ranked MLflow run comparison (`docs/ml/mlflow_run_comparison.csv`) without automatic registry promotion
- MLflow Model Registry (`forgecast-ai-failure-predictor`) with version metadata, modern `candidate` / `champion` aliases, explicit approval-gated champion promotion, and rollback support

## Technology Stack (V1–V3)

- **Language:** Python 3.12
- **Data & Numerics:** `pandas`, `numpy`, `scipy`
- **Machine Learning:** `scikit-learn`, `catboost`, `joblib`
- **Experiment Tracking:** `mlflow` (`>=3.0,<4.0`, local SQLite backend)
- **Visualization:** `matplotlib`, `seaborn`
- **Notebooks:** `jupyter`, `ipykernel`, `nbformat`
- **Testing:** `pytest`

## Dataset Source

- **Name:** AI4I 2020 Predictive Maintenance Dataset
- **Official Source:** [UCI Machine Learning Repository — Dataset 601](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Local Location:** `data/raw/ai4i2020.csv` (10,000 rows, 14 columns; excluded from Git via `.gitignore`)

## Project Structure

```text
forgecast-ai/
│
├── artifacts/
│   ├── v2/                   # Local reproducible V2 model artifacts (gitignored)
│   └── mlflow/               # Local MLflow SQLite DB & artifacts (gitignored)
│
├── data/
│   ├── raw/                  # Immutable original dataset (ai4i2020.csv, gitignored)
│   ├── processed/            # Reserved for future processed datasets
│   └── reference/            # Reserved for future reference artifacts
│
├── notebooks/
│   └── 01_eda_ai4i2020.ipynb # V1 Exploratory Data Analysis notebook
│
├── src/
│   └── forgecast_ai/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── loader.py     # Read-only dataset loader and schema constants
│       │   ├── inspection.py # Dataset inspection and data quality checks
│       │   ├── eda.py        # EDA summary statistics and figure generation
│       │   └── run_eda.py    # CLI entrypoint to run inspection and generate figures
│       └── ml/
│           ├── __init__.py
│           ├── preparation.py    # Feature selection, leakage exclusion, stratified split
│           ├── preprocessing.py  # Leak-free ColumnTransformer pipelines
│           ├── training.py       # Logistic Regression, Random Forest, CatBoost trainers
│           ├── evaluation.py     # Metrics, model comparison, and V2 diagnostic plots
│           ├── threshold.py      # Validation threshold sweep and selection
│           ├── artifacts.py      # Model/preprocessor/metadata serialization & loading
│           └── pipeline.py       # End-to-end V2 training CLI entrypoint
│       └── tracking/
│           ├── __init__.py
│           ├── config.py         # Windows-safe local MLflow SQLite & artifact URI helpers
│           ├── pyfunc_model.py   # Threshold-aware ForgeCastMaintenanceModel PyFunc wrapper
│           ├── tracker.py        # Candidate run logging and validation-ranked comparison
│           ├── pipeline.py       # Integrated V3 MLflow tracking CLI entrypoint
│           ├── registry.py       # Model registration, metadata, aliases, promotion & rollback
│           └── registry_cli.py   # CLI entrypoint for Model Registry lifecycle operations
│
├── tests/
│   ├── test_data_inspection.py   # V1 tests
│   ├── test_ml_pipeline.py       # V2 tests
│   ├── test_mlflow_tracking.py   # V3 tracking & PyFunc tests
│   └── test_mlflow_registry.py   # V3 Model Registry lifecycle tests
│
├── docs/
│   ├── v1_data_and_eda_report.md
│   ├── v2_ml_training_report.md
│   ├── eda/
│   │   └── figures/          # V1 EDA PNG plots
│   └── ml/
│       ├── model_comparison.csv
│       ├── model_comparison.json
│       ├── mlflow_run_comparison.csv
│       ├── threshold_analysis.csv
│       ├── selected_model_summary.json
│       └── figures/          # V2 ML comparison & evaluation PNG plots
│
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Environment Setup & Installation

From the project root:

```powershell
# 1. Create virtual environment (if not already created)
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

## How to Run V1 EDA, V2 ML Pipeline & Tests

```powershell
# Run V1 inspection, EDA summary, and figure generation
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m forgecast_ai.data.run_eda

# Run V2 end-to-end ML training, evaluation, threshold tuning, and artifact saving (standalone)
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m forgecast_ai.ml.pipeline

# Run V3 experiment-tracked training pipeline (logs candidate runs to local MLflow SQLite store)
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m forgecast_ai.tracking.pipeline

# Manage Model Registry versions and aliases (explicit approval required for champion/rollback)
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m forgecast_ai.tracking.registry_cli register --run-id <RUN_ID> --assign-candidate
.\.venv\Scripts\python.exe -m forgecast_ai.tracking.registry_cli alias-info --alias candidate
.\.venv\Scripts\python.exe -m forgecast_ai.tracking.registry_cli promote --version <VERSION> --approve
.\.venv\Scripts\python.exe -m forgecast_ai.tracking.registry_cli rollback --version <PREV_VERSION> --approve

# Run all V1, V2 & V3 tests
.\.venv\Scripts\pytest.exe
```

### V3 Model Registry Lifecycle (Aliases, Approval & Rollback)

- **Registered Model:** `forgecast-ai-failure-predictor` stores candidate PyFunc versions with `model_key`, `source_run_id`, validation metrics (`val_pr_auc`, `val_roc_auc`, `val_f1`), `selected_threshold`, and `registered_at_utc`.
- **Aliases (instead of deprecated stages):**
  - `candidate`: Explicitly assigned to a registered version for staging/review (`assign-candidate` or `register --assign-candidate`).
  - `champion`: Assigned **only** via explicit approval (`promote_to_champion(..., approved=True)` or `--approve`). Candidate selection never promotes automatically.
- **Controlled Replacement & Rollback:** Promoting a new `champion` preserves and tags the superseded version (`lifecycle_status=previous_champion`, `superseded_by_version`), enabling immediate audited rollback to an earlier version (`rollback_champion(..., approved=True)` or `rollback --approve`).

You can also open and run `notebooks/01_eda_ai4i2020.ipynb` using the `.venv` Python kernel.

## Key Dataset Findings (Observed in V1)

- **Dataset Size & Completeness:** 10,000 rows × 14 columns with **0 missing values** and **0 exact duplicate rows**.
- **Severe Class Imbalance:** `Machine failure = 1` occurs in **339 of 10,000** records (**3.39%**), an imbalance ratio of **28.50:1** (9,661 non-failures vs. 339 failures).
- **Failure Modes:** Individual failure mode counts are `HDF` (115), `OSF` (98), `PWF` (95), `TWF` (46), and `RNF` (19).
- **Target Consistency Quirks:**
  - **9 rows** have `Machine failure = 1` with all five failure mode flags equal to `0`.
  - **18 rows** have `Machine failure = 0` while a failure mode flag (`RNF`) is `1`.
  - **24 rows** exhibit multiple simultaneous failure modes (`sum > 1`).
- **Product Quality (`Type`):** `L` (6,000 rows, **3.92%** failure rate), `M` (2,997 rows, **2.77%** failure rate), `H` (1,003 rows, **2.09%** failure rate).
- **Feature Relationships & Failure Patterns:**
  - `Air temperature [K]` and `Process temperature [K]` are strongly positively correlated ($r = 0.88$).
  - `Rotational speed [rpm]` and `Torque [Nm]` are strongly negatively correlated ($r = -0.88$).
  - Failed machines exhibit higher mean `Torque [Nm]` (50.17 vs. 39.63 Nm) and higher mean `Tool wear [min]` (143.78 vs. 106.69 min) than non-failed machines.

## Key ML Results (Observed in V2)

- **Validation Comparison (at default `0.50` threshold, `n=1,500`, `51` failures):**
  - **CatBoost** (`auto_class_weights='Balanced'`): `PR-AUC = 0.7516`, `ROC-AUC = 0.9827`, `Precision = 0.6515`, `Recall = 0.8431`, `F1 = 0.7350`
  - **Random Forest** (`class_weight='balanced'`): `PR-AUC = 0.6703`, `ROC-AUC = 0.9752`, `Precision = 0.6667`, `Recall = 0.5882`, `F1 = 0.6250`
  - **Logistic Regression** (`class_weight='balanced'`): `PR-AUC = 0.3829`, `ROC-AUC = 0.8750`, `Precision = 0.1365`, `Recall = 0.7255`, `F1 = 0.2298`
- **Selected Model & Threshold:** **CatBoost** with validation-optimized decision threshold **`0.76`** (`max_f1` on validation: `Precision = 0.7500`, `Recall = 0.7647`, `F1 = 0.7573`).
- **Held-Out Test Evaluation (CatBoost @ `0.76`, `n=1,500`, `51` failures):**
  - `PR-AUC = 0.7944`, `ROC-AUC = 0.9799`, `Precision = 0.7500`, `Recall = 0.6471`, `F1 = 0.6947` (`TP=33, FP=11, FN=18, TN=1438`).
- **Threshold Trade-Off (`0.76` vs. `0.50`):** Threshold `0.76` (chosen via `max_f1` on validation) yields **higher precision** (`0.7500` vs. `0.6515` on validation; `0.7500` vs. `0.6000` on test, cutting test false positives from `28` to `11`) at the cost of **lower recall** (`0.7647` vs. `0.8431` on validation; `0.6471` vs. `0.8235` on test, increasing missed test failures from `9` to `18`).

## Important Dataset Limitations & Leakage Risks

- **Target Leakage Risk (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`):** The five failure mode flags directly encode failure conditions and are excluded from all V2 ML features.
- **Identifier Risk (`UDI`, `Product ID`):** `UDI` is strictly monotonic (`1..10000`) and `Product ID` is unique per row with its first character duplicating `Type`; both are excluded from all V2 ML features.
- **Synthetic Benchmark Nature:** AI4I 2020 is a synthetic dataset simulating milling machine behavior; correlations and model performance reflect simulated thresholds and random failures (`RNF`).

## Current Project Status

- **V1 (Data Foundation & EDA):** Complete (`v1.0.0`).
- **V2 (Machine Learning Training Pipeline):** Complete (`v2.0.0`).
- **V3 (MLflow Experiment Tracking & Model Versioning):** Complete (Tracking, PyFunc wrapper, Registry & Alias lifecycle).
- **V4+ (Serving, Containerization, Monitoring):** Not started.
