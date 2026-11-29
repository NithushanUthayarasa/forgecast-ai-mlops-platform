# ForgeCast AI

**ForgeCast AI** is a Machine Learning Engineering project for industrial predictive maintenance, built iteratively across versions V1–V10.

## Project Overview & Objective

The objective of **ForgeCast AI** is to build a reliable, production-grade predictive maintenance system using the **AI4I 2020 Predictive Maintenance Dataset**.

### V1 Scope (Current Release)
**V1: Data Foundation & Exploratory Data Analysis** establishes the project foundation without training any machine learning models:
- Clean, modular Python package layout (`src/forgecast_ai/`)
- Read-only raw dataset management (`data/raw/ai4i2020.csv`)
- Reusable dataset inspection, data quality validation, and EDA utilities
- Exploratory Jupyter notebook (`notebooks/01_eda_ai4i2020.ipynb`)
- Publication-ready EDA visualizations (`docs/eda/figures/`)
- Automated Pytest suite for data loading, quality checks, and EDA generation
- Comprehensive V1 documentation ([docs/v1_data_and_eda_report.md](docs/v1_data_and_eda_report.md))

## Technology Stack (V1)

- **Language:** Python 3.12
- **Data & Numerics:** `pandas`, `numpy`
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
├── data/
│   ├── raw/                  # Immutable original dataset (ai4i2020.csv, gitignored)
│   ├── processed/            # Reserved for future processed datasets
│   └── reference/            # Reserved for future reference artifacts
│
├── notebooks/
│   └── 01_eda_ai4i2020.ipynb # Exploratory Data Analysis notebook
│
├── src/
│   └── forgecast_ai/
│       ├── __init__.py
│       └── data/
│           ├── __init__.py
│           ├── loader.py     # Read-only dataset loader and schema constants
│           ├── inspection.py # Dataset inspection and data quality checks
│           ├── eda.py        # EDA summary statistics and figure generation
│           └── run_eda.py    # CLI entrypoint to run inspection and generate figures
│
├── tests/
│   └── test_data_inspection.py
│
├── docs/
│   ├── v1_data_and_eda_report.md
│   └── eda/
│       └── figures/          # Generated EDA PNG plots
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

# 3. Install V1 dependencies
pip install -r requirements.txt
```

## How to Run EDA & Tests

```powershell
# Run the V1 inspection, EDA summary, and figure generation CLI
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m forgecast_ai.data.run_eda

# Run the test suite
.\.venv\Scripts\pytest.exe
```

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

## Important Dataset Limitations & Leakage Risks

- **Target Leakage Risk (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`):** The five failure mode flags directly encode failure conditions and have high correlation with `Machine failure` (except `RNF`). Using them as input features to predict `Machine failure` would constitute severe target leakage.
- **Identifier Risk (`UDI`, `Product ID`):** `UDI` is strictly monotonic (`1..10000`) and `Product ID` is unique per row with its first character duplicating `Type`. Neither should be used as predictive features.
- **Synthetic Benchmark Nature:** AI4I 2020 is a synthetic dataset simulating milling machine behavior; correlations observed in V1 do not imply real-world causal guarantees outside the simulation assumptions.

## Current Project Status

- **V1 (Data Foundation & EDA):** Complete.
- **V2+ (Modeling, MLOps, Serving):** Not started (out of scope for V1).
