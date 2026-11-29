# ForgeCast AI — V1 Data & Exploratory Data Analysis Report

## 1. Dataset Overview

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Source:** [UCI Machine Learning Repository (Dataset 601)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Raw File:** `data/raw/ai4i2020.csv` (preserved unmodified)
- **Dimensions:** 10,000 rows × 14 columns

## 2. Feature Descriptions

| Column | Role | Dtype | Description | Observed Range / Values |
| --- | --- | --- | --- | --- |
| `UDI` | Identifier | `int64` | Unique row identifier | `1` to `10000` (unique, monotonic) |
| `Product ID` | Identifier | `object` | Product serial with quality prefix (`L`/`M`/`H`) | 10,000 unique strings |
| `Type` | Categorical | `object` | Product quality variant | `L` (6,000), `M` (2,997), `H` (1,003) |
| `Air temperature [K]` | Numerical | `float64` | Ambient air temperature (K) | `295.3` – `304.5` (mean `300.00`, std `2.00`) |
| `Process temperature [K]` | Numerical | `float64` | Process temperature (K) | `305.7` – `313.8` (mean `310.01`, std `1.48`) |
| `Rotational speed [rpm]` | Numerical | `int64` | Spindle rotational speed (rpm) | `1168` – `2886` (mean `1538.78`, std `179.28`) |
| `Torque [Nm]` | Numerical | `float64` | Applied torque (Nm) | `3.8` – `76.6` (mean `39.99`, std `9.97`) |
| `Tool wear [min]` | Numerical | `int64` | Cumulative tool wear (minutes) | `0` – `253` (mean `107.95`, std `63.65`) |
| `Machine failure` | Target | `int64` | Binary failure indicator | `0` (9,661), `1` (339) |
| `TWF` | Failure Mode | `int64` | Tool Wear Failure flag | `0` / `1` (`46` positives) |
| `HDF` | Failure Mode | `int64` | Heat Dissipation Failure flag | `0` / `1` (`115` positives) |
| `PWF` | Failure Mode | `int64` | Power Failure flag | `0` / `1` (`95` positives) |
| `OSF` | Failure Mode | `int64` | Overstrain Failure flag | `0` / `1` (`98` positives) |
| `RNF` | Failure Mode | `int64` | Random Failure flag | `0` / `1` (`19` positives) |

## 3. Data Quality Findings

Automated checks in `src/forgecast_ai/data/inspection.py` confirmed:
- **Missing Values:** `0` missing values across all 14 columns.
- **Exact Duplicate Rows:** `0` duplicate rows.
- **Identifier Integrity:**
  - `UDI` is strictly unique and monotonically increasing.
  - `Product ID` is strictly unique, and its leading character matches `Type` for all 10,000 rows (`0` mismatches).
- **Domain Sanity Checks:**
  - `0` rows with `Air temperature [K] <= 0`, `Process temperature [K] <= 0`, or `Rotational speed [rpm] <= 0`.
  - `0` rows with `Torque [Nm] < 0` or `Tool wear [min] < 0`.
  - `0` rows where `Process temperature [K] <= Air temperature [K]`.
  - All binary target and failure mode columns contain strictly `{0, 1}`.

## 4. Target Information & Consistency

- **Primary Binary Target:** `Machine failure`
  - Class `0` (No Failure): **9,661** (96.61%)
  - Class `1` (Failure): **339** (3.39%)
  - Imbalance Ratio: **28.50 : 1**
- **Discrepancies Between `Machine failure` and Failure Mode Flags:**
  - **9 rows** have `Machine failure == 1` while `TWF + HDF + PWF + OSF + RNF == 0`.
  - **18 rows** have `Machine failure == 0` while one failure mode flag (`RNF`) is `1`.
  - **24 rows** have multiple failure modes active simultaneously (`sum > 1`).

## 5. Exploratory Data Analysis Findings

- **Product Quality (`Type`):**
  - `L`: 6,000 samples, 235 failures (**3.92%** failure rate)
  - `M`: 2,997 samples, 83 failures (**2.77%** failure rate)
  - `H`: 1,003 samples, 21 failures (**2.09%** failure rate)
- **Failure vs. Non-Failure Numerical Comparisons:**
  - `Air temperature [K]`: Failure mean `300.89 K` (median `301.6`) vs. Non-failure mean `299.97 K` (median `300.0`)
  - `Process temperature [K]`: Failure mean `310.29 K` (median `310.4`) vs. Non-failure mean `310.00 K` (median `310.0`)
  - `Rotational speed [rpm]`: Failure mean `1496.49 rpm` (median `1365.0`, std `384.94`) vs. Non-failure mean `1540.26 rpm` (median `1507.0`, std `167.39`)
  - `Torque [Nm]`: Failure mean `50.17 Nm` (median `53.7`, std `16.37`) vs. Non-failure mean `39.63 Nm` (median `39.9`, std `9.47`)
  - `Tool wear [min]`: Failure mean `143.78 min` (median `165.0`, std `72.76`) vs. Non-failure mean `106.69 min` (median `107.0`, std `62.95`)
- **Linear Correlations (Pearson $r$):**
  - `Air temperature [K]` ↔ `Process temperature [K]`: `0.8761`
  - `Rotational speed [rpm]` ↔ `Torque [Nm]`: `-0.8750`
  - `Torque [Nm]` ↔ `Machine failure`: `0.1913`
  - `Tool wear [min]` ↔ `Machine failure`: `0.1054`
  - `Air temperature [K]` ↔ `Machine failure`: `0.0826`
  - Note: Correlation does not imply causation.

## 6. Potential Leakage Risks

1. **Failure Mode Columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`):** These flags are sub-labels describing the failure mode itself (`HDF` $r = 0.58$, `OSF` $r = 0.53$, `PWF` $r = 0.52$, `TWF` $r = 0.36$ with `Machine failure`). They must be **excluded** from feature sets when predicting `Machine failure`.
2. **Identifier Columns (`UDI`, `Product ID`):** `UDI` encodes row order and `Product ID` is a unique key whose prefix duplicates `Type`. Both must be **excluded** from modeling features.

## 7. Dataset Limitations

- Synthetic dataset simulating a milling process; physical thresholds and distributions reflect synthetic generation rules rather than noisy real-world plant telemetry.
- Strong class imbalance (3.39% positive rate) means accuracy alone is misleading for future modeling phases.
- `RNF` (Random Failure) has near-zero correlation (`0.0045`) with `Machine failure` and `18` instances where `RNF == 1` yet `Machine failure == 0`.

## 8. Visualizations

All V1 figures are generated reproducibly into `docs/eda/figures/`:

- [01_target_and_failure_modes.png](eda/figures/01_target_and_failure_modes.png) — Binary target distribution and individual failure mode counts.
- [02_numerical_distributions.png](eda/figures/02_numerical_distributions.png) — Histograms and KDEs for the 5 numerical sensor/process features.
- [03_categorical_type_analysis.png](eda/figures/03_categorical_type_analysis.png) — Product `Type` (`L`, `M`, `H`) counts and failure rates.
- [04_correlation_heatmap.png](eda/figures/04_correlation_heatmap.png) — Pearson correlation matrix across numerical features, target, and failure modes.
- [05_failure_vs_nonfailure_boxplots.png](eda/figures/05_failure_vs_nonfailure_boxplots.png) — Feature distributions split by `Machine failure` (`0` vs `1`).
- [06_feature_relationships.png](eda/figures/06_feature_relationships.png) — `Torque` vs `Rotational speed` and `Process temperature` vs `Air temperature` colored by `Machine failure`.
