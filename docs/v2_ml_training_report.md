# ForgeCast AI — V2 Machine Learning Training Report

## 1. ML Pipeline Architecture

The V2 pipeline is implemented as modular Python components under `src/forgecast_ai/ml/` and orchestrated end-to-end by `src/forgecast_ai/ml/pipeline.py`:

- `preparation.py`: Leak-free feature/target selection and deterministic stratified 70 / 15 / 15 splitting.
- `preprocessing.py`: Scikit-learn `ColumnTransformer` pipelines for both encoded tabular models and native-categorical CatBoost.
- `training.py`: Training routines for Logistic Regression, Random Forest, and CatBoost using class-imbalance weighting computed strictly from the training split.
- `evaluation.py`: Binary classification metrics (`Precision`, `Recall`, `F1-score`, `PR-AUC`, `ROC-AUC`, confusion matrices, classification reports), CSV/JSON model comparison output, and diagnostic plots.
- `threshold.py`: Validation-only decision threshold sweep (`0.05`–`0.95`) and principled threshold selection.
- `artifacts.py`: Reproducible persistence and loading of the trained model, fitted preprocessor, selected threshold, feature schema, metadata, and evaluation summary under `artifacts/v2/`.
- `pipeline.py`: Reproducible CLI entrypoint (`python -m forgecast_ai.ml.pipeline`).

## 2. Feature Selection & Leakage Prevention

Based on V1 data quality and correlation findings ([V1 Data & EDA Report](v1_data_and_eda_report.md)):

- **Target:** `Machine failure` (binary `0`/`1`, 339 positives out of 10,000 rows = `3.39%`).
- **Selected Predictive Features (6):**
  - Categorical (1): `Type` (`L`, `M`, `H`)
  - Numerical (5): `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`
- **Explicitly Excluded Columns (7):**
  - Identifiers: `UDI`, `Product ID` (monotonically ordered / unique key whose prefix duplicates `Type`)
  - Post-failure mode sub-labels: `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (direct failure-mode indicators that leak the target)

`prepare_features_and_target()` enforces this exclusion list with a runtime guard so neither identifiers nor failure-mode flags can enter `X`.

## 3. Dataset Splitting

`split_dataset()` performs a two-stage stratified split using `random_state=42`:

| Split | Rows | Failures (`1`) | Non-Failures (`0`) | Failure Rate | Role |
| --- | ---: | ---: | ---: | ---: | --- |
| Training (70%) | 7,000 | 237 | 6,763 | 3.3857% | Model & preprocessor fitting only |
| Validation (15%) | 1,500 | 51 | 1,449 | 3.4000% | Model selection & threshold optimization |
| Held-Out Test (15%) | 1,500 | 51 | 1,449 | 3.4000% | Single final unbiased evaluation |

The held-out test set was never used for preprocessor fitting, model selection, or threshold selection.

## 4. Preprocessing

Two leak-free `ColumnTransformer` pipelines are fitted exclusively on `X_train`:

- **Tabular Preprocessor (`build_tabular_preprocessor`, used by Logistic Regression & Random Forest):**
  - Numerical pipeline: `SimpleImputer(strategy="median")` → `StandardScaler()`
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
  - Transformed output features (8): `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Type_H`, `Type_L`, `Type_M`.
- **CatBoost Preprocessor (`build_catboost_preprocessor`, used by CatBoost):**
  - Numerical pipeline: `SimpleImputer(strategy="median")`
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")`
  - Configured with `.set_output(transform="pandas")` so feature names and raw string categories (`L`, `M`, `H`) are preserved cleanly for CatBoost's native `cat_features=["Type"]`.

## 5. Models & Class Imbalance Strategy

Because `Machine failure` represents only `3.39%` of observations (~`28.5:1` negative-to-positive ratio), all three candidate models apply native **cost-sensitive class weighting** derived from `y_train` rather than synthetic oversampling (e.g., SMOTE), avoiding synthetic distortion of sensor relationships:

1. **Logistic Regression (Baseline):** `class_weight="balanced"`, `max_iter=1000`, `random_state=42`.
2. **Random Forest Classifier:** `n_estimators=300`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`.
3. **CatBoost Classifier:** `iterations=500`, `learning_rate=0.05`, `depth=6`, `auto_class_weights="Balanced"`, `cat_features=["Type"]`, `eval_metric="PRAUC"`, `random_seed=42`, `allow_writing_files=False`.

## 6. Evaluation Methodology & Validation Results

Models are evaluated on the validation set (`1,500` rows, `51` failures) with emphasis on minority-class detection (`PR-AUC`, `Recall`, `Precision`, `F1-score`) alongside `ROC-AUC`.

### Validation Model Comparison (Default Threshold = `0.50`)

| Model | Imbalance Strategy | PR-AUC | ROC-AUC | Precision | Recall | F1-score | TP | FP | FN | TN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost** | `auto_class_weights='Balanced'` | **0.7516** | **0.9827** | 0.6515 | **0.8431** | **0.7350** | 43 | 23 | 8 | 1,426 |
| **Random Forest** | `class_weight='balanced'` | 0.6703 | 0.9752 | **0.6667** | 0.5882 | 0.6250 | 30 | 15 | 21 | 1,434 |
| **Logistic Regression** | `class_weight='balanced'` | 0.3829 | 0.8750 | 0.1365 | 0.7255 | 0.2298 | 37 | 234 | 14 | 1,215 |

### Model Selection Reasoning

**CatBoost** was selected as the best model because it achieved the highest threshold-independent ranking performance on the validation set (**PR-AUC = 0.7516**, **ROC-AUC = 0.9827**), outperforming Random Forest (`PR-AUC = 0.6703`) and the linear Logistic Regression baseline (`PR-AUC = 0.3829`). At the default `0.50` threshold, Logistic Regression triggers `234` false positives (`Precision = 0.1365`) due to non-linear failure boundaries (such as high-torque/low-speed overstrain and thermal dissipation thresholds), whereas CatBoost captures these non-linear interactions cleanly while handling `Type` natively.

## 7. Threshold Optimization (Validation Only)

Using validation probabilities from the selected **CatBoost** model, thresholds from `0.05` to `0.95` (step `0.01`) were evaluated (`docs/ml/threshold_analysis.csv`):

| Threshold | Precision | Recall | F1-score | TP | FP | FN | TN | Predicted Positives |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.4123 | 0.9216 | 0.5697 | 47 | 67 | 4 | 1,382 | 114 |
| 0.30 | 0.5294 | 0.8824 | 0.6618 | 45 | 40 | 6 | 1,409 | 85 |
| 0.40 | 0.6027 | 0.8627 | 0.7097 | 44 | 29 | 7 | 1,420 | 73 |
| 0.50 (default) | 0.6515 | 0.8431 | 0.7350 | 43 | 23 | 8 | 1,426 | 66 |
| 0.60 | 0.6780 | 0.7843 | 0.7273 | 40 | 19 | 11 | 1,430 | 59 |
| 0.70 | 0.7143 | 0.7843 | 0.7477 | 40 | 16 | 11 | 1,433 | 56 |
| **0.76 (selected)** | **0.7500** | **0.7647** | **0.7573** | **39** | **13** | **12** | **1,436** | **52** |
| 0.80 | 0.7391 | 0.6667 | 0.7010 | 34 | 12 | 17 | 1,437 | 46 |

- **Selected Threshold:** **`0.76`** via `max_f1` on validation data.
- **Why not `0.50`?** Because `auto_class_weights="Balanced"` upweights the minority class during training, predicted failure probabilities are shifted upward relative to the true base rate (`3.39%`). Raising the threshold from `0.50` to `0.76` aligns the predicted alert rate (`3.47%`) closely with the actual failure rate (`3.40%`), reducing validation false positives from `23` to `13` (`Precision` increases from `0.6515` to `0.7500`) and increasing `F1` from `0.7350` to `0.7573`, at the cost of `4` additional false negatives (`Recall` `0.8431` → `0.7647`).

## 8. Final Held-Out Test Set Evaluation

Evaluated **once** on the held-out test set (`1,500` rows, `51` failures) using the saved CatBoost model and `0.76` threshold:

- **Test PR-AUC:** `0.7944`
- **Test ROC-AUC:** `0.9799`

| Evaluation Threshold | Precision | Recall | F1-score | TP | FP | FN | TN | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Selected (`0.76`)** | **0.7500** | **0.6471** | **0.6947** | 33 | 11 | 18 | 1,438 | 0.9807 |
| Default (`0.50`, reference only) | 0.6000 | 0.8235 | 0.6942 | 42 | 28 | 9 | 1,421 | 0.9753 |

### Test Classification Report (Selected Threshold = `0.76`)

```text
                precision    recall  f1-score   support

No Failure (0)       0.99      0.99      0.99      1449
   Failure (1)       0.75      0.65      0.69        51

      accuracy                           0.98      1500
     macro avg       0.87      0.82      0.84      1500
  weighted avg       0.98      0.98      0.98      1500
```

### Trade-Off Analysis (False Positives vs. False Negatives)

- At **`0.76`**, the model keeps maintenance false alarms low (`11` FP, `75.0%` precision) while catching `33/51` (`64.7%`) failures.
- At **`0.50`**, recall is substantially higher (`42/51` = `82.4%`, only `9` missed failures), while false alarms more than double (`28` FP, `60.0%` precision).
- In industrial deployment, if missed failures (`FN`) carry far higher downtime/safety cost than inspection alerts (`FP`), future versions could adopt a cost-weighted or minimum-recall validation rule (e.g., optimizing $F_2$ or enforcing `recall >= 0.80` on validation) rather than symmetric `F1`.

## 9. Saved Artifacts & Comparison Outputs

- **Tracked Evaluation Reports & Plots (`docs/ml/`):**
  - [model_comparison.csv](ml/model_comparison.csv) & [model_comparison.json](ml/model_comparison.json)
  - [threshold_analysis.csv](ml/threshold_analysis.csv) & [selected_model_summary.json](ml/selected_model_summary.json)
  - [01_model_metric_comparison.png](ml/figures/01_model_metric_comparison.png)
  - [02_threshold_precision_recall.png](ml/figures/02_threshold_precision_recall.png)
  - [03_selected_model_confusion_matrix.png](ml/figures/03_selected_model_confusion_matrix.png)
  - [04_precision_recall_curves.png](ml/figures/04_precision_recall_curves.png)
  - [05_roc_curves.png](ml/figures/05_roc_curves.png)
- **Local Reproducible Model Bundle (`artifacts/v2/`, excluded from Git via `.gitignore`):**
  - `model.joblib`, `preprocessor.joblib`, `threshold.json`, `feature_names.json`, `model_metadata.json`, `evaluation_results.json`

## 10. Limitations

1. **No Hyperparameter Tuning:** Models use well-reasoned baseline hyperparameters without grid/Bayesian search or cross-validation tuning, which is deferred to keep V2 focused and transparent.
2. **Probability Calibration:** `auto_class_weights="Balanced"` shifts predicted probabilities upward; probabilities should not be interpreted as calibrated real-world failure probabilities without post-hoc calibration (e.g., Platt scaling / isotonic regression).
3. **Synthetic Dataset Assumptions & `RNF` Irreducibility:** As observed in V1, AI4I 2020 is a simulated benchmark containing random failures (`RNF`) and `9` failure rows without a recorded failure mode, placing an empirical ceiling on achievable recall/precision from sensor telemetry alone.
4. **Validation Sample Variance on Thresholding:** With `51` positive cases in the 1,500-row validation split, selecting a single peak-F1 threshold (`0.76`) showed slightly lower recall on the 51 test positives (`0.6471` vs. `0.7647` on validation).
