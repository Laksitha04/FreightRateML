# FreightRateML

Spotter — Machine Learning Engineer Assessment

## Overview

I built a freight rate prediction model using 48,000 historical shipment records to predict rates for 12,000 unseen shipments and generate a daily forecast for December 2025.

My focus was on realistic time-based validation, handling data quality issues and selecting features based on experimental results.

## Data and preprocessing

- Checked missing values, duplicate records and unusual freight rates.
- Corrected negative weights using absolute values, treating them as likely sign errors.
- Treated zero and missing weights as missing values.
- Created distance, weight, ton-mile and cyclical calendar features; the final model retains only weekday-related calendar inputs.
- Retained extreme freight rates to evaluate performance on the original data distribution.

## Validation strategy

I used a chronological split because the task involves predicting future freight rates.

| Period | Records | Purpose |
|---|---:|---|
| January–August | 38,477 | Training |
| September | 4,670 | Model selection |
| October | 4,853 | Development evaluation |
| January–October | 48,000 | Final training |

September and October were reused for model selection and are not untouched holdouts. October evaluation trains on January–September (43,147 records).

## Initial model comparison

September validation results before the final feature engineering changes:

| Model | MAE ($) | MAPE |
|---|---:|---:|
| Median baseline | 1151.11 | 67.81% |
| Ridge Regression | 139.88 | 7.39% |
| Random Forest | 138.66 | 6.03% |
| CatBoost (RMSE loss) | 117.70 | 5.32% |
| CatBoost (MAE loss) | 105.10 | 4.35% |

## Feature experiments

I tested whether adding `quote_signal` and correcting negative weights improved the selected CatBoost model.

| Experiment | MAE ($) | MAPE |
|---|---:|---:|
| Original model | 105.10 | 4.35% |
| Quote signal | 110.43 | 4.92% |
| Quote signal + absolute weight | 107.73 | 4.55% |
| **Absolute weight only** | **103.66** | **4.27%** |

Although `quote_signal` is available in the main validation dataset, adding it did not improve September MAE in these experiments. It is also unavailable in the fixed December inputs.

I therefore excluded it from the final model.

Market index and geographical coordinates were excluded to maintain a common feature set across both prediction tasks. Their incremental contribution was not independently tested in my pipeline.

## Temporal feature experiment

Removing `month_sin`, `month_cos` and `day` while retaining weekday features improved both chronological evaluations at the same 1,486 iterations. This reduces reliance on month-specific patterns that may not generalize to November and December.

| Period | Previous MAE | Final MAE | Previous MAPE | Final MAPE |
|---|---:|---:|---:|---:|
| September | $103.66 | $100.90 | 4.27% | 4.19% |
| October | $117.24 | $105.27 | 5.50% | 4.97% |

## Final model

CatBoostRegressor with:

- Iterations: 1486
- Depth: 6
- Learning rate: 0.05
- Loss function: MAE
- Random seed: 42
- Selected features: 12

## Final chronological evaluation

| Metric | September | October |
|---|---:|---:|
| MAE | $100.90 | $105.27 |
| RMSE | $614.61 | $647.54 |
| MAPE | 4.19% | 4.97% |
| R² | 0.8372 | 0.8205 |

Removing month and day features reduced October MAE by 10.21% relative to the preceding model.

The median absolute error was $30.79, and 90% of October predictions had an absolute error of approximately $113.95 or less.

![Actual vs Predicted](reports/actual_vs_predicted.png)

## Feature importance

Distance and log-distance account for approximately 85.34% of the October evaluation model's feature importance. Ton miles and equipment type are the next most important features.

![Feature Importance](reports/feature_importance.png)

## December forecast

The fixed shipment travels from Lexington to Fort Wayne, covering 360 miles with Dry Van equipment and a weight of 32,000 lbs.

The predicted daily rates range from $816.78 to $836.71. With only weekday-dependent inputs changing, predictions repeat exactly each week.

![December Forecast](scorer_results/candidate_december.png)

These predictions reflect learned weekday patterns rather than observed December market rates; holidays and longer-term trends are not explicitly modeled.

## Installation

Python 3.13 was used for development.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The original assessment datasets are not included in this repository. Place the supplied files in the `data/` directory:

```text
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

## Run the final pipeline

```bash
python src/test_features.py
python src/experiment.py
python src/temporal_validation.py
python src/evaluate.py
python src/predict.py
```

Additional exploratory analysis and initial model comparison scripts are available in `src/`.

## Verify predictions

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The provided scorer successfully validated all 12,000 final predictions and 31 December predictions. Final shipment predictions range from $165.09 to $6,797.69 (mean $2,356.46), with zero missing predictions.

Official validation metrics are calculated separately by Spotter.

## Deliverables

- `validation_predictions.csv` — Final shipment predictions.
- `models/freight_rate_model.cbm` — Trained CatBoost model.
- `data/december_chart_inputs.csv` — December predictions.
- `scorer_results/candidate_december.png` — Required December chart.
- `reports/` — Evaluation results, charts and assessment report.
- `src/` — Python implementation.

## Limitations

The model predicts typical shipments reasonably well but struggles with rare, exceptionally high freight rates. The large errors on these shipments explain the difference between MAE and RMSE.

The model also lacks external market information, and the limited historical period restricts its ability to learn annual seasonality. The 1,486 iterations were retained from the earlier experiment without retuning after temporal feature removal. Earlier model comparison scripts and tables represent development-stage configurations.

## Assessment report

[View the detailed PDF report](reports/Spotter_Freight_Rate_Report.pdf)

## Author

**Laksitha S**

KPR Institute of Engineering and Technology (KPRIET)

Roll Number: 24CS105
