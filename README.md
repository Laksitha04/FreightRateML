# FreightRateML

Spotter — Machine Learning Engineer Assessment

## Overview

I built a freight rate prediction model using 48,000 historical shipment records to predict rates for 12,000 unseen shipments and generate a daily forecast for December 2025.

My focus was on realistic time-based validation, handling data quality issues and selecting features based on experimental results.

## Data and preprocessing

- Checked missing values, duplicate records and unusual freight rates.
- Corrected negative weights using absolute values, treating them as likely sign errors.
- Treated zero and missing weights as missing values.
- Created distance, weight, ton-mile and cyclical calendar features.
- Retained extreme freight rates to evaluate performance on the original data distribution.

## Validation strategy

I used a chronological split because the task involves predicting future freight rates.

| Period | Records | Purpose |
|---|---:|---|
| January–August | 38,477 | Training |
| September | 4,670 | Model selection |
| October | 4,853 | Test evaluation |
| January–October | 48,000 | Final training |

October was evaluated twice: once for the original model and again after the feature engineering improvements.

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

## Final model

CatBoostRegressor with:

- Iterations: 1486
- Depth: 6
- Learning rate: 0.05
- Loss function: MAE
- Random seed: 42
- Selected features: 15

## October test results

| Metric | Original model | Final model |
|---|---:|---:|
| MAE | $119.83 | $117.24 |
| RMSE | $651.77 | $650.61 |
| MAPE | 5.73% | 5.50% |
| R² | 0.8182 | 0.8188 |

The final model reduced October MAE by approximately 2.16%.

The median absolute error was $40.56, and 90% of predictions had an absolute error of approximately $141.85 or less.

![Actual vs Predicted](reports/actual_vs_predicted.png)

## Feature importance

Distance and log-distance account for approximately 88.31% of the model's feature importance. Equipment type and ton miles are the next most important features.

![Feature Importance](reports/feature_importance.png)

## December forecast

The fixed shipment travels from Lexington to Fort Wayne, covering 360 miles with Dry Van equipment and a weight of 32,000 lbs.

The predicted daily rates range from $803.53 to $822.80, showing recurring weekly fluctuations.

![December Forecast](scorer_results/candidate_december.png)

These predictions reflect learned calendar patterns rather than observed December market rates.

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
python src/evaluate.py
python src/predict.py
```

Additional exploratory analysis and initial model comparison scripts are available in `src/`.

## Verify predictions

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The provided scorer successfully validated all 12,000 final predictions and 31 December predictions.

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

The model also lacks external market information, and the limited historical period restricts its ability to learn annual seasonality. The selected iteration count is close to the experimental upper limit of 1500.

## Assessment report

[View the detailed PDF report](reports/Spotter_Freight_Rate_Report.pdf)

## Author

**Laksitha S**

KPR Institute of Engineering and Technology (KPRIET)

Roll Number: 24CS105