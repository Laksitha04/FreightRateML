# FreightRateML — Freight Rate Prediction

Machine Learning Engineer Assessment for Spotter.

## Project Overview

FreightRateML is a machine learning solution designed to predict freight transportation rates using historical shipment data, geographical route information, equipment types, shipment weight, distance and temporal features.

The project uses CatBoost regression with chronological validation to simulate real-world freight rate forecasting.

## Objectives

- Analyze historical freight transportation data.
- Identify and handle missing and invalid values.
- Develop meaningful predictive features.
- Compare multiple machine learning algorithms.
- Optimize model performance.
- Generate predictions for 12,000 unseen shipments.
- Forecast daily freight rates for a fixed shipment throughout December 2025.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- Matplotlib

## Dataset Overview

| Dataset | Records | Period |
|---|---:|---|
| Labeled training data | 48,000 | January–October 2025 |
| Unlabeled validation data | 12,000 | November–December 2025 |
| Fixed December forecast | 31 | December 2025 |

## Data Preprocessing

- Converted dates into datetime format.
- Identified missing and negative shipment weights.
- Converted invalid weights into missing values.
- Created missing-weight indicators.
- Checked duplicate load identifiers.
- Retained extreme target values for realistic evaluation.

## Feature Engineering

Engineered features include:

- Log-transformed distance
- Weight in tons
- Ton miles
- Route identifiers
- Day of the week
- Weekend indicators
- Cyclical month encoding
- Cyclical weekday encoding
- Missing-weight indicators

The final model uses 15 selected features available across both prediction datasets.

## Validation Strategy

A chronological split was used instead of random splitting to better represent future freight rate prediction.

| Period | Records | Purpose |
|---|---:|---|
| January–August | 38,477 | Initial training |
| September | 4,670 | Model selection and optimization |
| October | 4,853 | Independent testing |
| January–October | 48,000 | Final model training |

## Model Comparison

September internal validation results:

| Model | MAE ($) | RMSE ($) | MAPE | R² |
|---|---:|---:|---:|---:|
| Median Baseline | 1151.11 | 1570.08 | 67.81% | -0.0623 |
| Ridge Regression | 139.88 | 622.91 | 7.39% | 0.8328 |
| Random Forest | 138.66 | 622.25 | 6.03% | 0.8331 |
| CatBoost | 117.70 | 613.26 | 5.32% | 0.8379 |
| Optimized CatBoost MAE | 105.10 | 617.40 | 4.35% | 0.8357 |

The optimized CatBoost model achieved approximately 90.87% lower MAE than the median baseline.

## Final Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | CatBoostRegressor |
| Iterations | 1083 |
| Depth | 6 |
| Learning rate | 0.05 |
| Loss function | MAE |
| Random seed | 42 |

## Independent Test Performance

The selected model was trained on January–September data and evaluated on unseen October shipments.

| Metric | Result |
|---|---:|
| MAE | $119.83 |
| RMSE | $651.77 |
| MAPE | 5.73% |
| R² | 0.8182 |
| Median absolute error | $41.50 |
| 90th percentile absolute error | $147.83 |

These results represent internal historical testing, not Spotter's official validation score.

## Actual vs Predicted Freight Rates

![Actual vs Predicted](reports/actual_vs_predicted.png)

## Feature Importance

![Feature Importance](reports/feature_importance.png)

Distance and log-transformed distance collectively account for approximately 88.92% of the model's feature importance.

## December 2025 Forecast

Fixed shipment configuration:

- Pickup: Lexington
- Delivery: Fort Wayne
- Distance: 360 miles
- Equipment: Dry Van
- Weight: 32,000 lbs

![December Forecast](scorer_results/candidate_december.png)

The predicted freight rates range from $821.04 to $843.91, with recurring weekly fluctuations.

## Project Structure

```text
FreightRateML/
├── data/
├── models/
│   └── freight_rate_model.cbm
├── reports/
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── model_comparison.csv
│   ├── optimization_results.csv
│   ├── test_metrics.csv
│   └── Spotter_Freight_Rate_Report.pdf
├── scorer_results/
│   └── candidate_december.png
├── src/
│   ├── eda.py
│   ├── advanced_eda.py
│   ├── features.py
│   ├── test_features.py
│   ├── train.py
│   ├── optimize.py
│   ├── evaluate.py
│   └── predict.py
├── requirements.txt
├── score.py
├── validation_predictions.csv
└── README.md
```

## Installation

Python 3.13 was used during development.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the original assessment datasets in the `data/` directory using the filenames expected by the scripts.

## Reproduce Results

Run the following commands from the project root:

```bash
python src/eda.py
python src/advanced_eda.py
python src/test_features.py
python src/train.py
python src/optimize.py
python src/evaluate.py
python src/predict.py
```

## Submission Verification

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The provided scorer checks submission compliance and generates the required December chart. Official validation accuracy is calculated separately by Spotter.

## Model Limitations

- Rare, exceptionally expensive shipments produce substantial prediction errors.
- The model does not use external real-time freight market information.
- Market index and quote signal were excluded to maintain consistent feature availability across prediction datasets.
- The December forecast represents learned historical patterns rather than verified future market movements.
- Additional historical data could improve seasonal modeling.

## Assessment Report

[Download the detailed assessment report](reports/Spotter_Freight_Rate_Report.pdf)

## Author

**Laksitha S**

KPR Institute of Engineering and Technology (KPRIET)

Roll Number: 24CS105

Developed for the Spotter Machine Learning Engineer Assessment.