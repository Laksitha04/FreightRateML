# Historical feature experiment using the original 15-feature configuration,
# before temporal feature removal. Retained to reproduce the quote-signal
# and absolute-weight comparison results.
import pandas as pd
import numpy as np

from features import create_features
from catboost import CatBoostRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

raw = pd.read_csv("data/train_test.csv")

categorical_features = [
    "pickup",
    "delivery",
    "equipment"
]

numerical_features = [
    "distance",
    "weight",
    "weight_missing",
    "log_distance",
    "weight_tons",
    "ton_miles",
    "month_sin",
    "month_cos",
    "weekday_sin",
    "weekday_cos",
    "day",
    "is_weekend"
]

experiments = [
    {
        "name": "A - Existing Model",
        "use_quote": False,
        "fix_weight": False
    },
    {
        "name": "B - Quote Signal",
        "use_quote": True,
        "fix_weight": False
    },
    {
        "name": "C - Quote Signal + Absolute Weight",
        "use_quote": True,
        "fix_weight": True
    },
    {
        "name": "D - Absolute Weight Only",
        "use_quote": False,
        "fix_weight": True
    }
]

results = []

for config in experiments:
    print("\nTraining:", config["name"], flush=True)
    df = raw.copy()
    if config["fix_weight"]:
        df["weight"] = df["weight"].abs()
    else:
        df.loc[df["weight"] <= 0, "weight"] = np.nan

    df = create_features(df)

    feature_columns = (
        categorical_features + numerical_features
    )

    

    feature_columns = (
        categorical_features + numerical_features
    )

    if config["use_quote"]:
        feature_columns.append("quote_signal")

    train = df[df["date"] < "2025-09-01"]

    validation = df[
        (df["date"] >= "2025-09-01") &
        (df["date"] < "2025-10-01")
    ]

    X_train = train[feature_columns]
    y_train = train["posted_rate"]

    X_val = validation[feature_columns]
    y_val = validation["posted_rate"]

    model = CatBoostRegressor(
        iterations=1500,
        depth=6,
        learning_rate=0.05,
        loss_function="MAE",
        cat_features=categorical_features,
        random_seed=42,
        early_stopping_rounds=100,
        verbose=False,
        allow_writing_files=False
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        use_best_model=True
    )

    predictions = np.maximum(
        model.predict(X_val), 1.0
    )

    mae = mean_absolute_error(
        y_val, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    mape = mean_absolute_percentage_error(
        y_val, predictions
    ) * 100

    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": config["name"],
        "Quote Signal": config["use_quote"],
        "Absolute Weight": config["fix_weight"],
        "Iterations": model.tree_count_,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "R2": r2
    })

    print(f"MAE: ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"R2: {r2:.4f}")
    print(f"Iterations: {model.tree_count_}")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print("\n===== FEATURE EXPERIMENT RESULTS =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/feature_experiment_results.csv",
    index=False
)

print("\nBest configuration:")
print(results_df.iloc[0].to_string())

print("\nExperiment completed successfully!")