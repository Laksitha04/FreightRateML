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


# Load dataset
df = pd.read_csv("data/train_test.csv")
df = create_features(df)


# Feature selection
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

feature_columns = (
    categorical_features + numerical_features
)


# Chronological split
train = df[df["date"] < "2025-09-01"]

validation = df[
    (df["date"] >= "2025-09-01") &
    (df["date"] < "2025-10-01")
]

X_train = train[feature_columns]
y_train = train["posted_rate"]

X_val = validation[feature_columns]
y_val = validation["posted_rate"]


# Different model configurations
configurations = [

    {
        "name": "CatBoost Original",
        "depth": 6,
        "learning_rate": 0.05,
        "loss_function": "RMSE"
    },

    {
        "name": "CatBoost Depth 4",
        "depth": 4,
        "learning_rate": 0.05,
        "loss_function": "RMSE"
    },

    {
        "name": "CatBoost Depth 8",
        "depth": 8,
        "learning_rate": 0.05,
        "loss_function": "RMSE"
    },

    {
        "name": "CatBoost Slow Learning",
        "depth": 6,
        "learning_rate": 0.03,
        "loss_function": "RMSE"
    },

    {
        "name": "CatBoost MAE",
        "depth": 6,
        "learning_rate": 0.05,
        "loss_function": "MAE"
    },

    {
        "name": "CatBoost Log Target",
        "depth": 6,
        "learning_rate": 0.05,
        "loss_function": "RMSE",
        "log_target": True
    }

]


results = []


for config in configurations:

    print("\nTraining:", config["name"])

    use_log = config.get("log_target", False)

    train_target = (
        np.log1p(y_train) if use_log else y_train
    )

    val_target = (
        np.log1p(y_val) if use_log else y_val
    )

    model = CatBoostRegressor(
        iterations=1500,
        depth=config["depth"],
        learning_rate=config["learning_rate"],
        loss_function=config["loss_function"],
        cat_features=categorical_features,
        random_seed=42,
        early_stopping_rounds=100,
        verbose=False,
        allow_writing_files=False
    )

    model.fit(
        X_train,
        train_target,
        eval_set=(X_val, val_target),
        use_best_model=True
    )

    predictions = model.predict(X_val)

    if use_log:
        predictions = np.expm1(predictions)

    predictions = np.maximum(predictions, 1.0)

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    mape = mean_absolute_percentage_error(
        y_val, predictions
    ) * 100

    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": config["name"],
        "Depth": config["depth"],
        "Learning Rate": config["learning_rate"],
        "Loss": config["loss_function"],
        "Log Target": use_log,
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


# Compare results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print("\n===== OPTIMIZATION RESULTS =====")

print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/optimization_results.csv",
    index=False
)

print("\nOptimization completed successfully!")