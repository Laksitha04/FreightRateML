import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
    "weekday_sin",
    "weekday_cos",
    "is_weekend"
]

feature_columns = (
    categorical_features + numerical_features
)


# Train on January to August
train = df[df["date"] < "2025-09-01"]

# Validate on September
test = df[(df["date"] >= "2025-09-01") & (df["date"] < "2025-10-01")].copy()

X_train = train[feature_columns]
y_train = train["posted_rate"]

X_test = test[feature_columns]
y_test = test["posted_rate"]


print("\n===== SEPTEMBER VALIDATION SPLIT =====")

print("Training records:", len(train))
print("Testing records:", len(test))

print("Training start:", train["date"].min())
print("Training end:", train["date"].max())

print("Testing start:", test["date"].min())
print("Testing end:", test["date"].max())


# Train optimized model
model = CatBoostRegressor(
    iterations=1486,
    depth=6,
    learning_rate=0.05,
    loss_function="MAE",
    cat_features=categorical_features,
    random_seed=42,
    verbose=200,
    allow_writing_files=False
)

model.fit(X_train, y_train)


# Predictions
predictions = model.predict(X_test)

predictions = np.maximum(predictions, 1.0)


# Evaluation
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

mape = mean_absolute_percentage_error(
    y_test, predictions
) * 100

r2 = r2_score(y_test, predictions)


print("\n===== SEPTEMBER VALIDATION RESULTS =====")

print(f"MAE: ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"MAPE: {mape:.2f}%")
print(f"R2: {r2:.4f}")


# Error analysis
test["predicted_rate"] = predictions

test["absolute_error"] = np.abs(
    test["posted_rate"] - test["predicted_rate"]
)

test["percentage_error"] = (
    test["absolute_error"] /
    test["posted_rate"]
) * 100


print("\n===== ERROR PERCENTILES =====")

print(
    test["absolute_error"].quantile(
        [0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    )
)


print("\n===== ERROR BY EQUIPMENT =====")

print(
    test.groupby("equipment")[
        "absolute_error"
    ].agg(["count", "mean", "median"])
)


print("\n===== TOP 10 PREDICTION ERRORS =====")

print(
    test.nlargest(10, "absolute_error")[
        [
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "posted_rate",
            "predicted_rate",
            "absolute_error"
        ]
    ].to_string(index=False)
)


# Feature importance
importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.get_feature_importance()
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")

print(importance.to_string(index=False))


# Save evaluation results
pd.DataFrame([{
    "MAE": mae,
    "RMSE": rmse,
    "MAPE": mape,
    "R2": r2
}]).to_csv(
    "reports/september_test_metrics.csv",
    index=False
)

test.to_csv(
    "reports/september_test_predictions.csv",
    index=False
)

importance.to_csv(
    "reports/september_feature_importance.csv",
    index=False
)


# Actual vs predicted chart
plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    predictions,
    alpha=0.35,
    s=12
)

limit = max(y_test.max(), predictions.max())

plt.plot(
    [0, limit],
    [0, limit],
    "r--",
    label="Perfect prediction"
)

plt.xlabel("Actual Freight Rate ($)")
plt.ylabel("Predicted Freight Rate ($)")
plt.title("Actual vs Predicted Freight Rates")
plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/september_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# Feature importance chart
plt.figure(figsize=(10, 7))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.gca().invert_yaxis()

plt.xlabel("Feature Importance")
plt.title("CatBoost Feature Importance")
plt.tight_layout()

plt.savefig(
    "reports/september_feature_importance.png",
    dpi=300
)

plt.close()


print("\nEvaluation completed successfully!")


