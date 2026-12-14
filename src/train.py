import pandas as pd
import numpy as np

from features import create_features

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

from catboost import CatBoostRegressor


# Load and prepare data
df = pd.read_csv("data/train_test.csv")
df = create_features(df)


# Features available across all datasets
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

test = df[df["date"] >= "2025-10-01"]


X_train = train[feature_columns]
y_train = train["posted_rate"]

X_val = validation[feature_columns]
y_val = validation["posted_rate"]


print("\n===== DATA SPLIT =====")

print("Training records:", len(train))
print("Validation records:", len(validation))
print("Testing records:", len(test))


# Preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numerical",
     numerical_pipeline,
     numerical_features),

    ("categorical",
     categorical_pipeline,
     categorical_features)
])


# Evaluation function
results = []


def evaluate(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mape = mean_absolute_percentage_error(
        actual, predicted
    ) * 100

    r2 = r2_score(actual, predicted)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "R2": r2
    })

    print(f"\n===== {name} =====")
    print(f"MAE: ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"R2: {r2:.4f}")


# Model 1: Baseline
print("\nTraining Median Baseline...")

baseline = DummyRegressor(strategy="median")

baseline.fit(X_train, y_train)

evaluate(
    "Median Baseline",
    y_val,
    baseline.predict(X_val)
)


# Model 2: Ridge Regression
print("\nTraining Ridge Regression...")

ridge = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge(alpha=1.0))
])

ridge.fit(X_train, y_train)

evaluate(
    "Ridge Regression",
    y_val,
    ridge.predict(X_val)
)


# Model 3: Random Forest
print("\nTraining Random Forest...")

forest = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ))
])

forest.fit(X_train, y_train)

evaluate(
    "Random Forest",
    y_val,
    forest.predict(X_val)
)


# Model 4: CatBoost
print("\nTraining CatBoost...")

catboost = CatBoostRegressor(
    iterations=800,
    depth=6,
    learning_rate=0.05,
    loss_function="RMSE",
    cat_features=categorical_features,
    random_seed=42,
    verbose=100,
    early_stopping_rounds=50,
    allow_writing_files=False
)

catboost.fit(
    X_train,
    y_train,
    eval_set=(X_val, y_val),
    use_best_model=True
)

evaluate(
    "CatBoost",
    y_val,
    catboost.predict(X_val)
)


# Model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print("\n===== FINAL MODEL COMPARISON =====")

print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nResults saved successfully!")