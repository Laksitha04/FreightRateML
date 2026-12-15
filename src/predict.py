import pandas as pd
import numpy as np

from pathlib import Path
from features import create_features
from catboost import CatBoostRegressor


# Create output directories
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)


# Load datasets
train = pd.read_csv("data/train_test.csv")

validation = pd.read_csv(
    "data/validation.csv"
)

december = pd.read_csv(
    "data/december_chart_inputs.csv"
)

template = pd.read_csv(
    "data/validation_predictions_template.csv"
)


# Feature engineering
train_features = create_features(train)

validation_features = create_features(validation)

december_features = create_features(december)


# Selected features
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


# Prepare final training data
X_train = train_features[feature_columns]

y_train = train_features["posted_rate"]

X_validation = validation_features[feature_columns]

X_december = december_features[feature_columns]


print("\n===== FINAL TRAINING DATA =====")

print("Training records:", len(X_train))
print("Validation records:", len(X_validation))
print("December records:", len(X_december))


# Final optimized model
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


# Train on all labeled data
print("\nTraining final model...")

model.fit(X_train, y_train)


# Save trained model
model.save_model("models/freight_rate_model.cbm")

print("\nModel saved successfully!")


# Generate validation predictions
validation_predictions = model.predict(
    X_validation
)

validation_predictions = np.maximum(
    validation_predictions, 1.0
)


# Match predictions with template IDs
prediction_df = pd.DataFrame({
    "load_id": validation["load_id"],
    "predicted_rate": np.round(
        validation_predictions, 2
    )
})

submission = template[["load_id"]].merge(
    prediction_df,
    on="load_id",
    how="left",
    validate="one_to_one"
)


# Validate submission
assert len(submission) == 12000

assert submission["load_id"].is_unique

assert submission["predicted_rate"].notna().all()

assert np.isfinite(
    submission["predicted_rate"]
).all()

assert (submission["predicted_rate"] > 0).all()

assert submission.columns.tolist() == [
    "load_id",
    "predicted_rate"
]

assert set(submission["load_id"]) == set(
    validation["load_id"]
)


# Save validation predictions
submission.to_csv(
    "validation_predictions.csv",
    index=False
)


# Generate December predictions
december_predictions = model.predict(
    X_december
)

december_predictions = np.maximum(
    december_predictions, 1.0
)

december["predicted_rate"] = np.round(
    december_predictions, 2
)


# Validate December predictions
assert len(december) == 31

assert december["predicted_rate"].notna().all()

assert np.isfinite(
    december["predicted_rate"]
).all()

assert (december["predicted_rate"] > 0).all()


# Save December predictions
december.to_csv(
    "data/december_chart_inputs.csv",
    index=False
)


# Display validation results
print("\n===== VALIDATION PREDICTIONS =====")

print(submission.head(10))

print("\nTotal predictions:", len(submission))

print(
    "Minimum predicted rate:",
    submission["predicted_rate"].min()
)

print(
    "Maximum predicted rate:",
    submission["predicted_rate"].max()
)

print(
    "Average predicted rate:",
    submission["predicted_rate"].mean()
)

print(
    "Missing predictions:",
    submission["predicted_rate"].isna().sum()
)


# Display December predictions
print("\n===== DECEMBER PREDICTIONS =====")

print(
    december[
        ["date", "predicted_rate"]
    ].to_string(index=False)
)


print("\n===== OUTPUT FILES =====")

print("models/freight_rate_model.cbm")
print("validation_predictions.csv")
print("data/december_chart_inputs.csv")

print("\nFinal prediction generation completed successfully!")
