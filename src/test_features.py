import pandas as pd
from features import create_features

train = pd.read_csv("data/train_test.csv")
validation = pd.read_csv("data/validation.csv")
december = pd.read_csv("data/december_chart_inputs.csv")

train_features = create_features(train)
validation_features = create_features(validation)
december_features = create_features(december)

print("\n===== FEATURE ENGINEERING RESULTS =====")

print("Training shape:", train_features.shape)
print("Validation shape:", validation_features.shape)
print("December shape:", december_features.shape)

print("\n===== FEATURE COLUMNS =====")

print(train_features.columns.tolist())

print("\n===== INVALID WEIGHT HANDLING =====")

print("Training:", train_features["weight_missing"].sum())
print("Validation:", validation_features["weight_missing"].sum())

print("\n===== COMMON FEATURES =====")

common = (
    set(train_features.columns)
    & set(validation_features.columns)
    & set(december_features.columns)
)

print(sorted(common))

print("\n===== SAMPLE ENGINEERED FEATURES =====")

print(
    train_features[
        [
            "route",
            "distance",
            "log_distance",
            "weight_tons",
            "ton_miles",
            "month",
            "day_of_week",
            "is_weekend"
        ]
    ].head().to_string(index=False)
)

print("\nFeature engineering completed successfully!")