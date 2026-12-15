import pandas as pd
from features import create_features

train = pd.read_csv("data/train_test.csv")
validation = pd.read_csv("data/validation.csv")
december = pd.read_csv("data/december_chart_inputs.csv")

train_features = create_features(train)
validation_features = create_features(validation)
december_features = create_features(december)
# Verify negative weight correction
for raw, processed in [
    (train, train_features),
    (validation, validation_features),
    (december, december_features)
]:
    negative = raw["weight"] < 0

    assert (
        processed.loc[negative, "weight"]
        == raw.loc[negative, "weight"].abs()
    ).all()

    assert (
        processed.loc[negative, "weight_missing"] == 0
    ).all()

    assert (processed["weight"].dropna() > 0).all()

    missing = raw["weight"].isna() | (raw["weight"] == 0)

    assert processed.loc[missing, "weight"].isna().all()

    assert (
        processed.loc[missing, "weight_missing"] == 1
    ).all()

print("Weight correction tests passed!")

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