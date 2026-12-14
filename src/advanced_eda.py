import pandas as pd
import numpy as np

train = pd.read_csv("data/train_test.csv")
validation = pd.read_csv("data/validation.csv")
december = pd.read_csv("data/december_chart_inputs.csv")

# Convert dates
train["date"] = pd.to_datetime(train["date"])
validation["date"] = pd.to_datetime(validation["date"])

print("\n===== DATE RANGES =====")

print("Training start:", train["date"].min())
print("Training end:", train["date"].max())

print("Validation start:", validation["date"].min())
print("Validation end:", validation["date"].max())

print("\n===== INVALID WEIGHTS =====")

print("Training negative weights:",
      (train["weight"] < 0).sum())

print("Validation negative weights:",
      (validation["weight"] < 0).sum())

print("Training zero weights:",
      (train["weight"] == 0).sum())

print("Validation zero weights:",
      (validation["weight"] == 0).sum())

print("\n===== EQUIPMENT TYPES =====")

print(train["equipment"].value_counts())

print("\n===== TARGET CORRELATIONS =====")

numeric = train.select_dtypes(include=np.number)

print(
    numeric.corr()["posted_rate"]
    .sort_values(ascending=False)
)

print("\n===== QUOTE SIGNAL ANALYSIS =====")

rate_per_mile = train["posted_rate"] / train["distance"]

print("Correlation with rate per mile:",
      train["quote_signal"].corr(rate_per_mile))

quote_estimate = train["quote_signal"] * train["distance"]

print("Correlation with posted rate:",
      quote_estimate.corr(train["posted_rate"]))

print("\n===== MONTHLY FREIGHT RATES =====")

train["month"] = train["date"].dt.to_period("M")

print(
    train.groupby("month")["posted_rate"]
    .agg(["count", "mean", "median", "std"])
)

print("\n===== TARGET PERCENTILES =====")

print(
    train["posted_rate"].quantile(
        [0, 0.01, 0.05, 0.25, 0.5,
         0.75, 0.95, 0.99, 1]
    )
)

print("\n===== TOP 10 EXPENSIVE SHIPMENTS =====")

print(
    train.nlargest(10, "posted_rate")[
        ["pickup", "delivery", "distance",
         "equipment", "weight", "posted_rate"]
    ].to_string(index=False)
)

print("\n===== DUPLICATE LOAD IDS =====")

print("Training:", train["load_id"].duplicated().sum())
print("Validation:", validation["load_id"].duplicated().sum())

print("\n===== DECEMBER DATASET =====")

print(december.shape)
print(december.columns.tolist())
print(december.head().to_string(index=False))