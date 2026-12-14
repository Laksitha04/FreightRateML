import pandas as pd

train = pd.read_csv("data/train_test.csv")
validation = pd.read_csv("data/validation.csv")

print("\n===== DATASET SHAPES =====")
print("Training dataset:", train.shape)
print("Validation dataset:", validation.shape)

print("\n===== COLUMN NAMES =====")
print(train.columns.tolist())

print("\n===== FIRST 5 ROWS =====")
print(train.head().to_string())

print("\n===== DATA TYPES =====")
print(train.dtypes)

print("\n===== MISSING VALUES =====")
print(train.isnull().sum())

print("\n===== VALIDATION MISSING VALUES =====")
print(validation.isnull().sum())

print("\n===== DUPLICATE ROWS =====")
print("Training:", train.duplicated().sum())
print("Validation:", validation.duplicated().sum())

print("\n===== STATISTICAL SUMMARY =====")
print(train.describe().to_string())

print("\n===== UNIQUE VALUES =====")
print(train.nunique())