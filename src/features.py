import pandas as pd
import numpy as np


def create_features(df):

    df = df.copy()

    # Convert date
    df["date"] = pd.to_datetime(df["date"])

    # Correct likely sign errors in shipment weights
    df["weight"] = df["weight"].abs()

    # Identify missing and zero weights
    df["weight_missing"] = (
        df["weight"].isna() | (df["weight"] <= 0)
        ).astype(int)

    # Treat zero weights as missing
    df.loc[df["weight"] <= 0, "weight"] = np.nan

    # Route feature
    df["route"] = df["pickup"] + "_" + df["delivery"]

    # Date features
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = (
        df["date"].dt.isocalendar().week.astype(int)
    )

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Cyclical features
    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["weekday_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["weekday_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    # Distance features
    df["log_distance"] = np.log1p(df["distance"])

    # Weight features
    df["weight_tons"] = df["weight"] / 2000

    # Distance and weight interaction
    df["ton_miles"] = (
        df["distance"] * df["weight_tons"]
    )

    return df