"""
Flight Fare Prediction with EDA + Random Forest Regression.

Expected columns are similar to common Indian flight-fare datasets:
Airline, Source, Destination, Route, Dep_Time, Arrival_Time,
Duration, Total_Stops, Additional_Info, Price.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


CSV_PATH = "flight_fares.csv"
TARGET = "Price"


def duration_to_minutes(value):
    if pd.isna(value):
        return np.nan
    value = str(value)
    h, m = 0, 0
    for token in value.split():
        if token.endswith("h"):
            h = int(token[:-1])
        elif token.endswith("m"):
            m = int(token[:-1])
    return 60 * h + m


def preprocess(df):
    df = df.copy()

    if "Duration" in df:
        df["Duration_min"] = df["Duration"].apply(duration_to_minutes)

    if "Dep_Time" in df:
        dep = pd.to_datetime(df["Dep_Time"], errors="coerce")
        df["Dep_hour"] = dep.dt.hour
        df["Dep_minute"] = dep.dt.minute

    if "Arrival_Time" in df:
        arr = pd.to_datetime(df["Arrival_Time"], errors="coerce")
        df["Arrival_hour"] = arr.dt.hour
        df["Arrival_minute"] = arr.dt.minute

    if "Date_of_Journey" in df:
        date = pd.to_datetime(df["Date_of_Journey"], dayfirst=True, errors="coerce")
        df["Journey_day"] = date.dt.day
        df["Journey_month"] = date.dt.month
        df["Journey_year"] = date.dt.year

    if "Total_Stops" in df:
        mapping = {
            "non-stop": 0, "1 stop": 1, "2 stops": 2,
            "3 stops": 3, "4 stops": 4
        }
        df["Total_Stops"] = df["Total_Stops"].map(mapping).fillna(
            pd.to_numeric(df["Total_Stops"], errors="coerce")
        )

    drop = [
        c for c in [
            "Price", "Duration", "Dep_Time", "Arrival_Time",
            "Date_of_Journey", "Route"
        ] if c in df.columns
    ]
    X = df.drop(columns=drop)
    y = df[TARGET]

    return X, y


def main():
    df = pd.read_csv(CSV_PATH)
    print(df.info())
    print("\nMissing values:\n", df.isna().sum())

    X, y = preprocess(df)

    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numeric),
        ]
    )

    model = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestRegressor(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"MAE: {mean_absolute_error(y_test, pred):.2f}")
    print(f"R2 : {r2_score(y_test, pred):.4f}")


if __name__ == "__main__":
    main()
