from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


PROCESSED_PATH = Path("data/processed/hourly_demand.parquet")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")


def build_january_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])
    df = df[(df["pickup_hour"] >= "2023-01-01") & (df["pickup_hour"] < "2023-02-01")]
    df = df[["PULocationID", "pickup_hour", "pickups"]]

    full_hours = pd.date_range(df["pickup_hour"].min(), df["pickup_hour"].max(), freq="h")
    zones = df["PULocationID"].unique()
    full_index = pd.MultiIndex.from_product(
        [zones, full_hours], names=["PULocationID", "pickup_hour"]
    )

    df_full = (
        df.set_index(["PULocationID", "pickup_hour"])
          .reindex(full_index)
          .reset_index()
    )

    df_full["pickups"] = df_full["pickups"].fillna(0)
    df_full = df_full.sort_values(["PULocationID", "pickup_hour"])

    # Next-hour target
    df_full["pickups_next_hour"] = df_full.groupby("PULocationID")["pickups"].shift(-1)
    df_full = df_full.dropna()

    return df_full


def add_features(df_full: pd.DataFrame) -> pd.DataFrame:
    df_full = df_full.sort_values(["PULocationID", "pickup_hour"])

    # Lags
    df_full["lag_1"] = df_full.groupby("PULocationID")["pickups"].shift(1)
    df_full["lag_24"] = df_full.groupby("PULocationID")["pickups"].shift(24)

    # Rolling mean over previous 24 hours (excluding current hour)
    df_full["rolling_mean_24"] = (
        df_full.groupby("PULocationID")["pickups"]
              .shift(1)
              .rolling(24)
              .mean()
    )

    # Calendar features
    df_full["hour"] = df_full["pickup_hour"].dt.hour
    df_full["day_of_week"] = df_full["pickup_hour"].dt.dayofweek
    df_full["is_weekend"] = df_full["day_of_week"].isin([5, 6]).astype(int)

    return df_full.dropna()


def evaluate_model(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> dict:
    tscv = TimeSeriesSplit(n_splits=n_splits)

    maes = []
    rmses = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        maes.append(mean_absolute_error(y_test, preds))
        rmses.append(np.sqrt(mean_squared_error(y_test, preds)))

    return {
        "mae_mean": float(np.mean(maes)),
        "rmse_mean": float(np.mean(rmses)),
        "mae_folds": [float(m) for m in maes],
        "rmse_folds": [float(r) for r in rmses],
    }


def main():
    print("Loading processed data...")
    df = pd.read_parquet(PROCESSED_PATH)

    print("Building full hourly grid (January 2023)...")
    df_full = build_january_dataset(df)

    print("Adding features...")
    df_model = add_features(df_full).sort_values("pickup_hour")

    features = [
        "PULocationID",
        "lag_1",
        "lag_24",
        "rolling_mean_24",
        "hour",
        "day_of_week",
        "is_weekend",
    ]
    X = df_model[features]
    y = df_model["pickups_next_hour"]

    preprocess = ColumnTransformer(
        transformers=[
            ("zone", OneHotEncoder(handle_unknown="ignore"), ["PULocationID"]),
            ("num", "passthrough", ["lag_1", "lag_24", "rolling_mean_24", "hour", "day_of_week", "is_weekend"]),
        ]
    )

    # Baseline model
    ridge = Pipeline(
        steps=[("preprocess", preprocess), ("model", Ridge(alpha=1.0))]
    )

    # Advanced model
    rf = RandomForestRegressor(
        n_estimators=50,
        max_depth=20,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    rf_pipe = Pipeline(steps=[("preprocess", preprocess), ("model", rf)])

    print("Evaluating Ridge baseline...")
    ridge_metrics = evaluate_model(ridge, X, y)

    print("Evaluating Random Forest...")
    rf_metrics = evaluate_model(rf_pipe, X, y)

    # Save metrics
    REPORT_DIR.mkdir(exist_ok=True)
    metrics = {"ridge": ridge_metrics, "random_forest": rf_metrics}
    with open(REPORT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Fitting final Random Forest on full January dataset...")
    rf_pipe.fit(X, y)

    # Save final model
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(rf_pipe, MODEL_DIR / "random_forest_model.joblib")

    print("Saved model to models/random_forest_model.joblib")
    print("Saved metrics to reports/metrics.json")
    print("Done.")


if __name__ == "__main__":
    main()
