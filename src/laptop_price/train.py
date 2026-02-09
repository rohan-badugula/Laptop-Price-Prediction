from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    METADATA_PATH,
    MODEL_PATH,
    NUMERICAL_FEATURES,
)
from .features import build_model_features, parse_resolution


def train_model(raw_df: pd.DataFrame, random_state: int = 42) -> tuple[Pipeline, dict[str, float], pd.DataFrame]:
    features = build_model_features(raw_df)
    target = np.log(raw_df["Price"])

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=random_state,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numerical", "passthrough", NUMERICAL_FEATURES),
        ]
    )

    regressor = RandomForestRegressor(
        n_estimators=350,
        min_samples_leaf=1,
        random_state=random_state,
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )

    model.fit(x_train, y_train)

    test_predictions_log = model.predict(x_test)
    test_predictions = np.exp(test_predictions_log)
    y_test_exp = np.exp(y_test)

    metrics = {
        "r2": float(r2_score(y_test_exp, test_predictions)),
        "mae": float(mean_absolute_error(y_test_exp, test_predictions)),
        "rmse": float(mean_squared_error(y_test_exp, test_predictions) ** 0.5),
    }

    return model, metrics, features


def _build_metadata(raw_df: pd.DataFrame, features_df: pd.DataFrame, metrics: dict[str, float]) -> dict:
    resolutions = sorted(
        {
            f"{x}x{y}"
            for x, y in raw_df["ScreenResolution"].map(parse_resolution)
        }
    )

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "algorithm": "RandomForestRegressor",
            "target": "Price",
            "target_transform": "log",
            "metrics": metrics,
        },
        "ui_options": {
            "company": sorted(features_df["company"].unique().tolist()),
            "type_name": sorted(features_df["type_name"].unique().tolist()),
            "cpu_brand": sorted(features_df["cpu_brand"].unique().tolist()),
            "gpu_brand": sorted(features_df["gpu_brand"].unique().tolist()),
            "os": sorted(features_df["os"].unique().tolist()),
            "resolution": resolutions,
            "ram_gb": sorted(features_df["ram_gb"].astype(int).unique().tolist()),
            "hdd_gb": sorted(features_df["hdd_gb"].astype(int).unique().tolist()),
            "ssd_gb": sorted(features_df["ssd_gb"].astype(int).unique().tolist()),
        },
        "defaults": {
            "weight_kg": round(float(features_df["weight_kg"].median()), 2),
            "screen_size_inch": round(float(raw_df["Inches"].median()), 1),
        },
    }

    return metadata


def run_training(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> dict[str, float]:
    raw_df = pd.read_csv(data_path)

    model, metrics, features_df = train_model(raw_df)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metadata = _build_metadata(raw_df=raw_df, features_df=features_df, metrics=metrics)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train laptop price model and save artifacts.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to laptop data CSV")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Output path for model joblib")
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH, help="Output path for metadata JSON")
    args = parser.parse_args()

    metrics = run_training(data_path=args.data, model_path=args.model, metadata_path=args.metadata)
    print("Training complete")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
