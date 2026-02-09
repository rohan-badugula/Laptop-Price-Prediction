from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json

import joblib
import numpy as np
import pandas as pd

from .config import METADATA_PATH, MODEL_FEATURE_COLUMNS, MODEL_PATH
from .features import build_screen_features


@dataclass(frozen=True)
class PredictionInput:
    company: str
    type_name: str
    ram_gb: int
    weight_kg: float
    touchscreen: int
    ips: int
    screen_size_inch: float
    resolution: str
    cpu_brand: str
    hdd_gb: int
    ssd_gb: int
    gpu_brand: str
    os: str


def _build_feature_row(payload: PredictionInput) -> pd.DataFrame:
    screen = build_screen_features(payload.resolution, payload.screen_size_inch)

    feature_row = pd.DataFrame(
        [
            {
                "company": payload.company,
                "type_name": payload.type_name,
                "ram_gb": int(payload.ram_gb),
                "weight_kg": float(payload.weight_kg),
                "touchscreen": int(payload.touchscreen),
                "ips": int(payload.ips),
                "ppi": float(screen.ppi),
                "cpu_brand": payload.cpu_brand,
                "hdd_gb": int(payload.hdd_gb),
                "ssd_gb": int(payload.ssd_gb),
                "gpu_brand": payload.gpu_brand,
                "os": payload.os,
            }
        ]
    )

    return feature_row[MODEL_FEATURE_COLUMNS]


@lru_cache(maxsize=1)
def load_model(model_path: str = str(MODEL_PATH)):
    return joblib.load(model_path)


@lru_cache(maxsize=1)
def load_metadata(metadata_path: str = str(METADATA_PATH)) -> dict:
    with open(metadata_path, "r", encoding="utf-8") as file:
        return json.load(file)


def predict_price(payload: PredictionInput) -> float:
    model = load_model()
    features = _build_feature_row(payload)
    log_price = float(model.predict(features)[0])
    return float(np.exp(log_price))
