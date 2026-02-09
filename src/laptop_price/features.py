from __future__ import annotations

from dataclasses import dataclass
import math
import re

import pandas as pd

from .config import MODEL_FEATURE_COLUMNS

RESOLUTION_PATTERN = re.compile(r"(\d+)x(\d+)")


@dataclass(frozen=True)
class ScreenFeatures:
    resolution_x: int
    resolution_y: int
    touchscreen: int
    ips: int
    ppi: float


def parse_gb_value(value: str | int | float) -> int:
    if isinstance(value, (int, float)):
        return int(value)

    match = re.search(r"(\d+)", str(value))
    if not match:
        return 0
    return int(match.group(1))


def parse_weight_kg(value: str | float | int) -> float:
    if isinstance(value, (int, float)):
        return float(value)

    cleaned = str(value).strip().lower().replace("kg", "")
    return float(cleaned)


def parse_resolution(screen_resolution: str) -> tuple[int, int]:
    match = RESOLUTION_PATTERN.search(screen_resolution)
    if not match:
        raise ValueError(f"Could not parse resolution from: {screen_resolution}")
    return int(match.group(1)), int(match.group(2))


def extract_cpu_brand(cpu_value: str) -> str:
    value = cpu_value.lower()
    if "intel core i7" in value:
        return "Intel Core i7"
    if "intel core i5" in value:
        return "Intel Core i5"
    if "intel core i3" in value:
        return "Intel Core i3"
    if "intel" in value:
        return "Other Intel"
    if "amd" in value:
        return "AMD"
    return "Other"


def extract_gpu_brand(gpu_value: str) -> str:
    first_token = str(gpu_value).split()[0]
    return first_token


def normalize_os(os_value: str) -> str:
    value = str(os_value).lower()
    if "windows" in value:
        return "Windows"
    if "mac" in value:
        return "Mac"
    if "linux" in value:
        return "Linux"
    return "Other"


def extract_memory_breakdown(memory_value: str) -> tuple[int, int]:
    memory_text = str(memory_value).replace(".0", "").replace("GB", "").replace("TB", "000")
    parts = [part.strip() for part in memory_text.split("+")]

    hdd = 0
    ssd = 0

    for part in parts:
        match = re.search(r"(\d+)", part)
        if not match:
            continue
        capacity = int(match.group(1))
        lowered = part.lower()

        if "ssd" in lowered:
            ssd += capacity
        elif "hdd" in lowered:
            hdd += capacity
        elif "hybrid" in lowered:
            hdd += capacity
        elif "flash storage" in lowered:
            ssd += capacity

    return hdd, ssd


def build_screen_features(screen_resolution: str, screen_size_inch: float) -> ScreenFeatures:
    resolution_x, resolution_y = parse_resolution(screen_resolution)
    touchscreen = int("touchscreen" in screen_resolution.lower())
    ips = int("ips" in screen_resolution.lower())
    ppi = math.sqrt(resolution_x**2 + resolution_y**2) / screen_size_inch

    return ScreenFeatures(
        resolution_x=resolution_x,
        resolution_y=resolution_y,
        touchscreen=touchscreen,
        ips=ips,
        ppi=ppi,
    )


def build_model_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df["ram_gb"] = df["Ram"].apply(parse_gb_value)
    df["weight_kg"] = df["Weight"].apply(parse_weight_kg)

    screen_features = df.apply(
        lambda row: build_screen_features(row["ScreenResolution"], float(row["Inches"])),
        axis=1,
    )
    df["touchscreen"] = screen_features.apply(lambda value: value.touchscreen)
    df["ips"] = screen_features.apply(lambda value: value.ips)
    df["ppi"] = screen_features.apply(lambda value: value.ppi)

    memory_features = df["Memory"].apply(extract_memory_breakdown)
    df["hdd_gb"] = memory_features.apply(lambda value: value[0])
    df["ssd_gb"] = memory_features.apply(lambda value: value[1])

    df["cpu_brand"] = df["Cpu"].apply(extract_cpu_brand)
    df["gpu_brand"] = df["Gpu"].apply(extract_gpu_brand)
    df["os"] = df["OpSys"].apply(normalize_os)

    features = pd.DataFrame(
        {
            "company": df["Company"],
            "type_name": df["TypeName"],
            "ram_gb": df["ram_gb"],
            "weight_kg": df["weight_kg"],
            "touchscreen": df["touchscreen"],
            "ips": df["ips"],
            "ppi": df["ppi"],
            "cpu_brand": df["cpu_brand"],
            "hdd_gb": df["hdd_gb"],
            "ssd_gb": df["ssd_gb"],
            "gpu_brand": df["gpu_brand"],
            "os": df["os"],
        }
    )

    return features[MODEL_FEATURE_COLUMNS]
