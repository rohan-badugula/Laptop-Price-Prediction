from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "laptop_data.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

MODEL_FEATURE_COLUMNS = [
    "company",
    "type_name",
    "ram_gb",
    "weight_kg",
    "touchscreen",
    "ips",
    "ppi",
    "cpu_brand",
    "hdd_gb",
    "ssd_gb",
    "gpu_brand",
    "os",
]

CATEGORICAL_FEATURES = [
    "company",
    "type_name",
    "cpu_brand",
    "gpu_brand",
    "os",
]

NUMERICAL_FEATURES = [
    "ram_gb",
    "weight_kg",
    "touchscreen",
    "ips",
    "ppi",
    "hdd_gb",
    "ssd_gb",
]
