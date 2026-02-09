# Laptop Price Prediction (End-to-End ML + Docker)

A learning-oriented machine learning project that predicts laptop prices from hardware specifications and deploys a Streamlit app in Docker.

Docker Hub image: `rohanbadugula9/laptop_price`  
Link: https://hub.docker.com/r/rohanbadugula9/laptop_price

## Why This Repo Exists

This repository is structured to help you practice:
- data preprocessing and feature engineering for tabular ML
- training and evaluating a regression model
- packaging model artifacts for inference
- containerizing both training and serving workflows

## Project Architecture

```text
.
├── app.py                      # Streamlit UI (inference client)
├── src/laptop_price/
│   ├── config.py               # Paths and feature configuration
│   ├── features.py             # Feature engineering utilities
│   ├── train.py                # Training/evaluation/artifact export
│   └── inference.py            # Model + metadata loading, prediction API
├── scripts/train_model.py      # CLI wrapper for model training
├── data/laptop_data.csv        # Raw training dataset
├── artifacts/                  # Saved model + metadata
├── tests/                      # Basic unit tests for feature logic
├── Dockerfile                  # Multi-stage (trainer + app)
├── docker-compose.yml          # Compose services for train/app
└── README.md
```

## ML Pipeline Explained

### 1. Problem Framing
- Task: regression (predict continuous `Price`)
- Inputs: laptop specs (brand, RAM, CPU, storage, display, OS, etc.)
- Output: estimated price in INR

### 2. Feature Engineering
`src/laptop_price/features.py` transforms raw columns into model-ready fields:
- `Ram` and `Weight` parsed into numeric values
- display text converted into:
  - `touchscreen` (0/1)
  - `ips` (0/1)
  - `ppi` (pixels per inch from resolution and screen size)
- `Memory` split into `hdd_gb` and `ssd_gb`
- CPU/GPU strings reduced to stable categories
- OS values normalized into `Windows`, `Mac`, `Linux`, `Other`

### 3. Modeling
`src/laptop_price/train.py` uses:
- `OneHotEncoder` for categorical features
- passthrough for numeric features
- `RandomForestRegressor` as the final model
- `log(Price)` as target transformation for better stability

### 4. Evaluation
Metrics are calculated on a held-out test split and saved in metadata:
- R2
- MAE
- RMSE

### 5. Artifacts
Training writes:
- `artifacts/model.joblib` (full sklearn pipeline)
- `artifacts/metadata.json` (UI options, defaults, metrics, generation timestamp)

## Inference Flow

1. Streamlit app reads metadata for dropdown options.
2. User inputs a laptop configuration.
3. `PredictionInput` is converted into model features.
4. Model predicts log-price.
5. Prediction is exponentiated back to actual price.

See: `app.py` and `src/laptop_price/inference.py`.

## Local Setup

### Prerequisites
- Python 3.10+
- pip

### Install

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Train Model

```bash
python scripts/train_model.py
```

### Run App

```bash
streamlit run app.py
```

## Docker Setup

## What the Dockerfile teaches

The Dockerfile has two runnable targets:
- `trainer`: runs offline model training and writes artifacts
- `app`: runs the Streamlit UI for inference

This pattern is useful because training and serving often have different lifecycles.

### Build and Run App Image

```bash
docker build --target app -t laptop-price:app .
docker run --rm -p 8501:8501 laptop-price:app
```

### Run Training in Docker

```bash
docker build --target trainer -t laptop-price:trainer .
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" laptop-price:trainer
```

### Using Docker Compose

```bash
docker compose run --rm train
docker compose up app
```

## Pull From Docker Hub

```bash
docker pull rohanbadugula9/laptop_price:latest
docker run --rm -p 8501:8501 rohanbadugula9/laptop_price:latest
```

## Legacy Cleanup Done

Removed old deployment files:
- `Procfile`
- `setup.sh`

The repo now uses direct Streamlit runtime configuration and container-first workflows.

## Suggested Learning Path

1. Run `scripts/train_model.py` and inspect `artifacts/metadata.json`.
2. Trace the transformation logic in `src/laptop_price/features.py`.
3. Launch `streamlit run app.py` and test edge-case inputs.
4. Build both Docker targets and compare their behavior.
5. Push updated images with semantic tags (`v1`, `v2`, etc.) to Docker Hub.
