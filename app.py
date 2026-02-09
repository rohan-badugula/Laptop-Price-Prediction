from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from laptop_price.inference import PredictionInput, load_metadata, predict_price

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻", layout="centered")


@st.cache_data
def get_metadata() -> dict:
    return load_metadata()


def main() -> None:
    st.title("Laptop Price Predictor")
    st.caption("Feature-engineered ML model served with Streamlit")

    metadata = get_metadata()
    options = metadata["ui_options"]
    defaults = metadata["defaults"]

    company = st.selectbox("Brand", options["company"])
    type_name = st.selectbox("Laptop Type", options["type_name"])

    ram_gb = st.selectbox("RAM (GB)", options["ram_gb"])
    weight_kg = st.number_input(
        "Weight (kg)",
        min_value=0.5,
        max_value=5.0,
        value=float(defaults["weight_kg"]),
        step=0.01,
    )

    touchscreen = st.selectbox("Touchscreen", ["No", "Yes"])
    ips = st.selectbox("IPS Panel", ["No", "Yes"])

    screen_size_inch = st.slider(
        "Screen Size (inches)",
        min_value=10.0,
        max_value=18.0,
        value=float(defaults["screen_size_inch"]),
        step=0.1,
    )
    resolution = st.selectbox("Resolution", options["resolution"])

    cpu_brand = st.selectbox("CPU Family", options["cpu_brand"])
    hdd_gb = st.selectbox("HDD (GB)", options["hdd_gb"])
    ssd_gb = st.selectbox("SSD (GB)", options["ssd_gb"])
    gpu_brand = st.selectbox("GPU Brand", options["gpu_brand"])
    os = st.selectbox("Operating System", options["os"])

    if st.button("Predict Price", use_container_width=True):
        payload = PredictionInput(
            company=company,
            type_name=type_name,
            ram_gb=int(ram_gb),
            weight_kg=float(weight_kg),
            touchscreen=1 if touchscreen == "Yes" else 0,
            ips=1 if ips == "Yes" else 0,
            screen_size_inch=float(screen_size_inch),
            resolution=resolution,
            cpu_brand=cpu_brand,
            hdd_gb=int(hdd_gb),
            ssd_gb=int(ssd_gb),
            gpu_brand=gpu_brand,
            os=os,
        )

        predicted_price = predict_price(payload)
        st.success(f"Estimated Laptop Price: INR {predicted_price:,.0f}")


if __name__ == "__main__":
    main()
