from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
IMG_SIZE = (224, 224)
LABELS = ["Bird", "Drone"]

st.set_page_config(page_title="Aerial Object Classifier", page_icon="🛰️", layout="centered")
st.title("🛰️ Aerial Object Classification")
st.write("Upload an aerial image to classify it as **Bird** or **Drone**.")
st.info("This application requires a trained model in the `models/` folder. Train a model using the README instructions.")

available = {name: MODELS / f"{name}_best.keras"
             for name in ("cnn", "efficientnet")
             if (MODELS / f"{name}_best.keras").exists()}

if not available:
    st.warning("No trained model found. Run `python src/train_model.py --model both` first.")
else:
    model_name = st.selectbox("Choose model", list(available.keys()))
    uploaded = st.file_uploader("Upload JPG or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button("Predict", type="primary"):
            with st.spinner("Analyzing image..."):
                model = tf.keras.models.load_model(available[model_name])
                resized = image.resize(IMG_SIZE)
                arr = np.asarray(resized, dtype=np.float32)[None, ...]
                probability_drone = float(model.predict(arr, verbose=0)[0][0])
                prediction = 1 if probability_drone >= 0.5 else 0
                confidence = probability_drone if prediction == 1 else 1 - probability_drone
            st.subheader(f"Prediction: {LABELS[prediction]}")
            st.metric("Confidence", f"{confidence * 100:.2f}%")
            st.caption("Confidence is the model's output score, not a guarantee of correctness.")
