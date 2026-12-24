import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

st.set_page_config(page_title="Banana Ripeness Classifier", page_icon="🍌", layout="centered")

MODEL_PATH = Path("efficientnetb0.keras")
CLASSES_PATH = Path("class_names.json")
IMG_SIZE = (224, 224)

@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    classes = json.loads(CLASSES_PATH.read_text()) if CLASSES_PATH.exists() else [
        "overripe", "ripe", "rotten", "unripe"
    ]
    return model, classes

st.title("🍌 Banana Ripeness Classification Dashboard")
st.write("Upload a banana image or use your camera to classify ripeness in real time using **EfficientNetB0**.")

model, class_names = load_model_and_classes()

tab1, tab2 = st.tabs(["Upload Image", "Camera Input"])
image_source = None

with tab1:
    uploaded = st.file_uploader("Choose an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image_source = uploaded

with tab2:
    cam_img = st.camera_input("Take a photo")
    if cam_img is not None:
        image_source = cam_img

if image_source is not None:
    try:
        img = Image.open(image_source).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("Invalid image file. Please upload a valid JPG or PNG image.")
        st.stop()

    st.image(img, caption="Input Image", use_container_width=True)

    # Preprocess (matches EfficientNetB0 training pipeline)
    resized = img.resize(IMG_SIZE)
    arr = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
    arr = preprocess_input(arr)

    t0 = time.perf_counter()
    probs = model.predict(arr, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx]) * 100

    st.success(f"**Prediction:** {pred_class.upper()}")
    col1, col2 = st.columns(2)
    col1.metric("Confidence", f"{confidence:.2f}%")
    col2.metric("Inference Time", f"{elapsed_ms:.1f} ms")

    st.subheader("Class Probabilities")
    prob_dict = {cls: float(p) for cls, p in zip(class_names, probs)}
    st.bar_chart(prob_dict)
else:
    st.info("Upload an image or capture one with your camera to run inference.")