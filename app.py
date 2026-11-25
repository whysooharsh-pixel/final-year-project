import json
from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow import keras

IMG_SIZE = (224, 224)

# Below this confidence (%), the app warns that the result is unreliable
CONFIDENCE_THRESHOLD = 70

MODEL_PATH = Path("models/best_model.keras")
CLASS_NAMES_PATH = Path("models/class_names.json")

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌱",
    layout="centered"
)

@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names():
    with open(CLASS_NAMES_PATH, "r") as f:
        return json.load(f)


model = load_model()
class_names = load_class_names()


st.title("🌱 Plant Disease Detector")

st.write(
    "Upload a plant leaf image and the AI model will predict "
    "the most likely disease."
)

st.info(
    f"Model: EfficientNetB0 | "
    f"Classes: {len(class_names)}"
)

uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    # Display uploaded image
    st.image(
        uploaded_file,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Load image
    image = keras.utils.load_img(
        uploaded_file,
        target_size=IMG_SIZE
    )

    # Convert image to array
    image_array = keras.utils.img_to_array(image)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Make prediction
    with st.spinner("Analyzing the leaf..."):

        predictions = model.predict(
            image_array,
            verbose=0
        )

    # Get predicted class
    predicted_index = np.argmax(predictions[0])

    predicted_class = class_names[predicted_index]

    confidence = predictions[0][predicted_index] * 100

    st.subheader("🔍 Prediction")

    if confidence >= CONFIDENCE_THRESHOLD:
        st.success(
            f"Detected: {predicted_class}"
        )
    else:
        st.warning(
            f"Low confidence. Best guess: {predicted_class}. "
            "This result may be unreliable. Try a clearer, closer photo "
            "of a single leaf against a plain background."
        )

    st.metric(
        "Confidence",
        f"{confidence:.2f}%"
    )

    st.subheader("📊 Top Predictions")

    top_indices = np.argsort(
        predictions[0]
    )[::-1][:3]

    for index in top_indices:

        disease = class_names[index]
        probability = predictions[0][index] * 100

        st.write(
            f"**{disease}** — {probability:.2f}%"
        )

        st.progress(
            float(predictions[0][index])
        )


st.divider()

st.caption(
    "AI Plant Disease Detection System | "
    "EfficientNetB0 Transfer Learning"
)