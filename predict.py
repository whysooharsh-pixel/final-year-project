import json
from pathlib import Path

import numpy as np
from tensorflow import keras

MODEL_PATH = Path("models/best_model.keras")
CLASS_NAMES_PATH = Path("models/class_names.json")

IMG_SIZE = (224, 224)

# Load trained model
model = keras.models.load_model(MODEL_PATH)

# Load class names
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)


# Load image
image = keras.utils.load_img(
    "test_image.jpg",
    target_size=IMG_SIZE
)

image_array = keras.utils.img_to_array(image)
image_array = np.expand_dims(image_array, axis=0)

# Predict
predictions = model.predict(image_array, verbose=0)

predicted_index = np.argmax(predictions[0])
predicted_class = class_names[predicted_index]
confidence = predictions[0][predicted_index] * 100

print("\n==============================")
print("     PLANT DISEASE RESULT")
print("==============================")
print("Disease:", predicted_class)
print(f"Confidence: {confidence:.2f}%")
print("==============================")