import os

# Reduce small numerical differences compared with the Colab environment.
# This must be set before TensorFlow is imported.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("models/resnet50_finetuned_best.keras")
IMG_SIZE = (224, 224)

# Decision threshold selected on the validation set.
# All reported evaluation metrics use this binary decision.
THRESHOLD = 0.39

# Lower edge of the borderline band (display aid only).
# Fake probabilities from BORDERLINE_LOWER up to THRESHOLD are shown as
# "BORDERLINE". The binary decision at THRESHOLD is not changed.
BORDERLINE_LOWER = 0.20

model = tf.keras.models.load_model(MODEL_PATH)


def _decode_to_tensor(image_input):
    """
    Decode the image the same way as the Colab pipeline.

    - bytes: decoded with tf.io.decode_image (same as training/evaluation).
      If TensorFlow cannot decode the file, fall back to PIL.
    - PIL.Image: converted to RGB (kept so older test scripts still work).
    """
    if isinstance(image_input, (bytes, bytearray)):
        raw_bytes = bytes(image_input)
        try:
            tensor = tf.io.decode_image(
                raw_bytes, channels=3, expand_animations=False
            )
            tensor.set_shape([None, None, 3])
            return tensor
        except Exception:
            image_input = Image.open(io.BytesIO(raw_bytes))

    image = image_input.convert("RGB")
    return tf.convert_to_tensor(np.array(image))


def predict_image(image_input):
    # Decode (uint8 tensor, RGB)
    image_tensor = _decode_to_tensor(image_input)

    # Match the training pipeline: TensorFlow bilinear resizing
    image_tensor = tf.image.resize(image_tensor, IMG_SIZE)

    # Match training data type
    image_tensor = tf.cast(image_tensor, tf.float32)

    # Match ResNet50 ImageNet preprocessing
    image_tensor = tf.keras.applications.resnet50.preprocess_input(image_tensor)

    # Add batch dimension
    image_tensor = tf.expand_dims(image_tensor, axis=0)

    # Predict fake probability
    fake_probability = float(model.predict(image_tensor, verbose=0)[0][0])
    real_probability = 1.0 - fake_probability

    # Binary decision (used for all reported metrics)
    if fake_probability >= THRESHOLD:
        prediction = "FAKE"
    else:
        prediction = "REAL"

    # Display verdict with a borderline band
    if fake_probability >= THRESHOLD:
        verdict = "FAKE"
    elif fake_probability >= BORDERLINE_LOWER:
        verdict = "BORDERLINE"
    else:
        verdict = "REAL"

    return {
        "prediction": prediction,
        "verdict": verdict,
        "fake_probability": fake_probability,
        "real_probability": real_probability,
        "threshold": THRESHOLD,
        "borderline_lower": BORDERLINE_LOWER,
    }