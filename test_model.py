import tensorflow as tf
from pathlib import Path

MODEL_PATH = Path("models/resnet50_finetuned_best.keras")

print("Checking model file...")

if not MODEL_PATH.exists():
    print("ERROR: Model file not found!")
else:
    print("Model file found.")
    print("Loading ResNet50 model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nMODEL LOADED SUCCESSFULLY!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", model.count_params())