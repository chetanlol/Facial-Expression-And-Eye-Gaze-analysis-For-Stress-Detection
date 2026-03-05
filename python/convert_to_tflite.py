import tensorflow as tf
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVED_MODEL_PATH = os.path.join(BASE_DIR, "models", "stress_mobilenetv3_cbam_saved", "stress_mobilenetv3_cbam_saved")
TFLITE_MODEL_PATH = os.path.join(BASE_DIR, "models", "stress_mobilenetv3_cbam.tflite")

print("Converting SavedModel to TFLite...")

# Load SavedModel
model = tf.saved_model.load(SAVED_MODEL_PATH)
concrete_func = model.signatures["serving_default"]

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
tflite_model = converter.convert()

# Save TFLite model
with open(TFLITE_MODEL_PATH, "wb") as f:
    f.write(tflite_model)

print(f"TFLite model saved to: {TFLITE_MODEL_PATH}")
print("Conversion complete!")