import tensorflow as tf
import numpy as np
import cv2
import os

# ==============================
# Load TensorFlow SavedModel (Inference Only)
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Go up to capstone
SAVED_MODEL_PATH = os.path.join(BASE_DIR, "models", "stress_mobilenetv3_cbam_saved", "stress_mobilenetv3_cbam_saved")

print("✅ Loading SavedModel from:", SAVED_MODEL_PATH)

# Load SavedModel
model = tf.saved_model.load(SAVED_MODEL_PATH)

print("✅ SavedModel loaded successfully")

# ==============================
# Prediction Function
# ==============================
def predict_stress(frame):
    """
    Input: OpenCV frame (BGR)
    Output: stress probability (float)
    """

    # Preprocess
    frame = cv2.resize(frame, (224, 224))
    frame = frame.astype("float32") / 255.0
    frame = np.expand_dims(frame, axis=0)

    # Inference with SavedModel
    # Get the serving signature
    infer = model.signatures["serving_default"]

    # Create input tensor
    input_tensor = tf.convert_to_tensor(frame)

    # Run inference
    output = infer(input_tensor)

    # Get the output (assuming the output key is 'dense' or similar)
    # You may need to adjust this based on your model's output signature
    output_key = list(output.keys())[0]  # Get the first output key
    prob = float(output[output_key].numpy()[0][0])

    # Return probability in 0..1 range. Backend converts to 0..100 facial score.
    return prob
