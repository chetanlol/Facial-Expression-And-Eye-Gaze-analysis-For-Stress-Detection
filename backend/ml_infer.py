import tensorflow as tf
import numpy as np
import cv2
import os

# ==============================
# Load TensorFlow SavedModel (Inference Only)
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Go up to capstone
SAVED_MODEL_PATH = os.path.join(BASE_DIR, "models", "Stress_saved")

print("✅ Loading SavedModel from:", SAVED_MODEL_PATH)

# Load SavedModel
model = tf.saved_model.load(SAVED_MODEL_PATH)

print("✅ SavedModel loaded successfully")

# ==============================
# Prediction Function
# ==============================

# load smile cascade once (classical OpenCV detector)
_smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_smile.xml'
)


def predict_stress(frame):
    """
    Input: OpenCV BGR frame
    Output: tuple (stress_prob, smile_detected)
    """

    # run a very fast smile detector on the original frame before resizing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    smiles = _smile_cascade.detectMultiScale(
        gray,
        scaleFactor=1.7,
        minNeighbors=22,
        minSize=(25, 25)
    )
    smile_flag = len(smiles) > 0
    if smile_flag:
        print("DEBUG: Smile(s) detected, will down‑scale stress")

    # Preprocess for model
    model_input = cv2.resize(frame, (224, 224))
    model_input = model_input.astype("float32") / 255.0
    model_input = np.expand_dims(model_input, axis=0)

    # Inference with SavedModel
    infer = model.signatures["serving_default"]
    input_tensor = tf.convert_to_tensor(model_input)
    output = infer(input_tensor)

    output_key = list(output.keys())[0]
    print(f"DEBUG: Output key: {output_key}")
    print(f"DEBUG: Output shape: {output[output_key].shape}")
    print(f"DEBUG: Output value: {output[output_key].numpy()}")

    prob_array = output[output_key].numpy()
    if prob_array.ndim == 2 and prob_array.shape[0] == 1:
        prob = float(prob_array[0][0])
    elif prob_array.ndim == 1:
        prob = float(prob_array[0])
    elif prob_array.ndim == 0:
        prob = float(prob_array.item())
    else:
        prob = float(prob_array.flatten()[0])

    print(f"DEBUG: Raw prob: {prob}")

    # reduce probability if smiling (heuristic)
    if smile_flag:
        prob *= 0.3  # cut down stress when smiling
        print(f"DEBUG: Adjusted prob after smile: {prob}")

    # clamp
    prob = max(0.0, min(1.0, prob))
    print(f"DEBUG: Final probability: {prob}")

    return prob, smile_flag
