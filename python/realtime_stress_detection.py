import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import os

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("⚠️ MediaPipe not available, using simple face detection")

# ==============================
# Reduce CPU pressure
# ==============================
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# ==============================
# Load trained model (MobileNetV3 CBAM version - enhanced accuracy)
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "stress_mobilenetv3_cbam_saved", "stress_mobilenetv3_cbam_saved")

print("✅ Loading model from:", MODEL_PATH)
model = tf.saved_model.load(MODEL_PATH)
infer = model.signatures["serving_default"]
print("✅ Model loaded successfully")
try:
    print("Signature input signature:", infer.structured_input_signature)
    print("Signature outputs:", infer.structured_outputs)
except Exception as e:
    print("Could not inspect model signature:", e)

# ==============================
# Webcam
# ==============================
cap = cv2.VideoCapture(0)

# ==============================
# MediaPipe Face Mesh Setup
# ==============================
if MEDIAPIPE_AVAILABLE:
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    print("✅ MediaPipe Face Mesh initialized")
else:
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    print("✅ OpenCV Cascade Classifier initialized")

# ==============================
# Helper functions
def eye_gaze_score_fn(landmarks, w, h):
    # Use left and right eye landmarks for openness
    left_eye_top = np.array([landmarks.landmark[159].x * w, landmarks.landmark[159].y * h])
    left_eye_bottom = np.array([landmarks.landmark[145].x * w, landmarks.landmark[145].y * h])
    right_eye_top = np.array([landmarks.landmark[386].x * w, landmarks.landmark[386].y * h])
    right_eye_bottom = np.array([landmarks.landmark[374].x * w, landmarks.landmark[374].y * h])

    left_eye_openness = np.linalg.norm(left_eye_top - left_eye_bottom)
    right_eye_openness = np.linalg.norm(right_eye_top - right_eye_bottom)
    avg_openness = (left_eye_openness + right_eye_openness) / 2

    # Normalize openness (example: typical range 8-16 pixels)
    norm_openness = np.clip((avg_openness - 8) / (16 - 8), 0, 1)
    # Higher openness = less stress (so invert)
    eye_gaze_score = (1 - norm_openness) * 100
    return eye_gaze_score
# ==============================
def preprocess(face):
    face = cv2.resize(face, (224, 224))
    face = face.astype(np.float32) / 255.0
    return np.expand_dims(face, axis=0)


def call_infer(input_img):
    """Call the loaded SavedModel signature using the correct input name."""
    try:
        # Use the correct input name from the signature
        return infer(keras_tensor_890=tf.constant(input_img))
    except Exception as e:
        print(f"Inference error: {e}")
        return None

def align_face(frame, landmarks):
    """
    Align face to frontal position using eye landmarks.
    This makes the model invariant to head pose/rotation.
    """
    h, w, _ = frame.shape
    
    # Get eye positions from landmarks
    left_eye_idx = 33  # Left eye landmark
    right_eye_idx = 263  # Right eye landmark
    
    left_eye = np.array([
        landmarks.landmark[left_eye_idx].x * w,
        landmarks.landmark[left_eye_idx].y * h
    ])
    right_eye = np.array([
        landmarks.landmark[right_eye_idx].x * w,
        landmarks.landmark[right_eye_idx].y * h
    ])
    
    # Calculate angle between eyes
    eye_center = (left_eye + right_eye) / 2
    delta_x = right_eye[0] - left_eye[0]
    delta_y = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(delta_y, delta_x))
    
    # Get rotation matrix and rotate image
    rotation_matrix = cv2.getRotationMatrix2D(tuple(eye_center), angle, 1.0)
    aligned_frame = cv2.warpAffine(frame, rotation_matrix, (w, h))
    
    return aligned_frame

# Buffers for temporal smoothing
stress_buffer = deque(maxlen=18)  # Increased from 15
prob_buffer = deque(maxlen=10)  # Increased from 8 for more smoothing

frame_count = 0

# Heart rate scoring function (same as backend)
def hr_score_fn(hr_v):
    def eye_gaze_score_fn(landmarks, w, h):
        # Use left and right eye landmarks for openness
        left_eye_top = np.array([landmarks.landmark[159].x * w, landmarks.landmark[159].y * h])
        left_eye_bottom = np.array([landmarks.landmark[145].x * w, landmarks.landmark[145].y * h])
        right_eye_top = np.array([landmarks.landmark[386].x * w, landmarks.landmark[386].y * h])
        right_eye_bottom = np.array([landmarks.landmark[374].x * w, landmarks.landmark[374].y * h])

        left_eye_openness = np.linalg.norm(left_eye_top - left_eye_bottom)
        right_eye_openness = np.linalg.norm(right_eye_top - right_eye_bottom)
        avg_openness = (left_eye_openness + right_eye_openness) / 2

        # Normalize openness (example: typical range 8-16 pixels)
        norm_openness = np.clip((avg_openness - 8) / (16 - 8), 0, 1)
        # Higher openness = less stress (so invert)
        eye_gaze_score = (1 - norm_openness) * 100
        return eye_gaze_score
    """Score heart rate for stress detection (0-100 scale)"""
    if hr_v < 60:
        return 20  # Low HR, low stress
    if hr_v < 80:
        return 40  # Normal resting HR
    if hr_v < 100:
        return 70  # Elevated HR, moderate stress
    return 90  # High HR, high stress

# ==============================
# Main loop
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    h, w, _ = frame.shape

    label = "NO FACE"
    color = (255, 255, 0)
    eye_gaze_score = 0

    if MEDIAPIPE_AVAILABLE:
        # ====== Use MediaPipe for face mesh ======
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            # Calculate eye gaze score
            eye_gaze_score = eye_gaze_score_fn(landmarks, w, h)

            # -------- Draw spider web face mesh --------
            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                None,
                mp_styles.get_default_face_mesh_tesselation_style()
            )

            # -------- Draw eye contours --------
            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_face_mesh.FACEMESH_LEFT_EYE,
                None,
                mp_styles.get_default_face_mesh_contours_style()
            )
            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_face_mesh.FACEMESH_RIGHT_EYE,
                None,
                mp_styles.get_default_face_mesh_contours_style()
            )

            # -------- Draw iris --------
            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_face_mesh.FACEMESH_LEFT_IRIS,
                None,
                mp_styles.get_default_face_mesh_iris_connections_style()
            )
            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_face_mesh.FACEMESH_RIGHT_IRIS,
                None,
                mp_styles.get_default_face_mesh_iris_connections_style()
            )

            # -------- Get face bounding box from landmarks --------
            landmark_coords = np.array([(lm.x, lm.y) for lm in landmarks.landmark])
            x_coords = (landmark_coords[:, 0] * w).astype(int)
            y_coords = (landmark_coords[:, 1] * h).astype(int)

            x1 = max(0, x_coords.min() - 20)
            y1 = max(0, y_coords.min() - 20)
            x2 = min(w, x_coords.max() + 20)
            y2 = min(h, y_coords.max() + 20)

            # -------- Align face to frontal position --------
            aligned_frame = align_face(frame, landmarks)
            face_roi = aligned_frame[y1:y2, x1:x2]

            if face_roi.size != 0:
                input_img = preprocess(face_roi)

                # -------- DNN prediction on aligned face --------
                try:
                    output = call_infer(input_img)
                    if output is not None:
                        prediction = output['output_0'][0][0].numpy()
                        prob = float(prediction)
                    # Smooth predictions with buffer
                    prob_buffer.append(prob)
                    prob_smoothed = np.mean(list(prob_buffer))

                    # -------- Stress logic --------
                    stress_frame = prob_smoothed > 0.75  # Increased from 0.65
                    stress_buffer.append(stress_frame)

                    # Final decision - requires 13 out of 18 frames (more conservative)
                    stress_final = sum(stress_buffer) >= 13

                    # Convert probabilities to stress scores (0-100 scale)
                    facial_score = prob_smoothed * 100.0

                    # Mock HR for display
                    # Fusion formula: 70% facial, 30% eye gaze (HR removed)
                    fusion_score = 0.7 * facial_score + 0.3 * eye_gaze_score

                    if stress_final:
                        label = "STRESS DETECTED"
                        color = (0, 0, 255)
                    else:
                        label = "NO STRESS"
                        color = (0, 255, 0)

                    # Draw face bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                    # Display scores
                    cv2.putText(frame, f"Facial Score: {facial_score:.1f}%", (x1, y1-55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(frame, f"Eye Gaze Score: {eye_gaze_score:.1f}", (x1, y1-30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.putText(frame, f"Fusion Score: {fusion_score:.1f}", (x1, y1-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

                    # Display alignment status
                    cv2.putText(frame, "ALIGNED", (x1, y2+20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                except Exception as e:
                    print(f"Error during prediction: {e}")
                    label = "ERROR"
                    color = (0, 0, 255)

    else:
        # ====== Fallback to OpenCV Cascade ======
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) > 0:
            x, y, width, height = max(faces, key=lambda f: f[2] * f[3])
            
            face_roi = frame[y:y+height, x:x+width]
            
            if face_roi.size != 0:
                input_img = preprocess(face_roi)

                try:
                    output = call_infer(input_img)
                    prediction = list(output.values())[0][0][0].numpy()
                    prob = float(prediction)
                    
                    # Smooth predictions
                    prob_buffer.append(prob)
                    prob_smoothed = np.mean(list(prob_buffer))
                    
                    stress_frame = prob_smoothed > 0.75
                    stress_buffer.append(stress_frame)
                    stress_final = sum(stress_buffer) >= 13
                    
                    # Calculate scores with fusion (same as backend)
                    facial_score = prob_smoothed * 100.0
                    mock_hr = 75
                    hr_score = hr_score_fn(mock_hr)
                    fusion_score = (0.7 * hr_score) + (0.3 * facial_score)
                    
                    if stress_final:
                        label = "STRESS DETECTED"
                        color = (0, 0, 255)
                    else:
                        label = "NO STRESS"
                        color = (0, 255, 0)
                    
                    cv2.rectangle(frame, (x, y), (x+width, y+height), color, 3)
                    cv2.putText(frame, f"Facial Score: {facial_score:.1f}%", (x, y-60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(frame, f"HR Score: {hr_score:.0f} (Mock: {mock_hr} bpm)", (x, y-35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)
                    cv2.putText(frame, f"Fusion Score: {fusion_score:.1f}", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                    prob = float(prediction)
                    
                    prob_buffer.append(prob)
                    prob_smoothed = np.mean(list(prob_buffer))

                    stress_frame = prob_smoothed > 0.75
                    stress_buffer.append(stress_frame)

                    stress_final = sum(stress_buffer) >= 13

                    if stress_final:
                        label = "STRESS DETECTED"
                        color = (0, 0, 255)
                    else:
                        label = "NO STRESS"
                        color = (0, 255, 0)

                    cv2.rectangle(frame, (x, y), (x+width, y+height), color, 3)
                    cv2.putText(frame, f"Stress Prob: {prob_smoothed:.3f}", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                except Exception as e:
                    print(f"Error during prediction: {e}")
                    label = "ERROR"
                    color = (0, 0, 255)

    # Display status
    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    
    # Display frame count
    cv2.putText(frame, f"Frame: {frame_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Stress Detection - Face Mesh & Eye Gaze", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()

print("✅ Application closed")
