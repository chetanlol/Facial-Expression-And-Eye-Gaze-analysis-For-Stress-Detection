import cv2
import os
import gc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(BASE_DIR, "ravdess_raw")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset")

# 🔴 CHANGE THIS EACH RUN
TARGET_ACTOR = "Video_Speech_Actor_24"   # <<< CHANGE ACTOR HERE

STRESSED = ["04", "05", "06", "07"]
NORMAL = ["01", "02", "03"]

os.makedirs(os.path.join(OUTPUT_DIR, "stressed"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "normal"), exist_ok=True)

FRAME_RATE = 1
MAX_FRAMES_PER_VIDEO = 25

total_frames = 0

actor_path = os.path.join(INPUT_DIR, TARGET_ACTOR)
print("Processing only:", TARGET_ACTOR)

for root, _, files in os.walk(actor_path):
    for video in files:
        if not video.lower().endswith(".mp4"):
            continue

        video_path = os.path.join(root, video)
        print("\n🎥 Processing:", video_path)

        parts = video.split("-")
        if len(parts) < 3:
            continue

        emotion_code = parts[2]
        if emotion_code in STRESSED:
            label = "stressed"
        elif emotion_code in NORMAL:
            label = "normal"
        else:
            continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            continue

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        interval = max(1, fps // FRAME_RATE)

        frame_idx = 0
        saved = 0

        while saved < MAX_FRAMES_PER_VIDEO:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % interval == 0:
                frame = cv2.resize(frame, (224, 224))
                out_name = f"{TARGET_ACTOR}_{video[:-4]}_{saved}.jpg"
                out_path = os.path.join(OUTPUT_DIR, label, out_name)
                cv2.imwrite(out_path, frame)
                saved += 1
                total_frames += 1

            frame_idx += 1

        cap.release()
        del frame
        gc.collect()

        print(f"✅ Saved {saved} frames")

print("\n🎉 Actor processing completed")
print("📸 Frames saved from this actor:", total_frames)
