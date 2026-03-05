import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

stressed = len(os.listdir(os.path.join(DATASET_DIR, "stressed")))
normal = len(os.listdir(os.path.join(DATASET_DIR, "normal")))

print("Stressed images:", stressed)
print("Normal images:", normal)
