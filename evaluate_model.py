import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# =========================
# LOAD MODEL
# =========================

model = load_model("juxta_vascular_model.h5")
print("✅ Model loaded")

# =========================
# PATHS (CHANGE IF NEEDED)
# =========================

lung_folder = "final_lungs_extracted_dicom"
vessel_folder = "final_vessels_lung_images"
excel_path = "clean_labels.xlsx"

# =========================
# LOAD LABELS FROM EXCEL
# =========================

df = pd.read_excel(excel_path)

labels_dict = {}

for _, row in df.iterrows():
    patient_id = str(row["patient_id"]).strip()
    diagnosis = int(row["label"])

    # convert to binary
    if diagnosis == 1:
        labels_dict[patient_id] = 0   # benign
    elif diagnosis in [2, 3]:
        labels_dict[patient_id] = 1   # cancer

print("✅ Labels loaded:", len(labels_dict))

# =========================
# LOAD DATA
# =========================

X = []
y = []

for file in os.listdir(lung_folder):

    if not file.endswith(".png"):
        continue

    # extract patient id
    patient_id = file.split("_slice")[0]

    if patient_id not in labels_dict:
        continue

    lung_path = os.path.join(lung_folder, file)
    vessel_path = os.path.join(vessel_folder, file)

    lung = cv2.imread(lung_path, 0)
    vessel = cv2.imread(vessel_path, 0)

    if lung is None or vessel is None:
        continue

    # preprocess
    lung = cv2.resize(lung, (256, 256)) / 255.0
    vessel = cv2.resize(vessel, (256, 256)) / 255.0

    img = np.stack([lung, vessel], axis=-1)

    X.append(img)
    y.append(labels_dict[patient_id])

X = np.array(X)
y = np.array(y)

print("✅ Data loaded:", X.shape)

# =========================
# PREDICTION
# =========================

pred_probs = model.predict(X)

# same threshold as UI
threshold = 0.25
y_pred = (pred_probs > threshold).astype(int).reshape(-1)

# =========================
# METRICS
# =========================

accuracy = accuracy_score(y, y_pred)
cm = confusion_matrix(y, y_pred)

print("\n==============================")
print("📊 MODEL PERFORMANCE")
print("==============================")

print(f"\nAccuracy: {accuracy:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y, y_pred))

# =========================
# EXTRA METRICS (IMPORTANT)
# =========================

TN, FP, FN, TP = cm.ravel()

precision = TP / (TP + FP + 1e-8)
recall = TP / (TP + FN + 1e-8)
specificity = TN / (TN + FP + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)

print("\nDetailed Metrics:")
print(f"Precision: {precision:.4f}")
print(f"Recall (Sensitivity): {recall:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1-Score: {f1:.4f}")
