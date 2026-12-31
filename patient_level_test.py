import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================

model = load_model("juxta_vascular_model.h5")

print("✅ Model loaded")

# =========================
# INPUT PATIENT ID
# =========================

patient_id = "LIDC-IDRI-0510"  # 🔥 change this

lung_dir = "final_lungs_extracted_dicom"
vessel_dir = "final_vessels_lung_images"

predictions = []

print(f"\nProcessing patient: {patient_id}\n")

# =========================
# LOOP THROUGH ALL SLICES
# =========================

for file in os.listdir(lung_dir):

    if not file.startswith(patient_id):
        continue

    lung_path = os.path.join(lung_dir, file)
    vessel_path = os.path.join(vessel_dir, file)

    if not os.path.exists(vessel_path):
        continue

    lung_img = cv2.imread(lung_path, 0)
    vessel_img = cv2.imread(vessel_path, 0)

    if lung_img is None or vessel_img is None:
        continue

    lung_img = lung_img / 255.0
    vessel_img = vessel_img / 255.0

    combined = np.stack([lung_img, vessel_img], axis=-1)
    combined = np.expand_dims(combined, axis=0)

    pred = model.predict(combined)[0][0]
    predictions.append(pred)

# =========================
# FINAL DECISION
# =========================

if len(predictions) == 0:
    print("❌ No slices found for this patient")
    exit()

top_k = sorted(predictions, reverse=True)[:10]
avg_pred = np.mean(top_k)

print(f"Total slices used: {len(predictions)}")
print(f"Average prediction score: {avg_pred:.4f}")

# 🔥 FINAL RESULT
if avg_pred > 0.5:
    print("🧠 FINAL PATIENT PREDICTION: CANCER")
else:
    print("🧠 FINAL PATIENT PREDICTION: NON-CANCER")
