import cv2
import numpy as np
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================

model = load_model("juxta_vascular_model.h5")

print("✅ Model loaded")

# =========================
# GIVE TEST IMAGE PATHS
# =========================

lung_path = "final_lungs_extracted_dicom\LIDC-IDRI-0285_slice_071.png"
vessel_path = "final_vessels_lung_images\LIDC-IDRI-0285_slice_071.png"

# =========================
# LOAD IMAGES
# =========================

lung_img = cv2.imread(lung_path, cv2.IMREAD_GRAYSCALE)
vessel_img = cv2.imread(vessel_path, cv2.IMREAD_GRAYSCALE)

# Normalize
lung_img = lung_img / 255.0
vessel_img = vessel_img / 255.0

# Combine (juxta-vascular input)
combined = np.stack([lung_img, vessel_img], axis=-1)

# Add batch dimension
combined = np.expand_dims(combined, axis=0)

# =========================
# PREDICT
# =========================

prediction = model.predict(combined)[0][0]

print("Raw Prediction Score:", prediction)

# =========================
# INTERPRET RESULT
# =========================

if prediction > 0.5:
    print("🧠 Prediction: CANCER")
else:
    print("🧠 Prediction: NON-CANCER")
