import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================

model = load_model("juxta_vascular_model.h5")
print("✅ Model loaded")

# =========================
# INPUT IMAGE
# =========================

image_name = "LIDC-IDRI-0265_slice_096.png"   # 🔥 change if needed

lung_path = os.path.join("final_lungs_extracted_dicom", image_name)
vessel_path = os.path.join("final_vessels_lung_images", image_name)

# =========================
# LOAD IMAGES
# =========================

img = cv2.imread(lung_path)
vessel = cv2.imread(vessel_path, 0)

if img is None or vessel is None:
    print("❌ Error: Check image paths")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# =========================
# VESSEL OVERLAY
# =========================

vessel_color = cv2.applyColorMap(vessel, cv2.COLORMAP_JET)
overlay = cv2.addWeighted(img, 0.7, vessel_color, 0.3, 0)

output = overlay.copy()

# =========================
# SLIDING WINDOW SETTINGS
# =========================

h, w = gray.shape

PATCH_SIZE = 56   # 🔥 tighter boxes
STRIDE = 28       # 🔥 better scanning

boxes = []

print("\nRunning detection...\n")

# =========================
# DETECTION LOOP
# =========================

for y in range(0, h - PATCH_SIZE, STRIDE):
    for x in range(0, w - PATCH_SIZE, STRIDE):

        patch = gray[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

        # Resize to model input
        patch = cv2.resize(patch, (256, 256))

        # Normalize
        patch = patch / 255.0

        # Create 2-channel input
        patch = np.stack([patch, patch], axis=-1)   # (256,256,2)

        # Add batch dimension
        patch = np.expand_dims(patch, axis=0)       # (1,256,256,2)

        pred = model.predict(patch, verbose=0)[0][0]

        # Store score + location
        boxes.append((pred, x, y))

# =========================
# SELECT TOP REGIONS (IMPORTANT 🔥)
# =========================

# Sort by prediction score (descending)
boxes = sorted(boxes, reverse=True)

# Take top 3 strongest detections
top_boxes = boxes[:3]

# =========================
# DRAW BOXES
# =========================

for (score, x, y) in top_boxes:
    cv2.rectangle(output, (x, y), (x+PATCH_SIZE, y+PATCH_SIZE), (0, 0, 255), 2)
    cv2.putText(output, f"{score:.2f}", (x, y-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

# =========================
# SAVE OUTPUT
# =========================

cv2.imwrite("output_detected.png", output)

print("✅ Detection complete!")
print(f"🎯 Top scores: {[round(b[0],2) for b in top_boxes]}")
print("📁 Saved as: output_detected.png")
