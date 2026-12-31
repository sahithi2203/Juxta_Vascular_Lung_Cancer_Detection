import cv2
import numpy as np
import tensorflow as tf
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

image_name = "LIDC-IDRI-0289_slice_083.png"   # 🔥 change if needed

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
# PREPROCESS INPUT
# =========================

lung_resized = cv2.resize(gray, (256, 256)) / 255.0
vessel_resized = cv2.resize(vessel, (256, 256)) / 255.0

# 🔥 Correct 2-channel input (VERY IMPORTANT)
img_input = np.stack([lung_resized, vessel_resized], axis=-1)
img_input = np.expand_dims(img_input, axis=0)

# =========================
# GRAD-CAM SETUP
# =========================

# Get last convolution layer
last_conv_layer = model.get_layer("conv2d_2")

grad_model = tf.keras.models.Model(
    [model.inputs],
    [last_conv_layer.output, model.output]
)

# =========================
# COMPUTE GRAD-CAM
# =========================

with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(img_input)
    loss = predictions[:, 0]

grads = tape.gradient(loss, conv_outputs)

# Global average pooling
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

conv_outputs = conv_outputs[0]

# Weighted combination
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)

# Convert safely to numpy
if hasattr(heatmap, "numpy"):
    heatmap = heatmap.numpy()

# Normalize safely
heatmap = np.maximum(heatmap, 0)
heatmap = heatmap / (np.max(heatmap) + 1e-8)

# =========================
# RESIZE HEATMAP
# =========================

heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

# =========================
# MASK OUTSIDE LUNGS (CRITICAL)
# =========================

_, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
mask = cv2.resize(mask, (img.shape[1], img.shape[0]))

heatmap = heatmap * (mask / 255.0)

# =========================
# VESSEL OVERLAY (JUxta enhancement)
# =========================

vessel_color = cv2.applyColorMap(vessel, cv2.COLORMAP_JET)
vessel_overlay = cv2.addWeighted(img, 0.7, vessel_color, 0.3, 0)

# =========================
# FINAL HEATMAP OVERLAY
# =========================

heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)

final_output = cv2.addWeighted(vessel_overlay, 0.6, heatmap_color, 0.4, 0)

# =========================
# SAVE RESULT
# =========================

cv2.imwrite("gradcam_output.png", final_output)

print("✅ Grad-CAM output saved!")
