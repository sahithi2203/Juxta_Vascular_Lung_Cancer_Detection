import cv2
import numpy as np
import tensorflow as tf
import os
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================

model = load_model("juxta_vascular_model.h5")

# =========================
# INPUT IMAGE
# =========================

image_name = "LIDC-IDRI-0211_slice_179.png"

lung_path = os.path.join("final_lungs_extracted_dicom", image_name)
vessel_path = os.path.join("final_vessels_lung_images", image_name)

img = cv2.imread(lung_path)
vessel = cv2.imread(vessel_path, 0)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# =========================
# PREPROCESS
# =========================

lung = cv2.resize(gray, (256, 256)) / 255.0
vessel = cv2.resize(vessel, (256, 256)) / 255.0

input_img = np.stack([lung, vessel], axis=-1)
input_img = np.expand_dims(input_img, axis=0)

# =========================
# PREDICTION
# =========================

prediction = model.predict(input_img)[0][0]

# =========================
# GRAD-CAM
# =========================

last_conv_layer = model.get_layer("conv2d_2")

grad_model = tf.keras.models.Model(
    [model.inputs],
    [last_conv_layer.output, model.output]
)

with tf.GradientTape() as tape:
    conv_outputs, preds = grad_model(input_img)
    loss = preds[:, 0]

grads = tape.gradient(loss, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

conv_outputs = conv_outputs[0]
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)

heatmap = np.maximum(heatmap, 0)
heatmap = heatmap / (np.max(heatmap) + 1e-8)

if hasattr(heatmap, "numpy"):
    heatmap = heatmap.numpy()

heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

# =========================
# STRONG LUNG MASK
# =========================

_, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
h = mask.shape[0]
mask[int(h*0.7):, :] = 0  # remove bottom

kernel = np.ones((7,7), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

heatmap = heatmap * (mask / 255.0)

# =========================
# THRESHOLD
# =========================

heat_uint8 = (heatmap * 255).astype(np.uint8)
_, thresh = cv2.threshold(heat_uint8, 100, 255, cv2.THRESH_BINARY)

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

output = img.copy()

best_box = None
max_area = 0

for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    area = w * h

    if area > max_area and area > 150:
        max_area = area
        best_box = (x, y, w, h)

# =========================
# FALLBACK (IMPROVED)
# =========================

if best_box is not None:
    x, y, w, h = best_box

    # shrink box slightly
    pad = int(0.2 * w)
    x += pad
    y += pad
    w -= 2*pad
    h -= 2*pad

    cv2.rectangle(output, (x,y), (x+w, y+h), (0,0,255), 2)

elif prediction > 0.25:
    # use top region (not single pixel)
    _, maxVal, _, maxLoc = cv2.minMaxLoc(heat_uint8)

    x, y = maxLoc

    box_size = 30  # 🔥 smaller box
    x1 = max(0, x - box_size)
    y1 = max(0, y - box_size)
    x2 = min(img.shape[1], x + box_size)
    y2 = min(img.shape[0], y + box_size)

    cv2.rectangle(output, (x1,y1), (x2,y2), (0,0,255), 2)

# =========================
# LABEL
# =========================

if prediction > 0.25:
    label = "MALIGNANT"
    color = (0,0,255)
else:
    label = "BENIGN"
    color = (0,255,0)

cv2.putText(output, label, (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

# =========================
# SAVE
# =========================

cv2.imwrite("final_output.png", output)

print("Prediction:", prediction)
print("Final:", label)
