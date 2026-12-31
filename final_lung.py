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

image_name = "LIDC-IDRI-0149_slice_061.png"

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
print("Prediction:", prediction)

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
# LUNG MASK
# =========================

_, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
heatmap = heatmap * (mask / 255.0)

# =========================
# FIND CENTER (TOP REGION)
# =========================

threshold = np.percentile(heatmap, 95)
ys, xs = np.where(heatmap >= threshold)

if len(xs) == 0:
    y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
else:
    x = int(np.mean(xs))
    y = int(np.mean(ys))

# =========================
# OUTPUT IMAGE
# =========================

output = img.copy()

# =========================
# LABEL + CONDITIONAL BOX
# =========================

if prediction > 0.25:
    label = "MALIGNANT"
    color = (0,0,255)

    # 🔥 DRAW BOX ONLY FOR MALIGNANT
    box_size = 30

    x1 = max(0, x - box_size)
    y1 = max(0, y - box_size)
    x2 = min(img.shape[1], x + box_size)
    y2 = min(img.shape[0], y + box_size)

    cv2.rectangle(output, (x1,y1), (x2,y2), (0,0,255), 2)

else:
    label = "BENIGN"
    color = (0,255,0)

cv2.putText(output, label, (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

# =========================
# SAVE
# =========================

cv2.imwrite("final_output.png", output)

print("Final:", label)
