import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# =========================
# STEP 1: LOAD LABELS
# =========================

label_path = "clean_labels.xlsx"
df = pd.read_excel(label_path)

label_dict = dict(zip(df['patient_id'], df['label']))

print("Total labeled patients:", len(label_dict))

# =========================
# STEP 2: LOAD DATA
# =========================

lung_dir = "final_lungs_extracted_dicom"
vessel_dir = "final_vessels_lung_images"

X = []
y = []

print("\nLoading images...\n")

for file in os.listdir(lung_dir):

    if not file.endswith(".png"):
        continue

    # Extract patient ID
    patient_id = file.split('_slice_')[0]

    if patient_id not in label_dict:
        continue

    lung_path = os.path.join(lung_dir, file)
    vessel_path = os.path.join(vessel_dir, file)

    if not os.path.exists(vessel_path):
        continue

    lung_img = cv2.imread(lung_path, cv2.IMREAD_GRAYSCALE)
    vessel_img = cv2.imread(vessel_path, cv2.IMREAD_GRAYSCALE)

    if lung_img is None or vessel_img is None:
        continue

    # Normalize
    lung_img = lung_img / 255.0
    vessel_img = vessel_img / 255.0

    # Combine channels (juxta-vascular)
    combined = np.stack([lung_img, vessel_img], axis=-1)

    X.append(combined)
    y.append(label_dict[patient_id])

    # 🔥 LIMIT (important for laptop)
    if len(X) >= 12000:
        break

X = np.array(X)
y = np.array(y)

print("Data shape:", X.shape)
print("Label distribution:", np.unique(y, return_counts=True))

# =========================
# STEP 3: TRAIN-TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# STEP 4: BUILD CNN MODEL
# =========================

input_layer = Input(shape=(256, 256, 2))

x = Conv2D(32, (3,3), activation='relu')(input_layer)
x = MaxPooling2D(2,2)(x)

x = Conv2D(64, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)

x = Conv2D(128, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)

x = Flatten()(x)

x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)

output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=input_layer, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:\n")
model.summary()

# =========================
# STEP 5: HANDLE IMBALANCE
# =========================

class_weight = {
    0: len(y_train) / np.sum(y_train == 0),
    1: len(y_train) / np.sum(y_train == 1)
}

# =========================
# STEP 6: TRAIN MODEL
# =========================

print("\nTraining model...\n")

history = model.fit(
    X_train, y_train,
    epochs=6,
    batch_size=16,
    validation_data=(X_test, y_test),
    class_weight=class_weight
)

# =========================
# STEP 7: EVALUATION
# =========================

print("\nEvaluating model...\n")

y_pred = model.predict(X_test)
y_pred = (y_pred > 0.5).astype(int)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print("Test Accuracy:", acc)

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# =========================
# STEP 8: SAVE MODEL
# =========================

model.save("juxta_vascular_model.h5")

print("\n✅ MODEL TRAINED & SAVED SUCCESSFULLY")
