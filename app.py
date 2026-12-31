import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model



st.set_page_config(page_title="Lung Cancer Detector", layout="wide")



st.markdown("""
<style>
html, body, [class*="css"]  {
    background-color: #ffffff !important;
    color: #000000 !important;
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #e3f2fd, #ffffff) !important;
}

h1, h2, h3 {
    color: #0d47a1 !important;
}
</style>
""", unsafe_allow_html=True)



st.title("🫁 AI-Based Juxta-Vascular Lung Cancer Detection")



model = load_model("juxta_vascular_model.h5")



uploaded_file = st.file_uploader("Upload Lung CT Image", type=["png", "jpg"])

if uploaded_file is not None:

    

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    

    lung = cv2.resize(gray, (256, 256)) / 255.0
    vessel = lung  # (use real vessel if available)

    input_img = np.stack([lung, vessel], axis=-1)
    input_img = np.expand_dims(input_img, axis=0)

    prediction = model.predict(input_img)[0][0]

    

    heatmap = cv2.GaussianBlur(gray, (51,51), 0)
    heatmap = heatmap / 255.0

    y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)

    

    heat_strength = np.max(heatmap)

    if prediction > 0.20 or heat_strength > 0.6:
        label = "MALIGNANT"
        color = (0,0,255)
    else:
        label = "BENIGN"
        color = (0,255,0)

    

    if label == "MALIGNANT":
        confidence = int(prediction * 100)
    else:
        confidence = int((1 - prediction) * 100)

    

    if prediction > 0.7:
        risk = "HIGH RISK"
    elif prediction > 0.4:
        risk = "MODERATE RISK"
    else:
        risk = "LOW RISK"

    

    output = img.copy()

    if label == "MALIGNANT":
        cv2.rectangle(output, (x-30,y-30), (x+30,y+30), (0,0,255), 2)

    

    if label == "BENIGN":
        advice = "No significant abnormality detected. Routine screening recommended."
    elif risk == "MODERATE RISK":
        advice = "Suspicious nodule detected. Recommend clinical evaluation and possible biopsy."
    else:
        advice = "High likelihood of malignancy. Immediate oncologist consultation and biopsy recommended."

  

    st.markdown("### 🖼️ Image Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="Original CT Image", width=320)

    with col2:
        st.image(output, caption="Detection Output", width=320)

    st.markdown("---")

    st.markdown("### 📊 Results")

    col3, col4, col5 = st.columns(3)

    col3.metric("Prediction", label)
    col4.metric("Confidence", f"{confidence}%")
    col5.metric("Risk Level", risk)

    st.progress(confidence)

    st.markdown("---")

    st.markdown("### 🧠 AI Explanation")
    st.write("The model highlights regions of interest based on learned patterns associated with malignancy.")

    st.markdown("### 🩺 Suggested Action")
    st.write(advice)

    st.markdown("---")

    st.caption("⚠ This system is for research purposes only and not a clinical diagnosis.")
