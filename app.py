
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Road Damage Detection",
    page_icon="🛣️",
    layout="wide"
)

# Application title
st.title("🛣️ AI-Based Road Damage Detection")
st.write(
    "Upload a road image to detect possible road damage "
    "using the YOLO deep learning model."
)

st.divider()

# Model path
MODEL_PATH = "models/best.pt"

# Load trained model
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Check models/best.pt")
    st.stop()

model = load_model()

# Upload image
st.subheader("📤 Upload Road Image")

uploaded_file = st.file_uploader(
    "Choose a road image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Road Image")
    st.image(image, use_container_width=True)

    if st.button("🔍 Detect Road Damage"):

        with st.spinner("Analyzing road image..."):

            results = model.predict(
                source=image,
                conf=0.25,
                iou=0.5,
                imgsz=640
            )

            result = results[0]
            annotated_image = result.plot()

            total = len(result.boxes)

            # Detection summary
            st.divider()
            st.subheader("📊 Road Damage Detection Summary")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Total Damage Areas", total)

            with col2:
                if total > 0:
                    highest_confidence = max(
                        float(box.conf[0])
                        for box in result.boxes
                    )

                    st.metric(
                        "Highest Confidence",
                        f"{highest_confidence:.2%}"
                    )
                else:
                    st.metric("Highest Confidence", "0%")

            # Detection details
            st.subheader("🔍 Detection Results")

            if total > 0:

                st.success(
                    f"Detected {total} possible road damage areas."
                )

                for box in result.boxes:

                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0])

                    st.write(
                        f"- {class_name}: {confidence:.2%} confidence"
                    )

            else:
                st.warning(
                    "No road damage detected in this image."
                )

            # Annotated image
            st.subheader("🖼️ Annotated Road Image")

            st.image(
                annotated_image,
                channels="BGR",
                use_container_width=True
            )

st.divider()

st.caption(
    "AI-Based Road Damage Detection | YOLO11 | Python | Streamlit"
)
