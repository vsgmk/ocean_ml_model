"""
Streamlit application for Ocean AI Verification System.
User interface for AI detection and hazard classification.
"""

import streamlit as st
import logging
import sys
from pathlib import Path
from PIL import Image
import tempfile

# Add project root to path for imports
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from src.inference.pipeline import InferencePipeline

logger = logging.getLogger(__name__)

# Initialize pipeline ONCE (important)
pipeline = InferencePipeline(
    ai_model_path="models/ai_detector/v1/model.pth",
    hazard_model_path="models/hazard_classifier/v1/model.pth",
    ai_config_path="configs/ai_detector_config.yaml",
    hazard_config_path="configs/hazard_model_config.yaml",
    ai_class_mapping_path="models/ai_detector/v1/class_mapping.json",
    hazard_class_mapping_path="models/hazard_classifier/v1/class_mapping.json"
)


def main():
    """Main Streamlit application."""

    st.set_page_config(
        page_title="Ocean AI Verification System",
        page_icon="🌊",
        layout="wide"
    )

    st.title("🌊 Ocean AI Verification System")
    st.markdown("AI-based detection of image authenticity and ocean hazards.")

    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Select a page:",
        ["Home", "AI Detector", "Hazard Classification"]
    )

    if page == "Home":
        st.write("Welcome to the Ocean AI Verification System.")
        st.write("Upload an image to verify authenticity and detect hazards.")

    elif page in ["AI Detector", "Hazard Classification"]:

        uploaded_file = st.file_uploader(
            "Upload an image", type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_column_width=True)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                image.save(tmp.name)
                temp_path = tmp.name

            with st.spinner("Analyzing image..."):
                try:
                    result = pipeline.predict_image(temp_path)

                    st.subheader("🔍 Results")

                    st.write(f"**Authenticity:** {result['authenticity']}")
                    st.write(f"**Authenticity Confidence:** {result['auth_confidence']:.2f}%")

                    if result["authenticity"] == "Real":
                        st.write(f"**Hazard Detected:** {result['hazard']}")
                        st.write(f"**Hazard Confidence:** {result['hazard_confidence']:.2f}%")

                except Exception as e:
                    logger.error(f"Prediction failed: {e}")
                    st.error("An error occurred during prediction.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
