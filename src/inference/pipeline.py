"""
Inference pipeline for predictions.
Combines AI detection and hazard classification.
"""

import logging
from typing import Dict
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from PIL import Image
import yaml

from src.models.ai_detector_model import AIDetectorModel
from src.models.hazard_model import HazardModel
from src.data.preprocessing import DataPreprocessor

logger = logging.getLogger(__name__)


class InferencePipeline:
    """End-to-end inference pipeline."""

    def __init__(self,
                 ai_model_path: str,
                 hazard_model_path: str,
                 ai_config_path: str,
                 hazard_config_path: str,
                 ai_class_mapping_path: str,
                 hazard_class_mapping_path: str):

        self.device = torch.device("cpu")

        # Load configs
        self.ai_config = self._load_config(ai_config_path)
        self.hazard_config = self._load_config(hazard_config_path)

        # Load models
        self.ai_model = AIDetectorModel(self.ai_config).to(self.device)
        self.hazard_model = HazardModel(self.hazard_config).to(self.device)

        self.ai_model.load_state_dict(torch.load(ai_model_path, map_location=self.device))
        self.hazard_model.load_state_dict(torch.load(hazard_model_path, map_location=self.device))

        self.ai_model.eval()
        self.hazard_model.eval()

        # Preprocessors
        self.ai_preprocessor = DataPreprocessor(self.ai_config)
        self.hazard_preprocessor = DataPreprocessor(self.hazard_config)

        # Load class mappings
        self.ai_classes = self._load_class_mapping(ai_class_mapping_path)
        self.hazard_classes = self._load_class_mapping(hazard_class_mapping_path)

    def _load_config(self, path: str):
        with open(path, "r") as f:
            return yaml.safe_load(f)

    def _load_class_mapping(self, path: str):
        with open(path, "r") as f:
            mapping = json.load(f)
        # Reverse mapping {class_name: index} → {index: class_name}
        return {v: k for k, v in mapping.items()}

    def predict_image(self, image_path: str) -> Dict:

        image = Image.open(image_path).convert("RGB")

        # ----------------------
        # 1️⃣ AI Detection
        # ----------------------
        ai_transform = self.ai_preprocessor.get_inference_transforms()
        ai_tensor = ai_transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            ai_output = self.ai_model(ai_tensor)
            ai_probs = F.softmax(ai_output, dim=1)
            ai_confidence, ai_pred = torch.max(ai_probs, dim=1)

        ai_label = self.ai_classes[ai_pred.item()]
        auth_confidence = ai_confidence.item() * 100

        # If AI generated → stop here
        if ai_label.lower() == "ai":
            return {
                "authenticity": "AI Generated",
                "auth_confidence": auth_confidence,
                "hazard": None,
                "hazard_confidence": None
            }

        # ----------------------
        # 2️⃣ Hazard Detection
        # ----------------------
        hazard_transform = self.hazard_preprocessor.get_inference_transforms()
        hazard_tensor = hazard_transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            hazard_output = self.hazard_model(hazard_tensor)
            hazard_probs = F.softmax(hazard_output, dim=1)
            hazard_confidence, hazard_pred = torch.max(hazard_probs, dim=1)

        hazard_label = self.hazard_classes[hazard_pred.item()]
        hazard_confidence = hazard_confidence.item() * 100

        image.close()
        
        return {
            "authenticity": "Real",
            "auth_confidence": auth_confidence,
            "hazard": hazard_label,
            "hazard_confidence": hazard_confidence
        }


# ----------------------
# Standalone function for Streamlit
# ----------------------

def predict_image(image_path: str):

    pipeline = InferencePipeline(
        ai_model_path="models/ai_detector/v1/model.pth",
        hazard_model_path="models/hazard_classifier/v1/model.pth",
        ai_config_path="configs/ai_detector_config.yaml",
        hazard_config_path="configs/hazard_model_config.yaml",
        ai_class_mapping_path="models/ai_detector/v1/class_mapping.json",
        hazard_class_mapping_path="models/hazard_classifier/v1/class_mapping.json"
    )

    return pipeline.predict_image(image_path)
