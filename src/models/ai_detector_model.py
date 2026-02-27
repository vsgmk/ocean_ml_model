"""
AI Detector Model.
Detects whether content is AI-generated or human-generated.
"""

import logging
import torch
import torch.nn as nn
import torchvision.models as models

logger = logging.getLogger(__name__)


class AIDetectorModel(nn.Module):
    """Model for detecting AI-generated content."""

    def __init__(self, config: dict):
        """
        Initialize AI detector model.

        Args:
            config: Configuration dictionary (loaded YAML)
        """
        super(AIDetectorModel, self).__init__()

        self.config = config
        self.architecture = config["model"]["architecture"]
        self.num_classes = config["model"]["num_classes"]
        self.pretrained = config["model"].get("pretrained", True)

        self.model = self._build_model()

    def _build_model(self):
        """Build model architecture dynamically."""

        logger.info(f"Building architecture: {self.architecture}")

        if self.architecture == "efficientnet_b3":
            model = models.efficientnet_b3(
                weights=models.EfficientNet_B3_Weights.DEFAULT
            )
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, self.num_classes)

        elif self.architecture == "resnet50":
            model = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT
            )
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, self.num_classes)

        elif self.architecture == "resnet18":
            model = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT
            )
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, self.num_classes)

        else:
            raise ValueError(f"Unsupported architecture: {self.architecture}")

        return model

    def forward(self, x):
        """Forward pass."""
        return self.model(x)
