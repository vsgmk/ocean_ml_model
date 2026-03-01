"""
Data preprocessing module.
Handles normalization and augmentation for image datasets.
"""

import logging
from typing import Dict
from torchvision import transforms

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Create preprocessing pipelines for training and inference."""

    def __init__(self, config: Dict):
        """
        Initialize the preprocessor with config dictionary.

        Args:
            config: Model configuration dictionary
        """
        self.config = config
        self.image_size = tuple(config["preprocessing"]["image_size"])
        self.augmentation = config["preprocessing"].get("augmentation", False)

    def get_train_transforms(self):
        """Return transformations for training data."""
        transform_list = [
            transforms.Resize(self.image_size),
        ]

        if self.augmentation:
            transform_list.extend([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ])

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

        return transforms.Compose(transform_list)

    def get_val_transforms(self):
        """Return transformations for validation/test data."""
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def get_inference_transforms(self):
        """Return transformations for inference (production use)."""
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
