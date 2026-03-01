"""
Dataset loader module for AI detection and hazard classification.
Handles loading and batching of datasets for training and inference.
"""

import logging
from pathlib import Path
from typing import Tuple
import yaml
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load datasets for AI detector and hazard classifier models."""

    def __init__(self, config_path: str):
        """
        Initialize dataset loader with configuration.

        Args:
            config_path: Path to YAML configuration file
        """
        self.config = self._load_config(config_path)
        self.batch_size = self.config["training"]["batch_size"]
        self.image_size = tuple(self.config["preprocessing"]["image_size"])
        self.augmentation = self.config["preprocessing"]["augmentation"]

    def _load_config(self, config_path: str):
        with open(config_path, "r") as file:
            return yaml.safe_load(file)

    def _get_transforms(self, train: bool = True):
        """Create image transformations."""
        transform_list = []

        transform_list.append(transforms.Resize(self.image_size))

        if train and self.augmentation:
            transform_list.extend([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2)
            ])

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

        return transforms.Compose(transform_list)

    def _create_dataloader(self, dataset_path: Path, train: bool):
        dataset = datasets.ImageFolder(
            root=str(dataset_path),
            transform=self._get_transforms(train=train)
        )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=train,
            num_workers=4,
            pin_memory=True
        )

    def load_train_data(self, dataset_type: str):
        """
        Load training data.

        dataset_type: 'ai_detector' or 'hazard'
        """
        path = Path("data/processed") / dataset_type / "train"
        logger.info(f"Loading training data from {path}")
        return self._create_dataloader(path, train=True)

    def load_val_data(self, dataset_type: str):
        path = Path("data/processed") / dataset_type / "val"
        logger.info(f"Loading validation data from {path}")
        return self._create_dataloader(path, train=False)

    def load_test_data(self, dataset_type: str):
        path = Path("data/processed") / dataset_type / "test"
        logger.info(f"Loading test data from {path}")
        return self._create_dataloader(path, train=False)
