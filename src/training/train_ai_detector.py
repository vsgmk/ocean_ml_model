"""
Training script for AI Detector model.
"""

import logging
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import yaml

from src.data.dataset_loader import DatasetLoader
from src.models.ai_detector_model import AIDetectorModel
from src.evaluation.metrics import MetricsCalculator

logger = logging.getLogger(__name__)


class AIDetectorTrainer:
    """Trainer for AI Detector model."""

    def __init__(self, config_path: str):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.config_path = config_path

        # Dataset
        self.dataset_loader = DatasetLoader(config_path)
        self.train_loader = self.dataset_loader.load_train_data("ai_detector")
        self.val_loader = self.dataset_loader.load_val_data("ai_detector")

        # Model
        self.model = AIDetectorModel(self.config).to(self.device)

        # Loss
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config["training"]["learning_rate"]
        )

        # Metrics
        self.metrics_calculator = MetricsCalculator()

        self.epochs = self.config["training"]["epochs"]

    def train(self):

        logger.info("Starting AI Detector training")

        for epoch in range(self.epochs):

            self.model.train()
            total_loss = 0

            for images, labels in self.train_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                self.optimizer.zero_grad()

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(self.train_loader)

            logger.info(f"Epoch [{epoch+1}/{self.epochs}] Loss: {avg_loss:.4f}")

            self.validate()

        self.save_model("models/ai_detector/v1/model.pth")

    def validate(self):

        self.model.eval()

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self.val_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                _, preds = torch.max(outputs, 1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        metrics = self.metrics_calculator.calculate_all(
            all_labels,
            all_preds
        )

        logger.info(f"Validation Metrics: {metrics}")

    def save_model(self, output_path: str):

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), output_path)

        logger.info(f"Model saved to {output_path}")


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    trainer = AIDetectorTrainer(
        config_path="configs/ai_detector_config.yaml"
    )

    trainer.train()
