"""
Confusion matrix visualization and analysis.
"""

import logging
from typing import Optional, Dict
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

logger = logging.getLogger(__name__)


class ConfusionMatrixAnalyzer:
    """Analyze and visualize confusion matrices."""

    def __init__(self):
        self.logger = logger

    def compute(self, y_true, y_pred) -> np.ndarray:
        """
        Compute confusion matrix.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
        """
        self.logger.info("Computing confusion matrix")
        cm = confusion_matrix(y_true, y_pred)
        return cm

    def plot(self, cm: np.ndarray, class_names: list, output_path: Optional[str] = None):
        """
        Plot confusion matrix and optionally save.

        Args:
            cm: Confusion matrix array
            class_names: List of class names
            output_path: Path to save plot image
        """
        self.logger.info("Plotting confusion matrix")

        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest')
        plt.title("Confusion Matrix")
        plt.colorbar()

        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)

        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path)
            self.logger.info(f"Confusion matrix saved to {output_path}")

        plt.close()

    def get_metrics(self, y_true, y_pred, average: str = "macro") -> Dict[str, float]:
        """
        Compute evaluation metrics.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            average: averaging method for multi-class
        """
        self.logger.info("Calculating evaluation metrics")

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
            "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0),
        }
