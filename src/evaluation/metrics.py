"""
Evaluation metrics for model assessment.
"""

import logging
from typing import Dict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate evaluation metrics for models."""

    def __init__(self):
        self.logger = logger

    def accuracy(self, y_true, y_pred) -> float:
        return accuracy_score(y_true, y_pred)

    def precision(self, y_true, y_pred, average: str = "macro") -> float:
        return precision_score(y_true, y_pred, average=average, zero_division=0)

    def recall(self, y_true, y_pred, average: str = "macro") -> float:
        return recall_score(y_true, y_pred, average=average, zero_division=0)

    def f1(self, y_true, y_pred, average: str = "macro") -> float:
        return f1_score(y_true, y_pred, average=average, zero_division=0)

    def roc_auc(self, y_true, y_probs) -> float:
        """
        Compute ROC-AUC score (for binary classification).

        y_probs: predicted probabilities for positive class
        """
        try:
            return roc_auc_score(y_true, y_probs)
        except Exception:
            return 0.0

    def calculate_all(self, y_true, y_pred, y_probs=None) -> Dict[str, float]:
        metrics = {
            "accuracy": self.accuracy(y_true, y_pred),
            "precision": self.precision(y_true, y_pred),
            "recall": self.recall(y_true, y_pred),
            "f1_score": self.f1(y_true, y_pred),
        }

        if y_probs is not None:
            metrics["roc_auc"] = self.roc_auc(y_true, y_probs)

        return metrics
