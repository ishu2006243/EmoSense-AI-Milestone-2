"""Evaluation helpers for multi-label emotion classifiers."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)


def _validate_arrays(y_true: np.ndarray, y_probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    targets = np.asarray(y_true, dtype=np.int8)
    probabilities = np.asarray(y_probabilities, dtype=np.float64)
    if targets.ndim != 2 or probabilities.ndim != 2 or targets.shape != probabilities.shape:
        raise ValueError("Targets and probabilities must be equally shaped 2D arrays.")
    if targets.shape[0] == 0 or targets.shape[1] == 0:
        raise ValueError("Evaluation arrays must contain samples and labels.")
    if not np.isfinite(targets).all() or not np.isfinite(probabilities).all():
        raise ValueError("Evaluation arrays must contain only finite values.")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Targets must contain binary 0/1 values.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")
    return targets, probabilities


def predictions_at_threshold(y_probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Convert sigmoid probabilities to binary labels without forcing a positive label."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    return (np.asarray(y_probabilities) >= threshold).astype(np.int8)


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    labels: List[str],
    threshold: float,
) -> Dict[str, Any]:
    """Compute aggregate and per-class metrics; accuracy is exact subset match."""
    targets, probabilities = _validate_arrays(y_true, y_probabilities)
    if len(labels) != targets.shape[1]:
        raise ValueError("The number of label names must match the target width.")

    predictions = predictions_at_threshold(probabilities, threshold)
    per_class_f1 = f1_score(targets, predictions, average=None, zero_division=0)
    supports = targets.sum(axis=0)

    return {
        "threshold": float(threshold),
        "accuracy_definition": "subset_accuracy (all labels for a sample must match exactly)",
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "subset_accuracy": float(accuracy_score(targets, predictions)),
        "hamming_loss": float(hamming_loss(targets, predictions)),
        "per_class": {
            name: {
                "f1": float(per_class_f1[index]),
                "support": int(supports[index]),
                "predicted_positive": int(predictions[:, index].sum()),
            }
            for index, name in enumerate(labels)
        },
    }


def select_threshold(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    labels: List[str],
    candidates: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Select a global threshold by validation macro-F1, breaking ties by micro-F1."""
    targets, probabilities = _validate_arrays(y_true, y_probabilities)
    if len(labels) != targets.shape[1]:
        raise ValueError("The number of label names must match the target width.")
    thresholds = np.asarray(candidates if candidates is not None else np.arange(0.1, 0.901, 0.025))
    if thresholds.ndim != 1 or len(thresholds) == 0 or ((thresholds < 0) | (thresholds > 1)).any():
        raise ValueError("Threshold candidates must be a non-empty 1D array within [0, 1].")

    evaluated = [
        compute_multilabel_metrics(targets, probabilities, labels, float(threshold))
        for threshold in thresholds
    ]
    return max(evaluated, key=lambda result: (result["macro_f1"], result["micro_f1"], -result["threshold"]))