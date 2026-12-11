import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Approximate calibration error against ELPV's soft probability labels."""
    truth = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    error = 0.0
    for index in range(n_bins):
        upper_bound = probabilities < bins[index + 1] if index < n_bins - 1 else probabilities <= bins[index + 1]
        mask = (probabilities >= bins[index]) & upper_bound
        if mask.any():
            error += mask.mean() * abs(probabilities[mask].mean() - truth[mask].mean())
    return float(error)


def evaluate_predictions(y_true, y_pred, threshold=0.5, top_fraction=0.2):
    """Evaluate soft scores and thresholded classification without inventing labels."""
    truth = np.asarray(y_true, dtype=float).reshape(-1)
    probabilities = np.asarray(y_pred, dtype=float).reshape(-1)
    if truth.size == 0 or truth.size != probabilities.size:
        raise ValueError("y_true and y_pred must have the same non-zero number of samples.")
    if not np.isfinite(truth).all() or not np.isfinite(probabilities).all():
        raise ValueError("Evaluation values must be finite.")
    if ((truth < 0) | (truth > 1) | (probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("True and predicted probabilities must be in [0, 1].")
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1].")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1].")

    hard_truth = (truth >= threshold).astype(int)
    hard_prediction = (probabilities >= threshold).astype(int)
    positives = int(hard_truth.sum())
    top_count = max(1, int(np.ceil(len(truth) * top_fraction)))
    top_indices = np.argsort(-probabilities)[:top_count]
    roc_auc = (
        float(roc_auc_score(hard_truth, probabilities))
        if np.unique(hard_truth).size == 2
        else None
    )
    return {
        "mae": float(mean_absolute_error(truth, probabilities)),
        "accuracy": float(accuracy_score(hard_truth, hard_prediction)),
        "precision": float(precision_score(hard_truth, hard_prediction, zero_division=0)),
        "recall": float(recall_score(hard_truth, hard_prediction, zero_division=0)),
        "f1": float(f1_score(hard_truth, hard_prediction, zero_division=0)),
        "confusion_matrix": confusion_matrix(hard_truth, hard_prediction, labels=[0, 1]).tolist(),
        "roc_auc": roc_auc,
        "recall_at_top_fraction": (
            float(hard_truth[top_indices].sum() / positives) if positives else None
        ),
        "top_fraction": float(top_fraction),
        "label_threshold": float(threshold),
        "ece_soft": expected_calibration_error(truth, probabilities),
        "n_samples": int(len(truth)),
        "threshold_note": "Binary metrics treat ELPV scores >= threshold as positive; the original labels are soft probabilities.",
    }
