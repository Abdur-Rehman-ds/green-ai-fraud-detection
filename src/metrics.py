"""Evaluation metrics for the fraud class (Class = 1)."""
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score


def evaluate(y_true, y_score, threshold=0.5):
    """Compute precision, recall, F1 and PR-AUC for the fraud class.

    Parameters
    ----------
    y_true : array-like of 0/1 labels (1 = fraud)
    y_score : array-like of predicted fraud probabilities (from predict_proba[:, 1])
    threshold : float
        A score >= threshold is predicted as fraud. Precision, recall and F1
        use this threshold. PR-AUC uses the raw scores and ignores it.

    Returns
    -------
    dict with keys: precision, recall, f1, pr_auc (plain Python floats).
    Accuracy is intentionally not computed (FR-14).
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    if y_true.shape != y_score.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_score {y_score.shape}")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")
    if y_true.sum() == 0:
        raise ValueError("y_true has no fraud rows; metrics for the fraud class are undefined.")
    if np.isnan(y_score).any():
        raise ValueError("y_score contains NaN.")

    y_pred = (y_score >= threshold).astype(int)

    return {
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score, pos_label=1)),
    }
