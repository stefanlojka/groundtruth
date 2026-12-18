"""Binary classification metrics in plain NumPy.

Written out by hand (instead of importing scikit-learn) because there are only a few of
them and seeing the definitions is part of the point of this project.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Metrics:
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    average_precision: float
    roc_auc: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def confusion(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> tuple[int, int, int, int]:
    """Return (tp, fp, tn, fn) when predicting positive for ``score >= threshold``."""
    truth = labels.astype(bool)
    predicted = scores >= threshold
    tp = int(np.sum(predicted & truth))
    fp = int(np.sum(predicted & ~truth))
    tn = int(np.sum(~predicted & ~truth))
    fn = int(np.sum(~predicted & truth))
    return tp, fp, tn, fn


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def precision_recall_curve(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision and recall at every distinct score, highest score first.

    Returns ``(precision, recall, thresholds)``, all the same length. Entry ``i`` describes
    the classifier that predicts positive for ``score >= thresholds[i]``.
    """
    if len(labels) != len(scores):
        raise ValueError(f"labels ({len(labels)}) and scores ({len(scores)}) must have same length")
    if len(scores) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_truth = labels[order].astype(np.float64)
    # Tied scores cannot be separated by any threshold, so keep only the last of each run.
    last_of_run = np.r_[np.nonzero(np.diff(sorted_scores))[0], len(sorted_scores) - 1]
    tp = np.cumsum(sorted_truth)[last_of_run]
    predicted_positive = last_of_run + 1.0
    total_positive = sorted_truth.sum()
    precision = tp / predicted_positive
    recall = tp / total_positive if total_positive else np.zeros_like(tp)
    return precision, recall, sorted_scores[last_of_run]


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve (step-wise, no interpolation)."""
    if len(labels) == 0 or labels.sum() == 0:
        return 0.0
    precision, recall, _ = precision_recall_curve(labels, scores)
    recall_steps = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_steps * precision))


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative."""
    truth = labels.astype(bool)
    n_pos, n_neg = int(truth.sum()), int((~truth).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    # Mann-Whitney U from average ranks, which handles tied scores correctly.
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    starts = np.r_[0, np.nonzero(np.diff(sorted_scores))[0] + 1]
    ends = np.r_[starts[1:], len(scores)]
    for start, end in zip(starts, ends, strict=True):
        ranks[order[start:end]] = (start + end + 1) / 2.0  # mean of 1-based ranks
    u = ranks[truth].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """The score threshold that maximises F1 on the given data.

    Places the threshold midway between the optimal operating point and the next lower
    distinct score so there is equal margin on both sides of the boundary. The result is
    a float32 value, because the Rust runtime compares scores in float32; when no float32
    lies strictly between the two scores, the optimal operating point itself is returned.
    """
    if len(labels) == 0 or labels.sum() == 0:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )
    best = int(np.argmax(f1))
    upper = float(thresholds[best])
    if best + 1 < len(thresholds):
        lower = float(thresholds[best + 1])
        midpoint = float(np.float32((upper + lower) / 2.0))
        # Adjacent float32 scores have no value between them: rounding would land on one
        # of them, and landing on `lower` would flip that tile to positive.
        if lower < midpoint <= upper:
            return midpoint
    return upper


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> Metrics:
    tp, fp, tn, fn = confusion(labels, scores, threshold)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return Metrics(
        threshold=float(threshold),
        accuracy=_safe_div(tp + tn, tp + fp + tn + fn),
        precision=precision,
        recall=recall,
        f1=_safe_div(2 * precision * recall, precision + recall),
        average_precision=average_precision(labels, scores),
        roc_auc=roc_auc(labels, scores),
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )
