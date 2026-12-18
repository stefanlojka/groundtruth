import numpy as np
import pytest

from groundtruth import metrics as M


def test_confusion_counts_at_threshold():
    labels = np.array([1, 1, 0, 0, 1])
    scores = np.array([0.9, 0.4, 0.6, 0.1, 0.5])
    # A score equal to the threshold counts as positive.
    assert M.confusion(labels, scores, 0.5) == (2, 1, 1, 1)


def test_perfect_ranking_scores_one():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert M.average_precision(labels, scores) == pytest.approx(1.0)
    assert M.roc_auc(labels, scores) == pytest.approx(1.0)


def test_average_precision_hand_computed():
    # Ranked by score: 1, 0, 1, 0. Precision at the two positives is 1/1 and 2/3.
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert M.average_precision(labels, scores) == pytest.approx((1.0 + 2 / 3) / 2)


def test_roc_auc_hand_computed_and_ties():
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    # Of the 4 positive/negative pairs, 3 are ordered correctly.
    assert M.roc_auc(labels, scores) == pytest.approx(0.75)
    # A classifier that gives everything the same score is no better than chance.
    assert M.roc_auc(labels, np.full(4, 0.5)) == pytest.approx(0.5)


def test_tied_scores_are_one_operating_point():
    labels = np.array([1, 0, 1, 0])
    precision, recall, thresholds = M.precision_recall_curve(labels, np.full(4, 0.5))
    assert thresholds.tolist() == [0.5]
    assert precision.tolist() == [0.5]
    assert recall.tolist() == [1.0]


def test_best_f1_threshold_picks_margin_midpoint():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    threshold = M.best_f1_threshold(labels, scores)
    # Halfway between the lowest positive (0.7) and highest negative (0.3).
    assert threshold == pytest.approx(0.5)
    assert M.evaluate(labels, scores, threshold).f1 == pytest.approx(1.0)


@pytest.mark.parametrize(
    "scores",
    [
        # Adjacent float32 values whose midpoint rounds (half to even) onto the lower one.
        [np.float32(0.75), np.nextafter(np.float32(0.75), np.float32(1)), np.float32(0.9)],
        # Saturated sigmoid outputs, also adjacent in float32.
        [0.99999988, 0.99999994, 1.0],
    ],
)
def test_best_f1_threshold_never_collapses_onto_the_lower_score(scores):
    labels = np.array([0, 1, 1])
    scores = np.array(scores, dtype=np.float32)
    threshold = M.best_f1_threshold(labels, scores)
    # The threshold must survive the round trip to float32, which the Rust runtime uses.
    assert np.float32(threshold) > scores[0]
    assert M.evaluate(labels, scores, threshold).f1 == pytest.approx(1.0)


def test_precision_recall_curve_handles_empty_and_mismatched():
    p, r, t = M.precision_recall_curve(np.array([]), np.array([]))
    assert len(p) == len(r) == len(t) == 0
    with pytest.raises(ValueError, match="same length"):
        M.precision_recall_curve(np.array([1, 0]), np.array([0.5]))


def test_evaluate_reports_all_fields():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.1])
    m = M.evaluate(labels, scores, 0.5)
    assert (m.true_positives, m.false_positives, m.true_negatives, m.false_negatives) == (
        1,
        1,
        1,
        1,
    )
    assert m.accuracy == m.precision == m.recall == m.f1 == pytest.approx(0.5)


def test_degenerate_inputs_do_not_divide_by_zero():
    no_positives = np.zeros(3, dtype=np.uint8)
    scores = np.array([0.2, 0.5, 0.7])
    assert M.average_precision(no_positives, scores) == 0.0
    assert M.roc_auc(no_positives, scores) == 0.0
    assert M.best_f1_threshold(no_positives, scores) == 0.5
    assert M.evaluate(no_positives, scores, 0.9).precision == 0.0
