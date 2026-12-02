"""Evaluation math: accuracy, per-class metrics, confusion matrix shape."""

import numpy as np

from src.config import LABELS
from src.evaluate import compute_evaluation


def test_compute_evaluation_perfect_predictions():
    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    evaluation = compute_evaluation(y_true, y_true.copy())
    assert evaluation["accuracy"] == 1.0
    assert evaluation["num_examples"] == 8
    for label in LABELS:
        pc = evaluation["per_class"][label]
        assert pc["precision"] == 1.0
        assert pc["recall"] == 1.0
        assert pc["f1"] == 1.0
        assert pc["support"] == 2
    cm = np.array(evaluation["confusion_matrix"]["matrix"])
    assert cm.shape == (4, 4)
    assert cm.sum(axis=1).tolist() == [2, 2, 2, 2]  # rows sum to support
    assert np.trace(cm) == 8


def test_compute_evaluation_known_errors():
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y_pred = np.array([0, 1, 1, 1, 2, 3, 3, 3])  # 2 errors
    evaluation = compute_evaluation(y_true, y_pred)
    assert evaluation["accuracy"] == 0.75
    cm = np.array(evaluation["confusion_matrix"]["matrix"])
    assert cm[0, 1] == 1  # one World predicted as Sports
    assert cm[2, 3] == 1  # one Business predicted as Sci/Tech
    assert evaluation["per_class"]["World"]["recall"] == 0.5
    assert evaluation["per_class"]["Sports"]["precision"] == 2 / 3
    assert 0.0 < evaluation["macro_avg"]["f1"] < 1.0
