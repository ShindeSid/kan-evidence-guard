import numpy as np

from metrics import compute_metrics, expected_calibration_error


def test_perfect_predictions_have_ece_near_zero():
    y_true = np.array([0, 0, 1, 1] * 25)
    y_prob = y_true.astype(float)  # perfectly confident and correct
    ece = expected_calibration_error(y_true, y_prob)
    assert ece < 1e-6


def test_ece_detects_overconfidence():
    y_true = np.zeros(100)
    y_prob = np.full(100, 0.9)  # always says 90% positive, but always negative
    ece = expected_calibration_error(y_true, y_prob)
    assert ece > 0.8  # gap should be close to |0.9 - 0.0|


def test_compute_metrics_returns_expected_keys_and_ranges():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=200).astype(float)
    y_prob = rng.uniform(0, 1, size=200)
    m = compute_metrics(y_true, y_prob)
    expected_keys = {"accuracy", "precision", "recall", "f1", "auroc", "pr_auc", "brier", "ece"}
    assert set(m.keys()) == expected_keys
    for k, v in m.items():
        assert 0.0 <= v <= 1.0, f"{k}={v} out of [0,1]"


def test_perfect_classifier_scores_near_one():
    y_true = np.array([0] * 50 + [1] * 50)
    y_prob = np.array([0.01] * 50 + [0.99] * 50)
    m = compute_metrics(y_true, y_prob)
    assert m["accuracy"] > 0.99
    assert m["f1"] > 0.99
    assert m["auroc"] > 0.99
