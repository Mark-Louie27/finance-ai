import numpy as np

from metrics import compute_metrics
from modeling import MeanProbabilityMetaModel


def test_compute_metrics_includes_probability_quality_scores():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 0])
    y_proba = np.array([0.1, 0.3, 0.8, 0.4])

    result = compute_metrics(y_true, y_pred, y_proba)

    assert 0 <= result["brier"] <= 1
    assert result["log_loss"] >= 0
    assert result["confusion_matrix"] == [[2, 0], [1, 1]]


def test_compute_metrics_handles_single_class_auc():
    result = compute_metrics(
        np.array([1, 1, 1]),
        np.array([1, 0, 1]),
        np.array([0.8, 0.4, 0.7]),
    )

    assert np.isnan(result["auc"])
    assert result["brier"] >= 0
    assert result["log_loss"] >= 0


def test_mean_probability_meta_model_returns_two_class_probabilities():
    model = MeanProbabilityMetaModel()
    base_predictions = np.array([
        [0.2, 0.4, 0.6],
        [0.8, 0.6, 0.4],
    ])

    probabilities = model.predict_proba(base_predictions)

    np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])
    np.testing.assert_allclose(probabilities[:, 1], [0.4, 0.6])
