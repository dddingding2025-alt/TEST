import numpy as np

from sleep_n1.metrics import compute_metrics


def test_compute_metrics_contains_n1():
    y_true = np.array([0, 1, 1, 2, 3, 4])
    y_pred = np.array([0, 1, 2, 2, 3, 4])
    metrics = compute_metrics(y_true, y_pred)
    assert "macro_f1" in metrics
    assert "n1_f1" in metrics
    assert metrics["confusion"][1][1] == 1
