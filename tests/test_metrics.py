from src.solarguard.metrics import evaluate_predictions


def test_evaluate_predictions_returns_classification_and_soft_label_metrics():
    metrics = evaluate_predictions(
        y_true=[0.0, 0.0, 1.0, 1.0],
        y_pred=[0.1, 0.4, 0.7, 0.9],
        threshold=0.5,
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
    assert metrics["mae"] > 0


def test_roc_auc_is_unavailable_for_one_class():
    metrics = evaluate_predictions([0.0, 0.2], [0.1, 0.3])

    assert metrics["roc_auc"] is None
