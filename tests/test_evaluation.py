import numpy as np
from core.evaluation import DetectionMetrics


def test_perfect_map_and_precision():
    metrics = DetectionMetrics()
    metrics.update(
        np.array([[0, 0, 10, 10, 0.9, 2]]), [{"xyxy": [0, 0, 10, 10], "class_id": 2}]
    )
    result = metrics.compute()
    assert result["map50_pct"] == result["precision_pct"] == result["recall_pct"] == 100


def test_no_prediction_is_not_perfect_precision():
    metrics = DetectionMetrics()
    metrics.update([], [{"xyxy": [0, 0, 10, 10], "class_id": 2}])
    result = metrics.compute()
    assert result["precision_pct"] == result["map50_pct"] == 0
    assert result["fn"] == 1 and result["no_detections_at_operating_threshold"]


def test_duplicate_wrong_class_and_recall_penalty():
    metrics = DetectionMetrics()
    gt = [
        {"xyxy": [0, 0, 10, 10], "class_id": 2},
        {"xyxy": [30, 30, 40, 40], "class_id": 7},
    ]
    metrics.update(
        [[0, 0, 10, 10, 0.9, 2], [0, 0, 10, 10, 0.8, 2], [30, 30, 40, 40, 0.7, 2]], gt
    )
    result = metrics.compute()
    assert result["tp"] == 1 and result["fp"] == 2 and result["fn"] == 1
    assert result["map50_pct"] == 50


def test_ap_uses_low_confidence_candidates_but_operating_precision_does_not():
    metrics = DetectionMetrics(confidence=0.15)
    metrics.update([[0, 0, 10, 10, 0.1, 2]], [{"xyxy": [0, 0, 10, 10], "class_id": 2}])
    result = metrics.compute()
    assert result["precision_pct"] == 0
    assert result["map50_pct"] == 100
