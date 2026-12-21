import numpy as np
from benchmark import match_detections


def test_wrong_class_duplicate_and_missed_detections():
    gt = [
        {"xyxy": [0, 0, 10, 10], "class_id": 2},
        {"xyxy": [30, 30, 40, 40], "class_id": 5},
    ]
    pred = np.array(
        [[0, 0, 10, 10, 0.9, 2], [0, 0, 10, 10, 0.8, 2], [30, 30, 40, 40, 0.9, 7]]
    )
    assert match_detections(pred, gt) == (1, 2, 1)
    assert match_detections(np.zeros((0, 6)), gt) == (0, 0, 2)
