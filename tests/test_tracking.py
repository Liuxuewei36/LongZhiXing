import numpy as np
import pytest
from core.lane_tracker import LaneCounter, TrafficTracker


def track(x, y, tid=1, cls=2):
    return np.array([[x - 20, y - 30, x + 20, y + 30, tid, 0.95, cls]], np.float32)


@pytest.mark.parametrize(
    "lane,x,start,end",
    [
        ("上行1", 200, 600, 400),
        ("上行2", 400, 600, 400),
        ("下行1", 600, 400, 600),
        ("下行2", 800, 400, 600),
    ],
)
def test_all_four_lanes(lane, x, start, end):
    counter = LaneCounter()
    counter.update(track(x, start), 0, (1000, 1000))
    counter.update(track(x, end), 1, (1000, 1000))
    assert counter.counts[lane]["轿车"] == 1
    assert len(counter.events) == 1


def test_wrong_direction_and_no_segment_intersection():
    counter = LaneCounter()
    counter.update(track(200, 400), 0, (1000, 1000))
    counter.update(track(200, 600), 1, (1000, 1000))
    counter.update(track(50, 600, 2), 2, (1000, 1000))
    counter.update(track(50, 400, 2), 3, (1000, 1000))
    assert not counter.events


def test_jitter_and_duplicate_id():
    counter = LaneCounter()
    for index, y in enumerate([540, 521, 519, 522, 518, 510, 540, 510]):
        counter.update(track(200, y), index, (1000, 1000))
    assert len(counter.events) == 1


def test_gap_does_not_create_phantom_crossing():
    counter = LaneCounter(max_gap=3)
    counter.update(track(200, 600), 0, (1000, 1000))
    counter.update(track(200, 400), 10, (1000, 1000))
    assert not counter.events


def test_lane_boundary_not_double_counted():
    counter = LaneCounter()
    counter.update(track(300, 600), 0, (1000, 1000))
    counter.update(track(300, 400), 1, (1000, 1000))
    assert len(counter.events) == 1


def test_class_majority_vote():
    counter = LaneCounter()
    for i, (y, cls) in enumerate([(570, 7), (550, 7), (530, 7), (500, 2)]):
        counter.update(track(200, y, cls=cls), i, (1000, 1000))
    assert counter.counts["上行1"]["货车"] == 1


def test_bytetrack_low_confidence_occlusion_and_empty_frames():
    tracker = TrafficTracker(25)
    frame = np.zeros((1000, 1000, 3), np.uint8)
    ids = []
    for i in range(35):
        y = 610 - i * 5
        conf = 0.2 if 8 <= i < 12 else 0.95
        detections = [] if i in (15, 16) else [[180, y - 30, 220, y + 30, conf, 2]]
        tracks = tracker.update(detections, frame)
        ids.extend(int(row[4]) for row in tracks)
    assert len(set(ids)) == 1
    assert tracker.counter.counts["上行1"]["轿车"] == 1


def test_reset_starts_fresh_counts():
    tracker = TrafficTracker()
    assert len(tracker.counter.events) == 0
    assert sum(sum(x.values()) for x in tracker.counter.counts.values()) == 0
