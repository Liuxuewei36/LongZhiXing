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


def test_empty_lanes_disables_default_lane_loading_and_counting():
    counter = LaneCounter(lanes=[])
    assert counter.lanes == []
    assert counter.counts == {}
    assert counter.rows() == []
    counter.update(track(200, 600), 0, (1000, 1000))
    counter.update(track(200, 400), 1, (1000, 1000))
    assert counter.events == []
    assert counter.counts == {}
    assert 1 in counter.states
    assert len(counter.trajectories[1]) == 2


def test_tracker_empty_lanes_skips_panel_and_overlay():
    tracker = TrafficTracker(fps=25, lanes=[])
    assert tracker.counter.lanes == []
    frame = np.full((360, 640, 3), 42, dtype=np.uint8)

    tracks = tracker.update([], frame)
    annotated_empty = tracker.annotate(frame, tracks)
    assert np.array_equal(annotated_empty, frame)

    det = [[300, 200, 360, 280, 0.95, 2]]
    tracks = tracker.update(det, frame)
    annotated = tracker.annotate(frame, tracks)
    assert tracker.counter.events == []
    assert tracker.counter.counts == {}
    assert np.all(annotated[18:140, 18:240] == 42)


@pytest.mark.parametrize("bad_fps", [0, -10, float("nan"), float("inf"), False])
def test_tracker_rejects_invalid_fps(bad_fps):
    with pytest.raises(ValueError, match="fps"):
        TrafficTracker(fps=bad_fps)


def test_annotate_skips_non_vehicle_classes_and_does_not_leak_trajectories():
    tracker = TrafficTracker(fps=25, lanes=[])
    frame = np.full((200, 300, 3), 64, dtype=np.uint8)
    non_vehicle_and_untracked = np.array(
        [
            [20, 20, 80, 90, 99, 0.92, 0],  # class 0 (person), not in CLASS_NAMES
            [100, 40, 160, 110, 88, 0.88, 2],  # vehicle class, never seen by counter.update
        ],
        dtype=np.float32,
    )
    rendered = tracker.annotate(frame, non_vehicle_and_untracked)
    assert 99 not in tracker.counter.trajectories
    assert 88 not in tracker.counter.trajectories
    # Class-0 region must remain untouched
    assert np.all(rendered[15:95, 15:85] == 64)


@pytest.mark.parametrize("shape", [(1, 1, 3), (10, 10, 3), (24, 40, 3), (60, 90, 3)])
def test_annotate_stat_panel_roi_clips_safely_on_small_frames(shape):
    tracker = TrafficTracker(fps=25)
    small_frame = np.full(shape, 120, dtype=np.uint8)
    rendered = tracker.annotate(small_frame, [])
    assert rendered.shape == shape
    assert rendered.dtype == np.uint8

