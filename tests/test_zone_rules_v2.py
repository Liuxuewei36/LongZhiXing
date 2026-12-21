"""Regression tests for independent road-arm geometry and transition rules."""

import json
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from core.online_scene_moi import OnlineSceneCounter
from core.zone_transition import ZoneTransition
import scripts.eval_moi_ablation as moi_eval
from utils.ablation_io import get_ablation_row, upsert_ablation_row


def _baseline_stream(**options):
    _, roi, routes, topology = moi_eval.resolve_scene_geometry(
        Path("cam_4.mp4"), 1280 / 960, camera=4, topology_variant="v2"
    )
    counter = OnlineSceneCounter(
        roi, routes, 1280, 960, 15, policy="zone_transition", lost_grace=31,
        topology=topology, **options,
    )
    ne, sw = (0.60, 0.14), (0.08, 0.28)
    nw, se = (0.17, 0.13), (0.84, 0.61)
    frames = [[] for _ in range(38)]
    # Two directions on each road, a source gap, one missing destination frame, a stop.
    for tid, (start, end, cls) in enumerate([
        (ne, sw, 2), (sw, ne, 7), (nw, se, 7), (se, nw, 2),
        (ne, sw, 2), (ne, sw, 2), (ne, ne, 2),
    ], start=1):
        for i, (x, y) in enumerate(np.linspace(start, end, 31)):
            if tid == 6 and i == 26:
                continue
            frame = i + (7 if tid == 5 and i >= 4 else 0)
            frames[frame].append([
                (x - 0.02) * 1280, (y - 0.04) * 960, (x + 0.02) * 1280, y * 960,
                tid, 0.9, cls,
            ])
    for tracks in frames:
        counter.update(tracks, (960, 1280, 3))
    counter.finish()
    return counter


@pytest.mark.parametrize("options", [{}, {"zone_rules": "v1"}], ids=["default", "explicit-v1"])
def test_head_events_and_statuses_on_v2_geometry(options):
    # Recorded before the rule changes at 53776c7. Confirmation frames are one-based.
    counter = _baseline_stream(**options)
    assert [
        (e["track_id"], e["moi_id"], e["status"], e["vehicle_class"], e["event_frame"] + 1)
        for e in counter.events
    ] == [
        (2, 11, "counted", "Truck", 25),
        (1, 5, "counted", "Car", 29),
        (6, 5, "counted", "Car", 31),
    ]
    assert {
        tid: (row["status"], row["zone_status"]) for tid, row in counter.results.items()
    } == {
        1: ("counted", "zone_transition_confirmed"),
        2: ("counted", "zone_transition_confirmed"),
        3: ("right_censored_at_end", "no_stable_zone"),
        4: ("right_censored_at_end", "no_stable_zone"),
        5: ("right_censored_at_end", "zone_temporal_gap"),
        6: ("counted", "zone_transition_confirmed"),
        7: ("right_censored_at_end", "waiting_destination"),
    }


# Independent synthetic junction. At 15 fps dwell is 4 and max_gap is 6.
TOPOLOGY = {
    "arms": {
        "A": [[0.1, 0.4], [0.4, 0.4], [0.4, 0.51], [0.1, 0.51]],
        "B": [[0.5, 0.4], [0.9, 0.4], [0.9, 0.51], [0.5, 0.51]],
        "C": [[0.47, 0.53], [0.9, 0.53], [0.9, 0.8], [0.47, 0.8]],
    },
    "lookup": {("A", "B"): (8, "straight")},
    "zone_transition_enabled": True,
}
SOURCE = [(0.36, 0.5)] * 4
BETWEEN = [(0.41, 0.5), (0.45, 0.5), (0.49, 0.5)]
DEST = [(0.51, 0.5), (0.53, 0.5), (0.55, 0.5), (0.57, 0.5)]
GAP = [None] * 6  # Six missing frames give a frame difference of seven.


def _run(points, rules="v2"):
    engine = ZoneTransition(TOPOLOGY, 1280, 960, 15, zone_rules=rules)
    state, samples, events = {}, [], []
    for frame, point in enumerate(points):
        if point is None:  # Missing observation, distinct from an observed point outside the arms.
            continue
        x, y = point
        conf, cls = (0.95, 7) if frame < 5 else (0.1, 2)
        samples.append([frame, x - 0.02, y - 0.04, x + 0.02, y, conf, cls, x, y])
        event = engine.step(state, samples, inside_seen=True)
        if event is not None:
            events.append((frame + 1, event))
            break
    return state, events


@pytest.mark.parametrize("bad", ["v3", "V2", "", None, 2])
def test_invalid_zone_rules(bad):
    with pytest.raises(ValueError, match="zone_rules"):
        ZoneTransition(TOPOLOGY, 1280, 960, 15, zone_rules=bad)
    with pytest.raises(ValueError, match="zone_rules"):
        OnlineSceneCounter([], [], 1280, 960, 15, zone_rules=bad)
    with pytest.raises(ValueError, match="zone_rules"):
        moi_eval.format_moi_protocol_tag("cam_4.mp4", 900, "roi_exit", "verified_border", zone_rules=bad)
    with pytest.raises(ValueError, match="zone_rules"):
        moi_eval.evaluate_moi_ablation("unused.mp4", zone_rules=bad)


def test_counter_forwards_rules_to_both_engines():
    counter = OnlineSceneCounter(
        [], [], 1280, 960, 15, policy="zone_transition",
        topology={**TOPOLOGY, "auxiliary": TOPOLOGY}, zone_rules="v2",
    )
    assert counter.zone_engine.zone_rules == counter.aux_engine.zone_rules == "v2"


@pytest.mark.parametrize("rules", ["v1", "v2"])
def test_nonfinite_samples_are_rejected_before_computing_gaps(rules):
    engine = ZoneTransition(TOPOLOGY, 1280, 960, 15, zone_rules=rules)
    samples = np.zeros((8, 9))
    samples[:, 0] = [0, 1, 2, 3, np.inf, np.inf, 6, 7]
    with np.errstate(invalid="raise"):
        assert engine.motion(samples, 4, "A", "B") == ({}, "zone_temporal_gap")


@pytest.mark.parametrize("repeats", [1, 2])
def test_recovered_source_keeps_original_window_and_votes(repeats):
    points = [BETWEEN[0]] + SOURCE + (GAP + SOURCE) * repeats + BETWEEN + DEST
    old, events = _run(points, "v1")
    assert not events and old["status"] == "zone_temporal_gap"
    state, events = _run(points)
    assert state["source_idx"] == 1
    (frame, event), = events
    assert frame == len(points)
    assert event["entry_zone_frame"] == 1  # Original zero-based sample index in the stream.
    assert event["observations"] == len(points) - len(GAP) * repeats
    assert (event["moi_id"], event["status"]) == (8, "counted")
    assert event["vehicle_class"] == "Truck"  # Only the original source has truck votes.


@pytest.mark.parametrize("prefix", [
    SOURCE + GAP,
    SOURCE + BETWEEN[:1] + GAP + BETWEEN[1:],
    SOURCE + GAP + SOURCE[:3] + BETWEEN,
    SOURCE + GAP + SOURCE[:2] + [None] + SOURCE + BETWEEN,
    SOURCE + GAP + SOURCE + GAP,
    SOURCE + GAP + SOURCE + BETWEEN + DEST[:1] + GAP,
], ids=["cross-arm", "outside-source", "short-recovery", "interrupted-recovery",
        "valid-then-cross-arm", "valid-then-destination-gap"])
def test_each_unqualified_gap_is_still_rejected(prefix):
    state, events = _run(prefix + DEST)
    assert not events and state["status"] == "zone_temporal_gap"


def test_single_bridge_needs_four_real_destination_observations():
    points = SOURCE + BETWEEN + DEST[:2] + [None] + DEST[2:]
    state, events = _run(points[:-1])
    assert not events and state["run_count"] == 3
    assert state["zone_sequence"] == ["A"]
    state, events = _run(points)
    (frame, event), = events
    assert frame == len(points) and state["run_count"] == 4
    assert event["moi_id"] == 8 and event["observations"] == len(points) - 1
    assert event["destination_zone_frame"] == len(SOURCE + BETWEEN)
    assert not _run(points, "v1")[1]


@pytest.mark.parametrize(("attempt", "count"), [
    (DEST[:2] + [(0.53, 0.52)] + DEST[2:], 2),  # Real membership None
    (DEST[:2] + [(0.53, 0.54)] + DEST[2:], 2),  # Real membership C
    (DEST[:2] + [None, None] + DEST[2:], 2),
    (DEST[:1] + [None] + DEST[1:3] + [None] + DEST[3:], 1),
], ids=["observed-none", "observed-other-arm", "two-missing", "second-single-miss"])
def test_interrupted_destination_restarts_dwell(attempt, count):
    state, events = _run(SOURCE + BETWEEN + attempt)
    assert not events and state["zone_sequence"] == ["A"]
    assert state["run_zone"] == "B" and state["run_count"] == count
    assert not state.get("run_bridged")


def test_missing_frame_never_bridges_source_and_bridge_budget_resets():
    state, events = _run(SOURCE[:2] + [None] + SOURCE[2:])
    assert not events and state["run_count"] == 2 and not state.get("zone_sequence")
    retry = DEST[:1] + [None] + DEST[1:2] + [None] + DEST[:2] + [None] + DEST[2:]
    state, events = _run(SOURCE + BETWEEN + retry)
    assert len(events) == 1 and state["run_count"] == 4


@pytest.fixture
def synthetic_video(tmp_path):
    video = tmp_path / "cam_4.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 15, (160, 120))
    assert writer.isOpened()
    for _ in range(15):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()
    return video


@pytest.fixture
def detector_spy(monkeypatch):
    detector = Mock()
    detector.return_value.name = "stub.pt"
    detector.return_value.detect.return_value = np.empty((0, 6), dtype=np.float32)
    monkeypatch.setattr(moi_eval, "YOLODetector", detector)
    return detector


@pytest.fixture
def full_video_options(tmp_path, synthetic_video):
    gt = tmp_path / "events.csv"
    gt.write_text("video,moi_id,vehicle_class\ncam_4.mp4,5,Car\n", encoding="utf-8")
    info = moi_eval.parse_moi_gt_csv(gt, fps=15, camera=4, video_name=synthetic_video.name)
    assert moi_eval.required_window_frames(
        15, info["effective_max_seconds"], info["window_source"], info["bound_max_frames"]
    ) is None
    return dict(
        video=synthetic_video, gt_csv=gt, max_seconds=None, camera=4, device="cpu",
        weights=tmp_path / "stub.pt", exp_id="full", ablation_csv=tmp_path / "ablation_val.csv",
    )


@pytest.mark.parametrize(("prior", "requested"), [
    pytest.param({}, {"zone_rules": "v2"}, id="rules-v1-to-v2"),
    pytest.param({"zone_rules": "v2"}, {}, id="rules-v2-to-v1"),
    pytest.param({"topology_variant": "v2"}, {}, id="geometry"),
    pytest.param({}, {"policy": "strict"}, id="default-to-strict"),
    pytest.param({"policy": "strict"}, {}, id="strict-to-default"),
    pytest.param({}, {"eval_mode": "confirm"}, id="eval-mode"),
    pytest.param({}, {"border_exit_policy": "observed_only"}, id="border-policy"),
    pytest.param({"video_name": "cam_4_rain.mp4"}, {}, id="video"),
])
def test_full_video_rejects_protocol_change_before_loading(
    full_video_options, detector_spy, prior, requested
):
    table = full_video_options["ablation_csv"]
    fields = dict(
        video_name="cam_4.mp4", decoded_frames=15, eval_mode="roi_exit",
        border_exit_policy="verified_border",
    )
    fields.update(prior)
    tag = moi_eval.format_moi_protocol_tag(**fields)
    upsert_ablation_row("full", csv_path=table, moi_error_pct=10, notes=f"baseline | {tag}")
    before = table.read_bytes()
    with pytest.raises(ValueError, match="Protocol conflict"):
        moi_eval.evaluate_moi_ablation(**full_video_options, **requested)
    detector_spy.assert_not_called()
    detector_spy.return_value.detect.assert_not_called()
    assert table.read_bytes() == before


def test_full_video_checks_actual_frame_count_after_inference(full_video_options, detector_spy):
    table = full_video_options["ablation_csv"]
    tag = moi_eval.format_moi_protocol_tag("cam_4.mp4", 14, "roi_exit", "verified_border")
    upsert_ablation_row("full", csv_path=table, moi_error_pct=10, notes=tag)
    before = table.read_bytes()
    with pytest.raises(ValueError, match="Protocol conflict"):
        moi_eval.evaluate_moi_ablation(**full_video_options)
    detector_spy.assert_called_once()
    detector_spy.return_value.detect.assert_called()
    assert table.read_bytes() == before


@pytest.mark.parametrize("policy", ["strict", "corridor", "verified", "turn_gate"])
def test_non_zone_policies_require_v1(policy, detector_spy):
    with pytest.raises(ValueError, match="zone_rules.*zone_transition"):
        OnlineSceneCounter([], [], 1280, 960, 15, policy=policy, zone_rules="v2")
    with pytest.raises(ValueError, match="zone_rules.*zone_transition"):
        moi_eval.evaluate_moi_ablation("unused.mp4", policy=policy, zone_rules="v2")
    detector_spy.assert_not_called()
    detector_spy.return_value.detect.assert_not_called()
    counter = OnlineSceneCounter([], [], 1280, 960, 15, policy=policy, zone_rules="v1")
    assert counter.policy == policy and counter.zone_engine is None


def test_full_video_strict_v1_records_policy_and_allows_repeat(full_video_options, detector_spy):
    for _ in range(2):
        report = moi_eval.evaluate_moi_ablation(**full_video_options, policy="strict", zone_rules="v1")
        assert report["notes"] == (
            "moi_eval(video=cam_4.mp4, frames=1..15, eval_mode=roi_exit, "
            "border_exit_policy=verified_border, policy=strict)"
        )
    assert detector_spy.call_count == 2


@pytest.mark.parametrize("geometry", ["v1", "v2"])
def test_cli_protocol_guards_and_no_exp_id(
    tmp_path, monkeypatch, geometry, synthetic_video, detector_spy
):
    video = synthetic_video
    gt = tmp_path / "gt.csv"
    gt.write_text(
        "video,camera,moi_id,vehicle_class,count,max_frames,duration_sec,frame_window_1based\n"
        "cam_4.mp4,cam_4,5,Car,2,15,1,1..15\n", encoding="utf-8",
    )
    weights = tmp_path / "stub.pt"
    weights.write_bytes(b"stub")
    engine_rules = []

    def record_counter(*args, **kwargs):
        counter = OnlineSceneCounter(*args, **kwargs)
        engine_rules.append(counter.zone_engine.zone_rules)
        return counter

    monkeypatch.setattr(moi_eval, "OnlineSceneCounter", record_counter)
    table = tmp_path / "ablation_val.csv"
    out = tmp_path / "report.json"
    args = [
        "--video", str(video), "--camera", "4", "--gt-csv", str(gt),
        "--weights", str(weights), "--device", "cpu", "--imgsz", "320",
        "--ablation-csv", str(table), "--output-json", str(out), "--notes", "synthetic",
    ]
    if geometry == "v2":
        args += ["--topology-variant", "v2"]
    assert moi_eval.build_parser().parse_args(args).zone_rules == "v1"
    prefix = (
        "synthetic | moi_eval(video=cam_4.mp4, frames=1..15, eval_mode=roi_exit, "
        "border_exit_policy=verified_border"
    )
    if geometry == "v2":
        prefix += ", topology_variant=v2"
    expected = {"v1": prefix + ")", "v2": prefix + ", zone_rules=v2)"}
    for rule, flags in [("v1", []), ("v2", ["--zone-rules", "v2"])]:
        assert moi_eval.main(args + flags) == 0
        assert engine_rules[-1] == rule
        report = json.loads(out.read_text(encoding="utf-8").lstrip("\ufeff"))
        assert report["notes"] == expected[rule]
        assert report["ablation_csv"] is None and report["ablation_row"] is None
        assert not table.exists()

    for rule, other in [("v1", "v2"), ("v2", "v1")]:
        exp_id = f"synthetic_{rule}"
        run = args + ["--exp-id", exp_id, "--zone-rules"]
        assert moi_eval.main(run + [rule]) == 0
        assert get_ablation_row(exp_id, table)["notes"] == expected[rule]
        before = table.read_bytes()
        runs_before = len(engine_rules)
        detector_spy.reset_mock()
        with pytest.raises(ValueError, match="Protocol conflict"):
            moi_eval.main(run + [other])
        detector_spy.assert_not_called()
        detector_spy.return_value.detect.assert_not_called()
        assert len(engine_rules) == runs_before  # Conflict detected before inference.
        assert table.read_bytes() == before
