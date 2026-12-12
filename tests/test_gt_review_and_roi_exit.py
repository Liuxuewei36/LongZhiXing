"""Unit tests for 4-way ROI-exit evidence classification, border-exit policies,
provenance & window binding (10s vs 60s, rain/cam_10/cam_5 mismatches, short decode),
protocol notes / overwrite guard, and review-pack protection.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import scripts.eval_moi_ablation as moi_eval
import scripts.gt_review_pack as review_pack
from utils.ablation_io import get_ablation_row, upsert_ablation_row
from utils.paths import strip_bom_headers

# cam_4-like ROI: interior top boundary, border-coincident left/right/bottom edges
CAM4_LIKE_ROI = np.array(
    [[0.0, 0.20], [0.50, 0.10], [1.0, 0.25], [1.0, 1.0], [0.0, 1.0]],
    dtype=np.float32,
)

# cam_5-like ROI: right boundary recessed at x=0.80 (256 px away from right image border on 1280x960)
RECESSED_RIGHT_ROI = np.array(
    [[0.0, 0.20], [0.80, 0.20], [0.80, 1.0], [0.0, 1.0]],
    dtype=np.float32,
)


def _write_dummy_video(path: Path, *, frames: int, fps: float, size: tuple[int, int] = (320, 240)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    w, h = size
    for idx in range(frames):
        writer.write(np.full((h, w, 3), 30 + (idx % 7), dtype=np.uint8))
    writer.release()
    return path


def _stub_zero_detector(monkeypatch, target_module) -> None:
    monkeypatch.setattr(
        target_module,
        "YOLODetector",
        lambda accel, weights, warmup=False, lane_tiles=False: SimpleNamespace(
            name="stub_detector.pt",
            detect=lambda frame, conf=0.1: np.empty((0, 6), dtype=np.float32),
        ),
    )


def test_roi_exit_evidence_classification_observed_border_stationary_noncoincident_and_lost():
    fps = 15.0
    window_frames = 900
    source_size = (1280, 960)

    # 1. observed_roi_exit: approaches from outside, 1-frame entry jitter at F181, traverses ROI,
    #    then full bbox separates from top interior ROI edge at 0-based 225 (1-based 226)
    obs_observed = [
        (179, 0.46, 0.02, 0.50, 0.08, False),
        (180, 0.45, 0.12, 0.51, 0.20, True),
        (181, 0.46, 0.02, 0.50, 0.08, False),  # 1-frame entry boundary jitter -> must NOT trigger early exit
        *[(f, 0.45, 0.30, 0.52, 0.40, True) for f in range(182, 225)],
        *[(f, 0.46, 0.02, 0.50, 0.08, False) for f in range(225, 230)],
    ]
    res_obs = moi_eval.resolve_track_roi_exit(
        obs_observed, CAM4_LIKE_ROI, fps, window_frames=window_frames, source_size=source_size
    )
    assert res_obs["roi_exit_status"] == "observed_roi_exit"
    assert res_obs["roi_exit_frame_1based"] == 226
    assert res_obs["exit_is_inferred"] is False
    assert res_obs["in_window"] is True

    # 2. Valid inferred_border_roi_exit:
    #    - Last bbox x1 = 0.005 * 1280 = 6.4 px <= 32 px from left border; CAM4_LIKE_ROI left edge is at x=0 (0 px <= 16 px)
    #    - Continuous terminal outward movement toward left border
    #    - Disappears at 0-based 320 (last_visible=321, first_missing=322 < 900)
    obs_valid_border = []
    for idx, f in enumerate(range(305, 321)):
        x1 = max(0.005, 0.16 - idx * 0.011)
        obs_valid_border.append((f, x1, 0.60, x1 + 0.06, 0.72, True))
    res_border = moi_eval.resolve_track_roi_exit(
        obs_valid_border, CAM4_LIKE_ROI, fps, window_frames=window_frames, source_size=source_size
    )
    assert res_border["roi_exit_status"] == "inferred_border_roi_exit"
    assert res_border["border_side"] == "left"
    assert res_border["last_visible_frame_1based"] == 321
    assert res_border["first_missing_frame_1based"] == 322
    assert res_border["roi_exit_frame_1based"] == 322
    assert res_border["exit_is_inferred"] is True
    assert res_border["in_window"] is True

    # 3. Border-adjacent (x1 = 8 px from left border where ROI coincides) & disappears before cutoff,
    #    WITHOUT outward movement (stationary / slight inward drift) -> MUST be lost_inside_roi!
    obs_border_no_outward = [
        (340, 0.006, 0.55, 0.066, 0.67, True),
        (341, 0.006, 0.56, 0.066, 0.68, True),
        (342, 0.007, 0.57, 0.067, 0.69, True),
        (343, 0.007, 0.58, 0.067, 0.70, True),
        (344, 0.008, 0.59, 0.068, 0.71, True),
    ]
    res_no_outward = moi_eval.resolve_track_roi_exit(
        obs_border_no_outward, CAM4_LIKE_ROI, fps, window_frames=window_frames, source_size=source_size
    )
    assert res_no_outward["roi_exit_status"] == "lost_inside_roi"
    assert res_no_outward["roi_exit_frame_1based"] is None
    assert res_no_outward["exit_is_inferred"] is None
    assert res_no_outward["last_visible_frame_1based"] == 345
    assert res_no_outward["first_missing_frame_1based"] == 346
    assert res_no_outward["in_window"] is False

    # 3b. Drove toward left border earlier, then stopped still for last 2 frames before disappearing -> lost_inside_roi!
    obs_stopped_at_border = [
        (350, 0.030, 0.55, 0.090, 0.67, True),
        (351, 0.015, 0.55, 0.075, 0.67, True),
        (352, 0.008, 0.55, 0.068, 0.67, True),
        (353, 0.008, 0.55, 0.068, 0.67, True),
        (354, 0.008, 0.55, 0.068, 0.67, True),
    ]
    res_stopped = moi_eval.resolve_track_roi_exit(
        obs_stopped_at_border, CAM4_LIKE_ROI, fps, window_frames=window_frames, source_size=source_size
    )
    assert res_stopped["roi_exit_status"] == "lost_inside_roi"
    assert res_stopped["in_window"] is False

    # 4. Border-adjacent with strong outward rightward motion, BUT ROI right edge is recessed (x=0.80, 256 px from border):
    #    To even overlap RECESSED_RIGHT_ROI while touching x=1280, use a wide truck box [0.78..0.995] moving right;
    #    ROI does NOT coincide with right image border -> MUST be lost_inside_roi!
    obs_noncoincident_roi = [
        (360, 0.74, 0.55, 0.955, 0.70, True),
        (361, 0.75, 0.55, 0.965, 0.70, True),
        (362, 0.76, 0.55, 0.975, 0.70, True),
        (363, 0.77, 0.55, 0.985, 0.70, True),
        (364, 0.78, 0.55, 0.995, 0.70, True),
    ]
    res_noncoincident = moi_eval.resolve_track_roi_exit(
        obs_noncoincident_roi,
        RECESSED_RIGHT_ROI,
        fps,
        window_frames=window_frames,
        source_size=source_size,
    )
    assert res_noncoincident["roi_exit_status"] == "lost_inside_roi"
    assert res_noncoincident["in_window"] is False

    # 5. Mid-ROI lost track (far from all borders) -> lost_inside_roi
    obs_mid_lost = [(f, 0.45, 0.50, 0.53, 0.62, True) for f in range(400, 415)]
    res_mid_lost = moi_eval.resolve_track_roi_exit(
        obs_mid_lost, CAM4_LIKE_ROI, fps, window_frames=window_frames, source_size=source_size
    )
    assert res_mid_lost["roi_exit_status"] == "lost_inside_roi"
    assert res_mid_lost["last_visible_frame_1based"] == 415
    assert res_mid_lost["first_missing_frame_1based"] == 416
    assert res_mid_lost["in_window"] is False


def test_border_exit_policy_observed_only_vs_verified_border_and_confirm_mode():
    fps = 15.0
    window_frames = 900

    # Track 1: observed_roi_exit (MOI 8 Car)
    obs_1 = [(f, 0.45, 0.30, 0.52, 0.40, True) for f in range(100, 120)] + [
        (f, 0.46, 0.02, 0.50, 0.08, False) for f in range(120, 125)
    ]
    # Track 2: valid inferred_border_roi_exit (MOI 4 Car driving off left image border)
    obs_2 = [
        (
            200 + i,
            max(0.0, 0.14 - i * 0.011),
            0.60,
            0.20 - i * 0.011,
            0.72,
            True,
        )
        for i in range(14)
    ]
    # Track 3: in_transit_at_cutoff (confirmed at F885, still in ROI at F900, MOI 2 Car)
    obs_3 = [(f, 0.40, 0.40, 0.48, 0.52, True) for f in range(870, 900)]
    # Track 4: lost_inside_roi (confirmed at F410, vanished mid-ROI at F418, MOI 5 Car)
    obs_4 = [(f, 0.45, 0.50, 0.53, 0.62, True) for f in range(395, 418)]

    official_events = [
        {"track_id": 1, "moi_id": 8, "movement": "straight", "vehicle_class": "Car", "event_frame": 110},
        {"track_id": 2, "moi_id": 4, "movement": "right", "vehicle_class": "Car", "event_frame": 208},
        {"track_id": 3, "moi_id": 2, "movement": "straight", "vehicle_class": "Car", "event_frame": 884},
        {"track_id": 4, "moi_id": 5, "movement": "straight", "vehicle_class": "Car", "event_frame": 409},
    ]
    obs_map = {1: obs_1, 2: obs_2, 3: obs_3, 4: obs_4}
    gt_counts = {(8, "Car"): 1, (4, "Car"): 1}  # GT = 2 vehicles

    # Policy A: verified_border (default) -> counts Track 1 + Track 2 -> error = 0.0%; observed_only ref = 50.0%
    recs_vb, active_vb, obs_ref_vb, ev_vb = moi_eval.build_evaluated_events(
        official_events,
        obs_map,
        CAM4_LIKE_ROI,
        fps,
        window_frames,
        eval_mode="roi_exit",
        border_exit_policy="verified_border",
        effective_max_seconds=60.0,
    )
    assert ev_vb == {
        "observed_roi_exit": 1,
        "inferred_border_roi_exit": 1,
        "in_transit_at_cutoff": 1,
        "lost_inside_roi": 1,
    }
    assert active_vb == {(8, "Car"): 1, (4, "Car"): 1}
    assert obs_ref_vb == {(8, "Car"): 1}
    assert moi_eval.compute_moi_error_metrics(active_vb, gt_counts)["moi_error_pct"] == pytest.approx(0.0)
    assert moi_eval.compute_moi_error_metrics(obs_ref_vb, gt_counts)["moi_error_pct"] == pytest.approx(50.0)

    # Policy B: observed_only -> excludes inferred_border_roi_exit (Track 2)! Only Track 1 counted -> error = 50.0%
    recs_oo, active_oo, obs_ref_oo, ev_oo = moi_eval.build_evaluated_events(
        official_events,
        obs_map,
        CAM4_LIKE_ROI,
        fps,
        window_frames,
        eval_mode="roi_exit",
        border_exit_policy="observed_only",
        effective_max_seconds=60.0,
    )
    assert ev_oo == ev_vb
    assert active_oo == {(8, "Car"): 1}
    assert obs_ref_oo == {(8, "Car"): 1}
    by_tid_oo = {r["track_id"]: r for r in recs_oo}
    assert by_tid_oo[1]["counted_in_eval_mode"] is True
    assert by_tid_oo[2]["counted_in_eval_mode"] is False
    assert by_tid_oo[2]["roi_exit_status"] == "inferred_border_roi_exit"
    assert by_tid_oo[2]["exit_is_inferred"] is True

    # Mode C: confirm -> scores by confirmation frame (all 4 confirmed in 1..900), unaffected by border_exit_policy!
    _, active_conf_vb, _, _ = moi_eval.build_evaluated_events(
        official_events,
        obs_map,
        CAM4_LIKE_ROI,
        fps,
        window_frames,
        eval_mode="confirm",
        border_exit_policy="verified_border",
        effective_max_seconds=60.0,
    )
    _, active_conf_oo, _, _ = moi_eval.build_evaluated_events(
        official_events,
        obs_map,
        CAM4_LIKE_ROI,
        fps,
        window_frames,
        eval_mode="confirm",
        border_exit_policy="observed_only",
        effective_max_seconds=60.0,
    )
    assert active_conf_vb == active_conf_oo == {
        (8, "Car"): 1,
        (4, "Car"): 1,
        (2, "Car"): 1,
        (5, "Car"): 1,
    }


def test_frame_900_included_frame_901_excluded_and_cutoff_in_transit(tmp_path):
    fps = 15.0
    window_frames = 900  # 1-based frames 1..900 == [0.000, 60.000)s

    # Track 201: First separated frame is 0-based 899 (1-based 900, 59.933s) -> INCLUDED!
    obs_201 = [(f, 0.45, 0.25, 0.52, 0.35, True) for f in range(870, 899)] + [
        (899, 0.46, 0.02, 0.50, 0.07, False)
    ]

    # Track 202: First separated frame is 0-based 900 (1-based 901, 60.000s, outside window) -> EXCLUDED!
    obs_202 = [(f, 0.45, 0.25, 0.52, 0.35, True) for f in range(875, 900)] + [
        (900, 0.46, 0.02, 0.50, 0.07, False)
    ]

    # Track 203: Touching left border with outward motion, STILL visible on 1-based frame 900 (0-based 899) ->
    # did NOT disappear before cutoff -> in_transit_at_cutoff (NOT inferred_border_roi_exit)!
    obs_203 = [
        (886 + i, max(0.004, 0.14 - i * 0.011), 0.62, max(0.004, 0.14 - i * 0.011) + 0.06, 0.74, True)
        for i in range(14)  # ends at 0-based 899 == 1-based 900
    ]

    # Track 205: Broken >1s tracking jump (inside at 500, reappears outside 25 frames later at 525) -> lost_inside_roi
    obs_205 = [(f, 0.45, 0.45, 0.52, 0.55, True) for f in range(485, 501)] + [
        (525, 0.45, 0.02, 0.50, 0.07, False)
    ]

    official_events = [
        {"track_id": 201, "moi_id": 2, "movement": "straight", "vehicle_class": "Car", "event_frame": 880},
        {"track_id": 202, "moi_id": 2, "movement": "straight", "vehicle_class": "Car", "event_frame": 885},
        {"track_id": 203, "moi_id": 4, "movement": "right", "vehicle_class": "Car", "event_frame": 888},
        {"track_id": 205, "moi_id": 6, "movement": "left", "vehicle_class": "Car", "event_frame": 495},
    ]
    records, pred_counts, obs_only_counts, ev_counts = moi_eval.build_evaluated_events(
        official_events,
        {201: obs_201, 202: obs_202, 203: obs_203, 205: obs_205},
        CAM4_LIKE_ROI,
        fps,
        window_frames,
        eval_mode="roi_exit",
        border_exit_policy="verified_border",
        effective_max_seconds=60.0,
        half_open_duration=True,
    )
    by_id = {r["track_id"]: r for r in records}

    assert pred_counts == {(2, "Car"): 1}
    assert obs_only_counts == {(2, "Car"): 1}
    assert ev_counts == {
        "observed_roi_exit": 1,
        "inferred_border_roi_exit": 0,
        "in_transit_at_cutoff": 2,
        "lost_inside_roi": 1,
    }
    assert by_id[201]["counted_in_eval_mode"] is True and by_id[201]["roi_exit_frame_1based"] == 900
    assert by_id[202]["counted_in_eval_mode"] is False and by_id[202]["roi_exit_status"] == "in_transit_at_cutoff"
    assert by_id[203]["counted_in_eval_mode"] is False and by_id[203]["roi_exit_status"] == "in_transit_at_cutoff"
    assert by_id[205]["counted_in_eval_mode"] is False and by_id[205]["roi_exit_status"] == "lost_inside_roi"

    # Event-level GT CSV boundary filtering: frame 900 / 59.933s included, frame 901 / 60.000s excluded (with BOM)
    gt_f_file = tmp_path / "gt_900f_boundary.csv"
    gt_f_file.write_text(
        "\ufeffvideo_clip_id,frame_id,movement_id,vehicle_class_id\n"
        "8,1,5,1\n"
        "8,900,5,2\n"
        "8,901,5,1\n",
        encoding="utf-8",
    )
    parsed_f = moi_eval.parse_moi_gt_csv(gt_f_file, fps=15.0, explicit_max_seconds=60.0)
    assert parsed_f["counts"] == {(5, "Car"): 1, (5, "Truck"): 1}


def test_gt_provenance_binding_10s_vs_60s_rain_cam10_cam5_and_short_decode(
    tmp_path, monkeypatch
):
    _stub_zero_detector(monkeypatch, moi_eval)
    dummy_pt = tmp_path / "stub.pt"
    dummy_pt.write_bytes(b"stub")

    # 1. Compile without sibling review_manifest.json MUST require explicit --video
    orphan_dir = tmp_path / "orphan_review"
    orphan_dir.mkdir()
    orphan_csv = orphan_dir / "events_reviewed.csv"
    orphan_csv.write_text(
        ",".join(review_pack.REVIEW_COLUMNS) + "\n"
        "confirmed,10,20,125,80,79,5.267,120,observed_roi_exit,120,5,straight,Car,5,Car,ok\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing sibling review_manifest.json"):
        review_pack.compile_reviewed_gt(orphan_csv, output_csv=tmp_path / "fail_gt.csv")

    # Explicit video="cam_4.mp4" succeeds when manifest is absent
    explicit_gt = tmp_path / "explicit_cam4_gt.csv"
    review_pack.compile_reviewed_gt(
        orphan_csv,
        video="cam_4.mp4",
        max_frames=900,
        duration_sec=60.0,
        output_csv=explicit_gt,
    )
    assert explicit_gt.is_file()

    # 2. Compile WITH sibling review_manifest.json automatically binds video, max_frames, duration_sec
    pack_dir = tmp_path / "cam4_pack"
    pack_dir.mkdir()
    manifest_json = pack_dir / "review_manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "camera": 4,
                "video_name": "cam_4.mp4",
                "source_video": "data/AIC21_Track1_Vehicle_Counting/Dataset_A/cam_4.mp4",
                "fps": 15.0,
                "window_seconds_half_open": [0.0, 60.0],
                "rendered_video_frames": 900,
                "frame_indexing": {"first_frame_1based": 1, "last_frame_1based": 900},
            }
        ),
        encoding="utf-8",
    )
    reviewed_in_pack = pack_dir / "events_reviewed.csv"
    reviewed_in_pack.write_text(
        orphan_csv.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    # Disagreement between --video and manifest must raise ValueError
    with pytest.raises(ValueError, match="disagrees with review_manifest.json"):
        review_pack.compile_reviewed_gt(
            reviewed_in_pack, video="cam_4_rain.mp4", output_csv=tmp_path / "bad.csv"
        )

    bound_cam4_gt = tmp_path / "val_counting_gt.csv"
    comp_summary = review_pack.compile_reviewed_gt(reviewed_in_pack, output_csv=bound_cam4_gt)
    assert comp_summary["video"] == "cam_4.mp4"
    assert comp_summary["max_frames"] == 900
    assert comp_summary["duration_sec"] == pytest.approx(60.0)

    # Create test videos in tmp_path
    cam4_short = _write_dummy_video(tmp_path / "cam_4.mp4", frames=150, fps=15.0)  # only 10s (150 < 900)!
    cam4_rain = _write_dummy_video(tmp_path / "cam_4_rain.mp4", frames=30, fps=15.0)
    cam10_vid = _write_dummy_video(tmp_path / "cam_10.mp4", frames=30, fps=15.0)
    ablation_val = tmp_path / "ablation_val.csv"

    # 3. 10s requested against 60s bound GT -> rejected!
    with pytest.raises(ValueError, match="Window mismatch"):
        moi_eval.evaluate_moi_ablation(
            cam4_short,
            weights=dummy_pt,
            gt_csv=bound_cam4_gt,
            max_seconds=10.0,
            split="val",
            exp_id="exp_bad_10s",
            ablation_csv=ablation_val,
            device="cpu",
            imgsz=320,
            camera=4,
        )
    assert not ablation_val.exists()

    # 4. Weather variant (cam_4_rain.mp4) & other camera (cam_10.mp4) against cam_4.mp4 GT -> rejected!
    with pytest.raises(ValueError, match="no entries for exact video 'cam_4_rain.mp4'"):
        moi_eval.evaluate_moi_ablation(
            cam4_rain,
            weights=dummy_pt,
            gt_csv=bound_cam4_gt,
            split="val",
            exp_id="exp_bad_rain",
            ablation_csv=ablation_val,
            device="cpu",
            imgsz=320,
            camera=4,
        )
    with pytest.raises(ValueError, match="no entries for exact video 'cam_10.mp4'"):
        moi_eval.evaluate_moi_ablation(
            cam10_vid,
            weights=dummy_pt,
            gt_csv=bound_cam4_gt,
            split="val",
            exp_id="exp_bad_cam10",
            ablation_csv=ablation_val,
            device="cpu",
            imgsz=320,
            camera=10,
        )
    assert not ablation_val.exists()

    # 5. Insufficient decoded frames (cam_4.mp4 has 150 frames vs required 900 frames) -> rejected before writing CSV!
    with pytest.raises(ValueError, match="Decoded frame count insufficient"):
        moi_eval.evaluate_moi_ablation(
            cam4_short,
            weights=dummy_pt,
            gt_csv=bound_cam4_gt,
            max_seconds=None,
            split="val",
            exp_id="exp_short_decode",
            ablation_csv=ablation_val,
            device="cpu",
            imgsz=320,
            camera=4,
        )
    assert not ablation_val.exists()

    # 6. Official counting_example_cam_5_1min.csv compatibility (clip_id=10 <-> cam_5.mp4 600 frames @ 10fps, 60s)
    cam5_sample_gt = tmp_path / "counting_example_cam_5_1min.csv"
    cam5_sample_gt.write_text(
        "\ufeffvideo_clip_id,frame_id,movement_id,vehicle_class_id\n"
        "10,15,3,1\n"
        "10,245,11,1\n"
        "10,593,11,2\n",
        encoding="utf-8",
    )
    # Rejects cam_4_rain.mp4 (even though list_video_id.txt maps 10 -> cam_4_rain.mp4!) & cam_5_rain.mp4
    with pytest.raises(ValueError, match="strictly bound to 'cam_5.mp4'"):
        moi_eval.parse_moi_gt_csv(cam5_sample_gt, fps=15.0, video_name="cam_4_rain.mp4")
    with pytest.raises(ValueError, match="strictly bound to 'cam_5.mp4'"):
        moi_eval.parse_moi_gt_csv(cam5_sample_gt, fps=10.0, video_name="cam_5_rain.mp4")
    with pytest.raises(ValueError, match="Window mismatch"):
        moi_eval.parse_moi_gt_csv(
            cam5_sample_gt, fps=10.0, explicit_max_seconds=10.0, video_name="cam_5.mp4"
        )

    # Short cam_5.mp4 (100 frames < 600 frames) rejected; holdout protection preserved without --allow-holdout
    short_cam5_dir = tmp_path / "short_cam5"
    short_cam5_dir.mkdir()
    cam5_short = _write_dummy_video(short_cam5_dir / "cam_5.mp4", frames=100, fps=10.0)
    holdout_csv = tmp_path / "ablation_summary.csv"
    with pytest.raises(PermissionError, match="Holdout protection"):
        moi_eval.evaluate_moi_ablation(
            cam5_short,
            weights=dummy_pt,
            gt_csv=cam5_sample_gt,
            split="holdout",
            allow_holdout=False,
            ablation_csv=holdout_csv,
            device="cpu",
            imgsz=320,
            camera=5,
        )
    with pytest.raises(ValueError, match="Decoded frame count insufficient"):
        moi_eval.evaluate_moi_ablation(
            cam5_short,
            weights=dummy_pt,
            gt_csv=cam5_sample_gt,
            split="holdout",
            allow_holdout=True,
            exp_id="exp_cam5_short",
            ablation_csv=holdout_csv,
            device="cpu",
            imgsz=320,
            camera=5,
        )
    assert not holdout_csv.exists()

    # Full 600-frame cam_5.mp4 @ 10fps succeeds when allow_holdout=True and binds exact 600 frames
    full_cam5_dir = tmp_path / "full_cam5"
    full_cam5_dir.mkdir()
    cam5_600 = _write_dummy_video(full_cam5_dir / "cam_5.mp4", frames=620, fps=10.0)
    rep_cam5 = moi_eval.evaluate_moi_ablation(
        cam5_600,
        weights=dummy_pt,
        gt_csv=cam5_sample_gt,
        split="holdout",
        allow_holdout=True,
        exp_id="exp0_cam5_holdout",
        ablation_csv=holdout_csv,
        device="cpu",
        imgsz=320,
        camera=5,
    )
    assert rep_cam5["decoded_frames"] == 600
    assert rep_cam5["gt_provenance"]["is_cam5_official_example"] is True
    assert rep_cam5["gt_provenance"]["bound_video"] == "cam_5.mp4"
    assert rep_cam5["gt_provenance"]["bound_max_frames"] == 600
    assert rep_cam5["error_metrics"]["gt_total"] == 3


def test_protocol_notes_recording_dual_metrics_and_cross_protocol_overwrite_guard(
    tmp_path, monkeypatch
):
    _stub_zero_detector(monkeypatch, moi_eval)
    dummy_pt = tmp_path / "stub.pt"
    dummy_pt.write_bytes(b"stub")

    clip = _write_dummy_video(tmp_path / "cam_4.mp4", frames=30, fps=15.0)  # 2.0s = 30 frames
    gt_2s = tmp_path / "cam4_2s_gt.csv"
    gt_2s.write_text(
        "video,camera,moi_id,vehicle_class,count,max_frames,duration_sec,frame_window_1based,notes\n"
        "cam_4.mp4,cam_4,5,Car,2,30,2,1..30,2s test GT\n",
        encoding="utf-8",
    )

    val_csv = tmp_path / "ablation_val.csv"
    # Pre-existing detection row with human notes (no MOI score yet)
    upsert_ablation_row(
        "exp2_slim",
        csv_path=val_csv,
        model_name="YOLOv8n-SlimBiFPN",
        imgsz=640,
        map50=0.724,
        small_recall=0.518,
        notes="VisDrone vehicle ft",
    )

    rep = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        eval_mode="roi_exit",
        border_exit_policy="verified_border",
        gt_csv=gt_2s,
        split="val",
        exp_id="exp2_slim",
        notes="human remark kept",
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
    )
    # Verify terminal summary & JSON contain all 4 evidence categories + both active and observed_only MOI error
    term_line = moi_eval.format_terminal_summary(rep)
    for key in (
        "observed_roi_exit",
        "inferred_border_roi_exit",
        "in_transit_at_cutoff",
        "lost_inside_roi",
        "moi_error_pct=",
        "moi_error_observed_only_pct=",
    ):
        assert key in term_line
    assert set(rep["evidence_counts"].keys()) == set(moi_eval.EVIDENCE_CATEGORIES)
    assert rep["moi_error_pct"] == pytest.approx(100.0)
    assert rep["moi_error_observed_only_pct"] == pytest.approx(100.0)

    expected_tag = (
        "moi_eval(video=cam_4.mp4, frames=1..30, eval_mode=roi_exit, border_exit_policy=verified_border)"
    )
    assert expected_tag in rep["notes"]
    row = get_ablation_row("exp2_slim", val_csv)
    assert row is not None
    assert float(row["map50"]) == pytest.approx(0.724)  # prior detection metric untouched
    assert "VisDrone vehicle ft" in row["notes"]
    assert "human remark kept" in row["notes"]
    assert expected_tag in row["notes"]

    # Re-running the EXACT same protocol on exp2_slim is allowed (idempotent, no duplicate tag)
    rep_again = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        eval_mode="roi_exit",
        border_exit_policy="verified_border",
        gt_csv=gt_2s,
        split="val",
        exp_id="exp2_slim",
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
    )
    assert rep_again["notes"].count("moi_eval(") == 1

    # Running a DIFFERENT border_exit_policy or eval_mode on the SAME exp_id MUST fail!
    with pytest.raises(ValueError, match="Protocol conflict"):
        moi_eval.evaluate_moi_ablation(
            clip,
            weights=dummy_pt,
            eval_mode="roi_exit",
            border_exit_policy="observed_only",
            gt_csv=gt_2s,
            split="val",
            exp_id="exp2_slim",
            ablation_csv=val_csv,
            device="cpu",
            imgsz=320,
            camera=4,
        )
    with pytest.raises(ValueError, match="Protocol conflict"):
        moi_eval.evaluate_moi_ablation(
            clip,
            weights=dummy_pt,
            eval_mode="confirm",
            border_exit_policy="verified_border",
            gt_csv=gt_2s,
            split="val",
            exp_id="exp2_slim",
            ablation_csv=val_csv,
            device="cpu",
            imgsz=320,
            camera=4,
        )

    # Distinct exp_id writes cleanly without touching exp2_slim
    rep_obs = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        eval_mode="roi_exit",
        border_exit_policy="observed_only",
        gt_csv=gt_2s,
        split="val",
        exp_id="exp2_slim_obs_only",
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
    )
    assert "border_exit_policy=observed_only" in rep_obs["notes"]
    assert expected_tag in get_ablation_row("exp2_slim", val_csv)["notes"]


def test_gt_review_pack_compile_validation_manual_additions_dedup_and_bom(tmp_path):
    out_gt = tmp_path / "val_counting_gt.csv"
    review_csv = tmp_path / "events_for_review.csv"

    def write_review(rows_text: str, with_bom: bool = False):
        header = ",".join(review_pack.REVIEW_COLUMNS) + "\n"
        payload = "# comment header\n" + header + rows_text
        if with_bom:
            review_csv.write_text("\ufeff" + payload, encoding="utf-8")
        else:
            review_csv.write_text(payload, encoding="utf-8")

    # 1. Unresolved 'pending' row MUST fail
    write_review(
        "pending,10,1,80,45,44,2.933,78,observed_roi_exit,78,4,right,Car,4,Car,unfinished\n"
    )
    with pytest.raises(ValueError, match="unresolved pending"):
        review_pack.compile_reviewed_gt(
            review_csv, video="cam_4.mp4", max_frames=900, duration_sec=60.0, output_csv=out_gt
        )
    assert not out_gt.exists()

    # 2. Exit frame outside 1..900 (901 == 60.000s) MUST fail
    write_review(
        "confirmed,10,1,900,880,879,58.600,,in_transit_at_cutoff,901,4,right,Car,4,Car,out of window\n"
    )
    with pytest.raises(ValueError, match="outside valid"):
        review_pack.compile_reviewed_gt(
            review_csv, video="cam_4.mp4", max_frames=900, duration_sec=60.0, output_csv=out_gt
        )

    # 3. Invalid MOI for cam_4 (13) or invalid class ('Bicycle') MUST fail
    write_review(
        "confirmed,10,1,80,45,44,2.933,78,observed_roi_exit,78,4,right,Car,13,Car,bad moi\n"
    )
    with pytest.raises(ValueError, match="final_moi_id=13"):
        review_pack.compile_reviewed_gt(
            review_csv, video="cam_4.mp4", max_frames=900, duration_sec=60.0, output_csv=out_gt
        )

    write_review(
        "confirmed,10,1,80,45,44,2.933,78,observed_roi_exit,78,4,right,Car,4,Bicycle,bad class\n"
    )
    with pytest.raises(ValueError, match="Invalid final_vehicle_class"):
        review_pack.compile_reviewed_gt(
            review_csv, video="cam_4.mp4", max_frames=900, duration_sec=60.0, output_csv=out_gt
        )

    # 4. Duplicate confirmed track_id MUST fail
    write_review(
        "confirmed,15,1,80,45,44,2.933,78,observed_roi_exit,78,4,right,Car,4,Car,first\n"
        "confirmed,15,10,90,55,54,3.600,88,observed_roi_exit,88,5,straight,Car,5,Car,dup tid\n"
    )
    with pytest.raises(ValueError, match="duplicate confirmed track_id=15"):
        review_pack.compile_reviewed_gt(
            review_csv, video="cam_4.mp4", max_frames=900, duration_sec=60.0, output_csv=out_gt
        )

    # 5. Copy-pasted identical manual addition row (empty track_id) MUST fail
    write_review(
        "confirmed,,,,,,,,,240,,,,5,Car,missed straight\n"
        "confirmed,,,,,,,,,240,,,,5,Car,missed straight\n"
    )
    with pytest.raises(ValueError, match="duplicate manual vehicle row"):
        review_pack.compile_reviewed_gt(
            review_csv, video="cam_4.mp4", max_frames=900, duration_sec=60.0, output_csv=out_gt
        )

    # 6. Full valid workflow with UTF-8 BOM
    write_review(
        "confirmed,10,20,125,80,79,5.267,120,observed_roi_exit,120,4,right,Car,5,Car,fixed 4->5\n"
        "confirmed,11,810,900,870,869,57.933,900,observed_roi_exit,900,11,straight,Car,11,Truck,fixed Car->Truck\n"
        "drop,12,880,900,892,891,59.400,,in_transit_at_cutoff,,4,right,Car,4,Car,still in ROI at F900\n"
        "confirmed,,,,,,,,,310,,,,5,Car,manual missed car 1\n"
        "confirmed,,,,,,,,,515,,,,5,Truck,manual missed truck 2\n",
        with_bom=True,
    )
    summary = review_pack.compile_reviewed_gt(
        review_csv,
        video="cam_4.mp4",
        max_frames=900,
        duration_sec=60.0,
        output_csv=out_gt,
    )
    assert out_gt.is_file()
    assert summary["video"] == "cam_4.mp4"
    assert summary["max_frames"] == 900
    assert summary["duration_sec"] == pytest.approx(60.0)
    assert summary["confirmed_vehicles_total"] == 4
    assert summary["manual_added_vehicles"] == 2
    assert summary["dropped_rows"] == 1
    assert summary["counts_by_moi_class"] == {
        "5_Car": 2,
        "5_Truck": 1,
        "11_Truck": 1,
    }

    raw_lines = [
        ln
        for ln in out_gt.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    rows = list(csv.DictReader(io.StringIO("\n".join(raw_lines))))
    assert len(rows) == 24
    assert {r["video"] for r in rows} == {"cam_4.mp4"}
    assert {r["max_frames"] for r in rows} == {"900"}
    assert {r["duration_sec"] for r in rows} == {"60"}


def test_summary_gt_three_field_strict_validation_missing_duration_and_contradictions(
    tmp_path, monkeypatch
):
    _stub_zero_detector(monkeypatch, moi_eval)
    dummy_pt = tmp_path / "stub.pt"
    dummy_pt.write_bytes(b"stub")
    cam4_10s = _write_dummy_video(tmp_path / "cam_4.mp4", frames=150, fps=15.0)
    ablation_val = tmp_path / "ablation_val.csv"

    # 1a. Summary GT has `video` and `max_frames=900` but LACKS `duration_sec` column -> requesting 10s MUST raise ValueError!
    gt_no_dur_col = tmp_path / "gt_missing_dur_col.csv"
    gt_no_dur_col.write_text(
        "video,camera,moi_id,vehicle_class,count,max_frames,notes\n"
        "cam_4.mp4,cam_4,5,Car,3,900,missing duration_sec column\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duration_sec"):
        moi_eval.evaluate_moi_ablation(
            cam4_10s,
            weights=dummy_pt,
            gt_csv=gt_no_dur_col,
            max_seconds=10.0,
            split="val",
            exp_id="exp_no_dur_col",
            ablation_csv=ablation_val,
            device="cpu",
            imgsz=320,
            camera=4,
        )
    assert not ablation_val.exists()

    # 1b. Summary GT has `duration_sec` column header, but empty cell value alongside `video` & `max_frames=900` -> ValueError!
    gt_empty_dur = tmp_path / "gt_empty_dur_cell.csv"
    gt_empty_dur.write_text(
        "video,camera,moi_id,vehicle_class,count,max_frames,duration_sec\n"
        "cam_4.mp4,cam_4,5,Car,3,900,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duration_sec"):
        moi_eval.evaluate_moi_ablation(
            cam4_10s,
            weights=dummy_pt,
            gt_csv=gt_empty_dur,
            max_seconds=10.0,
            split="val",
            exp_id="exp_empty_dur_cell",
            ablation_csv=ablation_val,
            device="cpu",
            imgsz=320,
            camera=4,
        )
    assert not ablation_val.exists()

    # 1c. Missing/empty `video` or missing/empty `max_frames` on any row of summary GT -> ValueError!
    gt_empty_video = tmp_path / "gt_empty_video.csv"
    gt_empty_video.write_text(
        "video,camera,moi_id,vehicle_class,count,max_frames,duration_sec\n"
        ",cam_4,5,Car,3,900,60\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="video"):
        moi_eval.parse_moi_gt_csv(gt_empty_video, fps=15.0, video_name="cam_4.mp4")

    gt_partial_empty_dur = tmp_path / "gt_partial_empty_dur.csv"
    gt_partial_empty_dur.write_text(
        "video,moi_id,vehicle_class,count,max_frames,duration_sec\n"
        "cam_4.mp4,5,Car,2,900,60\n"
        "cam_4.mp4,8,Car,1,900,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duration_sec"):
        moi_eval.parse_moi_gt_csv(gt_partial_empty_dur, fps=15.0, video_name="cam_4.mp4")

    # 2a. Same-video inter-row `max_frames` contradiction (900 vs 150) -> ValueError!
    gt_row_mf_conflict = tmp_path / "gt_row_mf_conflict.csv"
    gt_row_mf_conflict.write_text(
        "video,moi_id,vehicle_class,count,max_frames,duration_sec\n"
        "cam_4.mp4,5,Car,2,900,60\n"
        "cam_4.mp4,8,Car,1,150,60\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Inconsistent max_frames"):
        moi_eval.parse_moi_gt_csv(gt_row_mf_conflict, fps=15.0, video_name="cam_4.mp4")

    # 2b. Same-video inter-row `duration_sec` contradiction (60 vs 10) -> ValueError!
    gt_row_dur_conflict = tmp_path / "gt_row_dur_conflict.csv"
    gt_row_dur_conflict.write_text(
        "video,moi_id,vehicle_class,count,max_frames,duration_sec\n"
        "cam_4.mp4,5,Car,2,900,60\n"
        "cam_4.mp4,8,Car,1,900,10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Inconsistent duration_sec"):
        moi_eval.parse_moi_gt_csv(gt_row_dur_conflict, fps=15.0, video_name="cam_4.mp4")

    # 2c. `max_frames` vs `duration_sec` contradicting video FPS (900 frames vs 10s @ 15.0 fps = 150 frames) -> ValueError!
    gt_fps_conflict = tmp_path / "gt_fps_conflict.csv"
    gt_fps_conflict.write_text(
        "video,moi_id,vehicle_class,count,max_frames,duration_sec\n"
        "cam_4.mp4,5,Car,2,900,10\n"
        "cam_4.mp4,8,Car,1,900,10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Frame window mismatch"):
        moi_eval.evaluate_moi_ablation(
            cam4_10s,
            weights=dummy_pt,
            gt_csv=gt_fps_conflict,
            max_seconds=10.0,
            split="val",
            exp_id="exp_fps_conflict",
            ablation_csv=ablation_val,
            device="cpu",
            imgsz=320,
            camera=4,
        )
    assert not ablation_val.exists()


def test_gt_review_pack_overwrite_protection_and_force_machine_only(tmp_path, monkeypatch):
    _stub_zero_detector(monkeypatch, review_pack)

    # Stub build_evaluated_events to emit 2 pending candidate rows so row-level notes editing can be tested realistically
    def _stub_evaluated_events(*args, **kwargs):
        sample_events = [
            {
                "track_id": 101,
                "moi_id": 5,
                "movement": "straight",
                "vehicle_class": "Car",
                "confirm_frame_0based": 9,
                "confirm_frame_1based": 10,
                "confirm_time_s": 0.600,
                "roi_exit_frame_0based": 17,
                "roi_exit_frame_1based": 18,
                "roi_exit_status": "observed_roi_exit",
                "last_visible_frame_1based": 20,
                "first_missing_frame_1based": None,
                "exit_is_inferred": False,
                "border_side": None,
            },
            {
                "track_id": 102,
                "moi_id": 4,
                "movement": "right",
                "vehicle_class": "Truck",
                "confirm_frame_0based": 14,
                "confirm_frame_1based": 15,
                "confirm_time_s": 0.933,
                "roi_exit_frame_0based": 23,
                "roi_exit_frame_1based": 24,
                "roi_exit_status": "observed_roi_exit",
                "last_visible_frame_1based": 26,
                "first_missing_frame_1based": None,
                "exit_is_inferred": False,
                "border_side": None,
            },
        ]
        ev_summary = {
            "observed_roi_exit": 2,
            "inferred_border_roi_exit": 0,
            "in_transit_at_cutoff": 0,
            "lost_inside_roi": 0,
        }
        return sample_events, {(5, "Car"): 1, (4, "Truck"): 1}, {(5, "Car"): 1, (4, "Truck"): 1}, ev_summary

    monkeypatch.setattr(review_pack, "build_evaluated_events", _stub_evaluated_events)

    clip = _write_dummy_video(tmp_path / "cam_4.mp4", frames=30, fps=15.0)
    dummy_pt = tmp_path / "stub.pt"
    dummy_pt.write_bytes(b"stub")

    out_dir = tmp_path / "review_out"
    manifest = review_pack.export_review_pack(
        clip,
        weights=dummy_pt,
        tracker_preset="baseline",
        max_seconds=2.0,
        output_dir=out_dir,
        device="cpu",
        imgsz=320,
        camera=4,
    )
    assert manifest["rendered_video_frames"] == 30
    mp4 = moi_eval.project_path(manifest["review_video"])
    prelabel_csv = out_dir / "events_for_review.csv"
    manifest_json = out_dir / "review_manifest.json"
    assert mp4.is_file() and mp4.stat().st_size > 0
    assert prelabel_csv.is_file() and manifest_json.is_file()

    # Manifest MUST record exact SHA-256 of events_for_review.csv
    recorded_sha = manifest["events_for_review_sha256"]
    assert len(recorded_sha) == 64
    assert recorded_sha == review_pack.compute_file_sha256(prelabel_csv)

    active_lines = [
        ln
        for ln in prelabel_csv.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    assert strip_bom_headers(active_lines[0].split(",")) == list(review_pack.REVIEW_COLUMNS)
    assert len(active_lines) == 3  # header + 2 pending rows
    original_csv_text = prelabel_csv.read_text(encoding="utf-8")

    # 1. Repeated export without --force MUST error out and preserve existing pre-label file untouched
    with pytest.raises(FileExistsError, match="--output-dir"):
        review_pack.export_review_pack(
            clip,
            weights=dummy_pt,
            tracker_preset="tuned",
            max_seconds=2.0,
            output_dir=out_dir,
            device="cpu",
            imgsz=320,
            camera=4,
            force=False,
        )
    assert prelabel_csv.read_text(encoding="utf-8") == original_csv_text
    assert json.loads(manifest_json.read_text(encoding="utf-8"))["tracker_preset"] == "baseline"

    # 2. Untouched events_for_review.csv with matching SHA-256 in review_manifest.json -> --force rebuilds cleanly!
    rebuilt_manifest = review_pack.export_review_pack(
        clip,
        weights=dummy_pt,
        tracker_preset="tuned",
        max_seconds=2.0,
        output_dir=out_dir,
        device="cpu",
        imgsz=320,
        camera=4,
        force=True,
    )
    assert rebuilt_manifest["tracker_preset"] == "tuned"
    assert rebuilt_manifest["events_for_review_sha256"] == review_pack.compute_file_sha256(prelabel_csv)

    # 3. In a temporary copy of the review pack, modify ONLY one row's `notes` while keeping ALL rows `pending`:
    #    `export --force` MUST be rejected due to SHA-256 mismatch and leave events_for_review.csv unchanged!
    notes_edit_dir = tmp_path / "review_copy_notes_only"
    shutil.copytree(out_dir, notes_edit_dir)
    copy_csv = notes_edit_dir / "events_for_review.csv"
    with copy_csv.open("r", encoding="utf-8", newline="") as fh:
        raw_copy_lines = fh.readlines()

    comment_prefix = [ln for ln in raw_copy_lines if ln.lstrip().startswith("#")]
    body_lines = [ln for ln in raw_copy_lines if not ln.lstrip().startswith("#")]
    parsed_rows = list(csv.DictReader(io.StringIO("".join(body_lines))))
    assert len(parsed_rows) == 2
    assert all(r["review_status"] == "pending" for r in parsed_rows)
    parsed_rows[0]["notes"] = "human note: verify occlusion near traffic pole (still pending)"
    assert all(r["review_status"] == "pending" for r in parsed_rows)

    rewritten_buf = io.StringIO()
    for c_line in comment_prefix:
        rewritten_buf.write(c_line)
    rewriter = csv.DictWriter(
        rewritten_buf, fieldnames=list(review_pack.REVIEW_COLUMNS), lineterminator="\n"
    )
    rewriter.writeheader()
    rewriter.writerows(parsed_rows)
    notes_edited_text = rewritten_buf.getvalue()
    with copy_csv.open("w", encoding="utf-8", newline="") as fh:
        fh.write(notes_edited_text)
    assert review_pack.compute_file_sha256(copy_csv) != rebuilt_manifest["events_for_review_sha256"]

    with pytest.raises(FileExistsError, match="--output-dir"):
        review_pack.export_review_pack(
            clip,
            weights=dummy_pt,
            max_seconds=2.0,
            output_dir=notes_edit_dir,
            device="cpu",
            imgsz=320,
            camera=4,
            force=True,
        )
    with copy_csv.open("r", encoding="utf-8", newline="") as fh:
        assert fh.read() == notes_edited_text

    # 4. Missing original SHA-256 in review_manifest.json (even when events_for_review.csv is untouched) -> --force rejected!
    legacy_dir = tmp_path / "review_copy_no_hash"
    shutil.copytree(out_dir, legacy_dir)
    legacy_csv = legacy_dir / "events_for_review.csv"
    legacy_manifest_path = legacy_dir / "review_manifest.json"
    legacy_csv_before = legacy_csv.read_text(encoding="utf-8")
    legacy_m = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
    legacy_m.pop("events_for_review_sha256", None)
    legacy_manifest_path.write_text(json.dumps(legacy_m, indent=2), encoding="utf-8")

    with pytest.raises(FileExistsError, match="--output-dir"):
        review_pack.export_review_pack(
            clip,
            weights=dummy_pt,
            max_seconds=2.0,
            output_dir=legacy_dir,
            device="cpu",
            imgsz=320,
            camera=4,
            force=True,
        )
    assert legacy_csv.read_text(encoding="utf-8") == legacy_csv_before

    # 5. Human edits with UTF-8 BOM inside events_for_review.csv -> refused even with --force!
    bom_edit_dir = tmp_path / "review_copy_bom_edit"
    shutil.copytree(out_dir, bom_edit_dir)
    bom_csv = bom_edit_dir / "events_for_review.csv"
    human_edited_text = (
        "\ufeff"
        + bom_csv.read_text(encoding="utf-8")
        + "confirmed,,,,,,,,,18,,,,5,Car,human added vehicle\n"
    )
    with bom_csv.open("w", encoding="utf-8", newline="") as fh:
        fh.write(human_edited_text)
    with pytest.raises(FileExistsError, match="--output-dir"):
        review_pack.export_review_pack(
            clip,
            weights=dummy_pt,
            max_seconds=2.0,
            output_dir=bom_edit_dir,
            device="cpu",
            imgsz=320,
            camera=4,
            force=True,
        )
    with bom_csv.open("r", encoding="utf-8", newline="") as fh:
        assert fh.read() == human_edited_text

    # 6. Presence of events_reviewed.csv -> refused unconditionally (even if events_for_review.csv hash matches & force=True)!
    draft_dir = tmp_path / "review_out_with_draft"
    shutil.copytree(out_dir, draft_dir)
    reviewed_draft = draft_dir / "events_reviewed.csv"
    draft_text = (
        ",".join(review_pack.REVIEW_COLUMNS) + "\n"
        "confirmed,101,1,20,10,9,0.600,18,observed_roi_exit,18,5,straight,Car,5,Car,my draft\n"
    )
    reviewed_draft.write_text(draft_text, encoding="utf-8")
    with pytest.raises(FileExistsError, match="events_reviewed.csv"):
        review_pack.export_review_pack(
            clip,
            weights=dummy_pt,
            max_seconds=2.0,
            output_dir=draft_dir,
            device="cpu",
            imgsz=320,
            camera=4,
            force=True,
        )
    assert reviewed_draft.read_text(encoding="utf-8") == draft_text
