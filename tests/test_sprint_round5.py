"""Unit tests for unified tracker presets, slim BiFPN + pretrained transfer guard,
VisDrone offline raw/YOLO converter, and MOI ablation evaluator (holdout guard, window truncation, union L1).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import warnings

import cv2
import numpy as np
from PIL import Image
import pytest
import torch
import yaml

import benchmark
from configs import SLIM_MODEL_YAML, TRACKER_PRESETS, get_tracker_config
from core.lane_tracker import TrafficTracker
from core.movement_tracker import MovementTracker, load_moi_config
from core.training import TrafficTransferTrainer
from models.custom_modules import (
    ChannelGate,
    SlimResidualBiFPN,
    WeightedFusion,
    build_custom_model,
    collect_custom_branch,
    model_complexity,
)
import scripts.eval_moi_ablation as moi_eval
import scripts.export_diff_candidates as diff_exp
import scripts.prepare_visdrone_vehicle as visdrone_prep
import train as train_entry
from utils.ablation_io import (
    DEFAULT_ABLATION_CSV,
    DEFAULT_VAL_ABLATION_CSV,
    enforce_split_isolation,
    get_ablation_row,
)
from utils.paths import ROOT


def test_tracker_presets_and_low_conf_passthrough(tmp_path, monkeypatch):
    base_cfg = get_tracker_config("baseline")
    assert base_cfg["det_conf"] == pytest.approx(0.25)
    assert base_cfg["track_high_thresh"] == pytest.approx(0.25)
    assert base_cfg["track_low_thresh"] == pytest.approx(0.10)
    assert base_cfg["new_track_thresh"] == pytest.approx(0.25)
    assert base_cfg["track_buffer"] == 30
    assert base_cfg["match_thresh"] == pytest.approx(0.80)

    tuned_cfg = get_tracker_config("  TUNED ")
    assert tuned_cfg["det_conf"] == pytest.approx(0.08)
    assert tuned_cfg["track_high_thresh"] == pytest.approx(0.20)
    assert tuned_cfg["track_low_thresh"] == pytest.approx(0.08)
    assert tuned_cfg["new_track_thresh"] == pytest.approx(0.20)
    assert tuned_cfg["track_buffer"] == 30
    assert tuned_cfg["match_thresh"] == pytest.approx(0.80)

    custom_cfg = get_tracker_config("tuned", overrides={"track_buffer": 45})
    assert custom_cfg["track_buffer"] == 45
    assert TRACKER_PRESETS["tuned"]["track_buffer"] == 30  # preset dict never mutated

    with pytest.raises(ValueError, match="Unknown tracker preset"):
        get_tracker_config("nonexistent")
    with pytest.raises(KeyError, match="Unknown tracker override"):
        get_tracker_config("baseline", overrides={"typo_thresh": 0.2})
    with pytest.raises(ValueError, match="track_low_thresh"):
        get_tracker_config("baseline", overrides={"track_low_thresh": 0.5, "track_high_thresh": 0.2})

    # Verify TrafficTracker and MovementTracker wire preset thresholds
    tr_base = TrafficTracker(fps=25, lanes=[], tracker_preset="baseline")
    tr_tuned = TrafficTracker(fps=25, lanes=[], tracker_preset="tuned")
    assert tr_base.det_conf == pytest.approx(0.25)
    assert tr_tuned.det_conf == pytest.approx(0.08)
    assert tr_tuned.tracker.args.track_high_thresh == pytest.approx(0.20)
    assert tr_tuned.tracker.args.track_low_thresh == pytest.approx(0.08)

    moi_cfg = load_moi_config(ROOT / "configs" / "moi_cam_10.json")
    mv_tuned = MovementTracker(10, moi_cfg, tracker_preset="tuned")
    assert mv_tuned.det_conf == pytest.approx(0.08)
    assert mv_tuned.tracker.args.track_high_thresh == pytest.approx(0.20)

    # Verify det_conf=0.08 is passed all the way to detector.detect() in benchmark_video & diff adapter
    video_path = tmp_path / "track_passthrough.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    assert writer.isOpened()
    for _ in range(6):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    observed_confs = []

    class LowScoreDetector:
        is_onnx = False
        resolved_device = "cpu"

        def detect(self, frame, conf=None):
            threshold = 0.25 if conf is None else float(conf)
            observed_confs.append(threshold)
            # Frame 0 starts track at 0.30; subsequent frames drop to 0.12 (would be truncated if conf=0.25!)
            score = 0.30 if len(observed_confs) in (1, 6) else 0.12
            raw = np.array([[30, 30, 80, 90, score, 2]], dtype=np.float32)
            return raw[raw[:, 4] >= threshold]

    from core.hardware_accel import HardwareAccelerator

    accel = HardwareAccelerator("cpu", imgsz=320)
    benchmark.benchmark_video(
        LowScoreDetector(), accel, video_path, max_frames=4, lanes=[], tracker_preset="tuned"
    )
    assert observed_confs and all(c == pytest.approx(0.08) for c in observed_confs)

    adapter = diff_exp._TrackingAdapter(fps=10.0, lanes=[], tracker_preset="tuned")
    observed_confs.clear()
    dets = adapter.detect_and_step(LowScoreDetector(), np.zeros((120, 160, 3), dtype=np.uint8))
    assert observed_confs == [pytest.approx(0.08)]
    assert len(dets) == 1  # 0.30 / 0.12 box preserved


def test_slim_bifpn_transfer_freeze_guard_and_dynamic_grouping(tmp_path):
    from ultralytics import YOLO

    torch.set_num_threads(2)

    # 1. WeightedFusion static accumulation emits zero TracerWarning during ONNX/JIT trace
    class _FusionWrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fusion = WeightedFusion(3, 16)

        def forward(self, a, b, c):
            return self.fusion([a, b, c])

    wrap = _FusionWrap().eval()
    xs = tuple(torch.randn(1, 16, 10, 10) for _ in range(3))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad():
            torch.jit.trace(wrap, xs)
    tracer_warnings = [w for w in caught if "Iterating over a tensor" in str(w.message)]
    assert not tracer_warnings

    # 2. Build offline dummy YOLOv8n pretrained .pt (works in CI without weights/yolov8n.pt)
    src_yolo = YOLO("yolov8n.yaml", task="detect")
    src_pt = tmp_path / "offline_yolov8n.pt"
    src_yolo.save(str(src_pt))

    # 3. Freezing random weights (pretrained=None with freeze>0) MUST fail
    with pytest.raises(RuntimeError, match="Refusing to train with freeze="):
        build_custom_model(pretrained=None, model_yaml=SLIM_MODEL_YAML, freeze=4)

    # 4. Explicit transfer into yolov8n_slim_bifpn.yaml transfers 100% of YOLOv8n params + Detect head
    slim = build_custom_model(pretrained=src_pt, model_yaml=SLIM_MODEL_YAML, freeze=4, verbose=True)
    summary = slim.transfer_summary
    assert summary["head_transferred"] is True
    assert summary["matched_params"] == 3_157_200
    assert summary["param_match_ratio"] > 0.95

    comp = model_complexity(slim.model, 320)
    assert 3_157_200 < comp["parameters"] < 3_300_000

    # Zeroing SlimResidualBiFPN gates reproduces exact pretrained YOLOv8n forward pass
    slim_branch = next(m for m in slim.model.modules() if isinstance(m, SlimResidualBiFPN))
    assert any(isinstance(m, ChannelGate) for m in slim_branch.modules())
    src_eval = YOLO(str(src_pt)).model.eval()
    slim_eval = slim.model.eval()
    with torch.no_grad():
        slim_branch.gates.zero_()
        probe = torch.rand(1, 3, 128, 128)
        assert torch.allclose(src_eval(probe)[0], slim_eval(probe)[0], atol=1e-5, rtol=1e-5)

    # 5. Dynamic parameter grouping in TrafficTransferTrainer covers SlimResidualBiFPN + ChannelGate
    for layer in list(slim.model.model)[:4]:
        for p in layer.parameters():
            p.requires_grad = False
    trainer = TrafficTransferTrainer.__new__(TrafficTransferTrainer)
    trainer.args = SimpleNamespace(freeze=4)
    trainer.model = slim.model
    optimizer = trainer.build_optimizer(slim.model, lr=0.002)

    _, custom_param_ids = collect_custom_branch(slim.model)
    assert len(custom_param_ids) > 0
    grouped_new = set()
    grouped_pre = set()
    for group in optimizer.param_groups:
        ids = {id(p) for p in group["params"]}
        if group["traffic_group"].startswith("new_branch"):
            assert group["lr"] == pytest.approx(0.002)
            grouped_new |= ids
        else:
            assert group["lr"] == pytest.approx(0.002 * 0.01)
            grouped_pre |= ids
    assert grouped_new == custom_param_ids
    assert not (grouped_new & grouped_pre)


def test_prepare_visdrone_vehicle_offline_raw_and_yolo_formats(tmp_path):
    # --- Part A: Raw 1-based 8-column VisDrone2019-DET layout ---
    raw_src = tmp_path / "visdrone_raw"
    for split in ("train", "val"):
        img_dir = raw_src / f"VisDrone2019-DET-{split}" / "images"
        ann_dir = raw_src / f"VisDrone2019-DET-{split}" / "annotations"
        img_dir.mkdir(parents=True)
        ann_dir.mkdir(parents=True)
        Image.new("RGB", (1000, 1000), color=(30, 40, 50)).save(img_dir / "0001.jpg")
        # Test: score=0, cat=0, w<=0, 3=bicycle, 8=awning-tricycle, 1=pedestrian,
        #       4=car (small 20x20 -> 0.0004 < 0.0025), 5=van (100x100 -> 0.01 >= 0.0025),
        #       6=truck (30x30 -> 0.0009 < 0.0025), 9=bus (80x60 -> 0.0048 >= 0.0025, trailing comma)
        (ann_dir / "0001.txt").write_text(
            "10,10,50,50,0,4,0,0\n"       # score == 0 -> skip!
            "10,10,50,50,1,0,0,0\n"       # cat == 0 (ignored) -> skip!
            "10,10,0,40,1,4,0,0\n"        # width == 0 -> skip!
            "10,10,30,-5,1,6,0,0\n"       # height <= 0 -> skip!
            "20,20,30,30,1,3,0,0\n"       # 3 = bicycle -> discard!
            "40,40,35,35,1,8,0,0\n"       # 8 = awning-tricycle -> discard!
            "60,60,25,50,1,1,0,0\n"       # 1 = pedestrian -> discard!
            "100,200,20,20,1,4,0,0\n"     # 4 = car -> COCO 2 (small)
            "300,300,100,100,1,5,0,0\n"   # 5 = van -> COCO 2 (large)
            "500,500,30,30,1,6,0,1\n"     # 6 = truck -> COCO 7 (small)
            "700,600,80,60,1,9,0,0,\n",   # 9 = bus -> COCO 5 (large, trailing comma)
            encoding="utf-8",
        )

    raw_out = tmp_path / "out_from_raw"
    rep_raw = visdrone_prep.prepare_visdrone_dataset(raw_src, raw_out, input_format="auto")
    assert rep_raw["formats_detected"] == ["raw"]
    train_stats = rep_raw["splits"]["train"]
    assert train_stats["images"] == 1
    assert train_stats["total_boxes"] == 4
    assert train_stats["class_counts"] == {"2_car": 2, "5_bus": 1, "7_truck": 1}
    assert train_stats["small_boxes"] == 2
    assert train_stats["small_ratio"] == pytest.approx(0.5)

    parsed_lines = (raw_out / "labels" / "train" / "0001.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(parsed_lines) == 4
    classes_out = [int(ln.split()[0]) for ln in parsed_lines]
    assert classes_out == [2, 2, 7, 5]

    # Generated YAML must keep nc=80 and pass train.py COCO vehicle validation
    yaml_file = Path(rep_raw["dataset_yaml"])
    loaded_yaml = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    assert loaded_yaml["nc"] == 80
    train_entry.validate_coco_vehicle_dataset(yaml_file)

    # --- Part B: Ultralytics 0-based 5-column YOLO layout ---
    yolo_src = tmp_path / "visdrone_yolo"
    for split in ("train", "val"):
        img_dir = yolo_src / "images" / split
        lbl_dir = yolo_src / "labels" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        Image.new("RGB", (640, 640), color=(20, 20, 20)).save(img_dir / "0002.jpg")
        # 0=pedestrian, 2=bicycle, 7=awning-tricycle, 9=motor -> discard!
        # 3=car -> 2, 4=van -> 2, 5=truck -> 7, 8=bus -> 5
        (lbl_dir / "0002.txt").write_text(
            "0 0.5 0.5 0.04 0.08\n"
            "2 0.2 0.2 0.03 0.03\n"
            "7 0.3 0.3 0.05 0.05\n"
            "9 0.4 0.4 0.03 0.04\n"
            "3 0.50 0.50 0.020 0.020\n"   # 3 -> 2 (small: 0.0004)
            "4 0.60 0.60 0.100 0.080\n"   # 4 -> 2 (large: 0.0080)
            "5 0.70 0.70 0.040 0.040\n"   # 5 -> 7 (small: 0.0016)
            "8 0.80 0.40 0.120 0.100\n",  # 8 -> 5 (large: 0.0120)
            encoding="utf-8",
        )

    yolo_out = tmp_path / "out_from_yolo"
    rep_yolo = visdrone_prep.prepare_visdrone_dataset(yolo_src, yolo_out, input_format="auto")
    assert rep_yolo["formats_detected"] == ["yolo"]
    assert rep_yolo["splits"]["val"]["class_counts"] == {"2_car": 2, "5_bus": 1, "7_truck": 1}
    assert rep_yolo["splits"]["val"]["small_boxes"] == 2

    # Unrecognizable format in auto mode must raise ValueError
    with pytest.raises(ValueError):
        visdrone_prep.convert_annotation_lines(["3 120 240 50 60"], input_format="auto")
    with pytest.raises(ValueError):
        visdrone_prep.convert_annotation_lines(["1,2,3,4,5,6"], input_format="auto")


def test_eval_moi_ablation_holdout_guard_window_truncation_and_union_l1(
    tmp_path, monkeypatch
):
    # 1. Holdout protection & val/holdout CSV cross-contamination guard
    holdout_cam5 = tmp_path / "cam_5.mp4"
    holdout_cam5.write_bytes(b"stub")
    val_cam4 = tmp_path / "cam_4.mp4"
    val_cam4.write_bytes(b"stub")

    with pytest.raises(PermissionError, match="Holdout protection"):
        enforce_split_isolation(holdout_cam5, split="val", allow_holdout=False)
    with pytest.raises(PermissionError, match="Holdout protection"):
        enforce_split_isolation(val_cam4, split="holdout", allow_holdout=False)

    assert (
        enforce_split_isolation(holdout_cam5, split="holdout", allow_holdout=True)
        == DEFAULT_ABLATION_CSV
    )
    assert enforce_split_isolation(val_cam4, split="val") == DEFAULT_VAL_ABLATION_CSV

    # Cross-CSV pollution must be blocked
    with pytest.raises(ValueError, match="Refusing to write val"):
        enforce_split_isolation(val_cam4, split="val", ablation_csv=DEFAULT_ABLATION_CSV)
    with pytest.raises(ValueError, match="Refusing to write holdout"):
        enforce_split_isolation(
            holdout_cam5,
            split="holdout",
            allow_holdout=True,
            ablation_csv=DEFAULT_VAL_ABLATION_CSV,
        )

    # 2. Union-key moi_error_pct: false predictions on an MOI where GT=0 MUST be counted!
    gt_counts = {(1, "Car"): 10, (2, "Car"): 10}  # GT sum = 20
    # Pred misses 3 on MOI 1 (7 vs 10 -> |7-10|=3), exact on MOI 2 (10 vs 10 -> 0),
    # AND falsely predicts 5 on MOI 4 where GT=0 (|5-0|=5) + 2 Trucks on MOI 2 where GT=0 (|2-0|=2)
    pred_counts = {(1, "Car"): 7, (2, "Car"): 10, (4, "Car"): 5, (2, "Truck"): 2}
    metrics = moi_eval.compute_moi_error_metrics(pred_counts, gt_counts)
    # Union L1 = 3 + 0 + 5 + 2 = 10; 10 / 20 * 100 = 50.0% (if GT-only keys were used, it'd falsely be 15%!)
    assert metrics["l1_abs_error"] == 10
    assert metrics["moi_error_pct"] == pytest.approx(50.0)
    assert metrics["total_count_error_pct"] == pytest.approx(20.0)  # |24 - 20| / 20 * 100

    # 3. End-to-end max_seconds truncation (both explicit and auto-inferred from GT timestamp_s)
    clip = tmp_path / "cam_4.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    assert writer.isOpened()
    for _ in range(100):  # 10.0 seconds @ 10 fps
        writer.write(np.zeros((180, 320, 3), dtype=np.uint8))
    writer.release()

    gt_ts_csv = tmp_path / "val_ts_gt.csv"
    gt_ts_csv.write_text(
        "timestamp_s,movement_id,vehicle_class_id\n"
        "1.2,4,1\n"
        "3.0,4,1\n"
        "4.0,6,2\n",
        encoding="utf-8",
    )

    dummy_pt = tmp_path / "dummy.pt"
    dummy_pt.write_bytes(b"pt")

    monkeypatch.setattr(
        moi_eval,
        "YOLODetector",
        lambda accel, weights, warmup=False, lane_tiles=False: SimpleNamespace(
            name="dummy_slim.pt",
            detect=lambda frame, conf=0.1: np.empty((0, 6), dtype=np.float32),
        ),
    )

    val_csv = tmp_path / "custom_ablation_val.csv"
    # Omit max_seconds: must auto-align to max(timestamp_s)=4.0s (41 frames 0..40, NOT 100 frames!)
    auto_rep = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        tracker_preset="tuned",
        gt_csv=gt_ts_csv,
        max_seconds=None,
        split="val",
        exp_id="exp2_slim",
        model_name="SlimBiFPN",
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
    )
    assert auto_rep["effective_max_seconds"] == pytest.approx(4.0)
    assert auto_rep["decoded_frames"] == 41
    assert auto_rep["det_conf"] == pytest.approx(0.08)
    assert auto_rep["error_metrics"]["gt_total"] == 3
    assert auto_rep["error_metrics"]["moi_error_pct"] == pytest.approx(100.0)
    row = get_ablation_row("exp2_slim", val_csv)
    assert row is not None and float(row["moi_error_pct"]) == pytest.approx(100.0)

    # Explicit --max-seconds 2.5 overrides GT window -> 25 frames @ 10fps, filtering GT > 2.5s (only 1.2s remains)
    explicit_rep = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        tracker_preset="baseline",
        gt_csv=gt_ts_csv,
        max_seconds=2.5,
        split="val",
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
    )
    assert explicit_rep["decoded_frames"] == 25
    assert explicit_rep["error_metrics"]["gt_total"] == 1
