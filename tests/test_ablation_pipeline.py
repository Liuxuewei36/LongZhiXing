"""Unit tests for ablation_io, small_recall, benchmark batch backfill, Temporal NMS, and 300 DPI PPT charts."""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

import benchmark
from core.evaluation import compute_small_recall, small_recall
import scripts.export_diff_candidates as diff_exp
import scripts.plot_ppt_charts as ppt_charts
from utils.ablation_io import (
    ABLATION_COLUMNS,
    get_ablation_row,
    read_ablation_rows,
    upsert_ablation_row,
)


def test_ablation_io_frozen_schema_partial_upsert_and_bom(tmp_path):
    csv_path = tmp_path / "ablation_summary.csv"
    assert len(ABLATION_COLUMNS) == 13
    assert list(ABLATION_COLUMNS) == [
        "exp_id",
        "model_name",
        "imgsz",
        "params_m",
        "gflops",
        "map50",
        "map50_95",
        "small_recall",
        "moi_error_pct",
        "bench_device",
        "fps_pt",
        "fps_onnx",
        "notes",
    ]

    # 1. Accuracy stage writes accuracy columns
    upsert_ablation_row(
        "exp2_bifpn",
        csv_path=csv_path,
        model_name="YOLOv8n-BiFPN-CBAM",
        imgsz=640,
        params_m=3.42,
        gflops=9.1,
        map50=0.918,
        map50_95=0.672,
        small_recall=0.694,
        moi_error_pct=3.15,
        notes="val split",
    )

    # 2. Speed benchmark stage updates FPS columns and passes None for accuracy/ONNX
    upsert_ablation_row(
        "exp2_bifpn",
        {"map50": None, "fps_onnx": None},
        csv_path=csv_path,
        bench_device="cuda:0",
        fps_pt=138.6,
    )
    row = get_ablation_row("exp2_bifpn", csv_path)
    assert row is not None
    assert row["map50"] == "0.918"
    assert row["small_recall"] == "0.694"
    assert row["moi_error_pct"] == "3.15"
    assert row["bench_device"] == "cuda:0"
    assert row["fps_pt"] == "138.6"
    assert row["fps_onnx"] == ""
    assert row["notes"] == "val split"

    # 3. Subsequent ONNX update + NaN/None must not overwrite existing values
    upsert_ablation_row("exp2_bifpn", csv_path=csv_path, fps_onnx=196.4)
    upsert_ablation_row(
        "exp2_bifpn", csv_path=csv_path, fps_pt=float("nan"), fps_onnx=None
    )
    row = get_ablation_row("exp2_bifpn", csv_path)
    assert row["fps_pt"] == "138.6"
    assert row["fps_onnx"] == "196.4"

    # 4. UTF-8 BOM tolerance (e.g. after Excel save)
    raw = csv_path.read_text(encoding="utf-8")
    csv_path.write_bytes(("\ufeff" + raw).encode("utf-8"))
    rows = read_ablation_rows(csv_path)
    assert len(rows) == 1 and rows[0]["exp_id"] == "exp2_bifpn"
    header = csv_path.read_text(encoding="utf-8").lstrip("\ufeff").splitlines()[0]
    assert header == ",".join(ABLATION_COLUMNS)

    with pytest.raises(KeyError):
        upsert_ablation_row("exp2_bifpn", csv_path=csv_path, unknown_col=123)


def test_small_recall_normalized_area_greedy_matching_and_empty_gt():
    # On 1280x720 (total area 921600, 0.0025 threshold = 2304 px^2):
    # - gt_small_a: 40x40 = 1600 px^2 -> norm area 0.001736 < 0.0025 (SMALL under norm, NOT <1024 px!)
    # - gt_small_b: 20x20 = 400 px^2  -> norm area 0.000434 < 0.0025 (SMALL)
    # - gt_large:   60x60 = 3600 px^2 -> norm area 0.003906 >= 0.0025 (NOT small)
    gts = [
        {"xyxy": [100, 100, 140, 140], "class_id": 2},
        {"xyxy": [300, 300, 320, 320], "class_id": 2},
        {"xyxy": [500, 500, 560, 560], "class_id": 2},
    ]
    preds = [
        # Two duplicate detections on gt_small_a (must match 1-to-1, never count twice)
        [100, 100, 140, 140, 0.92, 2],
        [101, 101, 139, 139, 0.85, 2],
        # Wrong class on gt_small_b (class 7 vs class 2)
        [300, 300, 320, 320, 0.95, 7],
        # Below conf_thres on gt_small_b
        [300, 300, 320, 320, 0.15, 2],
        # Hit on gt_large (must not affect small recall)
        [500, 500, 560, 560, 0.99, 2],
    ]

    # Class-aware with img_size=(1280, 720): 2 small GTs, only gt_small_a matched -> 0.5
    rec_norm = compute_small_recall(
        preds, gts, img_size=(1280, 720), conf_thres=0.25, class_aware=True
    )
    assert rec_norm == pytest.approx(0.5)

    # Class-agnostic: wrong-class box on gt_small_b now matches -> 2/2 = 1.0
    rec_agnostic = small_recall(
        preds, gts, img_size=(1280, 720), conf_thres=0.25, class_aware=False
    )
    assert rec_agnostic == pytest.approx(1.0)

    # Without img_size, pixel fallback (<1024) excludes 40x40 (1600) and keeps only 20x20 -> 0/1 = 0.0
    rec_pixel_fallback = compute_small_recall(
        preds, gts, img_size=None, conf_thres=0.25, class_aware=True
    )
    assert rec_pixel_fallback == pytest.approx(0.0)

    # Exact boundary on 640x640: 32x32 has norm area == 0.0025 (strictly '< 0.0025', so NOT small)
    only_large = [{"xyxy": [0, 0, 32, 32], "class_id": 2}]
    assert compute_small_recall(preds, only_large, img_size=(640, 640)) is None
    assert compute_small_recall(preds, [], img_size=(640, 640)) is None


def test_benchmark_batch_exp_map_weight_reuse_and_missing_onnx_skip(
    tmp_path, monkeypatch
):
    csv_path = tmp_path / "ablation_summary.csv"
    upsert_ablation_row("exp1_base", csv_path=csv_path, map50=89.5, moi_error_pct=5.2)
    upsert_ablation_row("exp2_bifpn", csv_path=csv_path, map50=92.1, moi_error_pct=3.4)
    upsert_ablation_row(
        "exp3_tracker_tuned", csv_path=csv_path, map50=92.1, moi_error_pct=2.3
    )

    w1_pt = tmp_path / "exp1.pt"
    w1_onnx = tmp_path / "exp1.onnx"
    w2_pt = tmp_path / "exp2_shared.pt"  # intentionally NO sibling .onnx
    for f in (w1_pt, w1_onnx, w2_pt):
        f.write_bytes(b"stub-weight")

    video_stub = tmp_path / "test.mp4"
    video_stub.write_bytes(b"stub-video")

    exp_map = tmp_path / "exp_map.json"
    exp_map.write_text(
        '{\n'
        f'  "exp1_base": "{w1_pt.as_posix()}",\n'
        f'  "exp2_bifpn": {{"pt": "{w2_pt.as_posix()}", "onnx": "{(tmp_path / "missing.onnx").as_posix()}"}}\n'
        '}\n',
        encoding="utf-8",
    )

    specs = benchmark.parse_exp_entries(
        exp_map, [f"exp3_tracker_tuned={w2_pt.as_posix()}"]
    )
    assert [s["exp_id"] for s in specs] == [
        "exp1_base",
        "exp2_bifpn",
        "exp3_tracker_tuned",
    ]
    assert specs[0]["onnx"] == w1_onnx.resolve()
    assert specs[1]["onnx"] is None
    assert specs[2]["onnx"] is None

    call_counts = {}

    def fake_detector(accel, weights=None, allow_cpu_fallback=False, **kwargs):
        p = Path(weights).resolve()
        call_counts[p.name] = call_counts.get(p.name, 0) + 1
        return SimpleNamespace(
            name=p.name,
            weight_path=p,
            is_onnx=p.suffix == ".onnx",
            resolved_device=accel.config.device,
        )

    def fake_bench_video(detector, accel, path, max_frames, lanes=None, **kwargs):
        mean_by_name = {
            "exp1.pt": 10.0,  # 100.0 FPS
            "exp1.onnx": 5.0,  # 200.0 FPS
            "exp2_shared.pt": 8.0,  # 125.0 FPS
        }
        return {"mean_ms": mean_by_name[detector.name], "p95_ms": 12.0, "processed_frames": 50}

    monkeypatch.setattr(benchmark, "YOLODetector", fake_detector)
    monkeypatch.setattr(benchmark, "benchmark_video", fake_bench_video)

    report = benchmark.run_ablation_batch_benchmark(
        specs,
        video_stub,
        device="cpu",
        imgsz=416,
        frames=50,
        ablation_csv=csv_path,
    )
    assert len(report["experiments"]) == 3
    # Shared weight exp2_shared.pt was measured only once across exp2_bifpn & exp3_tracker_tuned
    assert call_counts["exp2_shared.pt"] == 1

    r1 = get_ablation_row("exp1_base", csv_path)
    r2 = get_ablation_row("exp2_bifpn", csv_path)
    r3 = get_ablation_row("exp3_tracker_tuned", csv_path)
    assert r1["fps_pt"] == "100.0" and r1["fps_onnx"] == "200.0" and r1["map50"] == "89.5"
    assert r2["fps_pt"] == "125.0" and r2["fps_onnx"] == "" and r2["moi_error_pct"] == "3.4"
    assert r3["fps_pt"] == "125.0" and r3["fps_onnx"] == "" and r3["moi_error_pct"] == "2.3"


def test_temporal_nms_enforces_min_frame_gap_and_ranking():
    bursty_candidates = [
        {"frame_index": 100, "diff_score": 6.0},
        {"frame_index": 104, "diff_score": 9.5},  # peak of burst 1
        {"frame_index": 115, "diff_score": 8.0},  # within 60 of 104 -> suppressed
        {"frame_index": 163, "diff_score": 7.5},  # |163 - 104| = 59 < 60 -> suppressed
        {"frame_index": 164, "diff_score": 7.0},  # |164 - 104| = 60 -> kept!
        {"frame_index": 250, "diff_score": 8.8},  # |250 - 104| >= 60 and |250 - 164| >= 60 -> kept!
        {"frame_index": 260, "diff_score": 5.0},  # within 60 of 250 -> suppressed
    ]
    selected = diff_exp.temporal_nms(bursty_candidates, top_k=20, min_gap_frames=60)
    picked_frames = [item["frame_index"] for item in selected]
    assert picked_frames == [104, 250, 164]
    for i in range(len(picked_frames)):
        for j in range(i + 1, len(picked_frames)):
            assert abs(picked_frames[i] - picked_frames[j]) >= 60


def test_export_diff_pipeline_pngs_index_and_warmup_clip(tmp_path, monkeypatch):
    import cv2

    video_path = tmp_path / "mini.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.full((120, 160, 3), 50, dtype=np.uint8))
    writer.release()

    base_w = tmp_path / "base.pt"
    cand_w = tmp_path / "cand.pt"
    base_w.write_bytes(b"base")
    cand_w.write_bytes(b"cand")

    class StubDetector:
        def __init__(self, accel, weights, warmup=False):
            self.name = Path(weights).name
            self._calls = 0

        def detect(self, frame, conf=None):
            idx = self._calls
            self._calls += 1
            if "cand" in self.name and idx % 2 == 0:
                return np.array(
                    [[20, 20, 60, 70, 0.9, 2], [80, 30, 120, 80, 0.88, 2]],
                    dtype=np.float32,
                )
            return np.array([[20, 20, 60, 70, 0.9, 2]], dtype=np.float32)

    monkeypatch.setattr(diff_exp, "YOLODetector", StubDetector)

    out_dir = tmp_path / "candidates"
    result = diff_exp.export_diff_pipeline(
        video=video_path,
        baseline_weights=base_w,
        candidate_weights=cand_w,
        mode="tracking",
        device="cpu",
        imgsz=320,
        top_k=3,
        min_gap_frames=4,
        output_dir=out_dir,
        clip_range="4:8",
        warmup_frames=3,
    )
    assert result["exported_count"] == 3
    assert (out_dir / "candidates_index.csv").is_file()
    assert len(list(out_dir.glob("rank*.png"))) == 3
    clip_file = out_dir / "diff_clip_4_8.mp4"
    assert clip_file.is_file() and clip_file.stat().st_size > 0
    cap = cv2.VideoCapture(str(clip_file))
    clip_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    # Only frames 4..8 inclusive (5 frames) written; warmup frames 1..3 excluded
    assert clip_frames == 5



def test_plot_ppt_charts_handles_partial_nan_csv_at_300_dpi(tmp_path):
    mock_csv = tmp_path / "mock_ablation.csv"
    out_dir = tmp_path / "charts_out"
    mock_csv.write_text(
        "exp_id,model_name,imgsz,params_m,gflops,map50,map50_95,small_recall,moi_error_pct,bench_device,fps_pt,fps_onnx,notes\n"
        "exp0_yolov8n,YOLOv8n,640,3.01,8.1,0.885,0.621,0.542,6.40,cuda:0,155.0,220.5,baseline\n"
        "exp1_bifpn,BiFPN,640,3.25,8.7,0.908,,NaN,4.15,cuda:0,140.2,,no onnx yet\n"
        "exp2_cbam,BiFPN+CBAM,640,3.42,9.1,0.924,0.681,0.695,,cuda:0,,,accuracy only\n"
        "exp3_zone,BiFPN+CBAM+Zone,640,3.42,9.1,0.924,0.681,0.695,2.85,cuda:0,138.0,198.0,full pipeline\n",
        encoding="utf-8",
    )

    exit_code = ppt_charts.main(
        ["--csv", str(mock_csv), "--output-dir", str(out_dir)]
    )
    assert exit_code == 0

    comp_png = out_dir / "ablation_metrics_comparison.png"
    scatter_png = out_dir / "fps_tradeoff_scatter.png"
    assert comp_png.is_file() and comp_png.stat().st_size > 10_000
    assert scatter_png.is_file() and scatter_png.stat().st_size > 10_000

    for png in (comp_png, scatter_png):
        with Image.open(png) as img:
            assert img.width >= 3000 and img.height >= 1200  # ~13.6in * 300dpi
            dpi = img.info.get("dpi")
            if dpi:
                assert round(dpi[0]) == 300
            rgb = img.convert("RGB")
            # Pure white background at outer corner
            assert rgb.getpixel((2, 2)) == (255, 255, 255)
