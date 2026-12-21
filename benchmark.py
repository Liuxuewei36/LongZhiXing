"""Measured comparison report. Missing labels/trained weights stay unverified."""

from utils.paths import ROOT, read_json, portable_data, project_path
from utils.ablation_io import DEFAULT_ABLATION_CSV, upsert_ablation_row
from utils.image_io import write_image
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from configs import TRACKER_PRESETS, dataloader_workers, get_tracker_config
from utils.dataset_config import runtime_dataset_yaml
import platform
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from core.detector import YOLODetector, SyntheticDetector, baseline_weights
from core.hardware_accel import HardwareAccelerator, processing_frame
from core.lane_tracker import TrafficTracker, CLASS_NAMES, load_lanes
from models.custom_modules import (
    build_custom_model,
    model_complexity,
    register_custom_modules,
)
from utils.prepare_demo_data import prepare, video_info


def match_detections(predictions, objects):
    """按同类 IoU 贪心匹配预测框与真值，返回 TP、FP、FN。

    One-to-one class-aware IoU >= .5; returns TP, FP, FN (not mAP)."""
    if not objects or not len(predictions):
        return 0, len(predictions), len(objects)
    gt = np.array([obj["xyxy"] for obj in objects], dtype=float)
    pred = np.asarray(predictions)[:, :4]
    top_left = np.maximum(pred[:, None, :2], gt[None, :, :2])
    bottom_right = np.minimum(pred[:, None, 2:], gt[None, :, 2:])
    intersection = np.maximum(0, bottom_right - top_left).prod(2)
    pred_area = np.maximum(0, pred[:, 2:] - pred[:, :2]).prod(1)
    gt_area = np.maximum(0, gt[:, 2:] - gt[:, :2]).prod(1)
    iou = intersection / np.maximum(
        pred_area[:, None] + gt_area[None, :] - intersection, 1e-9
    )
    cls_match = (
        np.asarray(predictions)[:, 5, None]
        == np.array([o["class_id"] for o in objects])[None, :]
    )
    eligible = cls_match & (iou >= 0.5)
    # Maximize valid match cardinality before IoU, avoiding low-IoU assignments.
    rows, cols = linear_sum_assignment(-(eligible * (1000 + iou)))
    tp = int(eligible[rows, cols].sum())
    return tp, len(predictions) - tp, len(objects) - tp


def benchmark_video(
    detector,
    accel,
    path,
    max_frames,
    lanes=None,
    truth=None,
    save_preview=None,
    tracker_preset="baseline",
):
    """执行完整视频管线并保存每帧耗时及计数，可选匹配带标注真值。"""
    info = video_info(path)
    cap = cv2.VideoCapture(str(path))
    tcfg = get_tracker_config(tracker_preset)
    det_conf = tcfg["det_conf"]
    tracker = TrafficTracker(info["fps"], lanes, tracker_preset=tracker_preset)
    # Prime image-dependent NMS kernels and native drawing/decoder paths using
    # actual content. Discard all warmup tracks, then rewind to frame zero.
    ok, warm_frame = cap.read()
    if ok:
        warm_frame = processing_frame(warm_frame)
        warm_tracker = TrafficTracker(info["fps"], lanes, tracker_preset=tracker_preset)
        for _ in range(5):
            detections = detector.detect(warm_frame, conf=det_conf)
            tracks = warm_tracker.update(detections, warm_frame)
            warm_tracker.annotate(warm_frame, tracks)
        if getattr(detector, "is_onnx", False) and getattr(
            detector, "resolved_device", accel.config.device
        ).startswith("cuda"):
            detector.verify_onnx_providers()
        accel.synchronize()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    tp = fp = fn = 0
    processed = 0
    accel.samples.clear()
    try:
        for index in range(min(max_frames, info["frames"])):
            with accel.measure():
                ok, frame = cap.read()
                if not ok:
                    break
                frame = processing_frame(frame)
                detections = detector.detect(frame, conf=det_conf)
                tracks = tracker.update(detections, frame)
                rendered = tracker.annotate(frame, tracks)
            processed += 1
            if truth:
                a, b, c = match_detections(
                    detections, truth["frames"][index]["objects"]
                )
                tp, fp, fn = tp + a, fp + b, fn + c
            if save_preview and index == min(max_frames, info["frames"]) // 2:
                write_image(str(save_preview), rendered)
    finally:
        cap.release()
    if not ok and accel.samples:
        accel.samples.pop()  # exclude failed decode/EOF, never a processing sample
    result = {
        **accel.summary(),
        "processed_frames": processed,
        "latency_samples_ms": list(accel.samples),
        "counts": tracker.counter.counts,
        "events": tracker.counter.events,
        "latency_scope": "decode + resize to max1280w + detection + CPU transfer + ByteTrack + counting + drawing; UI excluded",
        "precision_pct": None,
        "recall_pct": None,
        "count_error_pct": None,
    }
    if truth:
        expected = Counter(
            (e["lane"], CLASS_NAMES[e["class_id"]])
            for e in truth["crossing_events"]
            if e["frame"] < processed
        )
        # Sum absolute per-lane/per-class discrepancies: opposing errors cannot cancel.
        absolute_error = sum(
            abs(n - expected[(lane, cls)])
            for lane, values in tracker.counter.counts.items()
            for cls, n in values.items()
        )
        total_gt = sum(expected.values())
        result.update(
            precision_pct=100 * tp / max(1, tp + fp),
            recall_pct=100 * tp / max(1, tp + fn),
            count_error_pct=100 * absolute_error / total_gt if total_gt else None,
            true_crossings=total_gt,
            counted_crossings=len(tracker.counter.events),
            count_absolute_error=absolute_error,
            count_error_definition="sum(abs(predicted[lane,class]-GT[lane,class])) / sum(GT)",
            detection_definition="framewise class-aware matching at IoU>=0.5; NOT mAP",
        )
    return result


def validate_detection(detector, dataset):
    """使用本机解析的数据集配置验证车辆类别检测指标。"""
    cfg = getattr(detector, "effective_config", detector.accelerator.config)
    metrics = detector.model.val(
        data=str(runtime_dataset_yaml(dataset)),
        workers=dataloader_workers(),
        device=cfg.device,
        imgsz=cfg.imgsz,
        plots=False,
        verbose=False,
    )
    # Class-specific indices, not average over irrelevant COCO classes.
    ids = list(map(int, metrics.box.ap_class_index))
    names = detector.model.names
    wanted = [i for i, cid in enumerate(ids) if names[cid] in ("car", "bus", "truck")]
    if not wanted:
        raise ValueError(
            "Validation dataset must contain car/bus/truck with model-compatible class IDs"
        )
    return {
        "precision_pct": float(np.mean(metrics.box.p[wanted]) * 100),
        "recall_pct": float(np.mean(metrics.box.r[wanted]) * 100),
        "map50_pct": float(np.mean(metrics.box.ap50[wanted]) * 100),
        "map50_95_pct": float(np.mean(metrics.box.ap[wanted]) * 100),
        "evaluated_classes": [names[ids[i]] for i in wanted],
    }


def parse_exp_entries(exp_map_path=None, exp_cli_items=None):
    """解析 --exp-map JSON 与可重复 --exp exp_id=path，合并为有序实验权重映射。"""
    entries = {}
    order = []

    def ensure_slot(exp_id):
        key = str(exp_id).strip()
        if not key:
            raise ValueError("exp_id in --exp-map/--exp cannot be empty")
        if key not in entries:
            entries[key] = {"pt": None, "onnx": None}
            order.append(key)
        return entries[key]

    def assign_string_spec(slot, raw_path):
        resolved = project_path(str(raw_path).strip())
        if resolved.suffix.lower() == ".onnx":
            slot["onnx"] = resolved
        else:
            slot["pt"] = resolved

    if exp_map_path is not None:
        map_file = project_path(exp_map_path)
        raw_text = map_file.read_text(encoding="utf-8").lstrip("\ufeff")
        loaded = json.loads(raw_text)
        if not isinstance(loaded, dict):
            raise ValueError(f"--exp-map must be a JSON object, got {type(loaded).__name__}")
        for raw_id, spec in loaded.items():
            slot = ensure_slot(raw_id)
            if isinstance(spec, str):
                assign_string_spec(slot, spec)
            elif isinstance(spec, dict):
                if spec.get("pt"):
                    slot["pt"] = project_path(str(spec["pt"]).strip())
                if spec.get("onnx"):
                    slot["onnx"] = project_path(str(spec["onnx"]).strip())
            else:
                raise ValueError(f"Unsupported weight spec for {raw_id!r}: {spec!r}")

    for item in exp_cli_items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --exp format {item!r}; expected exp_id=weight_path")
        raw_id, raw_path = item.split("=", 1)
        if not raw_path.strip():
            raise ValueError(f"Missing weight path in --exp {item!r}")
        slot = ensure_slot(raw_id)
        assign_string_spec(slot, raw_path)

    results = []
    for exp_id in order:
        slot = entries[exp_id]
        pt_path = slot["pt"]
        explicit_onnx = slot["onnx"]
        if pt_path is not None and not pt_path.is_file():
            raise FileNotFoundError(f"PyTorch weight for {exp_id!r} does not exist: {pt_path}")
        onnx_path = None
        onnx_note = None
        if explicit_onnx is not None:
            if explicit_onnx.is_file():
                onnx_path = explicit_onnx
            elif pt_path is None:
                raise FileNotFoundError(
                    f"ONNX weight for {exp_id!r} does not exist and no .pt was given: {explicit_onnx}"
                )
            else:
                onnx_note = f"explicit onnx not found ({explicit_onnx.name}), skipped"
        elif pt_path is not None:
            sibling = pt_path.with_suffix(".onnx")
            if sibling.is_file():
                onnx_path = sibling
            else:
                onnx_note = f"sibling onnx not found ({sibling.name}), skipped"
        if pt_path is None and onnx_path is None:
            raise ValueError(f"No valid .pt or .onnx weight provided for {exp_id!r}")
        results.append(
            {
                "exp_id": exp_id,
                "pt": pt_path,
                "onnx": onnx_path,
                "onnx_note": onnx_note,
            }
        )
    return results


def run_ablation_batch_benchmark(
    exp_specs,
    video,
    *,
    device="auto",
    imgsz=416,
    frames=120,
    lanes=None,
    ablation_csv=None,
    tracker_preset="baseline",
):
    """按 exp_id 批量测速（复用相同权重结果）并安全回填 ablation_summary.csv 测速列。"""
    register_custom_modules()
    video_path = project_path(video)
    base_accel = HardwareAccelerator(device, imgsz)
    bench_device = base_accel.config.device
    active_lanes = [] if lanes is None else lanes
    csv_target = ablation_csv if ablation_csv is not None else DEFAULT_ABLATION_CSV

    measured_cache = {}

    def measure_single_weight(weight_path: Path):
        cache_key = (str(weight_path.resolve()), tracker_preset)
        if cache_key in measured_cache:
            return measured_cache[cache_key]
        run_accel = HardwareAccelerator(device, imgsz)
        det = YOLODetector(run_accel, weight_path, allow_cpu_fallback=False)
        res = benchmark_video(
            det,
            run_accel,
            video_path,
            frames,
            active_lanes,
            tracker_preset=tracker_preset,
        )
        mean_ms = res.get("mean_ms")
        fps = round(1000.0 / float(mean_ms), 2) if mean_ms and mean_ms > 0 else None
        measured_cache[cache_key] = {
            "fps": fps,
            "mean_ms": mean_ms,
            "p95_ms": res.get("p95_ms"),
            "processed_frames": res.get("processed_frames", 0),
        }
        return measured_cache[cache_key]

    summary_rows = []
    for spec in exp_specs:
        exp_id = spec["exp_id"]
        pt_metrics = measure_single_weight(spec["pt"]) if spec["pt"] is not None else None
        onnx_metrics = (
            measure_single_weight(spec["onnx"]) if spec["onnx"] is not None else None
        )
        fps_pt = pt_metrics["fps"] if pt_metrics else None
        fps_onnx = onnx_metrics["fps"] if onnx_metrics else None
        updated = upsert_ablation_row(
            exp_id,
            csv_path=csv_target,
            bench_device=bench_device,
            fps_pt=fps_pt,
            fps_onnx=fps_onnx,
        )
        summary_rows.append(
            {
                "exp_id": exp_id,
                "bench_device": bench_device,
                "pt_weight": str(spec["pt"]) if spec["pt"] else None,
                "onnx_weight": str(spec["onnx"]) if spec["onnx"] else None,
                "fps_pt": fps_pt,
                "fps_onnx": fps_onnx,
                "onnx_note": spec["onnx_note"],
                "csv_row": updated,
            }
        )
    return {
        "ablation_csv": str(project_path(csv_target)),
        "bench_device": bench_device,
        "imgsz": base_accel.config.imgsz,
        "video": str(video_path),
        "frames": frames,
        "experiments": summary_rows,
    }


def main():
    """解析入口参数并执行相应训练、评测或交互界面流程。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--video", type=project_path)
    parser.add_argument("--lanes", type=project_path)
    parser.add_argument(
        "--count-truth",
        type=project_path,
        help="JSON crossing_events list with frame,lane,class_id",
    )
    parser.add_argument(
        "--custom-weights",
        type=project_path,
        help="Trained checkpoint, not random initialization",
    )
    parser.add_argument(
        "--data", type=project_path, help="Labeled YOLO validation dataset YAML"
    )
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--output", type=project_path, default=ROOT / "reports")
    parser.add_argument(
        "--exp-map",
        type=project_path,
        help="JSON file mapping exp_id to .pt/.onnx weight paths for batch FPS backfill",
    )
    parser.add_argument(
        "--exp",
        action="append",
        help="Repeatable exp_id=weight_path entry for batch FPS backfill",
    )
    parser.add_argument(
        "--ablation-csv",
        type=project_path,
        default=DEFAULT_ABLATION_CSV,
        help="Target ablation_summary.csv path for --exp-map/--exp backfill",
    )
    parser.add_argument(
        "--tracker-preset",
        choices=sorted(TRACKER_PRESETS),
        default="baseline",
        help="Centralized tracker preset from configs.TRACKER_PRESETS (default: baseline)",
    )
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    register_custom_modules()
    if args.exp_map or args.exp:
        exp_specs = parse_exp_entries(args.exp_map, args.exp)
        if args.video:
            batch_video = args.video
            batch_lanes = load_lanes(args.lanes) if args.lanes else []
        else:
            manifest = prepare(offline=args.synthetic_only)
            batch_video = Path(manifest["path"])
            lane_path = args.lanes or (
                ROOT / Path("configs", "lanes_public_demo.json")
                if manifest["kind"] == "public_video"
                else None
            )
            batch_lanes = load_lanes(lane_path)
        batch_report = run_ablation_batch_benchmark(
            exp_specs,
            batch_video,
            device=args.device,
            imgsz=args.imgsz,
            frames=args.frames,
            lanes=batch_lanes,
            ablation_csv=args.ablation_csv,
            tracker_preset=args.tracker_preset,
        )
        print(json.dumps(portable_data(batch_report), ensure_ascii=False, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = prepare(offline=args.synthetic_only)
    synth_path = Path(manifest["synthetic_path"])
    truth = read_json(synth_path.with_suffix(".json"))
    accel = HardwareAccelerator(args.device, args.imgsz)
    synthetic = benchmark_video(
        SyntheticDetector(),
        accel,
        synth_path,
        len(truth["frames"]),
        truth=truth,
        save_preview=args.output / "synthetic_preview.jpg",
    )
    synthetic["kind"] = "synthetic_color_detector_functional_test_not_yolo"
    report = {
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "environment": accel.info(),
        "python": platform.python_version(),
        "targets": {
            "required_precision_pct": 90,
            "required_count_error_pct": 5,
            "required_max_latency_ms": 100,
            "stretch_precision_pct": 92.4,
            "stretch_count_error_pct": 3.1,
            "stretch_latency_ms": 40,
        },
        "synthetic_functional_test": synthetic,
        "models": [],
        "measurement_notes": [
            "Targets are acceptance criteria, never fabricated measurements.",
            "Latency excludes initialization and five content-based pipeline warmups; no timed frames are skipped.",
            "Real accuracy requires --data; real counting error requires --count-truth and calibrated --lanes.",
            "Synthetic metrics cannot establish real-world YOLO performance.",
        ],
    }
    if not args.synthetic_only:
        video = args.video or Path(manifest["path"])
        lane_path = args.lanes or (
            ROOT / Path("configs", "lanes_public_demo.json")
            if not args.video and manifest["kind"] == "public_video"
            else None
        )
        lanes = load_lanes(lane_path)
        report["video"] = {
            "path": str(video),
            **video_info(video),
            "kind": manifest["kind"] if not args.video else "user_supplied",
            "lane_config": str(lane_path or ROOT / Path("configs", "lanes.json")),
        }
        for name in ("YOLOv8n", "YOLOv8n-BiFPN-CBAM"):
            accel = HardwareAccelerator(args.device, args.imgsz)
            status = (
                "pretrained_coco"
                if name == "YOLOv8n"
                else "untrained_architecture_timing_only"
            )
            if name == "YOLOv8n":
                detector = YOLODetector(accel, allow_cpu_fallback=False)
            elif args.custom_weights:
                detector = YOLODetector(
                    accel, args.custom_weights, allow_cpu_fallback=False
                )
                status = "user_supplied_checkpoint_training_not_independently_verified"
            else:
                model = build_custom_model(baseline_weights())
                initialized = ROOT / Path("weights", "custom_initialized_UNTRAINED.pt")
                model.save(str(initialized))
                detector = YOLODetector(accel, initialized, allow_cpu_fallback=False)
            if not getattr(detector, "is_onnx", False) and isinstance(
                detector.model.model, torch.nn.Module
            ):
                complexity = model_complexity(detector.model.model, accel.config.imgsz)
            else:
                complexity = {
                    "parameters": None,
                    "gflops_conv_linear": None,
                    "image_size": accel.config.imgsz,
                    "profile_batch": 1,
                    "flops_scope": "skipped_for_onnx_or_non_nn_module",
                }
            results = benchmark_video(
                detector,
                accel,
                video,
                args.frames,
                lanes,
                save_preview=args.output / f"{name}_preview.jpg",
                tracker_preset=args.tracker_preset,
            )
            if args.data and (name == "YOLOv8n" or args.custom_weights):
                results.update(validate_detection(detector, args.data))
            if args.count_truth and (name == "YOLOv8n" or args.custom_weights):
                raw = read_json(args.count_truth)
                expected = Counter(
                    (e["lane"], CLASS_NAMES[int(e["class_id"])])
                    for e in raw["crossing_events"]
                    if e["frame"] < results["processed_frames"]
                )
                error = sum(
                    abs(count - expected[(lane, cls)])
                    for lane, values in results["counts"].items()
                    for cls, count in values.items()
                )
                results["count_error_pct"] = (
                    100 * error / sum(expected.values())
                    if sum(expected.values())
                    else None
                )
            report["models"].append(
                {
                    "model": name,
                    "weights_status": status,
                    "weights": detector.name,
                    **complexity,
                    **results,
                }
            )
    (args.output / "benchmark.json").write_text(
        json.dumps(portable_data(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    fields = [
        "model",
        "weights_status",
        "parameters",
        "gflops_conv_linear",
        "precision_pct",
        "recall_pct",
        "map50_pct",
        "map50_95_pct",
        "count_error_pct",
        "mean_ms",
        "p95_ms",
        "max_ms",
        "over_100ms",
        "processed_frames",
    ]
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["models"])
    with (args.output / "frame_latencies.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["model", "frame", "processing_ms", "under_100ms"])
        for model in report["models"]:
            for index, ms in enumerate(model["latency_samples_ms"]):
                writer.writerow([model["model"], index, ms, ms < 100])
    rows = [
        "# 车水马龙 · 实测验证报告",
        "",
        f"生成时间：{report['generated_at']}",
        "",
        "**92.4% / 3.1% / 40ms 是期望目标，不是预设实验结论。**",
        "",
        "| 模型 | 权重状态 | Precision | 计数误差 | 平均/ms | P95/ms | 最大/ms | 超100ms帧数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        precision = (
            "该视频未提供检测标注"
            if m["precision_pct"] is None
            else f"{m['precision_pct']:.2f}%"
        )
        error = (
            "该视频未提供计数标注"
            if m["count_error_pct"] is None
            else f"{m['count_error_pct']:.2f}%"
        )
        rows.append(
            f"| {m['model']} | {m['weights_status']} | {precision} | {error} | {m['mean_ms']:.2f} | {m['p95_ms']:.2f} | {m['max_ms']:.2f} | {m['over_100ms']} |"
        )
    rows += [
        "",
        "## 合成视频功能验证（独立于 YOLO 精度）",
        "",
        f"真值越线 {synthetic['true_crossings']} 次，实计 {synthetic['counted_crossings']} 次；分车道/车型绝对计数误差 {synthetic['count_error_pct']:.2f}%。",
        f"端到端处理均值 {synthetic['mean_ms']:.2f}ms，最大 {synthetic['max_ms']:.2f}ms。",
        "",
        "## 测量口径与限制",
        "",
        "- 延迟包含原始视频解码、缩放至最大1280像素宽、检测、设备到 CPU 传输、ByteTrack、计数、绘图；不含网页编码、传输和浏览器渲染。",
        "- 排除模型加载与 5 帧预热；所有测量帧均处理，报告均值、P95、最大值和超时次数。",
        "- 准确率使用标注集上的 Precision，同时输出 Recall、mAP50 与 mAP50-95；没有真值时留空。",
        "- 未训练的 BiFPN+CBAM 仅验证结构、计算量与运行延迟，不能用于声称精度提升。",
        "- 未训练头的候选框分布不同，不能把其耗时与基线的差异解释为训练后性能收益。",
        "- 默认标定适配合成视频；内置公开样片使用独立目视标定，新相机必须重新标定。",
        "- 有限样本达标不保证所有场景和未来每一帧均达标。",
        "",
    ]
    (args.output / "report.md").write_text("\n".join(rows), encoding="utf-8")
    print(
        json.dumps(
            portable_data(
                {
                    "report": str(args.output / "report.md"),
                    "synthetic": {
                        k: synthetic[k]
                        for k in [
                            "true_crossings",
                            "counted_crossings",
                            "count_error_pct",
                            "mean_ms",
                            "max_ms",
                        ]
                    },
                    "models": [
                        {
                            k: m[k]
                            for k in [
                                "model",
                                "weights_status",
                                "mean_ms",
                                "p95_ms",
                                "max_ms",
                            ]
                        }
                        for m in report["models"]
                    ],
                }
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
