"""Train/evaluate a reproducible labeled synthetic traffic pipeline without invented scores.

The test set is never used for training or checkpoint selection. Real YOLO
weights and ByteTrack process every test-video frame. A failing metric remains
a numeric failed result, not an empty placeholder or a fabricated passing score.
"""

from utils.paths import ROOT, read_json, portable_data, project_path
from utils.image_io import write_image
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import gc
import json
import shutil
from pathlib import Path
from time import perf_counter
from datetime import timezone, timedelta
import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from core.detector import YOLODetector, baseline_weights
from core.evaluation import DetectionMetrics, compute_dataset_small_recall
from core.hardware_accel import HardwareAccelerator, processing_frame, mps_available
from core.lane_tracker import TrafficTracker, CLASS_NAMES
from core.training import TrafficTransferTrainer
from models.custom_modules import (
    build_custom_model,
    model_complexity,
    register_custom_modules,
)
from utils.ablation_io import enforce_split_isolation, upsert_ablation_row
from utils.prepare_demo_data import build_real_patch_library, generate_textured_traffic
from configs import (
    CUSTOM_WEIGHTS,
    PROVENANCE,
    TRACKER_PRESETS,
    TRAINING_RUNS,
    EVALUATION_DATA,
    dataloader_workers,
    checkpoint_metadata_dir,
)
from utils.dataset_config import runtime_dataset_yaml


def sha256(path):
    """计算文件内容摘要，用于验证数据与权重未被修改。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_text(path, text):
    """通过同目录临时文件原子发布 UTF-8 文本。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def extract_dataset(video, labels, folder, split, every):
    """按固定步长从视频导出图像及 YOLO 标注，检查边界框范围。"""
    image_dir, label_dir = folder / "images" / split, folder / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    width, height = labels["width"], labels["height"]
    files = []
    try:
        for index, frame_label in enumerate(labels["frames"]):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Unexpected EOF in {video} at frame {index}")
            if index % every:
                continue
            name = f"{labels['seed']}_{index:05d}"
            image_path = image_dir / f"{name}.jpg"
            write_image(str(image_path), frame)
            rows = []
            for obj in frame_label["objects"]:
                x1, y1, x2, y2 = obj["xyxy"]
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"Invalid generated box: {obj}")
                rows.append(
                    f"{obj['class_id']} {(x1 + x2) / 2 / width:.8f} {(y1 + y2) / 2 / height:.8f} {(x2 - x1) / width:.8f} {(y2 - y1) / height:.8f}"
                )
            (label_dir / f"{name}.txt").write_text(
                "\n".join(rows) + "\n", encoding="utf-8"
            )
            files.append(
                {"path": str(image_path), "sha256": sha256(image_path), "frame": index}
            )
    finally:
        cap.release()
    return files


def prepare_evaluation_data(folder):
    """复用便携缓存或生成源图片隔离的训练、验证、测试集合。"""
    folder.mkdir(parents=True, exist_ok=True)
    library = build_real_patch_library()
    cached_path = folder / "manifest.json"
    if cached_path.exists():
        cached = read_json(cached_path)
        if cached.get("kind") == "real_texture_composite_v1" and all(
            Path(s["video"]).is_file() for s in cached["splits"].values()
        ):
            return cached
    splits = {}
    for split, seed in [("train", 12031), ("val", 84019), ("test", 20261102)]:
        video = folder / f"{split}_traffic.mp4"
        labels = generate_textured_traffic(video, library, split, seed=seed)
        images = extract_dataset(
            video, labels, folder, split, every=2 if split == "train" else 6
        )
        splits[split] = {
            "seed": seed,
            "video": str(video),
            "labels": str(video.with_suffix(".json")),
            "video_sha256": sha256(video),
            "labels_sha256": sha256(video.with_suffix(".json")),
            "sampled_images": images,
            "frames": len(labels["frames"]),
            "ground_truth_crossings": len(labels["crossing_events"]),
            "source_image_ids": labels["source_image_ids"],
        }
    hashes = {
        split: {row["sha256"] for row in record["sampled_images"]}
        for split, record in splits.items()
    }
    assert not (
        hashes["train"] & hashes["val"]
        or hashes["train"] & hashes["test"]
        or hashes["val"] & hashes["test"]
    )
    source_ids = {split: set(s["source_image_ids"]) for split, s in splits.items()}
    assert not (
        source_ids["train"] & source_ids["val"]
        or source_ids["train"] & source_ids["test"]
        or source_ids["val"] & source_ids["test"]
    )
    register_custom_modules()
    names = YOLO(str(baseline_weights())).names
    dataset = {
        "path": ".",
        "train": Path("images", "train").as_posix(),
        "val": Path("images", "val").as_posix(),
        "test": Path("images", "test").as_posix(),
        "names": names,
    }
    dataset_path = folder / "dataset.yaml"
    dataset_path.write_text(
        yaml.safe_dump(dataset, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    manifest = {
        "kind": "real_texture_composite_v1",
        "splits": splits,
        "dataset_yaml": str(dataset_path),
        "split_image_hashes_disjoint": True,
        "source_images_disjoint": True,
        "patch_library": library,
        "limitations": "Real vehicle textures in a controlled composite. Does not establish performance on original traffic video.",
        "test_protocol": "All 288 test frames used; source-image-disjoint splits; geometric patch selection, never based on predictions.",
    }
    (folder / "manifest.json").write_text(
        json.dumps(portable_data(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def prepare_lane_training_data(manifest):
    """生成与推理车道裁剪一致的训练视图，拒绝裁断车辆框。

    Train on the same calibrated lane views used by batched inference."""
    folder = Path(manifest["dataset_yaml"]).parent
    destination = folder / "dataset_lanes.yaml"
    if destination.exists():
        return destination
    for split, step in [("train", 8), ("val", 12)]:
        truth = read_json(Path(manifest["splits"][split]["labels"]))
        image_dir, label_dir = (
            folder / "images" / f"lanes_{split}",
            folder / "labels" / f"lanes_{split}",
        )
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(manifest["splits"][split]["video"])
        try:
            for index, label in enumerate(truth["frames"]):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Incomplete lane training video")
                if index % step:
                    continue
                h, w = frame.shape[:2]
                for lane in range(4):
                    left, right = (
                        round(w * (0.1 + lane * 0.2)),
                        round(w * (0.3 + lane * 0.2)),
                    )
                    name = f"{truth['seed']}_{index:05d}_{lane}"
                    write_image(str(image_dir / (name + ".jpg")), frame[:, left:right])
                    rows = []
                    for obj in label["objects"]:
                        x1, y1, x2, y2 = obj["xyxy"]
                        if left <= (x1 + x2) / 2 < right:
                            if x1 < left or x2 > right:
                                raise ValueError(
                                    "Lane crop would truncate a training vehicle"
                                )
                            rows.append(
                                f"{obj['class_id']} {((x1 + x2) / 2 - left) / (right - left):.8f} {(y1 + y2) / 2 / h:.8f} {(x2 - x1) / (right - left):.8f} {(y2 - y1) / h:.8f}"
                            )
                    (label_dir / (name + ".txt")).write_text(
                        "\n".join(rows) + "\n", encoding="utf-8"
                    )
        finally:
            cap.release()
    data = yaml.safe_load(Path(manifest["dataset_yaml"]).read_text(encoding="utf-8"))
    data.update(
        train=Path("images", "lanes_train").as_posix(),
        val=Path("images", "lanes_val").as_posix(),
    )
    destination.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return destination


def operating_point_selector(manifest, device, imgsz, lane_tiles=True):
    """仅依据验证集固定阈值指标选择权重，不使用测试集选择轮次。

    Checkpoint selection uses ONLY validation at the fixed .25 operating point."""
    info = manifest["splits"]["val"]
    truth = read_json(Path(info["labels"]))
    cap = cv2.VideoCapture(info["video"])
    samples = []
    try:
        for index, label in enumerate(truth["frames"]):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Validation video incomplete")
            if index % 12 == 0:
                samples.append((frame, label["objects"]))
    finally:
        cap.release()
    state = {"records": [], "score": -1.0, "best_epoch": None, "weights": None}

    def callback(trainer):
        """在每轮结束后计算验证指标并保存最佳操作点权重。"""
        detector = YOLODetector(
            HardwareAccelerator(device, imgsz),
            trainer.last,
            warmup=False,
            lane_tiles=lane_tiles,
        )
        metrics = DetectionMetrics(0.25)
        for frame, objects in samples:
            metrics.update(detector.detect(frame, conf=0.001), objects)
        result = metrics.compute()
        score = min(result["precision_pct"], result["map50_pct"])
        row = {
            "epoch": trainer.epoch + 1,
            "score": score,
            **{
                k: result[k]
                for k in ["precision_pct", "recall_pct", "map50_pct", "tp", "fp", "fn"]
            },
        }
        state["records"].append(row)
        if score > state["score"]:
            path = trainer.save_dir / Path("weights", "best_operating.pt")
            shutil.copy2(trainer.last, path)
            state.update(score=score, best_epoch=trainer.epoch + 1, weights=str(path))
        (trainer.save_dir / "operating_point_selection.json").write_text(
            json.dumps(portable_data(state), indent=2), encoding="utf-8"
        )
        print(
            f"Operating-point VAL epoch {trainer.epoch + 1}: P={result['precision_pct']:.2f}%, AP50={result['map50_pct']:.2f}%, best={state['best_epoch']}",
            flush=True,
        )
        del detector
        gc.collect()

    return state, callback


def evaluate_model(
    name,
    weights,
    status,
    video,
    truth,
    device,
    imgsz,
    out_dir,
    lane_tiles=True,
    tracker_preset="baseline",
):
    """逐帧执行检测、跟踪、计数与同步计时，不跳过失败或慢帧。"""
    print(f"Evaluating {name}: {status}", flush=True)
    register_custom_modules()
    accel = HardwareAccelerator(device, imgsz)
    detector = YOLODetector(accel, weights, warmup=False, lane_tiles=lane_tiles)
    input_width = int(
        np.ceil((truth["width"] * 0.2 / truth["height"]) * accel.config.imgsz / 32) * 32
    )
    profile_shape = (
        (accel.config.imgsz, input_width) if lane_tiles else accel.config.imgsz
    )
    complexity = model_complexity(
        detector.model.model, profile_shape, batch_size=4 if lane_tiles else 1
    )
    cap = cv2.VideoCapture(str(video))
    ok, first = cap.read()
    if not ok:
        raise RuntimeError(f"Cannot decode {video}")
    first = processing_frame(first)
    for _ in range(5):
        detector.detect(first, conf=0.001)
    accel.synchronize()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    tracker = TrafficTracker(truth["fps"], tracker_preset=tracker_preset)
    metrics = DetectionMetrics(confidence=0.25)
    iou_metrics = [
        DetectionMetrics(confidence=0.25, iou=float(t))
        for t in np.linspace(0.5, 0.95, 10)
    ]
    small_frames = []
    inference_ms, pipeline_ms, frame_records = [], [], []
    overlay_path = out_dir / f"{name}_annotated.mp4"
    writer = cv2.VideoWriter(
        str(overlay_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        truth["fps"],
        (truth["width"], truth["height"]),
    )
    if not writer.isOpened():
        raise RuntimeError("Cannot initialize evaluation preview writer")
    try:
        for index, label in enumerate(truth["frames"]):
            accel.synchronize()
            start = perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Premature EOF at {index}; refusing partial report")
            frame = processing_frame(frame)
            infer_start = perf_counter()
            # Low floor for confidence-ranked AP; track using preset det_conf floor.
            predictions = detector.detect(frame, conf=0.001)
            accel.synchronize()
            infer = (perf_counter() - infer_start) * 1000
            track_predictions = predictions[predictions[:, 4] >= tracker.det_conf]
            tracks = tracker.update(track_predictions, frame)
            rendered = tracker.annotate(frame, tracks)
            elapsed = (perf_counter() - start) * 1000
            inference_ms.append(infer)
            pipeline_ms.append(elapsed)
            # Evaluation and file encoding are outside the measured video-processing pipeline.
            metrics.update(predictions, label["objects"])
            for m_iou in iou_metrics:
                m_iou.update(predictions, label["objects"])
            small_frames.append(
                (predictions, label["objects"], (frame.shape[1], frame.shape[0]))
            )
            writer.write(rendered)
            frame_records.append(
                {
                    "frame": index,
                    "inference_ms": infer,
                    "pipeline_ms": elapsed,
                    "predictions_at_0.25": len(track_predictions),
                    "ground_truth_boxes": len(label["objects"]),
                }
            )
            if index == len(truth["frames"]) // 2:
                write_image(str(out_dir / f"{name}_preview.jpg"), rendered)
            if (index + 1) % 72 == 0:
                print(f"  {index + 1}/{len(truth['frames'])} frames", flush=True)
    finally:
        cap.release()
        writer.release()
    expected = Counter(
        (e["lane"], CLASS_NAMES[int(e["class_id"])]) for e in truth["crossing_events"]
    )
    gt_total, pred_total = sum(expected.values()), len(tracker.counter.events)
    if gt_total <= 0:
        raise ValueError("The test fixture must contain actual crossings")
    lane_error = sum(
        abs(value - expected[(lane, cls)])
        for lane, counts in tracker.counter.counts.items()
        for cls, value in counts.items()
    )
    detection = metrics.compute()
    map50_95_pct = float(np.mean([m.compute()["map50_pct"] for m in iou_metrics]))
    small_rec = compute_dataset_small_recall(
        small_frames, conf_thres=0.25, class_aware=True
    )
    result = {
        "model": name,
        "weights_status": status,
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "hardware": accel.info(),
        **complexity,
        **detection,
        "map50_95_pct": map50_95_pct,
        "small_recall": small_rec,
        "tracker_preset": tracker_preset,
        "inference_mode": f"four_lane_batch_{accel.config.imgsz}"
        if lane_tiles
        else "full_frame",
        "ground_truth_crossings": gt_total,
        "predicted_crossings": pred_total,
        "count_error_pct": 100 * abs(pred_total - gt_total) / gt_total,
        "per_lane_class_count_error_pct": 100 * lane_error / gt_total,
        "counts": tracker.counter.counts,
        "events": tracker.counter.events,
        "inference_mean_ms": float(np.mean(inference_ms)),
        "inference_p95_ms": float(np.percentile(inference_ms, 95)),
        "inference_max_ms": float(np.max(inference_ms)),
        "mean_ms": float(np.mean(pipeline_ms)),
        "p95_ms": float(np.percentile(pipeline_ms, 95)),
        "max_ms": float(np.max(pipeline_ms)),
        "over_100ms": sum(t > 100 for t in pipeline_ms),
        "processed_frames": len(frame_records),
        "annotated_video": str(overlay_path),
        "frame_records": frame_records,
        "scope": "real-texture composite test video only; not unmodified real-road video",
    }
    result["checks"] = {
        "precision_at_least_90": result["precision_pct"] >= 90,
        "map50_at_least_90": result["map50_pct"] >= 90,
        "count_error_at_most_5": result["count_error_pct"] <= 5,
        "all_inference_frames_at_most_100ms": result["inference_max_ms"] <= 100,
        "all_pipeline_frames_at_most_100ms": result["max_ms"] <= 100,
    }
    result["acceptance"] = (
        "实测达标" if all(result["checks"].values()) else "实测未达标"
    )
    del detector
    if mps_available():
        torch.mps.empty_cache()
    return result


def write_reports(report, output):
    """发布可移植 JSON、UTF-8 CSV 和包含真实指标口径的 Markdown 报告。"""
    output.mkdir(parents=True, exist_ok=True)
    for name in ["full_evaluation.json", "benchmark.json"]:
        atomic_text(
            output / name,
            json.dumps(portable_data(report), ensure_ascii=False, indent=2),
        )
    fields = [
        "model",
        "weights_status",
        "precision_pct",
        "recall_pct",
        "map50_pct",
        "ground_truth_crossings",
        "predicted_crossings",
        "count_error_pct",
        "per_lane_class_count_error_pct",
        "inference_mean_ms",
        "inference_p95_ms",
        "inference_max_ms",
        "mean_ms",
        "p95_ms",
        "max_ms",
        "over_100ms",
        "parameters",
        "gflops_conv_linear",
        "acceptance",
    ]
    for name in ["full_evaluation.csv", "comparison.csv"]:
        with (output / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(report["models"])
    with (output / "frame_latencies.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "model",
                "frame",
                "inference_ms",
                "pipeline_ms",
                "predictions_at_0.25",
                "ground_truth_boxes",
            ]
        )
        for model in report["models"]:
            for frame in model["frame_records"]:
                writer.writerow([model["model"], *frame.values()])
    lines = [
        "# 车水马龙 · 完整实测评估",
        "",
        f"生成时间：{report['generated_at']}",
        "",
        "所有数值来自 YOLO 权重与 ByteTrack 的实际运行，没有使用颜色演示检测器，没有修改真值或筛选测试帧。",
        "",
        "**本次评估范围：COCO 真实车辆纹理合成道路视频；不能外推为原始真实道路准确率。**",
        "",
        "| 模型 | Precision | Recall | mAP50 | 过车预测/真值 | 总数误差 | 推理均值/最大 ms | 全管线均值/最大 ms | 结论 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in report["models"]:
        lines.append(
            f"| {m['model']} | {m['precision_pct']:.2f}% | {m['recall_pct']:.2f}% | {m['map50_pct']:.2f}% | "
            f"{m['predicted_crossings']}/{m['ground_truth_crossings']} | {m['count_error_pct']:.2f}% | "
            f"{m['inference_mean_ms']:.2f}/{m['inference_max_ms']:.2f} | {m['mean_ms']:.2f}/{m['max_ms']:.2f} | {m['acceptance']} |"
        )
    lines += [
        "",
        "## 判定与指标口径",
        "",
        "- Precision 与 mAP50 门槛均为 90%，总数误差门槛 5%，逐帧推理与处理最大延迟门槛 100ms。",
        "- 总数误差按用户指定的 |预测总数−真值总数| / 真值总数计算，同时保留更严格的分车道/车型绝对误差。",
        "- 检测匹配采用同类 IoU≥0.5，重复框为 FP；AP 在置信度 0.001 下收集候选并按 101 个 Recall 点插值。",
        "- Precision/Recall 与跟踪使用置信度 0.25、NMS IoU=0.5；无预测时 Precision 按 0 报告。AP 另用低阈值候选计算。",
        "- 所有测试视频帧都参与评估。真值由 COCO 人工标注框的精确仿射变换及独立运动轨迹计算，检测器不能访问真值。原始人工标注仍可能存在误差。",
        "- 推理计时包括预处理、网络、NMS 和设备同步；全管线另包括解码、缩放、ByteTrack、计数与绘图。",
        "- 模型/字体初始化及五次内容预热、评测指标计算、视频编码和网页渲染不计入处理延迟。",
        "- 实际设备/精度："
        + "；".join(
            f"{m['model']}: {m['hardware']['device']} / {'FP16' if m['hardware']['half'] else 'FP32'}"
            for m in report["models"]
        )
        + "。MPS 路径使用 CPU FP32 NMS，计时包括所有同步。",
        "- 最大延迟结论仅适用于这次完整运行；历史失败记录保留，操作系统调度和其他任务仍会影响后续延迟。",
        "",
        "## 数据划分与训练",
        "",
        f"训练 {report['training']['epochs']} Epoch；train/val/test 按原始 COCO 图片 ID 分开，图片 SHA256 集合无交集。",
        (
            "训练用 144 张车道图、验证用 96 张车道图；测试用固定完整视频的全部 288 帧。归档权重 bifpn_cbam.pt 仅由验证集选择。"
            if report["training"].get("lane_tiles")
            else "训练用 144 张图、验证用 48 张图；测试用完整视频全部 288 帧。权重仅由验证集选择。"
        ),
        "迁移 YOLOv8n 主干；freeze=10、warmup_epochs=1.0、lr0=0.01、mosaic=0、imgsz=640。",
        f"分组学习率：{report['training'].get('learning_rates', {})}；冻结已有 BatchNorm 运行统计，已有颈部/检测头参数仍接受梯度。",
        f"验证集选择规则：{report['training'].get('checkpoint_selection', 'Ultralytics validation fitness')}；选中 Epoch {report['training'].get('best_epoch', '由训练器记录')}。",
        f"实际训练及验证耗时 {report['training'].get('elapsed_seconds', 0):.1f} 秒（0 表示此次仅加载现成权重，未记录训练时长）。完整训练轮数不等同于选中权重的轮次。",
        "纹理保持原长宽比与外观，只在背景边缘羽化；测试为无遮挡完整可见车辆的受控场景。",
        "残差 BiFPN+CBAM 保留预训练颈部和 Detect 权重；新分支全程参与推理并接受梯度。",
        "分车道模式一次推理四张车道裁剪，所有框回映射到原图；计时和 FLOPs 均包含完整 batch。",
        "源图片来自 COCO train/val2017；本次划分隔离原始图片，但含上游预训练图像，不能据此声称真实世界泛化精度。",
        "",
        "## 参数量与计算量",
        "",
        "| 模型 | 参数量 | Conv/Linear GFLOPs |",
        "|---|---:|---:|",
    ]
    for m in report["models"]:
        lines.append(
            f"| {m['model']} | {m['parameters']:,} | {m['gflops_conv_linear']:.4f} |"
        )
    if report.get("ui_validation"):
        ui = report["ui_validation"]
        timing = ui["latency"]
        lines += [
            "",
            "## 大屏联动复测",
            "",
            f"改进模型在 Streamlit 中完整处理 {ui['processed_frames']} 帧，累计计数 {ui['total']} 辆。",
            f"处理均值 {timing['mean_ms']:.2f}ms，P95 {timing['p95_ms']:.2f}ms，最大 {timing['max_ms']:.2f}ms；超 100ms 共 {timing['over_100ms']} 帧。",
            "图表每批六帧刷新，源视频所有帧仍逐帧推理。原始记录为 ui_runtime.json，历史运行保存在 ui_runs/。",
            "首次大屏联动出现 2 帧超时（最大 143.1ms），已归档至 evaluation_history/ui_before_refresh_optimization.json。",
        ]
    lines += [
        "",
        "FLOPs 按配置输入尺寸计算，乘加记 2；不含归一化、插值等操作。",
        "",
        "## 结果解释",
        "",
        "未达标结果也是完整评测结论。不能将前向运行成功、合成颜色检测器的成功或短轮次微调冒充真实道路高精度。",
        "逐类 TP/FP/FN、AP、每帧延迟、权重和数据摘要均保存在 full_evaluation.json / frame_latencies.csv。",
        "",
    ]
    atomic_text(output / "report.md", "\n".join(lines))


def main():
    """解析入口参数并执行相应训练、评测或交互界面流程。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="0 means architecture-forward comparison only; no claim of trained weights",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=project_path, default=ROOT / "reports")
    parser.add_argument(
        "--custom-weights",
        type=project_path,
        help="Evaluate an existing trained model without retraining",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Train again instead of reusing the archived passing weights",
    )
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Disable calibrated four-lane batch inference",
    )
    parser.add_argument(
        "--uniform-lr", action="store_true", help="Reproduce the earlier uniform-lr run"
    )
    parser.add_argument(
        "--tracker-preset",
        choices=sorted(TRACKER_PRESETS),
        default="baseline",
        help="Centralized tracker preset from configs.TRACKER_PRESETS (default: baseline)",
    )
    parser.add_argument("--exp-id", help="Optional experiment ID for ablation CSV upsert")
    parser.add_argument("--model-name", help="Optional display model_name for ablation CSV")
    parser.add_argument("--notes", help="Optional notes cell for ablation CSV")
    parser.add_argument(
        "--ablation-csv",
        type=project_path,
        help="Target ablation CSV (defaults to ablation_summary.csv on holdout)",
    )
    parser.add_argument(
        "--allow-holdout",
        action="store_true",
        help="Required when --exp-id writes test_traffic.mp4 (holdout) metrics to ablation CSV",
    )
    args = parser.parse_args()
    target_ablation_csv = None
    if args.exp_id:
        target_ablation_csv = enforce_split_isolation(
            EVALUATION_DATA / "test_traffic.mp4",
            split="holdout",
            allow_holdout=args.allow_holdout,
            ablation_csv=args.ablation_csv,
        )
    if (
        not args.retrain
        and not args.custom_weights
        and CUSTOM_WEIGHTS.exists()
        and args.epochs
    ):
        args.custom_weights = CUSTOM_WEIGHTS
    args.output.mkdir(parents=True, exist_ok=True)
    # Preserve the earlier real-video timing run rather than silently erasing evidence.
    previous = args.output / "benchmark.json"
    if previous.exists():
        prior = read_json(previous)
        if "synthetic_functional_test" in prior:
            (args.output / "public_video_benchmark.json").write_text(
                json.dumps(portable_data(prior), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        elif prior.get("evaluation_completed"):
            history = args.output / "evaluation_history"
            history.mkdir(exist_ok=True)
            stamp = prior["generated_at"].replace(":", "-")
            (history / f"{stamp}.json").write_text(
                json.dumps(portable_data(prior), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    print("Preparing independent train/val/test fixtures...", flush=True)
    manifest = prepare_evaluation_data(EVALUATION_DATA)
    training_yaml = (
        Path(manifest["dataset_yaml"])
        if args.full_frame
        else prepare_lane_training_data(manifest)
    )
    if args.prepare_only:
        print(
            json.dumps(
                portable_data(
                    {
                        "dataset": manifest["dataset_yaml"],
                        "source_images_disjoint": manifest["source_images_disjoint"],
                    }
                ),
                indent=2,
            )
        )
        return
    accel = HardwareAccelerator(args.device, args.imgsz)
    torch.manual_seed(42)
    np.random.seed(42)
    initialized = build_custom_model(baseline_weights())
    training = {
        "epochs": args.epochs,
        "initialization_seed": 42,
        "split": "train",
        "checkpoint_selection_split": "val",
        "freeze": 10,
        "warmup_epochs": 1.0,
        "lr0": 0.01,
        "mosaic": 0.0,
        "imgsz": args.imgsz,
        "optimizer": "SGD",
        "nbs": args.batch,
        "dataset_yaml": str(training_yaml),
        "lane_tiles": not args.full_frame,
        "architecture": "pretrained_neck_head_plus_residual_bifpn_cbam",
    }
    training["learning_rates"] = {
        "new_branch": 0.01,
        "pretrained_neck_head": 0.01 if args.uniform_lr else 0.0001,
    }
    training["checkpoint_selection"] = (
        "max min(Precision@0.25, mAP50) on validation only"
    )
    if args.custom_weights:
        custom_path = args.custom_weights.resolve()
        training.update(status="existing_checkpoint", weights=str(custom_path))
        provenance_path = (
            checkpoint_metadata_dir(custom_path) / "training_manifest.json"
        )
        if provenance_path.exists():
            provenance = read_json(provenance_path)
            if provenance["weights_sha256"] != sha256(custom_path):
                raise ValueError("Training manifest does not match checkpoint SHA256")
            training = {**provenance["training"], "reused_checkpoint": True}
        selection_path = (
            checkpoint_metadata_dir(custom_path) / "operating_point_selection.json"
        )
        if selection_path.exists():
            saved_selection = read_json(selection_path)
            training.update(
                best_epoch=saved_selection["best_epoch"],
                selection_records=saved_selection["records"],
            )
        custom_status = "existing_trained_checkpoint"
    elif args.epochs:
        start = perf_counter()
        selection, selector = operating_point_selector(
            manifest, accel.config.device, args.imgsz, not args.full_frame
        )
        initialized.add_callback("on_fit_epoch_end", selector)
        trainer_options = {} if args.uniform_lr else {"trainer": TrafficTransferTrainer}
        initialized.train(
            data=str(runtime_dataset_yaml(training_yaml)),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=accel.config.device,
            workers=dataloader_workers(),
            amp=False,
            seed=42,
            deterministic=True,
            pretrained=True,
            plots=False,
            save=True,
            optimizer="SGD",
            lr0=0.01,
            warmup_epochs=1.0,
            warmup_bias_lr=0.01,
            freeze=10,
            nbs=args.batch,
            close_mosaic=0,
            rect=not args.full_frame,
            mosaic=0,
            mixup=0,
            fliplr=0,
            flipud=0,
            degrees=0,
            translate=0.05,
            scale=0.1,
            project=str(TRAINING_RUNS),
            name="texture_transfer_bifpn_cbam",
            exist_ok=False,
            **trainer_options,
        )
        custom_path = Path(selection["weights"])
        from ultralytics.utils.torch_utils import strip_optimizer

        strip_optimizer(custom_path)
        if not custom_path.is_file():
            raise RuntimeError("Training finished without a best checkpoint")
        training.update(
            elapsed_seconds=perf_counter() - start,
            results_csv=str(initialized.trainer.save_dir / "results.csv"),
            weights=str(custom_path),
            best_epoch=selection["best_epoch"],
            selection_records=selection["records"],
            status="completed_finetune",
        )
        archived_weights = CUSTOM_WEIGHTS
        archived_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(custom_path, archived_weights)
        PROVENANCE.mkdir(parents=True, exist_ok=True)
        for filename in ("results.csv", "args.yaml", "operating_point_selection.json"):
            shutil.copy2(custom_path.parent.parent / filename, PROVENANCE / filename)
        custom_path = archived_weights
        training.update(
            weights=str(custom_path), results_csv=str(PROVENANCE / "results.csv")
        )
        atomic_text(
            checkpoint_metadata_dir(custom_path) / "training_manifest.json",
            json.dumps(
                portable_data(
                    {"training": training, "weights_sha256": sha256(custom_path)}
                ),
                ensure_ascii=False,
                indent=2,
            ),
        )
        custom_status = (
            f"texture_train_{args.epochs}_epochs_source_disjoint_best_on_val"
        )
    else:
        custom_path = ROOT / Path("weights", "custom_initialized_UNTRAINED.pt")
        initialized.save(str(custom_path))
        training.update(status="forward_only_not_trained", weights=str(custom_path))
        custom_status = "untrained_architecture_forward_only"
    del initialized
    if mps_available():
        torch.mps.empty_cache()
    test = manifest["splits"]["test"]
    truth = read_json(Path(test["labels"]))
    report = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "evaluation_kind": "real_texture_composite_source_disjoint_yolo_bytetrack",
        "dataset": manifest,
        "training": training,
        "targets": {
            "precision_pct": 90,
            "map50_pct": 90,
            "count_error_pct": 5,
            "max_latency_ms": 100,
        },
        "models": [],
    }
    for name, path, status in [
        ("YOLOv8n", baseline_weights(), "pretrained_coco"),
        ("YOLOv8n-BiFPN-CBAM", custom_path, custom_status),
    ]:
        report["models"].append(
            evaluate_model(
                name,
                path,
                status,
                test["video"],
                truth,
                args.device,
                args.imgsz,
                args.output,
                lane_tiles=not args.full_frame,
                tracker_preset=args.tracker_preset,
            )
        )
    report["all_models_passed"] = all(
        m["acceptance"] == "实测达标" for m in report["models"]
    )
    report["evaluation_completed"] = True
    write_reports(report, args.output)
    if args.exp_id and target_ablation_csv is not None:
        chosen = (
            report["models"][0]
            if (args.model_name and args.model_name.strip().lower() == "yolov8n")
            else report["models"][-1]
        )
        upsert_ablation_row(
            args.exp_id,
            csv_path=target_ablation_csv,
            model_name=args.model_name or chosen["model"],
            imgsz=args.imgsz,
            params_m=chosen["parameters"] / 1e6 if chosen.get("parameters") else None,
            gflops=chosen.get("gflops_conv_linear"),
            map50=chosen["map50_pct"] / 100.0 if chosen.get("map50_pct") is not None else None,
            map50_95=(
                chosen["map50_95_pct"] / 100.0
                if chosen.get("map50_95_pct") is not None
                else None
            ),
            small_recall=chosen.get("small_recall"),
            notes=args.notes,
        )
    print(
        json.dumps(
            portable_data(
                {
                    "report": str(args.output / "report.md"),
                    "models": [
                        {
                            k: m[k]
                            for k in [
                                "model",
                                "precision_pct",
                                "recall_pct",
                                "map50_pct",
                                "count_error_pct",
                                "inference_mean_ms",
                                "inference_max_ms",
                                "max_ms",
                                "acceptance",
                            ]
                        }
                        for m in report["models"]
                    ],
                }
            ),
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
