"""Independent class-aware, confidence-ranked detection metrics at IoU 0.5."""

from collections import Counter, defaultdict
import numpy as np


def box_iou(box, boxes):
    """计算单个边界框与一组边界框的交并比。"""
    if not len(boxes):
        return np.zeros(0)
    boxes = np.asarray(boxes, dtype=float)
    intersection = np.maximum(
        0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    ).prod(1)
    area_a = np.maximum(0, np.asarray(box[2:]) - box[:2]).prod()
    area_b = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1)
    return intersection / np.maximum(area_a + area_b - intersection, 1e-9)


SMALL_NORM_AREA_THRESHOLD = 0.0025  # Equivalent to 32x32 on 640x640
SMALL_PIXEL_AREA_THRESHOLD = 1024.0  # Fallback pixel area when img_size is omitted


def _parse_gt_objects(gt_objects):
    """Normalize GT annotations (list of dicts or Nx4/Nx5 array) into (xyxy, class_id) tuples."""
    if gt_objects is None:
        return []
    if isinstance(gt_objects, np.ndarray):
        if gt_objects.size == 0:
            return []
        arr = np.asarray(gt_objects, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 4:
            raise ValueError(f"Expected 2D GT array with >=4 columns, got {arr.shape}")
        return [
            (row[:4].astype(float), int(row[4]) if arr.shape[1] >= 5 else 0)
            for row in arr
        ]
    parsed = []
    for item in gt_objects:
        if isinstance(item, dict):
            box = np.asarray(item["xyxy"], dtype=float)[:4]
            cls = int(item.get("class_id", 0))
        else:
            arr = np.asarray(item, dtype=float)
            if arr.size < 4:
                raise ValueError(f"Expected GT row with >=4 values, got {arr.shape}")
            box = arr[:4]
            cls = int(arr[4]) if arr.size >= 5 else 0
        parsed.append((box, cls))
    return parsed


def _parse_predictions(predictions):
    """Normalize predictions (list of dicts or Nx5/Nx6 array) into (xyxy, score, class_id)."""
    if predictions is None:
        return []
    if isinstance(predictions, np.ndarray):
        if predictions.size == 0:
            return []
        arr = np.asarray(predictions, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 5:
            raise ValueError(
                f"Expected 2D predictions array with >=5 columns, got {arr.shape}"
            )
        return [
            (
                row[:4].astype(float),
                float(row[4]),
                int(row[5]) if arr.shape[1] >= 6 else 0,
            )
            for row in arr
        ]
    parsed = []
    for item in predictions:
        if isinstance(item, dict):
            box = np.asarray(item["xyxy"], dtype=float)[:4]
            score = float(item.get("confidence", item.get("score", 0.0)))
            cls = int(item.get("class_id", 0))
        else:
            arr = np.asarray(item, dtype=float)
            if arr.size < 5:
                raise ValueError(
                    f"Expected prediction row with >=5 values, got {arr.shape}"
                )
            box = arr[:4]
            score = float(arr[4])
            cls = int(arr[5]) if arr.size >= 6 else 0
        parsed.append((box, score, cls))
    return parsed


def is_small_gt_box(xyxy, img_size=None):
    """Single unambiguous small-object GT criterion.

    - With (img_w, img_h): normalized box area < 0.0025 (32x32 on 640x640).
    - Without img_size: absolute pixel area < 1024.
    """
    x1, y1, x2, y2 = map(float, xyxy[:4])
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        return False
    area = w * h
    if img_size is not None:
        img_w, img_h = float(img_size[0]), float(img_size[1])
        if img_w <= 0.0 or img_h <= 0.0:
            raise ValueError(f"img_size must contain positive (img_w, img_h), got {img_size!r}")
        return (area / (img_w * img_h)) < SMALL_NORM_AREA_THRESHOLD
    return area < SMALL_PIXEL_AREA_THRESHOLD


def compute_small_recall(
    predictions,
    gt_objects,
    img_size=None,
    *,
    image_size=None,
    conf_thres=0.25,
    iou_thres=0.5,
    class_aware=True,
):
    """Compute small-object Recall via confidence-ranked 1-to-1 greedy matching at IoU >= 0.5.

    Returns a float in [0.0, 1.0], or None when there are no small-object GT boxes.
    """
    if img_size is None and image_size is not None:
        img_size = image_size
    all_gts = _parse_gt_objects(gt_objects)
    small_gts = [(box, cls) for box, cls in all_gts if is_small_gt_box(box, img_size)]
    if not small_gts:
        return None

    preds = [
        (box, score, cls)
        for box, score, cls in _parse_predictions(predictions)
        if score >= conf_thres
    ]
    preds.sort(key=lambda item: -item[1])

    gt_boxes = np.asarray([g[0] for g in small_gts], dtype=float)
    gt_classes = [g[1] for g in small_gts]
    matched_gt = set()

    for pred_box, _score, pred_cls in preds:
        overlaps = box_iou(pred_box, gt_boxes)
        candidates = [
            idx
            for idx in range(len(small_gts))
            if idx not in matched_gt and (not class_aware or gt_classes[idx] == pred_cls)
        ]
        if not candidates:
            continue
        best_idx = max(candidates, key=lambda idx: overlaps[idx])
        if overlaps[best_idx] >= iou_thres:
            matched_gt.add(best_idx)

    return float(len(matched_gt) / len(small_gts))


def compute_dataset_small_recall(
    frame_records,
    *,
    conf_thres=0.25,
    iou_thres=0.5,
    class_aware=True,
):
    """Aggregate exact micro-averaged small-object Recall across (preds, gts, (w, h)) frames."""
    total_small = 0
    matched_small = 0
    for preds, gts, size in frame_records:
        parsed_gts = _parse_gt_objects(gts)
        n_small = sum(1 for box, _ in parsed_gts if is_small_gt_box(box, size))
        if n_small == 0:
            continue
        rec = compute_small_recall(
            preds,
            gts,
            image_size=size,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            class_aware=class_aware,
        )
        total_small += n_small
        if rec is not None:
            matched_small += int(round(rec * n_small))
    if total_small == 0:
        return None
    return float(matched_small / total_small)


small_recall = compute_small_recall


class DetectionMetrics:
    """按类别和 IoU 匹配真实标注，计算 Precision、Recall 与置信度排序 AP50。

    Greedy per-image class matching, globally ranked 101-point interpolated AP.

    Every GT in every frame is included. Duplicate detections become FP. Classes
    without GT are excluded from macro mAP but their predictions remain FP for
    micro Precision. With zero predictions we report Precision=0 by convention."""

    def __init__(self, confidence=0.15, iou=0.5):
        """初始化按类别和 IoU 匹配真实标注所需的参数与状态。"""
        self.confidence = confidence
        self.iou = iou
        self.gt_counts = Counter()
        self.records = defaultdict(list)
        self.frames = 0

    def update(self, predictions, objects):
        """记录当前帧的类别真值数及按置信度排序的匹配结果。"""
        self.frames += 1
        gt = defaultdict(list)
        for obj in objects:
            cls = int(obj["class_id"])
            gt[cls].append(obj["xyxy"])
            self.gt_counts[cls] += 1
        matched = {cls: set() for cls in gt}
        predictions = np.asarray(predictions, dtype=float).reshape(-1, 6)
        for pred in sorted(predictions, key=lambda row: -row[4]):
            cls, score = int(pred[5]), float(pred[4])
            overlaps = box_iou(pred[:4], gt[cls])
            available = [
                i for i in range(len(overlaps)) if i not in matched.get(cls, set())
            ]
            best = max(available, key=lambda i: overlaps[i]) if available else None
            valid = best is not None and overlaps[best] >= self.iou
            if valid:
                matched[cls].add(best)
            self.records[cls].append((score, int(valid)))

    def compute(self):
        """汇总固定阈值 Precision/Recall 和 101 点插值宏平均 AP50。"""
        aps, per_class = [], {}
        tp = fp = 0
        for cls in sorted(set(self.gt_counts) | set(self.records)):
            records = sorted(self.records[cls], key=lambda pair: -pair[0])
            scores = np.asarray([pair[0] for pair in records])
            hits = np.asarray([pair[1] for pair in records])
            selected = scores >= self.confidence
            class_tp = int(hits[selected].sum())
            class_fp = int(selected.sum()) - class_tp
            tp += class_tp
            fp += class_fp
            ap = 0.0
            if len(hits) and self.gt_counts[cls]:
                cumulative_tp = np.cumsum(hits)
                precision = cumulative_tp / np.arange(1, len(hits) + 1)
                recall = cumulative_tp / self.gt_counts[cls]
                envelope = np.maximum.accumulate(precision[::-1])[::-1]
                sampled = [
                    float(envelope[recall >= r].max()) if (recall >= r).any() else 0.0
                    for r in np.linspace(0, 1, 101)
                ]
                ap = float(np.mean(sampled))
            if self.gt_counts[cls]:
                aps.append(ap)
            per_class[str(cls)] = {
                "gt_objects": self.gt_counts[cls],
                "tp": class_tp,
                "fp": class_fp,
                "fn": self.gt_counts[cls] - class_tp,
                "ap50_pct": ap * 100,
                "precision_pct": 100 * class_tp / max(1, class_tp + class_fp),
                "recall_pct": 100 * class_tp / max(1, self.gt_counts[cls]),
            }
        total_gt = sum(self.gt_counts.values())
        return {
            "precision_pct": 100 * tp / max(1, tp + fp),
            "recall_pct": 100 * tp / max(1, total_gt),
            "map50_pct": 100 * float(np.mean(aps)) if aps else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": total_gt - tp,
            "gt_objects": total_gt,
            "no_detections_at_operating_threshold": tp + fp == 0,
            "precision_convention": "0 when there are no predictions",
            "operating_confidence": self.confidence,
            "iou_threshold": self.iou,
            "ap_definition": "101 recall points, class-aware greedy IoU>=.5 matching, confidence-ranked macro AP",
            "per_class": per_class,
            "frames": self.frames,
        }
