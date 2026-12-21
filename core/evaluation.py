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
