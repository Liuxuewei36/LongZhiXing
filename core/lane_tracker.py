"""ByteTrack adapter and direction-sensitive, finite-segment crossing counter."""

from utils.paths import read_json, project_path
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from types import SimpleNamespace
import cv2
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from configs import CLASS_NAMES, CLASS_ENGLISH, CONFIGS, CONFIDENCE
from utils.fonts import draw_labels, font_for_text


@dataclass
class Lane:
    """保存车道名称、方向、多边形区域与归一化越线端点。"""

    name: str
    direction: int
    polygon: list
    line: list


def load_lanes(path=None):
    """读取 UTF-8 车道配置并验证归一化坐标、方向及车道数量。"""
    data = read_json(project_path(path) if path else CONFIGS / "lanes.json")
    lanes = [Lane(**lane) for lane in data["lanes"]]
    if len(lanes) < 4 or len({lane.name for lane in lanes}) != len(lanes):
        raise ValueError("At least four uniquely named lanes are required")
    if (
        sum(lane.direction == 1 for lane in lanes) < 2
        or sum(lane.direction == -1 for lane in lanes) < 2
    ):
        raise ValueError("At least two lanes per direction are required")
    for lane in lanes:
        points = np.asarray(lane.line + lane.polygon, dtype=float)
        if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
            raise ValueError("Lane coordinates must be finite and normalized to [0, 1]")
        if (
            lane.direction not in (-1, 1)
            or len(lane.line) != 2
            or len(lane.polygon) < 3
        ):
            raise ValueError("Invalid direction, line or polygon")
        if lane.line[0][0] >= lane.line[1][0]:
            raise ValueError("Counting lines must be ordered left to right")
    return lanes


class LaneCounter:
    """按跟踪 ID、车道方向和有限线段交点累计流量，抑制抖动与重复计数。"""

    def __init__(self, lanes=None, hysteresis_px=3.0, max_gap=30):
        """初始化按跟踪 ID、车道方向和有限线段交点累计流量所需的参数与状态。"""
        self.lanes = lanes or load_lanes()
        self.hysteresis = hysteresis_px
        self.max_gap = max_gap
        self.counts = {
            lane.name: {name: 0 for name in CLASS_NAMES.values()} for lane in self.lanes
        }
        self.states = {}
        self.counted_ids = set()
        self.events = []
        self.trajectories = defaultdict(lambda: deque(maxlen=35))

    def update(self, tracks, frame_index, frame_shape, timestamp=0.0):
        """更新轨迹与车型投票，检查有向越线并保证每个 ID 只计数一次。"""
        h, w = frame_shape[:2]
        for row in tracks:
            x1, y1, x2, y2, track_id, confidence, cls = row[:7]
            tid, cls = int(track_id), int(cls)
            if cls not in CLASS_NAMES:
                continue
            point = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            state = self.states.setdefault(
                tid, {"last": frame_index, "sides": {}, "classes": Counter()}
            )
            if frame_index - state["last"] > self.max_gap:
                state["sides"].clear()
            state["last"] = frame_index
            state["classes"][cls] += 1
            self.trajectories[tid].append(tuple(point.astype(int)))
            for lane in self.lanes:
                a, b = np.asarray(lane.line) * [w, h]
                vector = b - a
                # Signed perpendicular distance; positive is below a left-to-right line.
                offset = point - a
                dist = float(
                    (vector[0] * offset[1] - vector[1] * offset[0])
                    / np.linalg.norm(vector)
                )
                if abs(dist) < self.hysteresis:
                    continue
                side = 1 if dist > 0 else -1
                previous = state["sides"].get(lane.name)
                if previous and tid not in self.counted_ids:
                    old_side, old_point, old_dist = previous
                    if old_side != side and side == lane.direction:
                        fraction = old_dist / (old_dist - dist)
                        crossing = old_point + fraction * (point - old_point)
                        along = float(
                            np.dot(crossing - a, vector) / np.dot(vector, vector)
                        )
                        # Half-open segment gives shared lane boundaries exactly one owner.
                        if (
                            0 <= along < 1
                            and cv2.pointPolygonTest(
                                (np.asarray(lane.polygon) * [w, h]).astype(np.float32),
                                tuple(map(float, crossing)),
                                False,
                            )
                            >= 0
                        ):
                            vehicle = CLASS_NAMES[state["classes"].most_common(1)[0][0]]
                            self.counts[lane.name][vehicle] += 1
                            self.counted_ids.add(tid)
                            self.events.append(
                                {
                                    "frame": frame_index,
                                    "timestamp_s": round(timestamp, 3),
                                    "track_id": tid,
                                    "lane": lane.name,
                                    "direction": "上行"
                                    if lane.direction == -1
                                    else "下行",
                                    "vehicle": vehicle,
                                    "confidence": float(confidence),
                                }
                            )
                state["sides"][lane.name] = (side, point.copy(), dist)
        expired = [
            tid
            for tid, state in self.states.items()
            if frame_index - state["last"] > self.max_gap
        ]
        for tid in expired:
            del self.states[tid]
            self.trajectories.pop(tid, None)
        return self.counts

    def rows(self):
        """展开各车道车型计数为报表行。"""
        return [
            {"车道": lane, "车型": vehicle, "累计流量": count}
            for lane, values in self.counts.items()
            for vehicle, count in values.items()
        ]


class TrafficTracker:
    """连接 ByteTrack、分车道计数器与检测结果绘图。"""

    def __init__(self, fps=25, lanes=None):
        """初始化连接 ByteTrack、分车道计数器与检测结果绘图所需的参数与状态。"""
        args = SimpleNamespace(
            track_high_thresh=CONFIDENCE,
            track_low_thresh=0.1,
            new_track_thresh=CONFIDENCE,
            track_buffer=30,
            match_thresh=0.8,
            fuse_score=True,
        )
        self.tracker = BYTETracker(args, frame_rate=max(1, int(fps)))
        self.counter = LaneCounter(lanes, max_gap=max(10, int(fps)))
        for lane in self.counter.lanes:
            font_for_text(f"{lane.name}: 0", 20)
        self.frame_index = 0
        self.fps = fps

    def update(self, detections, frame):
        # Always update on empty frames: ByteTrack must age lost tracks correctly.
        """包括空检测帧在内推进 ByteTrack 状态与计数时间。"""
        boxes = Boxes(
            np.asarray(detections, dtype=np.float32).reshape(-1, 6), frame.shape[:2]
        )
        tracks = self.tracker.update(boxes, frame)
        self.counter.update(
            tracks, self.frame_index, frame.shape, self.frame_index / self.fps
        )
        self.frame_index += 1
        return tracks

    def annotate(self, frame, tracks):
        """绘制虚拟车道、检测框和轨迹；中文字体不可用时回退英文。"""
        image = frame.copy()
        h, w = image.shape[:2]
        overlay = image.copy()
        for i, lane in enumerate(self.counter.lanes):
            color = (220, 170, 45) if lane.direction == -1 else (65, 195, 255)
            polygon = (np.asarray(lane.polygon) * [w, h]).astype(np.int32)
            cv2.fillPoly(overlay, [polygon], color)
        image = cv2.addWeighted(image, 0.94, overlay, 0.06, 0)
        labels = []
        for i, lane in enumerate(self.counter.lanes):
            color = (220, 170, 45) if lane.direction == -1 else (65, 195, 255)
            a, b = (np.asarray(lane.line) * [w, h]).astype(int)
            cv2.line(image, tuple(a), tuple(b), color, 3, cv2.LINE_AA)
            total = sum(self.counter.counts[lane.name].values())
            label = f"{'UP' if lane.direction == -1 else 'DOWN'} {i % 2 + 1}: {total}"
            labels.append(
                (f"{lane.name}: {total}", label, (int(a[0]) + 5, int(a[1]) - 12), color)
            )
        for row in tracks:
            x1, y1, x2, y2, tid, conf, cls = row[:7]
            color = (60, 240, 135)
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(
                image,
                f"#{int(tid)} {CLASS_ENGLISH.get(int(cls), 'vehicle')} {conf:.2f}",
                (int(x1), max(18, int(y1) - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )
            points = np.asarray(self.counter.trajectories[int(tid)], dtype=np.int32)
            if len(points) > 1:
                cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)
        return draw_labels(image, labels)
