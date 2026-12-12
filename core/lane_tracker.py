
"""Enhanced ByteTrack adapter and lane counter with compact stat panel and moving direction arrows."""

from utils.paths import read_json, project_path
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional
import cv2
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from configs import CLASS_NAMES, CLASS_ENGLISH, CONFIGS, CONFIDENCE, get_tracker_config
from utils.fonts import draw_labels, font_for_text


@dataclass
class Lane:
    name: str
    direction: int
    polygon: list
    line: list
    movement: Optional[str] = None  # one of: 上行, 下行, 左行, 右行


def infer_movement(name: str, direction: int) -> str:
    if any(k in name for k in ("上行", "上", "UP")):
        return "上行"
    if any(k in name for k in ("下行", "下", "DOWN")):
        return "下行"
    if any(k in name for k in ("左行", "左", "LEFT")):
        return "左行"
    if any(k in name for k in ("右行", "右", "RIGHT")):
        return "右行"
    return "上行" if direction == -1 else "下行"


def load_lanes(path=None):
    data = read_json(project_path(path) if path else CONFIGS / "lanes.json")
    lanes = []
    for item in data["lanes"]:
        lane = Lane(**item)
        if lane.movement is None:
            lane.movement = infer_movement(lane.name, lane.direction)
        lanes.append(lane)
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
        if lane.direction not in (-1, 1) or len(lane.line) != 2 or len(lane.polygon) < 3:
            raise ValueError("Invalid direction, line or polygon")
        if lane.line[0][0] >= lane.line[1][0]:
            raise ValueError("Counting lines must be ordered left to right")
        if lane.movement not in {"上行", "下行", "左行", "右行"}:
            raise ValueError("movement must be one of 上行/下行/左行/右行")
    return lanes


class LaneCounter:
    def __init__(self, lanes=None, hysteresis_px=3.0, max_gap=30):
        self.lanes = load_lanes() if lanes is None else list(lanes)
        self.hysteresis = hysteresis_px
        self.max_gap = max_gap
        self.counts = {lane.name: {name: 0 for name in CLASS_NAMES.values()} for lane in self.lanes}
        self.states = {}
        self.counted_ids = set()
        self.counted_meta = {}
        self.events = []
        self.trajectories = defaultdict(lambda: deque(maxlen=35))

    def update(self, tracks, frame_index, frame_shape, timestamp=0.0):
        h, w = frame_shape[:2]
        for row in tracks:
            x1, y1, x2, y2, track_id, confidence, cls = row[:7]
            tid, cls = int(track_id), int(cls)
            if cls not in CLASS_NAMES:
                continue
            point = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            state = self.states.setdefault(tid, {"last": frame_index, "sides": {}, "classes": Counter()})
            if frame_index - state["last"] > self.max_gap:
                state["sides"].clear()
            state["last"] = frame_index
            state["classes"][cls] += 1
            self.trajectories[tid].append(tuple(point.astype(int)))
            for lane in self.lanes:
                a, b = np.asarray(lane.line) * [w, h]
                vector = b - a
                offset = point - a
                dist = float((vector[0] * offset[1] - vector[1] * offset[0]) / np.linalg.norm(vector))
                if abs(dist) < self.hysteresis:
                    continue
                side = 1 if dist > 0 else -1
                previous = state["sides"].get(lane.name)
                if previous and tid not in self.counted_ids:
                    old_side, old_point, old_dist = previous
                    if old_side != side and side == lane.direction:
                        fraction = old_dist / (old_dist - dist)
                        crossing = old_point + fraction * (point - old_point)
                        along = float(np.dot(crossing - a, vector) / np.dot(vector, vector))
                        if 0 <= along < 1 and cv2.pointPolygonTest((np.asarray(lane.polygon) * [w, h]).astype(np.float32), tuple(map(float, crossing)), False) >= 0:
                            vehicle = CLASS_NAMES[state["classes"].most_common(1)[0][0]]
                            self.counts[lane.name][vehicle] += 1
                            self.counted_ids.add(tid)
                            self.counted_meta[tid] = {"lane": lane.name, "movement": lane.movement, "color_key": lane.movement}
                            self.events.append({
                                "frame": frame_index,
                                "timestamp_s": round(timestamp, 3),
                                "track_id": tid,
                                "lane": lane.name,
                                "movement": lane.movement,
                                "vehicle": vehicle,
                                "confidence": float(confidence),
                            })
                state["sides"][lane.name] = (side, point.copy(), dist)
        expired = [tid for tid, state in self.states.items() if frame_index - state["last"] > self.max_gap]
        for tid in expired:
            del self.states[tid]
            self.trajectories.pop(tid, None)
        return self.counts

    def rows(self):
        return [
            {"车道": lane, "车型": vehicle, "累计流量": count}
            for lane, values in self.counts.items()
            for vehicle, count in values.items()
        ]


class TrafficTracker:
    def __init__(self, fps=25, lanes=None, tracker_preset="baseline", tracker_overrides=None):
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not np.isfinite(fps)
            or fps <= 0
        ):
            raise ValueError(f"fps must be a positive finite number, got {fps!r}")
        fps = float(fps)
        tcfg = get_tracker_config(tracker_preset, tracker_overrides)
        self.tracker_config = tcfg
        self.det_conf = tcfg["det_conf"]
        args = SimpleNamespace(
            track_high_thresh=tcfg["track_high_thresh"],
            track_low_thresh=tcfg["track_low_thresh"],
            new_track_thresh=tcfg["new_track_thresh"],
            track_buffer=tcfg["track_buffer"],
            match_thresh=tcfg["match_thresh"],
            fuse_score=tcfg["fuse_score"],
        )
        self.tracker = BYTETracker(args, frame_rate=max(1, round(fps)))
        self.counter = LaneCounter(lanes, max_gap=max(10, round(fps)))
        for lane in self.counter.lanes:
            font_for_text(f"{lane.name}: 0", 20)
        self.frame_index = 0
        self.fps = fps

    def update(self, detections, frame):
        boxes = Boxes(np.asarray(detections, dtype=np.float32).reshape(-1, 6), frame.shape[:2])
        tracks = self.tracker.update(boxes, frame)
        self.counter.update(tracks, self.frame_index, frame.shape, self.frame_index / self.fps)
        self.frame_index += 1
        return tracks

    @staticmethod
    def _movement_color(movement):
        return {
            "上行": (220, 170, 45),
            "下行": (65, 195, 255),
            "左行": (180, 110, 255),
            "右行": (120, 235, 120),
        }.get(movement, (230, 230, 230))

    @staticmethod
    def _arrow_points(center, movement, size=16):
        cx, cy = center
        if movement == "上行":
            return (cx, cy + size), (cx, cy - size)
        if movement == "下行":
            return (cx, cy - size), (cx, cy + size)
        if movement == "左行":
            return (cx + size, cy), (cx - size, cy)
        if movement == "右行":
            return (cx - size, cy), (cx + size, cy)
        return (cx, cy - size), (cx, cy + size)

    def annotate(self, frame, tracks):
        image = frame.copy()
        h, w = image.shape[:2]
        if self.counter.lanes:
            overlay = image.copy()
            for lane in self.counter.lanes:
                color = self._movement_color(lane.movement)
                polygon = (np.asarray(lane.polygon) * [w, h]).astype(np.int32)
                cv2.fillPoly(overlay, [polygon], color)
            image = cv2.addWeighted(image, 0.95, overlay, 0.05, 0)

            # draw lane lines only (counts go to compact side panel to avoid overlap)
            for lane in self.counter.lanes:
                color = self._movement_color(lane.movement)
                a, b = (np.asarray(lane.line) * [w, h]).astype(int)
                cv2.line(image, tuple(a), tuple(b), color, 3, cv2.LINE_AA)

        # tracks and trajectories
        for row in tracks:
            x1, y1, x2, y2, tid, conf, cls = row[:7]
            cls_id = int(cls)
            if cls_id not in CLASS_NAMES:
                continue
            tid = int(tid)
            color = (60, 240, 135)
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(image, f"#{tid} {CLASS_ENGLISH.get(cls_id, 'vehicle')} {conf:.2f}",
                        (int(x1), max(18, int(y1) - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            traj = self.counter.trajectories.get(tid, ())
            if len(traj) > 1:
                points = np.asarray(traj, dtype=np.int32)
                cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)
            if tid in self.counter.counted_meta:
                movement = self.counter.counted_meta[tid]["movement"]
                a, b = self._arrow_points((int((x1 + x2) / 2), int((y1 + y2) / 2)), movement, size=max(10, int(min(x2-x1, y2-y1) * 0.35)))
                arrow_color = self._movement_color(movement)
                cv2.arrowedLine(image, a, b, arrow_color, 3, cv2.LINE_AA, tipLength=0.35)

        # compact stat panel (local ROI blend with frame-boundary clipping)
        if self.counter.lanes and h > 0 and w > 0:
            lanes_sorted = list(self.counter.lanes)
            row_h = 26
            panel_x = min(18, w)
            panel_y = min(18, h)
            x2 = min(w, panel_x + 220)
            y2 = min(h, panel_y + 14 + row_h * len(lanes_sorted))
            roi = image[panel_y:y2, panel_x:x2]
            if roi.size > 0:
                panel_roi = np.full_like(roi, (8, 18, 35))
                cv2.rectangle(
                    panel_roi,
                    (0, 0),
                    (roi.shape[1] - 1, roi.shape[0] - 1),
                    (90, 120, 160),
                    1,
                )
                roi[:] = cv2.addWeighted(roi, 0.75, panel_roi, 0.25, 0)
                panel_labels = []
                for i, lane in enumerate(lanes_sorted):
                    y = panel_y + 22 + i * row_h
                    if y >= y2:
                        break
                    total = sum(self.counter.counts[lane.name].values())
                    color = self._movement_color(lane.movement)
                    short = {"上行": "UP", "下行": "DOWN", "左行": "LEFT", "右行": "RIGHT"}[lane.movement]
                    panel_labels.append((f"{lane.name}: {total}", f"{short} {lane.name}: {total}", (panel_x + 12, y), color))
                if panel_labels:
                    image = draw_labels(image, panel_labels)
        return image
