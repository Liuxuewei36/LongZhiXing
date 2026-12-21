"""Export objective Top-K side-by-side Baseline vs Candidate diff frames and demo clips.

Strictly no-GT judgment: scores observable divergence (box count delta, count jump,
spatial track-ID switch rate), applies mandatory Temporal NMS (--min-gap-frames),
and keeps peak image memory O(1) (never caches all video frames in RAM).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from configs import CLASS_NAMES, TRACKER_PRESETS, get_tracker_config
from core.detector import YOLODetector
from core.evaluation import box_iou
from core.hardware_accel import HardwareAccelerator, processing_frame
from core.lane_tracker import TrafficTracker, load_lanes
from models.custom_modules import register_custom_modules
from utils.image_io import write_image
from utils.paths import portable_data, project_path


def temporal_nms(
    candidates: list[dict],
    top_k: int = 20,
    min_gap_frames: int = 60,
    min_score: float = 0.0,
) -> list[dict]:
    """Select up to top_k highest-scoring frames with pairwise distance >= min_gap_frames."""
    if top_k <= 0:
        return []
    gap = max(1, int(min_gap_frames))
    eligible = [
        item for item in candidates if float(item.get("diff_score", 0.0)) >= min_score
    ]
    ranked = sorted(
        eligible,
        key=lambda item: (-float(item["diff_score"]), int(item["frame_index"])),
    )
    selected: list[dict] = []
    for item in ranked:
        frame_idx = int(item["frame_index"])
        if all(abs(frame_idx - int(kept["frame_index"])) >= gap for kept in selected):
            selected.append(item)
            if len(selected) >= top_k:
                break
    return selected


def parse_clip_range(spec: str) -> tuple[int, int]:
    """Parse START:END frame range (inclusive start, inclusive or half-open end >= start)."""
    if ":" not in spec:
        raise ValueError(f"Invalid --clip-range {spec!r}; expected START:END (e.g. 120:360)")
    left, right = spec.split(":", 1)
    start, end = int(left.strip()), int(right.strip())
    if start < 0 or end < start:
        raise ValueError(f"Invalid --clip-range {spec!r}; require 0 <= START <= END")
    return start, end


def count_spatial_id_switches(prev_tracks: np.ndarray, curr_tracks: np.ndarray, iou_thres: float = 0.5) -> int:
    """Count tracks whose highest-IoU (>= iou_thres) predecessor box had a different track_id."""
    if prev_tracks.size == 0 or curr_tracks.size == 0:
        return 0
    prev_boxes = prev_tracks[:, :4]
    prev_ids = prev_tracks[:, 4].astype(int)
    switches = 0
    for row in curr_tracks:
        overlaps = box_iou(row[:4], prev_boxes)
        if len(overlaps) == 0:
            continue
        best = int(np.argmax(overlaps))
        if overlaps[best] >= iou_thres and int(row[4]) != int(prev_ids[best]):
            switches += 1
    return switches


def compute_diff_score(
    base_boxes: int,
    cand_boxes: int,
    base_delta_count: int,
    cand_delta_count: int,
    base_cum_count: int,
    cand_cum_count: int,
    base_id_switches: int,
    cand_id_switches: int,
) -> float:
    """Symmetric, GT-free behavioral divergence score between Baseline and Candidate."""
    box_diff = abs(int(cand_boxes) - int(base_boxes))
    count_jump = abs(int(cand_delta_count) - int(base_delta_count))
    cum_gap = abs(int(cand_cum_count) - int(base_cum_count))
    switch_sum = int(base_id_switches) + int(cand_id_switches)
    return round(
        1.0 * box_diff + 3.0 * count_jump + 0.35 * cum_gap + 2.0 * switch_sum, 4
    )


def _filter_vehicle_tracks(tracks) -> np.ndarray:
    if tracks is None:
        return np.empty((0, 7), dtype=np.float32)
    arr = np.asarray(tracks, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 7), dtype=np.float32)
    arr = arr[:, :7] if arr.shape[1] >= 7 else arr
    mask = np.isin(arr[:, 6].astype(int), list(CLASS_NAMES))
    return arr[mask].copy()


class _TrackingAdapter:
    def __init__(self, fps: float, lanes, tracker_preset: str = "baseline"):
        self.tracker = TrafficTracker(fps=fps, lanes=lanes, tracker_preset=tracker_preset)

    def detect_and_step(self, detector: YOLODetector, frame: np.ndarray) -> np.ndarray:
        dets = detector.detect(frame, conf=self.tracker.det_conf)
        return np.asarray(dets, dtype=np.float32).reshape(-1, 6)

    def step_from_detections(self, dets: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, int]:
        raw_tracks = self.tracker.update(dets, frame)
        v_tracks = _filter_vehicle_tracks(raw_tracks)
        return v_tracks, len(self.tracker.counter.events)

    def render(self, frame: np.ndarray, dets_or_tracks: np.ndarray) -> np.ndarray:
        return self.tracker.annotate(frame, dets_or_tracks)


class _Cam10MOIAdapter:
    def __init__(self, fps: float, moi_cfg: dict, tracker_preset: str = "baseline"):
        from core.movement_tracker import MovementTracker

        self.tracker = MovementTracker(fps, moi_cfg, tracker_preset=tracker_preset)

    def detect_and_step(self, detector: YOLODetector, frame: np.ndarray) -> np.ndarray:
        dets = detector.detect(frame, conf=self.tracker.det_conf)
        return np.asarray(dets, dtype=np.float32).reshape(-1, 6)

    def step_from_detections(self, dets: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, int]:
        raw_tracks = self.tracker.update(dets, frame)
        v_tracks = _filter_vehicle_tracks(raw_tracks)
        return v_tracks, len(self.tracker.counter.events)

    def render(self, frame: np.ndarray, tracks: np.ndarray) -> np.ndarray:
        return self.tracker.annotate(frame, tracks)


class _AutoSceneMOIAdapter:
    def __init__(
        self,
        fps: float,
        width: int,
        height: int,
        roi,
        routes,
        topology,
        tracker_preset: str = "baseline",
    ):
        import math
        from core.online_scene_moi import OnlineSceneCounter
        from utils.prepare_aic21_dataset import new_bytetrack

        tcfg = get_tracker_config(tracker_preset)
        self.det_conf = min(tcfg["det_conf"], tcfg["track_low_thresh"])
        self.byte_tracker = new_bytetrack(
            fps, tcfg["track_high_thresh"], tcfg["track_low_thresh"], preset=tracker_preset
        )
        grace = max(31, math.ceil(0.5 * fps), int(getattr(self.byte_tracker, "max_time_lost", 30)) + 1)
        self.counter = OnlineSceneCounter(
            roi, routes, width, height, fps, policy="zone_transition", lost_grace=grace, topology=topology
        )

    def detect_and_step(self, detector: YOLODetector, frame: np.ndarray) -> np.ndarray:
        dets = detector.detect(frame, conf=self.det_conf)
        return np.asarray(dets, dtype=np.float32).reshape(-1, 6)

    def step_from_detections(self, dets: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, int]:
        from utils.prepare_aic21_dataset import update_bytetrack

        raw_tracks = update_bytetrack(self.byte_tracker, dets, frame)
        self.counter.update(raw_tracks, frame.shape)
        v_tracks = _filter_vehicle_tracks(raw_tracks)
        return v_tracks, len(self.counter.events)

    def render(self, frame: np.ndarray, _tracks: np.ndarray) -> np.ndarray:
        return self.counter.annotate(frame, show_routes=True)


def build_adapter_factory(
    mode: str,
    video_path: Path,
    fps: float,
    frame_w: int,
    frame_h: int,
    lanes_path: Path | None = None,
    moi_config_path: Path | None = None,
    tracker_preset: str = "baseline",
):
    """Return a factory creating independent Baseline / Candidate tracker adapters."""
    if mode == "tracking":
        lanes = load_lanes(lanes_path) if lanes_path else []
        return lambda preset=tracker_preset: _TrackingAdapter(
            fps=fps, lanes=lanes, tracker_preset=preset
        )

    if moi_config_path is not None:
        from core.movement_tracker import load_moi_config

        cfg = load_moi_config(moi_config_path)
        return lambda preset=tracker_preset: _Cam10MOIAdapter(
            fps=fps, moi_cfg=cfg, tracker_preset=preset
        )

    # Auto-recognize 20-camera AIC21 scene when reference screenshots exist
    lib_json = ROOT / "configs" / "aic21_scene_library.json"
    ref_dir = ROOT / "data" / "AIC21_Track1_Vehicle_Counting" / "screen_shot_with_roi_and_movement"
    topo_json = ROOT / "configs" / "aic21_verified_topology.json"
    if lib_json.is_file() and ref_dir.is_dir() and topo_json.is_file():
        from core.scene_moi import SceneLibrary
        from core.verified_moi import load_topology
        from run_aic21_stage9 import keyframes

        frames = keyframes(video_path)
        lib = SceneLibrary(lib_json, ref_dir)
        rec = lib.recognize(frames)
        if rec.get("status") == "recognized":
            roi, routes = lib.calibrated(rec, frame_w / frame_h)
            topology = load_topology(topo_json, rec, routes)
            return lambda preset=tracker_preset: _AutoSceneMOIAdapter(
                fps=fps,
                width=frame_w,
                height=frame_h,
                roi=roi,
                routes=routes,
                topology=topology,
                tracker_preset=preset,
            )

    fallback_cam10 = ROOT / "configs" / "moi_cam_10.json"
    if fallback_cam10.is_file():
        from core.movement_tracker import load_moi_config

        cfg = load_moi_config(fallback_cam10)
        return lambda preset=tracker_preset: _Cam10MOIAdapter(
            fps=fps, moi_cfg=cfg, tracker_preset=preset
        )
    raise RuntimeError("MOI mode could not recognize AIC21 scene and no --moi-config was provided")


def compose_side_by_side(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    meta: dict,
    base_label: str,
    cand_label: str,
) -> np.ndarray:
    """Compose side-by-side HD comparison image with top-left header metadata banner."""
    h, w = left_bgr.shape[:2]
    if right_bgr.shape[:2] != (h, w):
        right_bgr = cv2.resize(right_bgr, (w, h), interpolation=cv2.INTER_AREA)

    divider = np.full((h, 4, 3), (70, 115, 165), dtype=np.uint8)
    body = np.hstack([left_bgr, divider, right_bgr])
    total_w = body.shape[1]

    header_h = 64
    header = np.full((header_h, total_w, 3), (14, 23, 38), dtype=np.uint8)
    cv2.line(header, (0, header_h - 1), (total_w, header_h - 1), (70, 115, 165), 1)
    cv2.line(header, (w + 2, 6), (w + 2, header_h - 6), (70, 115, 165), 1)

    f_idx = meta["frame_index"]
    ts = meta["timestamp_s"]
    score = meta["diff_score"]
    b_box, c_box = meta["base_boxes"], meta["cand_boxes"]
    b_cnt, c_cnt = meta["base_count"], meta["cand_count"]
    b_sw, c_sw = meta["base_id_switches"], meta["cand_id_switches"]

    left_line1 = f"Frame #{f_idx} ({ts:.2f}s) | BASELINE: {base_label}"
    left_line2 = f"Boxes: {b_box} | Cumulative Count: {b_cnt} | ID Switches: {b_sw}"
    right_line1 = f"Frame #{f_idx} | Diff Score: {score:.2f} | CANDIDATE: {cand_label}"
    right_line2 = (
        f"Boxes: {c_box} ({c_box - b_box:+d}) | "
        f"Cumulative Count: {c_cnt} ({c_cnt - b_cnt:+d}) | ID Switches: {c_sw}"
    )

    cv2.putText(header, left_line1, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 242, 250), 2, cv2.LINE_AA)
    cv2.putText(header, left_line2, (16, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(header, right_line1, (w + 20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 242, 250), 2, cv2.LINE_AA)
    cv2.putText(header, right_line2, (w + 20, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (125, 240, 175), 1, cv2.LINE_AA)
    return np.vstack([header, body])


def write_candidates_index(rows: list[dict], csv_path: Path) -> Path:
    """Write candidates_index.csv with explicit UTF-8 encoding."""
    fields = [
        "rank",
        "frame_index",
        "timestamp_s",
        "diff_score",
        "base_boxes",
        "cand_boxes",
        "box_diff",
        "base_count",
        "cand_count",
        "count_jump_diff",
        "base_id_switches",
        "cand_id_switches",
        "image_file",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    csv_path.write_text(buf.getvalue(), encoding="utf-8")
    return csv_path


def export_diff_pipeline(
    video: str | Path,
    baseline_weights: str | Path,
    candidate_weights: str | Path,
    *,
    mode: str = "tracking",
    device: str = "auto",
    imgsz: int = 640,
    top_k: int = 20,
    min_gap_frames: int = 60,
    max_frames: int = 0,
    output_dir: str | Path = ROOT / "reports" / "candidates",
    lanes: str | Path | None = None,
    moi_config: str | Path | None = None,
    clip_range: str | None = None,
    warmup_frames: int = 60,
    clip_output: str | Path | None = None,
    tracker_preset: str = "baseline",
) -> dict:
    """Run two-model diff mining, export Top-K PNGs + index CSV, and optional side-by-side MP4."""
    register_custom_modules()
    video_path = project_path(video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_accel = HardwareAccelerator(device, imgsz)
    cand_accel = HardwareAccelerator(device, imgsz)
    base_det = YOLODetector(base_accel, baseline_weights, warmup=False)
    cand_det = YOLODetector(cand_accel, candidate_weights, warmup=False)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    ok, first_raw = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot decode first frame: {video_path}")

    max_w = 1920 if mode == "moi" else 1280
    first_proc = processing_frame(first_raw, max_width=max_w)
    proc_h, proc_w = first_proc.shape[:2]

    make_adapter = build_adapter_factory(
        mode=mode,
        video_path=video_path,
        fps=fps,
        frame_w=proc_w,
        frame_h=proc_h,
        lanes_path=project_path(lanes) if lanes else None,
        moi_config_path=project_path(moi_config) if moi_config else None,
        tracker_preset=tracker_preset,
    )

    exported_images = []
    index_csv_path = out_dir / "candidates_index.csv"

    if top_k > 0:
        # Pass 1: score frames and cache lightweight Nx6 detection arrays only (zero images in RAM)
        base_runner = make_adapter()
        cand_runner = make_adapter()
        cached_dets: list[tuple[np.ndarray, np.ndarray]] = []
        frame_records: list[dict] = []
        prev_base_tracks = np.empty((0, 7), dtype=np.float32)
        prev_cand_tracks = np.empty((0, 7), dtype=np.float32)
        prev_base_count = 0
        prev_cand_count = 0

        scan_cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        try:
            while True:
                if max_frames > 0 and frame_idx >= max_frames:
                    break
                ok, raw = scan_cap.read()
                if not ok:
                    break
                frame = processing_frame(raw, max_width=max_w)
                b_dets = base_runner.detect_and_step(base_det, frame)
                c_dets = cand_runner.detect_and_step(cand_det, frame)
                b_tracks, b_count = base_runner.step_from_detections(b_dets, frame)
                c_tracks, c_count = cand_runner.step_from_detections(c_dets, frame)

                b_sw = count_spatial_id_switches(prev_base_tracks, b_tracks)
                c_sw = count_spatial_id_switches(prev_cand_tracks, c_tracks)
                b_delta = b_count - prev_base_count
                c_delta = c_count - prev_cand_count
                score = compute_diff_score(
                    len(b_tracks), len(c_tracks), b_delta, c_delta, b_count, c_count, b_sw, c_sw
                )
                frame_records.append(
                    {
                        "frame_index": frame_idx,
                        "timestamp_s": round(frame_idx / fps, 3),
                        "diff_score": score,
                        "base_boxes": int(len(b_tracks)),
                        "cand_boxes": int(len(c_tracks)),
                        "box_diff": abs(int(len(c_tracks)) - int(len(b_tracks))),
                        "base_count": int(b_count),
                        "cand_count": int(c_count),
                        "count_jump_diff": abs(int(c_delta) - int(b_delta)),
                        "base_id_switches": int(b_sw),
                        "cand_id_switches": int(c_sw),
                    }
                )
                cached_dets.append((b_dets, c_dets))
                prev_base_tracks, prev_cand_tracks = b_tracks, c_tracks
                prev_base_count, prev_cand_count = b_count, c_count
                frame_idx += 1
        finally:
            scan_cap.release()

        selected = temporal_nms(frame_records, top_k=top_k, min_gap_frames=min_gap_frames)
        rank_by_frame = {
            int(item["frame_index"]): (rank, item)
            for rank, item in enumerate(selected, start=1)
        }

        # Pass 2: stream once up to max selected frame and render only the Top-K winning frames
        index_rows = []
        if rank_by_frame:
            max_needed = max(rank_by_frame)
            replay_base = make_adapter()
            replay_cand = make_adapter()
            render_cap = cv2.VideoCapture(str(video_path))
            try:
                for idx in range(max_needed + 1):
                    ok, raw = render_cap.read()
                    if not ok:
                        break
                    frame = processing_frame(raw, max_width=max_w)
                    b_dets, c_dets = cached_dets[idx]
                    b_tracks, _ = replay_base.step_from_detections(b_dets, frame)
                    c_tracks, _ = replay_cand.step_from_detections(c_dets, frame)
                    if idx in rank_by_frame:
                        rank, meta = rank_by_frame[idx]
                        left_img = replay_base.render(frame, b_tracks)
                        right_img = replay_cand.render(frame, c_tracks)
                        canvas = compose_side_by_side(
                            left_img, right_img, meta, base_det.name, cand_det.name
                        )
                        img_name = f"rank{rank:02d}_frame{idx:06d}.png"
                        img_path = out_dir / img_name
                        write_image(img_path, canvas)
                        row_out = {**meta, "rank": rank, "image_file": img_name}
                        index_rows.append((rank, row_out))
                        exported_images.append(str(img_path))
            finally:
                render_cap.release()

        index_rows.sort(key=lambda pair: pair[0])
        write_candidates_index([r for _, r in index_rows], index_csv_path)

    clip_saved = None
    if clip_range:
        start_frame, end_frame = parse_clip_range(clip_range)
        warm_start = max(0, start_frame - max(0, int(warmup_frames)))
        clip_path = (
            project_path(clip_output)
            if clip_output
            else out_dir / f"diff_clip_{start_frame}_{end_frame}.mp4"
        )
        clip_path.parent.mkdir(parents=True, exist_ok=True)

        clip_base = make_adapter()
        clip_cand = make_adapter()
        prev_b_tr = np.empty((0, 7), dtype=np.float32)
        prev_c_tr = np.empty((0, 7), dtype=np.float32)
        prev_b_cnt = 0
        prev_c_cnt = 0

        clip_cap = cv2.VideoCapture(str(video_path))
        writer = None
        written_frames = 0
        try:
            if warm_start > 0:
                clip_cap.set(cv2.CAP_PROP_POS_FRAMES, warm_start)
            for idx in range(warm_start, end_frame + 1):
                ok, raw = clip_cap.read()
                if not ok:
                    break
                frame = processing_frame(raw, max_width=max_w)
                b_dets = clip_base.detect_and_step(base_det, frame)
                c_dets = clip_cand.detect_and_step(cand_det, frame)
                b_tracks, b_cnt = clip_base.step_from_detections(b_dets, frame)
                c_tracks, c_cnt = clip_cand.step_from_detections(c_dets, frame)

                b_sw = count_spatial_id_switches(prev_b_tr, b_tracks)
                c_sw = count_spatial_id_switches(prev_c_tr, c_tracks)
                score = compute_diff_score(
                    len(b_tracks),
                    len(c_tracks),
                    b_cnt - prev_b_cnt,
                    c_cnt - prev_c_cnt,
                    b_cnt,
                    c_cnt,
                    b_sw,
                    c_sw,
                )
                prev_b_tr, prev_c_tr = b_tracks, c_tracks
                prev_b_cnt, prev_c_cnt = b_cnt, c_cnt

                if idx < start_frame:
                    continue  # Warmup tracking state only; do not write video frames

                meta = {
                    "frame_index": idx,
                    "timestamp_s": round(idx / fps, 3),
                    "diff_score": score,
                    "base_boxes": int(len(b_tracks)),
                    "cand_boxes": int(len(c_tracks)),
                    "base_count": int(b_cnt),
                    "cand_count": int(c_cnt),
                    "base_id_switches": int(b_sw),
                    "cand_id_switches": int(c_sw),
                }
                left_img = clip_base.render(frame, b_tracks)
                right_img = clip_cand.render(frame, c_tracks)
                canvas = compose_side_by_side(
                    left_img, right_img, meta, base_det.name, cand_det.name
                )
                if writer is None:
                    ch, cw = canvas.shape[:2]
                    writer = cv2.VideoWriter(
                        str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (cw, ch)
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Cannot initialize MP4 writer: {clip_path}")
                writer.write(canvas)
                written_frames += 1
        finally:
            clip_cap.release()
            if writer is not None:
                writer.release()
        if written_frames > 0:
            clip_saved = str(clip_path)

    return portable_data(
        {
            "video": str(video_path),
            "mode": mode,
            "baseline_weights": str(project_path(baseline_weights)),
            "candidate_weights": str(project_path(candidate_weights)),
            "min_gap_frames": min_gap_frames,
            "exported_count": len(exported_images),
            "candidates_index_csv": str(index_csv_path) if top_k > 0 else None,
            "exported_images": exported_images,
            "clip_output": clip_saved,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Input test video path")
    parser.add_argument("--baseline-weights", required=True, help="Baseline .pt or .onnx weights")
    parser.add_argument("--candidate-weights", required=True, help="Candidate .pt or .onnx weights")
    parser.add_argument(
        "--mode",
        choices=["tracking", "moi"],
        default="tracking",
        help="Comparison mode: 'tracking' (detection + ByteTrack/lanes) or 'moi' (AIC21 MOI counting)",
    )
    parser.add_argument("--lanes", help="Optional lanes JSON for tracking mode")
    parser.add_argument("--moi-config", help="Optional single-camera MOI JSON (e.g. configs/moi_cam_10.json)")
    parser.add_argument("--device", default="auto", help="Inference device (default: auto)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    parser.add_argument("--top-k", type=int, default=20, help="Number of top diff PNGs to export (default: 20)")
    parser.add_argument(
        "--min-gap-frames",
        type=int,
        default=60,
        help="Minimum frame gap for Temporal NMS deduplication (default: 60)",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame cap for quick runs (0=full)")
    parser.add_argument(
        "--output-dir",
        default="reports/candidates",
        help="Directory for candidate PNGs, index CSV, and clip MP4 (default: reports/candidates)",
    )
    parser.add_argument("--clip-range", help="Optional START:END frame indices to export side-by-side MP4")
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=60,
        help="Tracker warmup frames prior to --clip-range START (not written to MP4, default: 60)",
    )
    parser.add_argument("--clip-output", help="Optional output path for --clip-range MP4")
    parser.add_argument(
        "--tracker-preset",
        choices=sorted(TRACKER_PRESETS),
        default="baseline",
        help="Centralized tracker preset from configs.TRACKER_PRESETS (default: baseline)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    summary = export_diff_pipeline(
        video=args.video,
        baseline_weights=args.baseline_weights,
        candidate_weights=args.candidate_weights,
        mode=args.mode,
        device=args.device,
        imgsz=args.imgsz,
        top_k=args.top_k,
        min_gap_frames=args.min_gap_frames,
        max_frames=args.max_frames,
        output_dir=args.output_dir,
        lanes=args.lanes,
        moi_config=args.moi_config,
        clip_range=args.clip_range,
        warmup_frames=args.warmup_frames,
        clip_output=args.clip_output,
        tracker_preset=args.tracker_preset,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
