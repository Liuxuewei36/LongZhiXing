"""End-to-end online MOI ablation evaluator with holdout protection and union-key L1 error.

Runs live detector + ByteTrack (via centralized TRACKER_PRESETS) + Stage 10.6 OnlineSceneCounter
directly on raw video frames (never reuses cached Stage-1 YOLOv8n trajectories).
Supports both official event-level GT CSVs (counting_example_cam_5_1min.csv) and concise
summary count CSVs (configs/val_counting_gt.example.csv), automatic time-window truncation,
and strict val (reports/ablation_val.csv) vs holdout (reports/ablation_summary.csv) isolation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from configs import TRACKER_PRESETS, get_tracker_config
from core.detector import YOLODetector, baseline_weights
from core.hardware_accel import HardwareAccelerator, processing_frame
from core.online_scene_moi import OnlineSceneCounter
from core.scene_moi import SceneLibrary, transform
from core.verified_moi import load_topology
from models.custom_modules import register_custom_modules
from run_aic21_stage9 import keyframes
from utils.ablation_io import enforce_split_isolation, upsert_ablation_row
from utils.match_aic21_moi import resample
from utils.paths import portable_data, project_path, read_json, strip_bom_headers
from utils.prepare_aic21_dataset import new_bytetrack, update_bytetrack

SCENE_LIBRARY_JSON = ROOT / "configs" / "aic21_scene_library.json"
VERIFIED_TOPOLOGY_JSON = ROOT / "configs" / "aic21_verified_topology.json"
REF_SCREENSHOT_DIR = (
    ROOT
    / "data"
    / "AIC21_Track1_Vehicle_Counting"
    / "screen_shot_with_roi_and_movement"
)


def normalize_vehicle_class(raw_val) -> str:
    """Map AIC21 class ID (1/2) or label ('Car'/'Truck') to canonical 'Car' or 'Truck'."""
    text = str(raw_val).strip().lower()
    if text in ("1", "car", "轿车", "公交", "bus"):
        return "Car"
    if text in ("2", "truck", "货车"):
        return "Truck"
    raise ValueError(f"Unsupported AIC21 vehicle class {raw_val!r}; expected 1/Car or 2/Truck")


def infer_camera_from_name(video_path: str | Path) -> int | None:
    """Extract integer camera ID from cam_<id>[_<variant>].mp4 if matching."""
    m = re.fullmatch(r"cam_(\d+)(?:_[a-z0-9_-]+)?\.mp4", Path(video_path).name.lower())
    return int(m.group(1)) if m else None


def _matches_camera_filter(row_cam: str, target_cam: int | None, video_name: str) -> bool:
    token = row_cam.strip().lower()
    if not token:
        return True
    v_stem = Path(video_name).stem.lower()
    if token in (video_name.lower(), v_stem):
        return True
    m = re.fullmatch(r"(?:cam_)?(\d+)", token)
    if m and target_cam is not None:
        return int(m.group(1)) == int(target_cam)
    return False


def parse_moi_gt_csv(
    gt_csv_path: str | Path,
    *,
    fps: float | None = None,
    explicit_max_seconds: float | None = None,
    camera: int | None = None,
    video_name: str = "",
) -> dict:
    """Parse official event-level GT CSV or summary count GT CSV (UTF-8 / BOM / '#' comment safe).

    Returns dict with:
      - counts: dict[(moi_id, vehicle_class), int]
      - total: int
      - inferred_max_seconds: float | None
      - effective_max_seconds: float | None
      - window_source: str | None ('explicit', 'duration_col', 'timestamp_col', 'frame_col')
    """
    path = project_path(gt_csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"GT CSV does not exist: {path}")
    raw_lines = [
        line
        for line in path.read_text(encoding="utf-8").lstrip("\ufeff").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not raw_lines:
        raise ValueError(f"GT CSV is empty: {path}")

    reader = csv.DictReader(io.StringIO("\n".join(raw_lines)))
    if not reader.fieldnames:
        raise ValueError(f"GT CSV lacks header row: {path}")
    headers = [h.strip() for h in strip_bom_headers(reader.fieldnames)]
    reader.fieldnames = headers
    header_set = set(headers)

    moi_col = next((c for c in ("moi_id", "movement_id") if c in header_set), None)
    cls_col = next(
        (c for c in ("vehicle_class", "vehicle_class_id", "vehicle", "class") if c in header_set),
        None,
    )
    if moi_col is None or cls_col is None:
        raise ValueError(
            f"GT CSV {path.name} must contain moi_id/movement_id and vehicle_class/vehicle_class_id; "
            f"got {headers}"
        )

    cam_col = next((c for c in ("camera", "video") if c in header_set), None)
    dur_col = next(
        (c for c in ("duration_sec", "max_seconds", "window_sec", "end_sec") if c in header_set),
        None,
    )
    ts_col = next(
        (c for c in ("timestamp_s", "event_seconds", "time_s", "seconds") if c in header_set),
        None,
    )
    frame_col = next((c for c in ("frame_id", "frame", "event_frame") if c in header_set), None)
    is_summary = "count" in header_set

    filtered_rows = []
    for raw_row in reader:
        row = {k.strip(): (v or "").strip() for k, v in strip_bom_headers(raw_row).items() if k}
        if cam_col and row.get(cam_col):
            if not _matches_camera_filter(row[cam_col], camera, video_name):
                continue
        filtered_rows.append(row)

    inferred_sec: float | None = None
    window_source: str | None = None
    if dur_col:
        d_vals = [float(r[dur_col]) for r in filtered_rows if r.get(dur_col)]
        if d_vals:
            inferred_sec = max(d_vals)
            window_source = "duration_col"
    elif ts_col:
        t_vals = [float(r[ts_col]) for r in filtered_rows if r.get(ts_col)]
        if t_vals:
            inferred_sec = max(t_vals)
            window_source = "timestamp_col"
    elif frame_col and fps and fps > 0:
        f_vals = [float(r[frame_col]) for r in filtered_rows if r.get(frame_col)]
        if f_vals:
            max_f = max(f_vals)
            if "1min" in path.name.lower() and max_f <= round(60.0 * fps):
                inferred_sec = 60.0
                window_source = "duration_col"
            else:
                inferred_sec = max_f / float(fps)
                window_source = "frame_col"

    if explicit_max_seconds is not None and explicit_max_seconds > 0:
        effective_sec = float(explicit_max_seconds)
        window_source = "explicit"
    else:
        effective_sec = inferred_sec

    counts: Counter[tuple[int, str]] = Counter()
    for row in filtered_rows:
        if not is_summary and effective_sec is not None:
            if ts_col and row.get(ts_col):
                if float(row[ts_col]) > effective_sec + 1e-6:
                    continue
            elif frame_col and row.get(frame_col) and fps and fps > 0:
                # frame_id in AIC21 official CSV is 1-based (1..600 for 60s @ 10fps)
                f_val = float(row[frame_col])
                limit_f = round(effective_sec * fps) if frame_col == "frame_id" else effective_sec * fps
                if f_val > limit_f + 1e-6:
                    continue
        moi_id = int(row[moi_col])
        v_cls = normalize_vehicle_class(row[cls_col])
        inc = int(row["count"]) if is_summary else 1
        if inc < 0:
            raise ValueError(f"Negative count in GT CSV: {row}")
        if inc > 0:
            counts[(moi_id, v_cls)] += inc

    return {
        "counts": dict(counts),
        "total": int(sum(counts.values())),
        "inferred_max_seconds": inferred_sec,
        "effective_max_seconds": effective_sec,
        "window_source": window_source,
    }


def compute_moi_error_metrics(
    pred_counts: dict[tuple[int, str], int],
    gt_counts: dict[tuple[int, str], int],
) -> dict:
    """Compute union-key per-(MOI, class) L1 error % and net total error %.

    Formula: moi_error_pct = sum_{(m, c) in GT U Pred} |Pred(m, c) - GT(m, c)| / max(1, sum(GT)) * 100
    """
    union_keys = sorted(set(gt_counts.keys()) | set(pred_counts.keys()))
    breakdown = []
    l1_abs_error = 0
    for moi_id, v_cls in union_keys:
        g_val = int(gt_counts.get((moi_id, v_cls), 0))
        p_val = int(pred_counts.get((moi_id, v_cls), 0))
        diff = p_val - g_val
        l1_abs_error += abs(diff)
        breakdown.append(
            {
                "moi_id": int(moi_id),
                "vehicle_class": v_cls,
                "gt": g_val,
                "pred": p_val,
                "diff": diff,
                "abs_error": abs(diff),
            }
        )
    gt_total = int(sum(gt_counts.values()))
    pred_total = int(sum(pred_counts.values()))
    denom = max(1, gt_total)
    return {
        "gt_total": gt_total,
        "pred_total": pred_total,
        "l1_abs_error": int(l1_abs_error),
        "moi_error_pct": round(100.0 * l1_abs_error / denom, 4),
        "total_count_error_pct": round(100.0 * abs(pred_total - gt_total) / denom, 4),
        "per_moi_class": breakdown,
    }


def resolve_scene_geometry(
    video_path: Path,
    aspect: float,
    *,
    camera: int | None = None,
    scene_library_path: Path = SCENE_LIBRARY_JSON,
    ref_dir: Path = REF_SCREENSHOT_DIR,
    topology_path: Path = VERIFIED_TOPOLOGY_JSON,
) -> tuple[dict, np.ndarray, list[dict], dict]:
    """Recognize scene visually (or load identity-calibrated camera geometry when --camera is given)."""
    if camera is None and ref_dir.is_dir():
        frames = keyframes(video_path)
        lib = SceneLibrary(scene_library_path, ref_dir)
        rec = lib.recognize(frames)
        if rec.get("status") != "recognized":
            raise RuntimeError(f"Scene recognition rejected {video_path.name}: {rec}")
        roi, routes = lib.calibrated(rec, aspect)
        topology = load_topology(topology_path, rec, routes)
        return rec, roi, routes, topology

    resolved_cam = camera if camera is not None else infer_camera_from_name(video_path)
    if resolved_cam is None:
        raise RuntimeError(
            f"Cannot recognize scene without reference screenshots or --camera for {video_path.name}"
        )
    scenes = read_json(scene_library_path)["scenes"]
    key = str(int(resolved_cam))
    if key not in scenes:
        raise ValueError(f"Camera {resolved_cam} not found in {scene_library_path}")
    scene = scenes[key]
    homography = np.eye(3, dtype=float)
    rec = {
        "status": "recognized",
        "camera": int(resolved_cam),
        "homography": homography.tolist(),
        "recognition_mode": "explicit_or_filename_fallback",
    }
    scale = np.array([aspect, 1.0]) / math.hypot(aspect, 1.0)
    roi = transform(scene["roi_normalized"], homography).astype(np.float32)
    routes = []
    for route in scene["routes"]:
        xy = transform(route["points"], homography)
        routes.append({**route, "points_query": xy.tolist(), "path": resample(xy * scale, 24)})
    topology = load_topology(topology_path, rec, routes)
    return rec, roi, routes, topology


def target_frame_budget(
    nominal_frames: int,
    fps: float,
    effective_max_seconds: float | None,
    window_source: str | None,
) -> int:
    """Convert max_seconds window into exact frame budget without off-by-one truncation."""
    if effective_max_seconds is None or effective_max_seconds <= 0:
        return nominal_frames if nominal_frames > 0 else 10**9
    if window_source == "timestamp_col":
        # Event timestamp t_max (e.g. 4.0s at 10fps -> frame_index 40 -> 41 frames 0..40)
        budget = max(1, int(math.floor(effective_max_seconds * fps + 1e-6)) + 1)
    else:
        budget = max(1, int(round(effective_max_seconds * fps)))
    return min(nominal_frames, budget) if nominal_frames > 0 else budget


def evaluate_moi_ablation(
    video: str | Path,
    *,
    weights: str | Path | None = None,
    tracker_preset: str = "baseline",
    gt_csv: str | Path | None = None,
    max_seconds: float | None = None,
    split: str = "val",
    allow_holdout: bool = False,
    exp_id: str | None = None,
    model_name: str | None = None,
    notes: str | None = None,
    ablation_csv: str | Path | None = None,
    device: str = "auto",
    imgsz: int = 640,
    camera: int | None = None,
    policy: str = "zone_transition",
    output_json: str | Path | None = None,
) -> dict:
    """Run live detector + ByteTrack + MOI state machine and optionally upsert moi_error_pct."""
    register_custom_modules()
    video_path = project_path(video)
    target_csv = enforce_split_isolation(
        video_path,
        split=split,
        allow_holdout=allow_holdout,
        ablation_csv=ablation_csv,
    )
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")
    if max_seconds is not None and max_seconds < 0:
        raise ValueError(f"--max-seconds must be >= 0, got {max_seconds}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        nominal_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Invalid video FPS {fps!r} for {video_path}")
        ok, first_raw = cap.read()
        if not ok or first_raw is None:
            raise RuntimeError(f"Cannot decode first frame of {video_path}")
        raw_h, raw_w = first_raw.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        rec, roi, routes, topology = resolve_scene_geometry(
            video_path, raw_w / raw_h, camera=camera
        )
        recognized_cam = int(rec["camera"])

        gt_info = None
        effective_max_sec = max_seconds if (max_seconds is not None and max_seconds > 0) else None
        window_source = "explicit" if effective_max_sec is not None else None
        if gt_csv is not None:
            gt_info = parse_moi_gt_csv(
                gt_csv,
                fps=fps,
                explicit_max_seconds=effective_max_sec,
                camera=recognized_cam,
                video_name=video_path.name,
            )
            effective_max_sec = gt_info["effective_max_seconds"]
            window_source = gt_info["window_source"]

        frame_budget = target_frame_budget(
            nominal_frames, fps, effective_max_sec, window_source
        )

        tcfg = get_tracker_config(tracker_preset)
        det_conf = min(tcfg["det_conf"], tcfg["track_low_thresh"])
        resolved_weights = project_path(weights) if weights else baseline_weights()
        accel = HardwareAccelerator(device, imgsz)
        detector = YOLODetector(
            accel, resolved_weights, warmup=False, lane_tiles=False
        )
        byte_tracker = new_bytetrack(
            fps,
            tcfg["track_high_thresh"],
            tcfg["track_low_thresh"],
            preset=tracker_preset,
        )
        grace = max(
            31,
            math.ceil(0.5 * fps),
            int(getattr(byte_tracker, "max_time_lost", 30)) + 1,
        )
        first_proc = processing_frame(first_raw, max_width=1920)
        proc_h, proc_w = first_proc.shape[:2]
        counter = OnlineSceneCounter(
            roi,
            routes,
            proc_w,
            proc_h,
            fps,
            policy=policy,
            lost_grace=grace,
            topology=topology,
        )

        for _ in range(3):
            detector.detect(first_proc, conf=det_conf)
        accel.synchronize()

        decoded = 0
        t0 = time.perf_counter()
        while decoded < frame_budget:
            ok, raw = cap.read()
            if not ok:
                break
            if raw.shape[:2] != (raw_h, raw_w):
                raise RuntimeError("Frame geometry changed within video")
            frame = processing_frame(raw, max_width=1920)
            dets = detector.detect(frame, conf=det_conf)
            tracks = update_bytetrack(byte_tracker, dets, frame)
            counter.update(tracks, frame.shape)
            decoded += 1
        counter.finish()
        accel.synchronize()
        elapsed_s = time.perf_counter() - t0
    finally:
        cap.release()

    if decoded == 0:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")

    official_events = [
        e
        for e in counter.events
        if e.get("event_scope") != "auxiliary" and e.get("moi_id") is not None
    ]
    pred_counts: Counter[tuple[int, str]] = Counter()
    for ev in official_events:
        pred_counts[(int(ev["moi_id"]), normalize_vehicle_class(ev["vehicle_class"]))] += 1

    error_metrics = (
        compute_moi_error_metrics(dict(pred_counts), gt_info["counts"])
        if gt_info is not None
        else None
    )

    csv_row = None
    if exp_id:
        csv_row = upsert_ablation_row(
            exp_id,
            csv_path=target_csv,
            model_name=model_name or detector.name,
            imgsz=accel.config.imgsz,
            moi_error_pct=error_metrics["moi_error_pct"] if error_metrics else None,
            notes=notes,
        )

    report = portable_data(
        {
            "video": str(video_path),
            "camera": recognized_cam,
            "split": split,
            "weights": str(resolved_weights),
            "tracker_preset": tcfg["preset"],
            "det_conf": det_conf,
            "fps": fps,
            "nominal_frames": nominal_frames,
            "effective_max_seconds": effective_max_sec,
            "frame_budget": frame_budget,
            "decoded_frames": decoded,
            "elapsed_seconds": round(elapsed_s, 3),
            "official_moi_pred_total": int(sum(pred_counts.values())),
            "pred_by_moi_class": {
                f"{m}_{c}": n for (m, c), n in sorted(pred_counts.items())
            },
            "error_metrics": error_metrics,
            "diagnostics": counter.diagnostics(),
            "ablation_csv": str(target_csv) if exp_id else None,
            "ablation_row": csv_row,
        }
    )
    if output_json is not None:
        out_p = project_path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, help="Target AIC21 video path")
    p.add_argument("--weights", help="Detector .pt/.onnx weights (default: weights/yolov8n.pt)")
    p.add_argument(
        "--tracker-preset",
        choices=sorted(TRACKER_PRESETS),
        default="baseline",
        help="Centralized tracker preset (default: baseline)",
    )
    p.add_argument("--gt-csv", help="Official event CSV or summary MOI counting GT CSV")
    p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Truncate evaluation to first N seconds (auto-inferred from GT timestamps/duration if omitted)",
    )
    p.add_argument(
        "--split",
        choices=["val", "holdout"],
        default="val",
        help="Dataset split (default: val -> reports/ablation_val.csv)",
    )
    p.add_argument(
        "--allow-holdout",
        action="store_true",
        help="Explicitly authorize evaluating a holdout video (e.g. cam_5.mp4)",
    )
    p.add_argument("--exp-id", help="Optional exp_id to upsert moi_error_pct into ablation CSV")
    p.add_argument("--model-name", help="Optional display model_name for ablation CSV")
    p.add_argument("--notes", help="Optional notes for ablation CSV")
    p.add_argument(
        "--ablation-csv",
        help="Optional target ablation CSV (defaults to ablation_val.csv for val, ablation_summary.csv for holdout)",
    )
    p.add_argument("--device", default="auto", help="Inference device (default: auto)")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    p.add_argument("--camera", type=int, help="Optional explicit camera ID (1..20)")
    p.add_argument("--output-json", help="Optional path to save detailed JSON report")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate_moi_ablation(
        video=args.video,
        weights=args.weights,
        tracker_preset=args.tracker_preset,
        gt_csv=args.gt_csv,
        max_seconds=args.max_seconds,
        split=args.split,
        allow_holdout=args.allow_holdout,
        exp_id=args.exp_id,
        model_name=args.model_name,
        notes=args.notes,
        ablation_csv=args.ablation_csv,
        device=args.device,
        imgsz=args.imgsz,
        camera=args.camera,
        output_json=args.output_json,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
