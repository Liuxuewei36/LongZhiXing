"""End-to-end online MOI ablation evaluator with explicit ROI-exit evidence policies and provenance binding.

Runs live detector + ByteTrack (via centralized TRACKER_PRESETS) + Stage 10.6 OnlineSceneCounter
directly on raw video frames (never reuses cached Stage-1 YOLOv8n trajectories).

Evaluation modes (--eval-mode):
  - 'roi_exit' (default): retains the state machine's predicted MOI & vehicle class, and classifies
    each track's ROI departure across the half-open [0, max_seconds) window into 4 mutually exclusive
    evidence categories:
      1. observed_roi_exit        — prior bbox-ROI intersection followed by full bbox separation from ROI
                                    within frames 1..window_frames (e.g. cam_4 frame 900 included, 901 outside).
      2. inferred_border_roi_exit — simultaneously satisfies: (a) last visible bbox is within explicit source-pixel
                                    tolerance of an image border AND the ROI boundary at the vehicle's position
                                    coincides with that same image border, (b) continuous terminal observations
                                    move outward toward that border, and (c) track disappears strictly before cutoff.
                                    Records both last_visible_frame and first_missing_frame (explicitly marked inferred).
      3. in_transit_at_cutoff     — still overlapping ROI at the end of the window (never flushed as exited).
      4. lost_inside_roi          — disappeared inside ROI without meeting all 3 border-exit conditions.
  - 'confirm': scores by the state machine's online confirmation frame within [0, max_seconds)
               (unaffected by --border-exit-policy).

Border exit policies (--border-exit-policy, effective in 'roi_exit' mode):
  - 'verified_border' (default): counts observed_roi_exit + inferred_border_roi_exit.
  - 'observed_only': counts observed_roi_exit only (excludes inferred_border_roi_exit).
Both JSON and terminal output always report all 4 evidence counts, active `moi_error_pct`, and the
pure-observation reference `moi_error_observed_only_pct` on the exact same GT and frame window.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from core.online_scene_moi import OnlineSceneCounter, validate_policy_zone_rules
from core.scene_moi import SceneLibrary, overlap, transform
from core.verified_moi import TOPOLOGY_VARIANTS, load_topology
from core.zone_transition import ZONE_RULES
from models.custom_modules import register_custom_modules
from run_aic21_stage9 import keyframes
from utils.ablation_io import (
    enforce_split_isolation,
    get_ablation_row,
    upsert_ablation_row,
)
from utils.match_aic21_moi import resample
from utils.paths import portable_data, project_path, read_json, strip_bom_headers
from utils.prepare_aic21_dataset import VEHICLE_IDS, new_bytetrack, update_bytetrack

SCENE_LIBRARY_JSON = ROOT / "configs" / "aic21_scene_library.json"
VERIFIED_TOPOLOGY_JSON = ROOT / "configs" / "aic21_verified_topology.json"
REF_SCREENSHOT_DIR = (
    ROOT
    / "data"
    / "AIC21_Track1_Vehicle_Counting"
    / "screen_shot_with_roi_and_movement"
)

DEFAULT_SOURCE_SIZE = (1280, 960)
BORDER_BOX_TOL_PX = 32.0
ROI_BORDER_COINCIDENCE_TOL_PX = 16.0
MIN_OUTWARD_MOTION_PX = 6.0

EVIDENCE_CATEGORIES = (
    "observed_roi_exit",
    "inferred_border_roi_exit",
    "in_transit_at_cutoff",
    "lost_inside_roi",
)
BORDER_POLICIES = ("verified_border", "observed_only")
PROTOCOL_TAG_RE = re.compile(r"moi_eval\([^)]*\)")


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


def resolve_track_roi_exit(
    observations: list[tuple],
    roi: np.ndarray,
    fps: float,
    window_frames: int | None = None,
    *,
    source_size: tuple[int, int] = DEFAULT_SOURCE_SIZE,
    border_tol_px: float = BORDER_BOX_TOL_PX,
    roi_coincidence_tol_px: float = ROI_BORDER_COINCIDENCE_TOL_PX,
    min_outward_px: float = MIN_OUTWARD_MOTION_PX,
) -> dict:
    """Classify a track's ROI exit evidence from its complete per-frame normalized observations.

    Each item in `observations` is `(frame_idx_0based, x1, y1, x2, y2, inside_roi, ...)`.
    When `window_frames` is given, observations are strictly clipped to `[0, window_frames)`
    (1-based source frames `1..window_frames`; frame `window_frames + 1` is outside the window).
    """
    empty_result = {
        "roi_exit_status": "never_in_roi",
        "roi_exit_frame_0based": None,
        "roi_exit_frame_1based": None,
        "roi_exit_time_s": None,
        "last_visible_frame_0based": None,
        "last_visible_frame_1based": None,
        "first_missing_frame_0based": None,
        "first_missing_frame_1based": None,
        "exit_is_inferred": None,
        "border_side": None,
        "border_box_distance_px": None,
        "roi_border_distance_px": None,
        "in_window": False,
    }
    if not observations:
        return dict(empty_result)

    raw_ordered = sorted(observations, key=lambda item: int(item[0]))
    has_post_cutoff = window_frames is not None and any(
        int(item[0]) >= int(window_frames) for item in raw_ordered
    )
    ordered = (
        [item for item in raw_ordered if 0 <= int(item[0]) < int(window_frames)]
        if window_frames is not None
        else raw_ordered
    )
    if not ordered:
        return dict(empty_result)

    roi_norm = np.asarray(roi, dtype=np.float32)
    intersects = [
        bool(overlap([float(o[1]), float(o[2]), float(o[3]), float(o[4])], roi_norm))
        for o in ordered
    ]
    if not any(intersects):
        return dict(empty_result)

    f_last = int(ordered[-1][0])
    last_vis_f1 = f_last + 1
    first_in_idx = next(i for i, flag in enumerate(intersects) if flag)
    max_gap = max(2, int(round(float(fps))))

    # 1. observed_roi_exit: intersected official ROI first, then observed full bbox separated from ROI
    #    Counted at the FIRST separated source frame (guards against 1-frame entry boundary jitter).
    for j in range(first_in_idx + 1, len(ordered)):
        if not (intersects[j - 1] and not intersects[j]):
            continue
        prev_obs = ordered[j - 1]
        exit_obs = ordered[j]
        gap = int(exit_obs[0]) - int(prev_obs[0])
        stays_out_to_end = all(not intersects[k] for k in range(j, len(ordered)))
        two_consecutive_out = (
            (j + 1 < len(ordered))
            and (not intersects[j + 1])
            and (int(ordered[j + 1][0]) - int(exit_obs[0]) <= max_gap)
        )
        if not (stays_out_to_end or two_consecutive_out):
            continue
        if gap > max_gap:
            return {
                **empty_result,
                "roi_exit_status": "lost_inside_roi",
                "last_visible_frame_0based": int(prev_obs[0]),
                "last_visible_frame_1based": int(prev_obs[0]) + 1,
                "first_missing_frame_0based": int(prev_obs[0]) + 1,
                "first_missing_frame_1based": int(prev_obs[0]) + 2,
            }
        exit_f0 = int(exit_obs[0])
        exit_f1 = exit_f0 + 1
        exit_ts = round(exit_f0 / float(fps), 3)
        return {
            **empty_result,
            "roi_exit_status": "observed_roi_exit",
            "roi_exit_frame_0based": exit_f0,
            "roi_exit_frame_1based": exit_f1,
            "roi_exit_time_s": exit_ts,
            "last_visible_frame_0based": f_last,
            "last_visible_frame_1based": last_vis_f1,
            "exit_is_inferred": False,
            "in_window": True,
        }

    # 2. Track did not separate from ROI within [0, window_frames)
    # 2a. Still overlapping ROI at cutoff (or continuing past cutoff) -> in_transit_at_cutoff
    if (window_frames is not None and f_last >= int(window_frames) - 1) or has_post_cutoff:
        return {
            **empty_result,
            "roi_exit_status": "in_transit_at_cutoff",
            "last_visible_frame_0based": f_last,
            "last_visible_frame_1based": last_vis_f1,
        }

    first_missing_f0 = f_last + 1
    first_missing_f1 = first_missing_f0 + 1

    # 2b. Check 3 mandatory conditions for inferred_border_roi_exit in source pixels
    src_w, src_h = float(source_size[0]), float(source_size[1])
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid source_size {source_size!r}")
    roi_px = (roi_norm * np.array([src_w, src_h], dtype=np.float32)).astype(np.float32)

    bx1 = float(ordered[-1][1]) * src_w
    by1 = float(ordered[-1][2]) * src_h
    bx2 = float(ordered[-1][3]) * src_w
    by2 = float(ordered[-1][4]) * src_h
    bcx = 0.5 * (bx1 + bx2)
    bcy = 0.5 * (by1 + by2)

    tail_len = min(len(ordered), max(3, min(5, int(round(0.35 * float(fps))))))
    tail = ordered[-tail_len:]
    continuous_tail = len(tail) >= 3 and all(
        1 <= (int(tail[i + 1][0]) - int(tail[i][0])) <= 2 for i in range(len(tail) - 1)
    )

    candidates = []
    if continuous_tail:
        side_specs = (
            ("left", max(0.0, bx1), (0.0, float(np.clip(bcy, 0.0, src_h)))),
            ("right", max(0.0, src_w - bx2), (src_w, float(np.clip(bcy, 0.0, src_h)))),
            ("top", max(0.0, by1), (float(np.clip(bcx, 0.0, src_w)), 0.0)),
            ("bottom", max(0.0, src_h - by2), (float(np.clip(bcx, 0.0, src_w)), src_h)),
        )
        for side, box_dist_px, border_pt in side_specs:
            if box_dist_px > float(border_tol_px):
                continue
            # Distance from the image border at the vehicle's position to the official ROI polygon
            roi_dist_px = max(0.0, -float(cv2.pointPolygonTest(roi_px, border_pt, True)))
            if roi_dist_px > float(roi_coincidence_tol_px):
                continue

            if side == "left":
                outward_pos = [-0.5 * (float(o[1]) + float(o[3])) * src_w for o in tail]
            elif side == "right":
                outward_pos = [0.5 * (float(o[1]) + float(o[3])) * src_w for o in tail]
            elif side == "top":
                outward_pos = [-0.5 * (float(o[2]) + float(o[4])) * src_h for o in tail]
            else:
                outward_pos = [0.5 * (float(o[2]) + float(o[4])) * src_h for o in tail]

            steps = [outward_pos[i + 1] - outward_pos[i] for i in range(len(outward_pos) - 1)]
            net_outward = outward_pos[-1] - outward_pos[0]
            active_outward_steps = sum(1 for st in steps if st > 0.5)
            if (
                net_outward >= float(min_outward_px)
                and active_outward_steps >= max(1, len(steps) - 1)
                and all(st >= -1.5 for st in steps)
            ):
                candidates.append((net_outward, side, box_dist_px, roi_dist_px))

    if candidates:
        _, chosen_side, chosen_box_dist, chosen_roi_dist = max(
            candidates, key=lambda item: item[0]
        )
        exit_f0 = first_missing_f0
        exit_f1 = first_missing_f1
        exit_ts = round(exit_f0 / float(fps), 3)
        in_win = True if window_frames is None else (0 <= exit_f0 < int(window_frames))
        if in_win:
            return {
                **empty_result,
                "roi_exit_status": "inferred_border_roi_exit",
                "roi_exit_frame_0based": exit_f0,
                "roi_exit_frame_1based": exit_f1,
                "roi_exit_time_s": exit_ts,
                "last_visible_frame_0based": f_last,
                "last_visible_frame_1based": last_vis_f1,
                "first_missing_frame_0based": first_missing_f0,
                "first_missing_frame_1based": first_missing_f1,
                "exit_is_inferred": True,
                "border_side": chosen_side,
                "border_box_distance_px": round(float(chosen_box_dist), 2),
                "roi_border_distance_px": round(float(chosen_roi_dist), 2),
                "in_window": True,
            }

    # 2c. Remaining mid-ROI disappearances before cutoff lacking border evidence -> lost_inside_roi
    return {
        **empty_result,
        "roi_exit_status": "lost_inside_roi",
        "last_visible_frame_0based": f_last,
        "last_visible_frame_1based": last_vis_f1,
        "first_missing_frame_0based": first_missing_f0,
        "first_missing_frame_1based": first_missing_f1,
    }


def _is_official_cam5_example_csv(path: Path, header_set: set[str], rows: list[dict]) -> bool:
    """Detect AIC21 bundled counting_example_cam_5_1min.csv (known clip_id=10 <-> cam_5.mp4 mapping)."""
    if path.name.lower() == "counting_example_cam_5_1min.csv":
        return True
    if (
        "count" not in header_set
        and "video_clip_id" in header_set
        and "frame_id" in header_set
        and "cam_5" in path.name.lower()
    ):
        clip_ids = {(r.get("video_clip_id") or "").strip() for r in rows if r.get("video_clip_id")}
        if clip_ids == {"10"}:
            return True
    return False


def _parse_frame_window_max(raw_window: str) -> int | None:
    text = (raw_window or "").strip()
    if not text:
        return None
    m = re.fullmatch(r"1\.\.(\d+)", text)
    return int(m.group(1)) if m else None


def parse_moi_gt_csv(
    gt_csv_path: str | Path,
    *,
    fps: float | None = None,
    explicit_max_seconds: float | None = None,
    camera: int | None = None,
    video_name: str = "",
) -> dict:
    """Parse summary GT CSV or event-level GT CSV with strict provenance & window binding.

    Enforces:
      1. Summary GT CSVs bind exact `video` filename (e.g. `cam_4.mp4` != `cam_4_rain.mp4`, != `cam_10.mp4`),
         `max_frames`, and `duration_sec`; rejects mismatched requested `--max-seconds` (e.g. 10s vs 60s).
      2. Official `counting_example_cam_5_1min.csv` explicitly binds `cam_5.mp4` (first 600 frames,
         10.0 fps, 60.0s), accounting for the known AIC21 sample `video_clip_id=10` vs `list_video_id.txt`
         (`10=cam_4_rain.mp4, 11=cam_5.mp4`) numbering discrepancy.
      3. Half-open `[0, S)` filtering excludes `60.000s` (`frame_id > round(S * fps)`).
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

    all_rows = [
        {k.strip(): (v or "").strip() for k, v in strip_bom_headers(r).items() if k}
        for r in reader
    ]
    if not all_rows:
        raise ValueError(f"GT CSV contains no data rows: {path}")
    if fps is not None and (not math.isfinite(float(fps)) or float(fps) <= 0):
        raise ValueError(f"Invalid video FPS {fps!r} passed to parse_moi_gt_csv")

    is_summary = "count" in header_set
    target_video_base = Path(video_name).name if video_name else ""
    target_video_stem = Path(video_name).stem if video_name else ""

    # Official counting_example_cam_5_1min.csv binding
    is_cam5_official = _is_official_cam5_example_csv(path, header_set, all_rows)
    bound_video: str | None = None
    bound_max_frames: int | None = None
    bound_duration_sec: float | None = None
    provenance_note: str | None = None

    if is_cam5_official:
        bound_video = "cam_5.mp4"
        bound_max_frames = 600
        bound_duration_sec = 60.0
        provenance_note = (
            "official AIC21 sample counting_example_cam_5_1min.csv (sample video_clip_id=10 "
            "corresponds to cam_5.mp4 first 600 frames @ 10fps / 60s; list_video_id.txt uses 11=cam_5.mp4)"
        )
        if target_video_base and target_video_base.lower() != "cam_5.mp4":
            raise ValueError(
                f"{path.name} is strictly bound to 'cam_5.mp4' (600 frames @ 10fps, 60s; "
                f"official sample clip_id=10 maps to cam_5.mp4, not {target_video_base!r})"
            )
        if fps is not None and abs(float(fps) - 10.0) > 0.1:
            raise ValueError(
                f"{path.name} requires cam_5.mp4 at 10.0 fps (600 frames / 60s), got fps={fps}"
            )
        if explicit_max_seconds is not None and abs(float(explicit_max_seconds) - 60.0) > 1e-3:
            raise ValueError(
                f"Window mismatch: {path.name} is bound to 60.0s (600 frames) on cam_5.mp4, "
                f"got requested --max-seconds={explicit_max_seconds}"
            )
        filtered_rows = all_rows
    elif is_summary:
        required_summary_cols = ("video", "max_frames", "duration_sec")
        missing_summary_cols = [c for c in required_summary_cols if c not in header_set]
        if missing_summary_cols:
            raise ValueError(
                f"Summary GT CSV {path.name} missing required provenance column(s) {missing_summary_cols}; "
                "every summary GT row must provide non-empty and consistent video, max_frames, and duration_sec"
            )
        if any(not Path((r.get("video") or "").strip()).name for r in all_rows):
            raise ValueError(
                f"Summary GT CSV {path.name} contains row(s) with missing or empty 'video' field"
            )
        if target_video_base:
            filtered_rows = [
                r
                for r in all_rows
                if Path(r["video"]).name.lower() == target_video_base.lower()
            ]
            if not filtered_rows:
                avail = sorted({Path(r["video"]).name for r in all_rows})
                raise ValueError(
                    f"GT CSV {path.name} has no entries for exact video {target_video_base!r} "
                    f"(bound videos in GT: {avail})"
                )
        else:
            videos_ci = sorted({Path(r["video"]).name.lower() for r in all_rows})
            if len(videos_ci) > 1:
                avail = sorted({Path(r["video"]).name for r in all_rows})
                raise ValueError(
                    f"GT CSV {path.name} contains multiple videos {avail}; specify target video_name"
                )
            filtered_rows = all_rows

        exact_videos = sorted({Path(r["video"]).name for r in filtered_rows})
        if len(exact_videos) != 1 or not exact_videos[0]:
            raise ValueError(
                f"Inconsistent or empty 'video' values in summary GT CSV {path.name}: {exact_videos}"
            )
        bound_video = exact_videos[0]

        mf_values: set[int] = set()
        dur_values: set[float] = set()
        for row_idx, r in enumerate(filtered_rows, start=1):
            raw_mf = (r.get("max_frames") or "").strip()
            if not raw_mf:
                raise ValueError(
                    f"Summary GT CSV {path.name} has empty 'max_frames' on row {row_idx} for video={bound_video!r}"
                )
            try:
                mf_float = float(raw_mf)
                if not math.isfinite(mf_float) or not mf_float.is_integer() or int(mf_float) <= 0:
                    raise ValueError
                mf_int = int(mf_float)
            except ValueError as exc:
                raise ValueError(
                    f"Summary GT CSV {path.name} has invalid positive integer 'max_frames'={raw_mf!r} "
                    f"on row {row_idx} for video={bound_video!r}"
                ) from exc
            mf_values.add(mf_int)

            raw_dur = (r.get("duration_sec") or "").strip()
            if not raw_dur:
                raise ValueError(
                    f"Summary GT CSV {path.name} has empty 'duration_sec' on row {row_idx} for video={bound_video!r}"
                )
            try:
                dur_float = float(raw_dur)
                if not math.isfinite(dur_float) or dur_float <= 0:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(
                    f"Summary GT CSV {path.name} has invalid positive 'duration_sec'={raw_dur!r} "
                    f"on row {row_idx} for video={bound_video!r}"
                ) from exc
            dur_values.add(round(dur_float, 6))

        if len(mf_values) != 1:
            raise ValueError(
                f"Inconsistent max_frames values for video={bound_video!r} in summary GT CSV {path.name}: "
                f"{sorted(mf_values)}"
            )
        if len(dur_values) != 1:
            raise ValueError(
                f"Inconsistent duration_sec values for video={bound_video!r} in summary GT CSV {path.name}: "
                f"{sorted(dur_values)}"
            )
        bound_max_frames = next(iter(mf_values))
        bound_duration_sec = float(next(iter(dur_values)))
        if "frame_window_1based" in header_set:
            for row_idx, r in enumerate(filtered_rows, start=1):
                raw_win = (r.get("frame_window_1based") or "").strip()
                if raw_win:
                    parsed_win = _parse_frame_window_max(raw_win)
                    if parsed_win is None or parsed_win != bound_max_frames:
                        raise ValueError(
                            f"Summary GT CSV {path.name} row {row_idx} frame_window_1based={raw_win!r} "
                            f"contradicts max_frames={bound_max_frames}"
                        )
    elif "video" in header_set and any(r.get("video") for r in all_rows):
        if target_video_base:
            filtered_rows = [
                r
                for r in all_rows
                if Path(r.get("video", "")).name.lower() == target_video_base.lower()
            ]
            if not filtered_rows:
                avail = sorted({Path(r["video"]).name for r in all_rows if r.get("video")})
                raise ValueError(
                    f"GT CSV {path.name} has no entries for exact video {target_video_base!r} "
                    f"(bound videos in GT: {avail})"
                )
            bound_video = Path(filtered_rows[0]["video"]).name
        else:
            videos_in_gt = sorted({Path(r["video"]).name for r in all_rows if r.get("video")})
            if len(videos_in_gt) > 1:
                raise ValueError(
                    f"GT CSV {path.name} contains multiple videos {videos_in_gt}; specify target video_name"
                )
            filtered_rows = all_rows
            bound_video = videos_in_gt[0] if videos_in_gt else None
    elif "camera" in header_set and any(r.get("camera") for r in all_rows):
        if target_video_stem:
            # Strict stem match so cam_4_rain.mp4 ('cam_4_rain') NEVER matches 'cam_4'
            def _exact_cam_stem_match(token: str) -> bool:
                t = token.strip().lower()
                if t.endswith(".mp4"):
                    return Path(t).name == target_video_base.lower()
                if t.isdigit():
                    return f"cam_{int(t)}" == target_video_stem.lower()
                return t == target_video_stem.lower()

            filtered_rows = [r for r in all_rows if _exact_cam_stem_match(r.get("camera", ""))]
            if not filtered_rows:
                avail = sorted({r["camera"] for r in all_rows if r.get("camera")})
                raise ValueError(
                    f"GT CSV {path.name} has no entries matching exact video {target_video_base!r} "
                    f"(available camera/video keys: {avail})"
                )
        elif camera is not None:
            filtered_rows = [
                r
                for r in all_rows
                if r.get("camera", "").strip().lower() in (str(camera), f"cam_{camera}")
            ]
        else:
            filtered_rows = all_rows
    else:
        filtered_rows = all_rows

    dur_col = next(
        (c for c in ("duration_sec", "max_seconds", "window_sec", "end_sec") if c in header_set),
        None,
    )
    max_frames_col = "max_frames" if "max_frames" in header_set else None
    win_str_col = "frame_window_1based" if "frame_window_1based" in header_set else None
    ts_col = next(
        (c for c in ("timestamp_s", "event_seconds", "time_s", "seconds") if c in header_set),
        None,
    )
    frame_col = next(
        (
            c
            for c in (
                "frame_id",
                "manual_roi_exit_frame_1based",
                "roi_exit_frame_1based",
                "frame",
                "event_frame",
            )
            if c in header_set
        ),
        None,
    )

    if not is_cam5_official:
        if not is_summary:
            if dur_col:
                d_set = {round(float(r[dur_col]), 4) for r in filtered_rows if r.get(dur_col)}
                if len(d_set) > 1:
                    raise ValueError(
                        f"Inconsistent {dur_col} values in GT CSV {path.name}: {sorted(d_set)}"
                    )
                if d_set:
                    bound_duration_sec = float(next(iter(d_set)))
            if max_frames_col:
                mf_set = {
                    int(float(r[max_frames_col])) for r in filtered_rows if r.get(max_frames_col)
                }
                if len(mf_set) > 1:
                    raise ValueError(
                        f"Inconsistent max_frames values in GT CSV {path.name}: {sorted(mf_set)}"
                    )
                if mf_set:
                    bound_max_frames = int(next(iter(mf_set)))
            elif win_str_col:
                parsed_wins = {
                    _parse_frame_window_max(r[win_str_col])
                    for r in filtered_rows
                    if _parse_frame_window_max(r.get(win_str_col, "")) is not None
                }
                if len(parsed_wins) == 1:
                    bound_max_frames = int(next(iter(parsed_wins)))

        # Validate requested window against bound GT window
        if bound_duration_sec is not None and explicit_max_seconds is not None:
            if abs(float(explicit_max_seconds) - bound_duration_sec) > 1e-3:
                raise ValueError(
                    f"Window mismatch: requested --max-seconds={explicit_max_seconds}s, "
                    f"but GT {path.name} is bound to duration_sec={bound_duration_sec}s "
                    f"(video={bound_video or target_video_base or 'unspecified'})"
                )
        if (
            bound_max_frames is not None
            and bound_duration_sec is not None
            and fps is not None
            and fps > 0
        ):
            expected_f = int(round(bound_duration_sec * float(fps)))
            if expected_f != bound_max_frames:
                raise ValueError(
                    f"Frame window mismatch for {target_video_base or bound_video or path.name}: "
                    f"fps={fps} * duration_sec={bound_duration_sec} gives {expected_f} frames, "
                    f"but GT binds max_frames={bound_max_frames}"
                )

    inferred_sec: float | None = bound_duration_sec
    window_source: str | None = "duration_col" if bound_duration_sec is not None else None
    if inferred_sec is None:
        if ts_col:
            t_vals = [float(r[ts_col]) for r in filtered_rows if r.get(ts_col)]
            if t_vals:
                inferred_sec = max(t_vals)
                window_source = "timestamp_col"
        elif frame_col and fps and fps > 0:
            f_vals = [float(r[frame_col]) for r in filtered_rows if r.get(frame_col)]
            if f_vals:
                inferred_sec = max(f_vals) / float(fps)
                window_source = "frame_col"

    if explicit_max_seconds is not None and explicit_max_seconds > 0:
        effective_sec = float(explicit_max_seconds)
        window_source = "explicit"
    else:
        effective_sec = inferred_sec

    if bound_max_frames is None and effective_sec is not None and fps and fps > 0:
        if window_source in ("explicit", "duration_col"):
            bound_max_frames = int(round(effective_sec * float(fps)))

    half_open_duration = window_source in ("explicit", "duration_col")

    counts: Counter[tuple[int, str]] = Counter()
    for row in filtered_rows:
        if not is_summary and effective_sec is not None:
            if ts_col and row.get(ts_col):
                ts_val = float(row[ts_col])
                if ts_val < 0.0:
                    continue
                if half_open_duration:
                    if ts_val >= effective_sec - 1e-9:
                        continue
                else:
                    if ts_val > effective_sec + 1e-6:
                        continue
            elif frame_col and row.get(frame_col) and fps and fps > 0:
                f_val = float(row[frame_col])
                win_frames = bound_max_frames or int(round(effective_sec * fps))
                is_1based = frame_col in (
                    "frame_id",
                    "manual_roi_exit_frame_1based",
                    "roi_exit_frame_1based",
                )
                if is_1based:
                    if f_val < 1 or f_val > win_frames:
                        continue
                else:
                    if f_val < 0 or f_val >= win_frames:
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
        "is_summary": is_summary,
        "is_cam5_official_example": is_cam5_official,
        "bound_video": bound_video,
        "bound_max_frames": bound_max_frames,
        "bound_duration_sec": bound_duration_sec,
        "provenance_note": provenance_note,
        "inferred_max_seconds": inferred_sec,
        "effective_max_seconds": effective_sec,
        "window_source": window_source,
    }


def compute_moi_error_metrics(
    pred_counts: dict[tuple[int, str], int],
    gt_counts: dict[tuple[int, str], int],
) -> dict:
    """Compute union-key per-(MOI, class) L1 error % and net total error %."""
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
    topology_variant: str = "v1",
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
        topology = load_topology(
            topology_path, rec, routes, topology_variant=topology_variant
        )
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
    topology = load_topology(
        topology_path, rec, routes, topology_variant=topology_variant
    )
    return rec, roi, routes, topology


def required_window_frames(
    fps: float,
    effective_max_seconds: float | None,
    window_source: str | None,
    bound_max_frames: int | None = None,
) -> int | None:
    """Compute exact required decoded frame count when a GT or explicit time window is active."""
    if bound_max_frames is not None and bound_max_frames > 0:
        return int(bound_max_frames)
    if effective_max_seconds is None or effective_max_seconds <= 0:
        return None
    if window_source == "timestamp_col":
        return max(1, int(math.floor(effective_max_seconds * fps + 1e-6)) + 1)
    return max(1, int(round(effective_max_seconds * fps)))


def target_frame_budget(
    nominal_frames: int,
    fps: float,
    effective_max_seconds: float | None,
    window_source: str | None,
    bound_max_frames: int | None = None,
) -> int:
    """Convert window into decode loop cap (actual decoded count is validated post-loop)."""
    req = required_window_frames(fps, effective_max_seconds, window_source, bound_max_frames)
    if req is None:
        return nominal_frames if nominal_frames > 0 else 10**9
    return req


def format_moi_protocol_tag(
    video_name: str,
    decoded_frames: int | None,
    eval_mode: str,
    border_exit_policy: str,
    topology_variant: str = "v1",
    zone_rules: str = "v1",
    policy: str = "zone_transition",
) -> str:
    """Omit frames only for a full-video preview before decoding."""
    t_var = (topology_variant or "").strip().lower() if isinstance(topology_variant, str) else ""
    if t_var not in TOPOLOGY_VARIANTS:
        raise ValueError(
            f"Unsupported topology_variant {topology_variant!r}; expected one of {TOPOLOGY_VARIANTS}"
        )
    validate_policy_zone_rules(policy, zone_rules)
    fields = [f"video={Path(video_name).name}"]
    if decoded_frames is not None:
        fields.append(f"frames=1..{int(decoded_frames)}")
    fields.extend([f"eval_mode={eval_mode}", f"border_exit_policy={border_exit_policy}"])
    if t_var != "v1":
        fields.append(f"topology_variant={t_var}")
    if zone_rules != "v1":
        fields.append(f"zone_rules={zone_rules}")
    if policy != "zone_transition":
        fields.append(f"policy={policy}")
    return f"moi_eval({', '.join(fields)})"


def _non_frame_protocol(tag: str) -> dict[str, str]:
    """Older fingerprints omit the default geometry, rules and counting policy."""
    fields = {}
    for part in re.split(r",\s*(?=\w+=)", tag.removeprefix("moi_eval(").removesuffix(")")):
        key, separator, value = part.partition("=")
        if not separator or key in fields:
            raise ValueError(f"Protocol conflict: invalid MOI tag {tag!r}")
        fields[key] = value
    fields.pop("frames", None)
    fields.setdefault("topology_variant", "v1")
    fields.setdefault("zone_rules", "v1")
    fields.setdefault("policy", "zone_transition")
    return fields


def merge_and_guard_ablation_notes(
    existing_row: dict[str, str] | None,
    user_notes: str | None,
    protocol_tag: str,
    *,
    preview_without_frames: bool = False,
) -> str:
    """Preserve human notes, append protocol_tag, and block overwriting existing score under a different protocol."""
    existing_human = ""
    if existing_row is not None:
        existing_score = (existing_row.get("moi_error_pct") or "").strip()
        raw_existing_notes = (existing_row.get("notes") or "").strip()
        prior_tags = PROTOCOL_TAG_RE.findall(raw_existing_notes)
        if preview_without_frames:
            requested = _non_frame_protocol(protocol_tag)
            conflict = any(_non_frame_protocol(tag) != requested for tag in prior_tags)
        else:
            conflict = any(tag != protocol_tag for tag in prior_tags)
        if conflict or (existing_score and not prior_tags):
            raise ValueError(
                f"Protocol conflict on exp_id={existing_row.get('exp_id')!r}: existing row has "
                f"moi_error_pct={existing_score!r} ({raw_existing_notes or 'untagged protocol'}), "
                f"which differs from {protocol_tag}. Use a distinct --exp-id or --ablation-csv "
                "to avoid overwriting scores across different protocols."
            )
        cleaned = PROTOCOL_TAG_RE.sub("", raw_existing_notes)
        parts_cleaned = [p.strip() for p in cleaned.split("|") if p.strip()]
        existing_human = " | ".join(parts_cleaned)

    segments: list[str] = []
    if existing_human:
        segments.append(existing_human)
    new_human = (user_notes or "").strip()
    if new_human and new_human not in segments:
        segments.append(new_human)
    segments.append(protocol_tag)
    return " | ".join(segments)


def build_evaluated_events(
    official_events: list[dict],
    full_track_obs: dict[int, list[tuple]],
    roi: np.ndarray,
    fps: float,
    frame_budget: int,
    *,
    eval_mode: str = "roi_exit",
    border_exit_policy: str = "verified_border",
    source_size: tuple[int, int] = DEFAULT_SOURCE_SIZE,
    effective_max_seconds: float | None = None,
    half_open_duration: bool = True,
) -> tuple[list[dict], dict[tuple[int, str], int], dict[tuple[int, str], int], dict[str, int]]:
    """Evaluate state-machine-confirmed MOI tracks under active mode/policy AND pure-observed reference.

    Returns:
      (event_records, active_pred_counts, observed_only_pred_counts, four_category_evidence_counts)
    """
    mode = (eval_mode or "roi_exit").strip().lower()
    if mode not in ("roi_exit", "confirm"):
        raise ValueError(f"Unsupported eval_mode {eval_mode!r}; expected 'roi_exit' or 'confirm'")
    b_policy = (border_exit_policy or "verified_border").strip().lower()
    if b_policy not in BORDER_POLICIES:
        raise ValueError(
            f"Unsupported border_exit_policy {border_exit_policy!r}; expected one of {BORDER_POLICIES}"
        )

    records: list[dict] = []
    active_counts: Counter[tuple[int, str]] = Counter()
    observed_only_counts: Counter[tuple[int, str]] = Counter()
    evidence_counts: dict[str, int] = {cat: 0 for cat in EVIDENCE_CATEGORIES}

    for ev in official_events:
        tid = int(ev["track_id"])
        moi_id = int(ev["moi_id"])
        v_cls = normalize_vehicle_class(ev["vehicle_class"])
        movement = str(ev.get("movement", ""))
        confirm_f0 = int(ev["event_frame"])
        confirm_f1 = confirm_f0 + 1
        confirm_ts = round(confirm_f0 / float(fps), 3)

        exit_info = resolve_track_roi_exit(
            full_track_obs.get(tid, []),
            roi,
            fps,
            window_frames=frame_budget,
            source_size=source_size,
        )
        exit_status = exit_info["roi_exit_status"]
        if exit_status in evidence_counts:
            evidence_counts[exit_status] += 1
        exit_f0 = exit_info["roi_exit_frame_0based"]

        valid_exit_time = (
            exit_f0 is not None
            and bool(exit_info["in_window"])
            and (
                not (effective_max_seconds is not None and half_open_duration)
                or (exit_f0 / float(fps)) < float(effective_max_seconds) - 1e-9
            )
        )
        counted_observed_only = bool(valid_exit_time and exit_status == "observed_roi_exit")
        if counted_observed_only:
            observed_only_counts[(moi_id, v_cls)] += 1

        if mode == "roi_exit":
            if b_policy == "observed_only":
                counted = counted_observed_only
            else:
                counted = bool(
                    valid_exit_time
                    and exit_status in ("observed_roi_exit", "inferred_border_roi_exit")
                )
        else:
            # 'confirm' mode is unaffected by border_exit_policy
            in_time = 0 <= confirm_f0 < int(frame_budget)
            if in_time and effective_max_seconds is not None and half_open_duration:
                if (confirm_f0 / float(fps)) >= float(effective_max_seconds) - 1e-9:
                    in_time = False
            counted = bool(in_time)

        if counted:
            active_counts[(moi_id, v_cls)] += 1

        records.append(
            {
                "track_id": tid,
                "moi_id": moi_id,
                "movement": movement,
                "vehicle_class": v_cls,
                "state_machine_completion": ev.get("completion"),
                "confirm_frame_0based": confirm_f0,
                "confirm_frame_1based": confirm_f1,
                "confirm_time_s": confirm_ts,
                "roi_exit_status": exit_status,
                "roi_exit_frame_0based": exit_f0,
                "roi_exit_frame_1based": exit_info["roi_exit_frame_1based"],
                "roi_exit_time_s": exit_info["roi_exit_time_s"],
                "last_visible_frame_0based": exit_info["last_visible_frame_0based"],
                "last_visible_frame_1based": exit_info["last_visible_frame_1based"],
                "first_missing_frame_0based": exit_info["first_missing_frame_0based"],
                "first_missing_frame_1based": exit_info["first_missing_frame_1based"],
                "exit_is_inferred": exit_info["exit_is_inferred"],
                "border_side": exit_info["border_side"],
                "border_box_distance_px": exit_info["border_box_distance_px"],
                "roi_border_distance_px": exit_info["roi_border_distance_px"],
                "counted_in_eval_mode": counted,
                "counted_in_observed_only": counted_observed_only,
            }
        )

    return records, dict(active_counts), dict(observed_only_counts), evidence_counts


def evaluate_moi_ablation(
    video: str | Path,
    *,
    weights: str | Path | None = None,
    tracker_preset: str = "baseline",
    eval_mode: str = "roi_exit",
    border_exit_policy: str = "verified_border",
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
    topology_variant: str = "v1",
    zone_rules: str = "v1",
    policy: str = "zone_transition",
    output_json: str | Path | None = None,
) -> dict:
    """Run live detector + ByteTrack + MOI state machine and score with strict provenance/window checks."""
    validate_policy_zone_rules(policy, zone_rules)
    mode = (eval_mode or "roi_exit").strip().lower()
    if mode not in ("roi_exit", "confirm"):
        raise ValueError(f"Unsupported --eval-mode {eval_mode!r}; expected 'roi_exit' or 'confirm'")
    b_policy = (border_exit_policy or "verified_border").strip().lower()
    if b_policy not in BORDER_POLICIES:
        raise ValueError(
            f"Unsupported --border-exit-policy {border_exit_policy!r}; expected one of {BORDER_POLICIES}"
        )
    t_variant = (
        topology_variant.strip().lower() if isinstance(topology_variant, str) else ""
    )
    if t_variant not in TOPOLOGY_VARIANTS:
        raise ValueError(
            f"Unsupported --topology-variant {topology_variant!r}; expected one of {TOPOLOGY_VARIANTS}"
        )

    video_path = project_path(video)
    target_csv = enforce_split_isolation(
        video_path,
        split=split,
        allow_holdout=allow_holdout,
        ablation_csv=ablation_csv,
    )
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError(f"--max-seconds must be > 0, got {max_seconds}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    full_track_obs: dict[int, list[tuple]] = defaultdict(list)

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
            video_path,
            raw_w / raw_h,
            camera=camera,
            topology_variant=t_variant,
        )
        recognized_cam = int(rec["camera"])

        gt_info = None
        effective_max_sec = max_seconds if (max_seconds is not None and max_seconds > 0) else None
        window_source = "explicit" if effective_max_sec is not None else None
        bound_max_frames = None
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
            bound_max_frames = gt_info["bound_max_frames"]

        req_frames = required_window_frames(
            fps, effective_max_sec, window_source, bound_max_frames
        )
        frame_budget = target_frame_budget(
            nominal_frames, fps, effective_max_sec, window_source, bound_max_frames
        )
        half_open_duration = window_source in ("explicit", "duration_col", None)

        # For full videos the exact window is known only after decoding.
        if exp_id:
            preview_tag = format_moi_protocol_tag(
                video_path.name, req_frames, mode, b_policy,
                topology_variant=t_variant, zone_rules=zone_rules, policy=policy,
            )
            merge_and_guard_ablation_notes(
                get_ablation_row(exp_id, target_csv), notes, preview_tag,
                preview_without_frames=req_frames is None,
            )

        register_custom_modules()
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
            zone_rules=zone_rules,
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
            fh, fw = frame.shape[:2]
            dets = detector.detect(frame, conf=det_conf)
            tracks = update_bytetrack(byte_tracker, dets, frame)

            if tracks is not None and len(tracks):
                for row in np.asarray(tracks, dtype=float):
                    x1, y1, x2, y2, tid_f, conf_f, cls_f = row[:7]
                    if not np.isfinite([x1, y1, x2, y2, tid_f, conf_f, cls_f]).all():
                        continue
                    if int(cls_f) not in VEHICLE_IDS:
                        continue
                    nb = np.clip([x1 / fw, y1 / fh, x2 / fw, y2 / fh], 0.0, 1.0)
                    if nb[2] <= nb[0] or nb[3] <= nb[1]:
                        continue
                    in_roi = bool(overlap(nb, roi))
                    full_track_obs[int(tid_f)].append(
                        (
                            decoded,
                            float(nb[0]),
                            float(nb[1]),
                            float(nb[2]),
                            float(nb[3]),
                            in_roi,
                        )
                    )

            counter.update(tracks, frame.shape)
            decoded += 1
        counter.finish()
        accel.synchronize()
        elapsed_s = time.perf_counter() - t0
    finally:
        cap.release()

    if decoded == 0:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")
    if req_frames is not None and decoded != req_frames:
        raise ValueError(
            f"Decoded frame count insufficient for evaluation window on {video_path.name}: "
            f"decoded {decoded} frames, but required {req_frames} frames "
            f"(max_seconds={effective_max_sec}, nominal_frames={nominal_frames})"
        )

    official_events = [
        e
        for e in counter.events
        if e.get("event_scope") != "auxiliary" and e.get("moi_id") is not None
    ]
    event_records, pred_counts, obs_only_counts, evidence_counts = build_evaluated_events(
        official_events,
        full_track_obs,
        roi,
        fps,
        decoded,
        eval_mode=mode,
        border_exit_policy=b_policy,
        source_size=(raw_w, raw_h),
        effective_max_seconds=effective_max_sec,
        half_open_duration=half_open_duration,
    )

    error_metrics = None
    observed_only_error_metrics = None
    moi_error_pct = None
    moi_error_observed_only_pct = None
    if gt_info is not None:
        error_metrics = compute_moi_error_metrics(pred_counts, gt_info["counts"])
        observed_only_error_metrics = compute_moi_error_metrics(
            obs_only_counts, gt_info["counts"]
        )
        moi_error_pct = error_metrics["moi_error_pct"]
        moi_error_observed_only_pct = observed_only_error_metrics["moi_error_pct"]
        error_metrics["moi_error_observed_only_pct"] = moi_error_observed_only_pct

    protocol_tag = format_moi_protocol_tag(
        video_path.name, decoded, mode, b_policy,
        topology_variant=t_variant, zone_rules=zone_rules, policy=policy,
    )
    merged_notes = merge_and_guard_ablation_notes(
        get_ablation_row(exp_id, target_csv) if exp_id else None,
        notes,
        protocol_tag,
    )

    csv_row = None
    if exp_id:
        csv_row = upsert_ablation_row(
            exp_id,
            csv_path=target_csv,
            model_name=model_name or detector.name,
            imgsz=accel.config.imgsz,
            moi_error_pct=moi_error_pct,
            notes=merged_notes,
        )

    report = portable_data(
        {
            "video": str(video_path),
            "video_name": video_path.name,
            "camera": recognized_cam,
            "topology_variant": t_variant,
            **({"zone_rules": zone_rules} if zone_rules != "v1" else {}),
            "split": split,
            "eval_mode": mode,
            "border_exit_policy": b_policy,
            "border_exit_policy_effective": mode == "roi_exit",
            "window_definition": (
                f"[0.0, {effective_max_sec})s (1-based source frames 1..{decoded}; 0-based 0..{decoded - 1})"
                if effective_max_sec is not None
                else f"full decoded frames 1..{decoded}"
            ),
            "source_size": [raw_w, raw_h],
            "border_tolerances_px": {
                "border_box_tol_px": BORDER_BOX_TOL_PX,
                "roi_border_coincidence_tol_px": ROI_BORDER_COINCIDENCE_TOL_PX,
                "min_outward_motion_px": MIN_OUTWARD_MOTION_PX,
            },
            "weights": str(resolved_weights),
            "tracker_preset": tcfg["preset"],
            "det_conf": det_conf,
            "fps": fps,
            "nominal_frames": nominal_frames,
            "effective_max_seconds": effective_max_sec,
            "frame_budget": frame_budget,
            "decoded_frames": decoded,
            "elapsed_seconds": round(elapsed_s, 3),
            "state_machine_confirm_total": len(official_events),
            "official_moi_pred_total": int(sum(pred_counts.values())),
            "observed_only_pred_total": int(sum(obs_only_counts.values())),
            "evidence_counts": dict(evidence_counts),
            "roi_exit_status_summary": dict(evidence_counts),
            "moi_error_pct": moi_error_pct,
            "moi_error_observed_only_pct": moi_error_observed_only_pct,
            "notes": merged_notes,
            "gt_provenance": (
                {
                    "bound_video": gt_info["bound_video"],
                    "bound_max_frames": gt_info["bound_max_frames"],
                    "bound_duration_sec": gt_info["bound_duration_sec"],
                    "is_cam5_official_example": gt_info["is_cam5_official_example"],
                    "provenance_note": gt_info["provenance_note"],
                }
                if gt_info is not None
                else None
            ),
            "pred_by_moi_class": {
                f"{m}_{c}": n for (m, c), n in sorted(pred_counts.items())
            },
            "observed_only_pred_by_moi_class": {
                f"{m}_{c}": n for (m, c), n in sorted(obs_only_counts.items())
            },
            "events": event_records,
            "error_metrics": error_metrics,
            "observed_only_error_metrics": observed_only_error_metrics,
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


def format_terminal_summary(report: dict) -> str:
    """Human-readable terminal summary line highlighting 4 evidence counts and dual MOI errors."""
    ev = report["evidence_counts"]
    err = report["moi_error_pct"]
    obs_err = report["moi_error_observed_only_pct"]
    err_txt = f"{err:.2f}%" if err is not None else "N/A"
    obs_txt = f"{obs_err:.2f}%" if obs_err is not None else "N/A"
    return (
        f"[MOI Eval Summary] video={report['video_name']} | frames=1..{report['decoded_frames']} | "
        f"mode={report['eval_mode']} (border_policy={report['border_exit_policy']}) | "
        f"evidence={{observed_roi_exit: {ev['observed_roi_exit']}, "
        f"inferred_border_roi_exit: {ev['inferred_border_roi_exit']}, "
        f"in_transit_at_cutoff: {ev['in_transit_at_cutoff']}, "
        f"lost_inside_roi: {ev['lost_inside_roi']}}} | "
        f"moi_error_pct={err_txt} | moi_error_observed_only_pct={obs_txt}"
    )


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
    p.add_argument(
        "--eval-mode",
        choices=["roi_exit", "confirm"],
        default="roi_exit",
        help="Evaluation trigger: 'roi_exit' (actual ROI exit frame in [0, max_seconds), default) or 'confirm'",
    )
    p.add_argument(
        "--border-exit-policy",
        choices=list(BORDER_POLICIES),
        default="verified_border",
        help="Border exit policy in roi_exit mode: 'verified_border' (default) or 'observed_only'",
    )
    p.add_argument("--gt-csv", help="Official event CSV or summary MOI counting GT CSV")
    p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Half-open window [0, N) seconds (validated against GT bound window when GT is supplied)",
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
    p.add_argument("--notes", help="Optional human notes (preserved alongside auto protocol tag)")
    p.add_argument(
        "--ablation-csv",
        help="Optional target ablation CSV (defaults to ablation_val.csv for val, ablation_summary.csv for holdout)",
    )
    p.add_argument("--device", default="auto", help="Inference device (default: auto)")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    p.add_argument("--camera", type=int, help="Optional explicit camera ID (1..20)")
    p.add_argument(
        "--topology-variant",
        choices=list(TOPOLOGY_VARIANTS),
        default="v1",
        help="Road-arm topology geometry variant: 'v1' (default) or 'v2'",
    )
    p.add_argument(
        "--zone-rules", choices=ZONE_RULES, default="v1",
        help="Road-arm transition rules, independent of topology geometry",
    )
    p.add_argument("--output-json", help="Optional path to save detailed JSON report")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate_moi_ablation(
        video=args.video,
        weights=args.weights,
        tracker_preset=args.tracker_preset,
        eval_mode=args.eval_mode,
        border_exit_policy=args.border_exit_policy,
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
        topology_variant=args.topology_variant,
        zone_rules=args.zone_rules,
        output_json=args.output_json,
    )
    print(format_terminal_summary(report), flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
