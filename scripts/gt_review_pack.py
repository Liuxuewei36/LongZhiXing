"""Generate 60s human-review video + CSV pack (cam_4) and compile verified val_counting_gt.csv.

Subcommands:
  1. export  — Protects existing pre-label tables (`events_for_review.csv`) and human drafts
               (`events_reviewed.csv` or human-edited `events_for_review.csv`; `--force` only
               rebuilds untouched machine-generated files, never human drafts). Runs live detector +
               ByteTrack + scene topology over half-open [0, max_seconds) and exports MP4 + CSVs.
  2. compile — Binds exact `video` filename, `max_frames`, and `duration_sec` from sibling
               `review_manifest.json` (or requires explicit `--video <name.mp4>` when manifest is absent),
               strictly validates all rows, and writes `configs/val_counting_gt.csv`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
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
from core.scene_moi import COLORS, overlap, overlay
from core.verified_moi import draw_topology
from models.custom_modules import register_custom_modules
from scripts.eval_moi_ablation import (
    SCENE_LIBRARY_JSON,
    build_evaluated_events,
    infer_camera_from_name,
    resolve_scene_geometry,
    resolve_track_roi_exit,
)
from utils.ablation_io import is_holdout_video
from utils.paths import portable_data, project_path, read_json, strip_bom_headers
from utils.prepare_aic21_dataset import VEHICLE_IDS, new_bytetrack, update_bytetrack

REVIEW_COLUMNS = (
    "review_status",
    "track_id",
    "first_frame_1based",
    "last_frame_1based",
    "pred_confirm_frame_1based",
    "pred_confirm_frame_0based",
    "pred_confirm_time_s",
    "pred_roi_exit_frame_1based",
    "pred_roi_exit_status",
    "manual_roi_exit_frame_1based",
    "pred_moi_id",
    "pred_movement",
    "pred_vehicle_class",
    "final_moi_id",
    "final_vehicle_class",
    "notes",
)

CONFIRMED_STATUSES = frozenset({"confirmed", "keep", "kept", "added", "valid", "ok"})
DROPPED_STATUSES = frozenset(
    {"drop", "dropped", "delete", "deleted", "reject", "rejected", "ignore"}
)
PENDING_STATUSES = frozenset({"", "pending", "todo", "tbd", "?"})

MOVEMENT_SHORT = {"left": "L", "straight": "S", "right": "R"}


def valid_camera_mois(camera: int, scene_library_path: Path = SCENE_LIBRARY_JSON) -> dict[int, str]:
    """Return {moi_id: movement} mapping for a known AIC21 camera (1..20)."""
    scenes = read_json(scene_library_path)["scenes"]
    key = str(int(camera))
    if key not in scenes:
        raise ValueError(f"Camera {camera} not found in {scene_library_path}")
    return {int(r["moi_id"]): str(r["movement"]) for r in scenes[key]["routes"]}


def _strict_review_vehicle_class(raw_val: str) -> str:
    token = (raw_val or "").strip().lower()
    if token in ("car", "1"):
        return "Car"
    if token in ("truck", "2"):
        return "Truck"
    raise ValueError(
        f"Invalid final_vehicle_class {raw_val!r}; expected 'Car' (or '1') / 'Truck' (or '2')"
    )


SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def compute_file_sha256(file_path: Path) -> str:
    """Compute exact UTF-8 SHA-256 hex digest using explicit UTF-8 text read without newline translation."""
    with Path(file_path).open("r", encoding="utf-8", newline="") as fh:
        raw_text = fh.read()
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


def _verify_prelabel_sha256(prelabel_csv: Path, manifest_path: Path) -> tuple[bool, str]:
    """Verify existing events_for_review.csv SHA-256 against events_for_review_sha256 in review_manifest.json."""
    if not manifest_path.is_file():
        return False, f"missing {manifest_path.name}"
    try:
        manifest_data = read_json(manifest_path)
    except Exception as exc:
        return False, f"unreadable {manifest_path.name} ({exc})"
    if not isinstance(manifest_data, dict):
        return False, f"invalid JSON object in {manifest_path.name}"

    recorded_sha = str(manifest_data.get("events_for_review_sha256") or "").strip().lower()
    if not SHA256_HEX_RE.fullmatch(recorded_sha):
        return False, f"{manifest_path.name} lacks original 'events_for_review_sha256'"

    try:
        current_sha = compute_file_sha256(prelabel_csv)
    except (OSError, UnicodeDecodeError) as exc:
        return False, f"cannot read UTF-8 {prelabel_csv.name} ({exc})"

    if current_sha != recorded_sha:
        return (
            False,
            f"SHA-256 mismatch (current={current_sha[:12]}..., manifest={recorded_sha[:12]}...)",
        )
    return True, current_sha


def guard_existing_review_pack(out_dir: Path, *, force: bool = False) -> None:
    """Protect existing pre-label tables and human drafts before exporting a review pack.

    - `events_reviewed.csv`: ALWAYS refuses unconditionally (even with `--force`).
    - Existing `events_for_review.csv`:
      * Without `--force`: refuses and prompts for a different `--output-dir`.
      * With `--force`: verifies current file SHA-256 against `events_for_review_sha256` recorded in
        sibling `review_manifest.json`; allows rebuild ONLY when the recorded hash exists and matches
        byte-for-byte. Any hash mismatch (including editing only `notes` while keeping `pending`) or
        missing original hash in manifest is rejected and requires choosing a different `--output-dir`.
    """
    reviewed_csv = out_dir / "events_reviewed.csv"
    prelabel_csv = out_dir / "events_for_review.csv"
    manifest_path = out_dir / "review_manifest.json"

    if reviewed_csv.exists():
        raise FileExistsError(
            f"Human review draft already exists at {reviewed_csv}. "
            "Refusing to overwrite human work (--force never overwrites events_reviewed.csv); "
            "please choose a different --output-dir."
        )
    if prelabel_csv.exists():
        hash_matches, detail = _verify_prelabel_sha256(prelabel_csv, manifest_path)
        if not hash_matches:
            raise FileExistsError(
                f"Human edits detected or unverified pre-label table at {prelabel_csv} ({detail}). "
                "Refusing to overwrite (--force only rebuilds files matching review_manifest.json "
                "events_for_review_sha256); please choose a different --output-dir."
            )
        if not force:
            raise FileExistsError(
                f"Pre-labeled review table already exists at {prelabel_csv}. "
                "Choose a different --output-dir (or pass --force to rebuild untouched machine-generated files)."
            )


def _format_arm_cheatsheet(topology: dict | None) -> list[str]:
    if not topology or not topology.get("lookup"):
        return []
    by_origin: dict[str, list[str]] = defaultdict(list)
    for (orig, dest), (moi_id, mv) in sorted(
        topology["lookup"].items(), key=lambda item: item[1][0]
    ):
        short = MOVEMENT_SHORT.get(mv, mv[:1].upper())
        by_origin[orig].append(f"->{dest}:M{moi_id}({short})")
    return [f"{orig}: " + " ".join(items) for orig, items in by_origin.items()]


def _draw_review_frame(
    raw_frame: np.ndarray,
    *,
    camera: int,
    frame_idx_0based: int,
    window_frames: int,
    fps: float,
    max_seconds: float,
    roi: np.ndarray,
    routes: list[dict],
    topology: dict | None,
    frame_tracks: list[tuple],
    event_by_tid: dict[int, dict],
    cheatsheet_lines: list[str],
) -> np.ndarray:
    canvas = overlay(raw_frame, roi, routes)
    if topology is not None:
        canvas = draw_topology(canvas, topology)
    h, w = canvas.shape[:2]

    for tid, x1_n, y1_n, x2_n, y2_n, conf, cls_id, in_roi in frame_tracks:
        x1, y1 = int(round(x1_n * w)), int(round(y1_n * h))
        x2, y2 = int(round(x2_n * w)), int(round(y2_n * h))
        v_cls = "Truck" if int(cls_id) == 7 else "Car"
        ev = event_by_tid.get(int(tid))
        roi_tag = "IN_ROI" if in_roi else "OUT_ROI"

        if ev is not None:
            mv = ev["movement"]
            base_col = COLORS.get(mv, (65, 220, 80))
            box_col = (235, 80, 245) if not in_roi else base_col
            short = MOVEMENT_SHORT.get(mv, mv.upper())
            confirmed_now = frame_idx_0based >= int(ev["confirm_frame_0based"])
            moi_tag = (
                f"M{ev['moi_id']}({short})"
                if confirmed_now
                else f"->M{ev['moi_id']}({short})@F{ev['confirm_frame_1based']}"
            )
            label = f"#{tid} {v_cls} | {moi_tag} | {roi_tag}"
            thickness = 3 if not in_roi else 2
        else:
            box_col = (235, 80, 245) if not in_roi else (210, 210, 210)
            label = f"#{tid} {v_cls} | uncounted | {roi_tag}"
            thickness = 2 if not in_roi else 1

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_col, thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        ty_top = max(62, y1 - th - 8)
        cv2.rectangle(
            canvas,
            (max(0, x1), ty_top),
            (min(w - 1, x1 + tw + 8), ty_top + th + 6),
            (15, 20, 30),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (max(2, x1 + 4), ty_top + th + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            box_col,
            1,
            cv2.LINE_AA,
        )

    src_f1 = frame_idx_0based + 1
    ts = frame_idx_0based / float(fps)
    banner_h = 56
    roi_banner = canvas[0:banner_h, 0:w]
    if roi_banner.size > 0:
        dark = np.full_like(roi_banner, (12, 18, 30))
        roi_banner[:] = cv2.addWeighted(roi_banner, 0.22, dark, 0.78, 0)
    cv2.line(canvas, (0, banner_h - 1), (w, banner_h - 1), (0, 230, 255), 1)

    hud_line1 = (
        f"CAM_{camera} GT REVIEW | Source Frame: {src_f1:04d} / {window_frames:04d} "
        f"(1-based; 0-idx={frame_idx_0based:04d}) | Time: {ts:06.3f}s in [0, {max_seconds:.1f}s)"
    )
    hud_line2 = (
        f"Visible Vehicles: {len(frame_tracks)} | "
        f"Mark 1-based frame (1..{window_frames}) when bbox completely leaves yellow ROI (OUT_ROI)"
    )
    cv2.putText(
        canvas, hud_line1, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 250, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas, hud_line2, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (130, 230, 255), 1, cv2.LINE_AA
    )

    if cheatsheet_lines:
        box_w = 340
        box_h = 16 + 20 * len(cheatsheet_lines)
        x0 = max(0, w - box_w - 10)
        y0 = banner_h + 8
        y1_box = min(h, y0 + box_h)
        sub = canvas[y0:y1_box, x0 : min(w, x0 + box_w)]
        if sub.size > 0:
            bg = np.full_like(sub, (14, 22, 36))
            sub[:] = cv2.addWeighted(sub, 0.25, bg, 0.75, 0)
            cv2.rectangle(canvas, (x0, y0), (min(w - 1, x0 + box_w), y1_box - 1), (90, 140, 190), 1)
            for idx, text in enumerate(cheatsheet_lines):
                cv2.putText(
                    canvas,
                    text,
                    (x0 + 8, y0 + 20 + idx * 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (230, 240, 250),
                    1,
                    cv2.LINE_AA,
                )
    return canvas


def _write_events_for_review_csv(
    csv_path: Path,
    rows: list[dict],
    *,
    video_name: str,
    camera: int,
    window_frames: int,
    fps: float,
    max_seconds: float,
    valid_mois: dict[int, str],
) -> Path:
    moi_desc = ", ".join(f"{m}={mv}" for m, mv in sorted(valid_mois.items()))
    comments = [
        f"# CAM_{camera} ({video_name}) Human Review Table — Half-Open Window [0.000, {max_seconds:.3f})s",
        f"# Frame Indexing Convention: ALL *_1based columns use 1-BASED source frames 1..{window_frames} "
        f"(@ {fps:.1f} fps; 0-based index = frame_1based - 1 in 0..{window_frames - 1}; "
        f"frame {window_frames + 1} = {max_seconds:.3f}s is OUTSIDE [0, {max_seconds:.0f})s).",
        f"# Valid MOI IDs for cam_{camera}: {moi_desc} | Valid final_vehicle_class: Car or Truck.",
        "# Tip: You may save your edited copy as `events_reviewed.csv` in the same folder (or edit in-place).",
        "# How to complete review:",
        f"#   1. Confirmed vehicle: fill `manual_roi_exit_frame_1based` (integer 1..{window_frames} when bbox completely leaves yellow ROI),",
        "#      adjust `final_moi_id` / `final_vehicle_class` if needed, and change `review_status` from `pending` to `confirmed`.",
        f"#   2. False positive / duplicate / vehicle still inside ROI at frame {window_frames}: set `review_status` to `drop` (or delete row).",
        f"#   3. Missed vehicle (no track_id): append a new row with `review_status=confirmed`, `track_id` empty, "
        f"`manual_roi_exit_frame_1based` in 1..{window_frames}, `final_moi_id`, and `final_vehicle_class`.",
    ]
    buf = io.StringIO()
    for line in comments:
        buf.write(line + "\n")
    writer = csv.DictWriter(
        buf,
        fieldnames=list(REVIEW_COLUMNS),
        lineterminator="\n",
        extrasaction="ignore",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in REVIEW_COLUMNS})
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    return csv_path


def export_review_pack(
    video: str | Path = ROOT / "data" / "AIC21_Track1_Vehicle_Counting" / "Dataset_A" / "cam_4.mp4",
    *,
    weights: str | Path | None = None,
    tracker_preset: str = "baseline",
    max_seconds: float = 60.0,
    output_dir: str | Path = ROOT / "reports" / "gt_review" / "cam_4_60s",
    device: str = "auto",
    imgsz: int = 640,
    camera: int | None = None,
    allow_holdout: bool = False,
    force: bool = False,
) -> dict:
    """Run [0, max_seconds) detection+tracking+MOI pass and export review MP4 + events_for_review.csv."""
    out_dir = project_path(output_dir)
    guard_existing_review_pack(out_dir, force=force)

    register_custom_modules()
    video_path = project_path(video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")
    if max_seconds <= 0:
        raise ValueError(f"--max-seconds must be > 0, got {max_seconds}")
    if is_holdout_video(video_path) and not allow_holdout:
        raise PermissionError(
            f"Refusing to generate validation GT review pack on holdout video {video_path.name}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        nominal_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Invalid FPS {fps!r} for {video_path}")
        ok, first_raw = cap.read()
        if not ok or first_raw is None:
            raise RuntimeError(f"Cannot decode first frame of {video_path}")
        raw_h, raw_w = first_raw.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        rec, roi, routes, topology = resolve_scene_geometry(
            video_path, raw_w / raw_h, camera=camera
        )
        cam_id = int(rec["camera"])
        valid_mois = valid_camera_mois(cam_id)

        required_frames = max(1, int(round(float(max_seconds) * fps)))
        if nominal_frames > 0 and nominal_frames < required_frames:
            raise ValueError(
                f"Video {video_path.name} has only {nominal_frames} frames, "
                f"insufficient for requested [0, {max_seconds:g})s window ({required_frames} frames @ {fps}fps)"
            )
        window_frames = required_frames

        tcfg = get_tracker_config(tracker_preset)
        det_conf = min(tcfg["det_conf"], tcfg["track_low_thresh"])
        resolved_weights = project_path(weights) if weights else baseline_weights()
        accel = HardwareAccelerator(device, imgsz)
        detector = YOLODetector(accel, resolved_weights, warmup=False, lane_tiles=False)
        byte_tracker = new_bytetrack(
            fps, tcfg["track_high_thresh"], tcfg["track_low_thresh"], preset=tracker_preset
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
            policy="zone_transition",
            lost_grace=grace,
            topology=topology,
        )

        for _ in range(3):
            detector.detect(first_proc, conf=det_conf)
        accel.synchronize()

        per_frame_tracks: list[list[tuple]] = []
        full_track_obs: dict[int, list[tuple]] = defaultdict(list)
        track_classes: dict[int, Counter] = defaultdict(Counter)

        t0 = time.perf_counter()
        decoded = 0
        while decoded < window_frames:
            ok, raw = cap.read()
            if not ok:
                break
            if raw.shape[:2] != (raw_h, raw_w):
                raise RuntimeError("Frame geometry changed within video")
            frame = processing_frame(raw, max_width=1920)
            fh, fw = frame.shape[:2]
            dets = detector.detect(frame, conf=det_conf)
            tracks = update_bytetrack(byte_tracker, dets, frame)

            cur_vis: list[tuple] = []
            if tracks is not None and len(tracks):
                for row in np.asarray(tracks, dtype=float):
                    x1, y1, x2, y2, tid_f, conf_f, cls_f = row[:7]
                    if not np.isfinite([x1, y1, x2, y2, tid_f, conf_f, cls_f]).all():
                        continue
                    cls_i = int(cls_f)
                    if cls_i not in VEHICLE_IDS:
                        continue
                    nb = np.clip([x1 / fw, y1 / fh, x2 / fw, y2 / fh], 0.0, 1.0)
                    if nb[2] <= nb[0] or nb[3] <= nb[1]:
                        continue
                    tid_i = int(tid_f)
                    in_roi = bool(overlap(nb, roi))
                    obs_tuple = (
                        decoded,
                        float(nb[0]),
                        float(nb[1]),
                        float(nb[2]),
                        float(nb[3]),
                        in_roi,
                    )
                    full_track_obs[tid_i].append(obs_tuple)
                    track_classes[tid_i][cls_i] += float(conf_f)
                    cur_vis.append(
                        (
                            tid_i,
                            float(nb[0]),
                            float(nb[1]),
                            float(nb[2]),
                            float(nb[3]),
                            float(conf_f),
                            cls_i,
                            in_roi,
                        )
                    )
            per_frame_tracks.append(cur_vis)
            counter.update(tracks, frame.shape)
            decoded += 1

        counter.finish()
        accel.synchronize()
    finally:
        cap.release()

    if decoded != window_frames:
        raise RuntimeError(
            f"Decoded {decoded} frames from {video_path.name}, fewer than required {window_frames} frames"
        )

    official_events = [
        e
        for e in counter.events
        if e.get("event_scope") != "auxiliary" and e.get("moi_id") is not None
    ]
    evaluated_events, _, _, evidence_counts = build_evaluated_events(
        official_events,
        full_track_obs,
        roi,
        fps,
        decoded,
        eval_mode="roi_exit",
        border_exit_policy="verified_border",
        source_size=(raw_w, raw_h),
        effective_max_seconds=max_seconds,
        half_open_duration=True,
    )
    event_by_tid = {int(e["track_id"]): e for e in evaluated_events}

    review_rows = []
    for ev in sorted(
        evaluated_events, key=lambda item: (item["confirm_frame_1based"], item["track_id"])
    ):
        tid = int(ev["track_id"])
        obs = full_track_obs.get(tid, [])
        first_f1 = (int(obs[0][0]) + 1) if obs else ev["confirm_frame_1based"]
        last_f1 = (int(obs[-1][0]) + 1) if obs else ev["confirm_frame_1based"]
        pred_exit_f1 = ev["roi_exit_frame_1based"]
        exit_status = ev["roi_exit_status"]
        if pred_exit_f1 is not None:
            if ev.get("exit_is_inferred"):
                note_hint = (
                    f"auto_roi_exit_hint=F{pred_exit_f1} (inferred_border_roi_exit on {ev.get('border_side')} edge: "
                    f"last_visible=F{ev['last_visible_frame_1based']}, "
                    f"first_missing=F{ev['first_missing_frame_1based']} [INFERRED])"
                )
            else:
                note_hint = f"auto_roi_exit_hint=F{pred_exit_f1} (observed_roi_exit)"
        elif exit_status == "in_transit_at_cutoff":
            note_hint = f"WARN: still inside ROI at F{decoded} cutoff -> set review_status=drop if not exited"
        else:
            note_hint = (
                f"WARN: {exit_status} (last_visible=F{ev['last_visible_frame_1based'] or last_f1}, "
                f"first_missing=F{ev['first_missing_frame_1based'] or ''}) -> verify in video or drop"
            )

        review_rows.append(
            {
                "review_status": "pending",
                "track_id": tid,
                "first_frame_1based": first_f1,
                "last_frame_1based": last_f1,
                "pred_confirm_frame_1based": ev["confirm_frame_1based"],
                "pred_confirm_frame_0based": ev["confirm_frame_0based"],
                "pred_confirm_time_s": f"{ev['confirm_time_s']:.3f}",
                "pred_roi_exit_frame_1based": pred_exit_f1 if pred_exit_f1 is not None else "",
                "pred_roi_exit_status": exit_status,
                "manual_roi_exit_frame_1based": "",
                "pred_moi_id": ev["moi_id"],
                "pred_movement": ev["movement"],
                "pred_vehicle_class": ev["vehicle_class"],
                "final_moi_id": ev["moi_id"],
                "final_vehicle_class": ev["vehicle_class"],
                "notes": note_hint,
            }
        )

    review_csv_path = out_dir / "events_for_review.csv"
    _write_events_for_review_csv(
        review_csv_path,
        review_rows,
        video_name=video_path.name,
        camera=cam_id,
        window_frames=decoded,
        fps=fps,
        max_seconds=max_seconds,
        valid_mois=valid_mois,
    )

    hint_rows = []
    diag_by_tid = {int(r["track_id"]): r for r in counter.rows()}
    for tid, obs in sorted(full_track_obs.items()):
        if tid in event_by_tid:
            continue
        if not any(bool(o[5]) for o in obs):
            continue
        if len(obs) < 5:
            continue
        exit_info = resolve_track_roi_exit(
            obs, roi, fps, window_frames=decoded, source_size=(raw_w, raw_h)
        )
        top_cls = track_classes[tid].most_common(1)[0][0] if track_classes[tid] else 2
        d_row = diag_by_tid.get(tid, {})
        hint_rows.append(
            {
                "track_id": tid,
                "observations": len(obs),
                "first_frame_1based": int(obs[0][0]) + 1,
                "last_frame_1based": int(obs[-1][0]) + 1,
                "pred_roi_exit_frame_1based": exit_info["roi_exit_frame_1based"] or "",
                "pred_roi_exit_status": exit_info["roi_exit_status"],
                "pred_vehicle_class": "Truck" if top_cls == 7 else "Car",
                "state_machine_status": d_row.get("status", "uncounted"),
                "zone_sequence": d_row.get("zone_sequence", ""),
            }
        )
    hint_csv_path = out_dir / "uncounted_roi_tracks_hint.csv"
    hint_fields = [
        "track_id",
        "observations",
        "first_frame_1based",
        "last_frame_1based",
        "pred_roi_exit_frame_1based",
        "pred_roi_exit_status",
        "pred_vehicle_class",
        "state_machine_status",
        "zone_sequence",
    ]
    h_buf = io.StringIO()
    h_writer = csv.DictWriter(h_buf, fieldnames=hint_fields, lineterminator="\n")
    h_writer.writeheader()
    h_writer.writerows(hint_rows)
    hint_csv_path.write_text(h_buf.getvalue(), encoding="utf-8")

    sec_tag = f"{int(round(max_seconds))}s" if float(max_seconds).is_integer() else f"{max_seconds:g}s"
    mp4_name = f"review_cam_{cam_id}_{sec_tag}.mp4"
    mp4_path = out_dir / mp4_name
    cheatsheet = _format_arm_cheatsheet(topology)

    render_cap = cv2.VideoCapture(str(video_path))
    writer = None
    rendered_frames = 0
    try:
        for idx in range(decoded):
            ok, raw = render_cap.read()
            if not ok or raw is None:
                break
            frame = processing_frame(raw, max_width=1920)
            annotated = _draw_review_frame(
                frame,
                camera=cam_id,
                frame_idx_0based=idx,
                window_frames=decoded,
                fps=fps,
                max_seconds=max_seconds,
                roi=roi,
                routes=routes,
                topology=topology,
                frame_tracks=per_frame_tracks[idx],
                event_by_tid=event_by_tid,
                cheatsheet_lines=cheatsheet,
            )
            if writer is None:
                ah, aw = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (aw, ah)
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot initialize MP4 writer: {mp4_path}")
            writer.write(annotated)
            rendered_frames += 1
    finally:
        render_cap.release()
        if writer is not None:
            writer.release()

    if rendered_frames != decoded:
        raise RuntimeError(
            f"Review MP4 frame mismatch: decoded {decoded} frames in Pass 1, rendered {rendered_frames} in Pass 2"
        )

    review_csv_sha256 = compute_file_sha256(review_csv_path)
    elapsed_total = time.perf_counter() - t0
    manifest = portable_data(
        {
            "camera": cam_id,
            "video_name": video_path.name,
            "source_video": str(video_path),
            "source_size": [raw_w, raw_h],
            "weights": str(resolved_weights),
            "tracker_preset": tcfg["preset"],
            "fps": fps,
            "window_seconds_half_open": [0.0, float(max_seconds)],
            "frame_indexing": {
                "primary_csv_and_hud": "1-based source frames",
                "first_frame_1based": 1,
                "last_frame_1based": decoded,
                "first_frame_0based": 0,
                "last_frame_0based": decoded - 1,
                "last_frame_timestamp_s": round((decoded - 1) / fps, 3),
                "excluded_boundary_frame_1based": decoded + 1,
                "excluded_boundary_timestamp_s": round(decoded / fps, 3),
            },
            "review_video": str(mp4_path),
            "rendered_video_frames": rendered_frames,
            "events_for_review_csv": str(review_csv_path),
            "events_for_review_sha256": review_csv_sha256,
            "uncounted_roi_tracks_hint_csv": str(hint_csv_path),
            "predicted_events_total": len(review_rows),
            "pred_roi_exit_status_summary": dict(evidence_counts),
            "uncounted_roi_tracks_count": len(hint_rows),
            "valid_moi_ids": sorted(valid_mois),
            "elapsed_seconds": round(elapsed_total, 3),
            "compile_command": (
                f".venv/bin/python scripts/gt_review_pack.py compile "
                f"--review-csv {review_csv_path.relative_to(ROOT).as_posix() if review_csv_path.is_relative_to(ROOT) else review_csv_path.as_posix()} "
                f"--output-csv configs/val_counting_gt.csv"
            ),
        }
    )
    manifest_path = out_dir / "review_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def _resolve_compile_provenance(
    csv_path: Path,
    *,
    manifest_path: str | Path | None,
    video: str | None,
    camera: int | None,
    max_frames: int | None,
    duration_sec: float | None,
) -> tuple[str, int, int, float]:
    """Resolve (exact_video_name, camera_id, max_frames, duration_sec) from manifest or explicit args."""
    cand_manifest = (
        project_path(manifest_path)
        if manifest_path is not None
        else (csv_path.parent / "review_manifest.json")
    )
    if manifest_path is not None and not cand_manifest.is_file():
        raise FileNotFoundError(f"Manifest file does not exist: {cand_manifest}")

    if cand_manifest.is_file():
        m = read_json(cand_manifest)
        m_video = Path(str(m.get("video_name") or m["source_video"])).name
        m_cam = int(m["camera"])
        m_frames = int(
            m.get("rendered_video_frames")
            or m.get("frame_indexing", {}).get("last_frame_1based")
        )
        m_dur = float(m["window_seconds_half_open"][1])

        if video is not None and Path(video).name.lower() != m_video.lower():
            raise ValueError(
                f"--video {video!r} disagrees with review_manifest.json source_video {m_video!r}"
            )
        if camera is not None and int(camera) != m_cam:
            raise ValueError(
                f"--camera {camera} disagrees with review_manifest.json camera {m_cam}"
            )
        if max_frames is not None and int(max_frames) != m_frames:
            raise ValueError(
                f"--max-frames {max_frames} disagrees with review_manifest.json frames {m_frames}"
            )
        if duration_sec is not None and abs(float(duration_sec) - m_dur) > 1e-3:
            raise ValueError(
                f"--duration-sec {duration_sec} disagrees with review_manifest.json duration {m_dur}"
            )
        return m_video, m_cam, m_frames, m_dur

    # Manifest is absent -> exact video filename MUST be explicitly supplied!
    if not video or not str(video).strip():
        raise ValueError(
            f"Missing sibling review_manifest.json next to {csv_path.name}; "
            "explicitly provide --video <exact_video_filename.mp4> (e.g. --video cam_4.mp4), "
            "--max-frames, and --duration-sec."
        )
    v_name = Path(str(video).strip()).name
    if not v_name.lower().endswith(".mp4"):
        raise ValueError(
            f"--video must be an exact .mp4 filename (e.g. 'cam_4.mp4'), got {video!r}"
        )
    inferred_cam = infer_camera_from_name(v_name)
    if camera is None:
        if inferred_cam is None:
            raise ValueError(
                f"Cannot infer camera ID from {v_name!r}; provide --camera explicitly"
            )
        resolved_cam = inferred_cam
    else:
        resolved_cam = int(camera)
        if inferred_cam is not None and inferred_cam != resolved_cam:
            raise ValueError(
                f"Video filename {v_name!r} (camera {inferred_cam}) disagrees with --camera {resolved_cam}"
            )

    resolved_frames = 900 if max_frames is None else int(max_frames)
    resolved_dur = 60.0 if duration_sec is None else float(duration_sec)
    if resolved_frames < 1 or resolved_dur <= 0:
        raise ValueError("Require max_frames >= 1 and duration_sec > 0")
    return v_name, resolved_cam, resolved_frames, resolved_dur


def compile_reviewed_gt(
    review_csv: str | Path,
    *,
    manifest: str | Path | None = None,
    video: str | None = None,
    camera: int | None = None,
    max_frames: int | None = None,
    duration_sec: float | None = None,
    output_csv: str | Path = ROOT / "configs" / "val_counting_gt.csv",
    scene_library_path: Path = SCENE_LIBRARY_JSON,
) -> dict:
    """Strictly validate completed review CSV and write provenance-bound configs/val_counting_gt.csv."""
    csv_path = project_path(review_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Review CSV does not exist: {csv_path}")

    resolved_video, resolved_cam, resolved_frames, resolved_dur = _resolve_compile_provenance(
        csv_path,
        manifest_path=manifest,
        video=video,
        camera=camera,
        max_frames=max_frames,
        duration_sec=duration_sec,
    )
    if resolved_frames < 1 or resolved_dur <= 0:
        raise ValueError("Require max_frames >= 1 and duration_sec > 0")

    valid_mois = valid_camera_mois(resolved_cam, scene_library_path=scene_library_path)
    raw_text = csv_path.read_text(encoding="utf-8").lstrip("\ufeff")
    active_lines = [
        (line_no, line)
        for line_no, line in enumerate(raw_text.splitlines(), start=1)
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not active_lines:
        raise ValueError(f"Review CSV contains no header or data rows: {csv_path}")

    line_numbers = [ln for ln, _ in active_lines[1:]]
    csv_body = "\n".join(text for _, text in active_lines)
    reader = csv.DictReader(io.StringIO(csv_body))
    if not reader.fieldnames:
        raise ValueError(f"Review CSV lacks header row: {csv_path}")
    reader.fieldnames = [h.strip() for h in strip_bom_headers(reader.fieldnames)]
    required_cols = {
        "review_status",
        "track_id",
        "manual_roi_exit_frame_1based",
        "final_moi_id",
        "final_vehicle_class",
    }
    missing_cols = required_cols - set(reader.fieldnames)
    if missing_cols:
        raise ValueError(
            f"Review CSV missing required columns {sorted(missing_cols)}; got {reader.fieldnames}"
        )

    pending_errors = []
    seen_track_ids: dict[int, int] = {}
    seen_manual_signatures: dict[tuple, int] = {}
    counts: Counter[tuple[int, str]] = Counter()
    confirmed_records = []
    dropped_count = 0
    manual_added_count = 0

    for idx, raw_row in enumerate(reader):
        line_no = line_numbers[idx] if idx < len(line_numbers) else idx + 2
        row = {k.strip(): (v or "").strip() for k, v in strip_bom_headers(raw_row).items() if k}
        status_raw = row.get("review_status", "").strip().lower()
        tid_raw = row.get("track_id", "").strip()

        if status_raw in PENDING_STATUSES:
            pending_errors.append(
                f"line {line_no} (track_id={tid_raw or 'manual'}, status={status_raw or 'EMPTY'})"
            )
            continue
        if status_raw in DROPPED_STATUSES:
            dropped_count += 1
            continue
        if status_raw not in CONFIRMED_STATUSES:
            raise ValueError(
                f"Line {line_no}: unknown review_status {row.get('review_status')!r}; "
                f"use 'confirmed' (keep) or 'drop' (discard)"
            )

        parsed_tid: int | None = None
        if tid_raw:
            try:
                tid_f = float(tid_raw)
                if not tid_f.is_integer():
                    raise ValueError
                parsed_tid = int(tid_f)
            except ValueError as exc:
                raise ValueError(
                    f"Line {line_no}: invalid integer track_id {tid_raw!r} (leave blank for manual missed vehicle)"
                ) from exc
            if parsed_tid in seen_track_ids:
                raise ValueError(
                    f"Line {line_no}: duplicate confirmed track_id={parsed_tid} "
                    f"(already confirmed on line {seen_track_ids[parsed_tid]})"
                )
            seen_track_ids[parsed_tid] = line_no
        else:
            manual_added_count += 1

        exit_raw = row.get("manual_roi_exit_frame_1based", "").strip()
        if not exit_raw:
            raise ValueError(
                f"Line {line_no} (track_id={tid_raw or 'manual'}): confirmed row requires "
                f"non-empty manual_roi_exit_frame_1based in 1..{resolved_frames}"
            )
        try:
            exit_f = float(exit_raw)
            if not exit_f.is_integer():
                raise ValueError
            exit_frame_1based = int(exit_f)
        except ValueError as exc:
            raise ValueError(
                f"Line {line_no}: manual_roi_exit_frame_1based must be an integer, got {exit_raw!r}"
            ) from exc
        if not (1 <= exit_frame_1based <= resolved_frames):
            raise ValueError(
                f"Line {line_no} (track_id={tid_raw or 'manual'}): manual_roi_exit_frame_1based={exit_frame_1based} "
                f"is outside valid [0, {resolved_dur:g})s 1-based frame window 1..{resolved_frames}"
            )

        moi_raw = row.get("final_moi_id", "").strip()
        if not moi_raw:
            raise ValueError(f"Line {line_no}: confirmed row requires non-empty final_moi_id")
        try:
            moi_f = float(moi_raw)
            if not moi_f.is_integer():
                raise ValueError
            moi_id = int(moi_f)
        except ValueError as exc:
            raise ValueError(f"Line {line_no}: invalid integer final_moi_id {moi_raw!r}") from exc
        if moi_id not in valid_mois:
            raise ValueError(
                f"Line {line_no}: final_moi_id={moi_id} is not valid for cam_{resolved_cam}; "
                f"allowed: {sorted(valid_mois)}"
            )

        v_cls = _strict_review_vehicle_class(row.get("final_vehicle_class", ""))

        if parsed_tid is None:
            sig = (exit_frame_1based, moi_id, v_cls, row.get("notes", "").strip())
            if sig in seen_manual_signatures:
                raise ValueError(
                    f"Line {line_no}: duplicate manual vehicle row identical to line {seen_manual_signatures[sig]} "
                    f"(exit_frame={exit_frame_1based}, moi_id={moi_id}, class={v_cls}); "
                    "remove duplicate or distinguish distinct vehicles in `notes`"
                )
            seen_manual_signatures[sig] = line_no

        counts[(moi_id, v_cls)] += 1
        confirmed_records.append(
            {
                "track_id": parsed_tid,
                "exit_frame_1based": exit_frame_1based,
                "moi_id": moi_id,
                "vehicle_class": v_cls,
            }
        )

    if pending_errors:
        preview = ", ".join(pending_errors[:8])
        more = f" (+{len(pending_errors) - 8} more)" if len(pending_errors) > 8 else ""
        raise ValueError(
            f"Refusing to generate GT CSV: {len(pending_errors)} unresolved pending row(s) remain: "
            f"{preview}{more}"
        )

    out_path = project_path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur_str = str(int(resolved_dur)) if float(resolved_dur).is_integer() else f"{resolved_dur:g}"

    buf = io.StringIO()
    buf.write(
        f"# Verified Validation MOI Counting GT — Bound to video={resolved_video}, "
        f"max_frames={resolved_frames}, duration_sec={dur_str} (1-based frames 1..{resolved_frames}, ROI-exit trigger)\n"
    )
    out_fields = [
        "video",
        "camera",
        "moi_id",
        "vehicle_class",
        "count",
        "max_frames",
        "duration_sec",
        "frame_window_1based",
        "notes",
    ]
    writer = csv.DictWriter(buf, fieldnames=out_fields, lineterminator="\n")
    writer.writeheader()
    for moi_id in sorted(valid_mois):
        mv = valid_mois[moi_id]
        for v_cls in ("Car", "Truck"):
            writer.writerow(
                {
                    "video": resolved_video,
                    "camera": f"cam_{resolved_cam}",
                    "moi_id": moi_id,
                    "vehicle_class": v_cls,
                    "count": int(counts[(moi_id, v_cls)]),
                    "max_frames": resolved_frames,
                    "duration_sec": dur_str,
                    "frame_window_1based": f"1..{resolved_frames}",
                    "notes": f"verified {mv} ({resolved_video} [0,{dur_str})s ROI exit)",
                }
            )

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(buf.getvalue(), encoding="utf-8")
    tmp_path.replace(out_path)

    return portable_data(
        {
            "video": resolved_video,
            "camera": f"cam_{resolved_cam}",
            "review_csv": str(csv_path),
            "output_csv": str(out_path),
            "max_frames": resolved_frames,
            "duration_sec": resolved_dur,
            "frame_window_1based": f"1..{resolved_frames}",
            "confirmed_vehicles_total": len(confirmed_records),
            "manual_added_vehicles": manual_added_count,
            "dropped_rows": dropped_count,
            "counts_by_moi_class": {
                f"{m}_{c}": int(counts[(m, c)])
                for m in sorted(valid_mois)
                for c in ("Car", "Truck")
                if counts[(m, c)] > 0
            },
        }
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Generate 60s annotated review MP4 + events_for_review.csv")
    exp.add_argument(
        "--video",
        default="data/AIC21_Track1_Vehicle_Counting/Dataset_A/cam_4.mp4",
        help="Source validation video (default: Dataset_A/cam_4.mp4)",
    )
    exp.add_argument("--weights", help="Detector .pt/.onnx weights (default: weights/yolov8n.pt)")
    exp.add_argument(
        "--tracker-preset",
        choices=sorted(TRACKER_PRESETS),
        default="baseline",
        help="Tracker preset (default: baseline)",
    )
    exp.add_argument(
        "--max-seconds",
        type=float,
        default=60.0,
        help="Half-open window [0, N) seconds (default: 60.0 -> frames 1..900 @ 15fps)",
    )
    exp.add_argument(
        "--output-dir",
        default="reports/gt_review/cam_4_60s",
        help="Output review folder (default: reports/gt_review/cam_4_60s)",
    )
    exp.add_argument("--device", default="auto", help="Inference device (default: auto)")
    exp.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    exp.add_argument("--camera", type=int, help="Optional explicit camera ID")
    exp.add_argument("--allow-holdout", action="store_true")
    exp.add_argument(
        "--force",
        action="store_true",
        help="Rebuild untouched machine-generated files ONLY (never overwrites events_reviewed.csv or human edits)",
    )

    comp = sub.add_parser(
        "compile",
        help="Validate human-reviewed CSV and generate provenance-bound configs/val_counting_gt.csv",
    )
    comp.add_argument(
        "--review-csv",
        help="Completed review CSV path (defaults to events_reviewed.csv if present, else events_for_review.csv)",
    )
    comp.add_argument("--manifest", help="Optional review_manifest.json path (auto-detected beside --review-csv)")
    comp.add_argument(
        "--video",
        help="Exact video filename (e.g. cam_4.mp4); required when review_manifest.json is absent",
    )
    comp.add_argument("--camera", type=int, default=None, help="Optional camera ID (validated against manifest)")
    comp.add_argument("--max-frames", type=int, default=None, help="Optional max_frames (validated against manifest)")
    comp.add_argument("--duration-sec", type=float, default=None, help="Optional duration_sec (validated against manifest)")
    comp.add_argument(
        "--output-csv",
        default="configs/val_counting_gt.csv",
        help="Destination verified validation GT CSV (default: configs/val_counting_gt.csv)",
    )
    return p


def _default_review_csv_path() -> Path:
    default_dir = ROOT / "reports" / "gt_review" / "cam_4_60s"
    reviewed = default_dir / "events_reviewed.csv"
    return reviewed if reviewed.is_file() else (default_dir / "events_for_review.csv")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "export":
        result = export_review_pack(
            video=args.video,
            weights=args.weights,
            tracker_preset=args.tracker_preset,
            max_seconds=args.max_seconds,
            output_dir=args.output_dir,
            device=args.device,
            imgsz=args.imgsz,
            camera=args.camera,
            allow_holdout=args.allow_holdout,
            force=args.force,
        )
    else:
        target_review = args.review_csv if args.review_csv else _default_review_csv_path()
        result = compile_reviewed_gt(
            review_csv=target_review,
            manifest=args.manifest,
            video=args.video,
            camera=args.camera,
            max_frames=args.max_frames,
            duration_sec=args.duration_sec,
            output_csv=args.output_csv,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
