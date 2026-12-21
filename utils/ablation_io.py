"""Unified I/O for reports/ablation_summary.csv with frozen 13-column schema and partial upsert."""

from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path
from utils.paths import ROOT, project_path, read_json, strip_bom_headers

ABLATION_COLUMNS = (
    "exp_id",
    "model_name",
    "imgsz",
    "params_m",
    "gflops",
    "map50",
    "map50_95",
    "small_recall",
    "moi_error_pct",
    "bench_device",
    "fps_pt",
    "fps_onnx",
    "notes",
)
ABLATION_COLUMN_SET = frozenset(ABLATION_COLUMNS)
DEFAULT_ABLATION_CSV = ROOT / "reports" / "ablation_summary.csv"
DEFAULT_VAL_ABLATION_CSV = ROOT / "reports" / "ablation_val.csv"
EVAL_SPLITS_JSON = ROOT / "configs" / "eval_splits.json"


def is_holdout_video(
    video_path: str | Path, splits_path: str | Path | None = None
) -> bool:
    """判断目标视频是否属于 configs/eval_splits.json 定义的 holdout 盲测集。"""
    target = project_path(video_path).resolve()
    cfg_file = project_path(splits_path) if splits_path is not None else EVAL_SPLITS_JSON
    holdout_cams: set[int] = {5, 15, 20}
    holdout_resolved: set[Path] = set()
    holdout_basenames: set[str] = set()
    if cfg_file.is_file():
        splits = read_json(cfg_file)
        holdout = splits.get("holdout", {})
        holdout_cams = {int(c) for c in holdout.get("aic21_cameras", [5, 15, 20])}
        for entry in holdout.get("videos", []):
            for rel in entry.get("files", []):
                p = project_path(rel).resolve()
                holdout_resolved.add(p)
                holdout_basenames.add(p.name.lower())
    if target in holdout_resolved:
        return True
    name_lower = target.name.lower()
    m = re.fullmatch(r"cam_(\d+)(?:_[a-z0-9_-]+)?\.mp4", name_lower)
    if m and int(m.group(1)) in holdout_cams:
        return True
    if name_lower in holdout_basenames:
        return True
    return False


def enforce_split_isolation(
    video_path: str | Path | None = None,
    *,
    split: str = "val",
    allow_holdout: bool = False,
    ablation_csv: str | Path | None = None,
    splits_path: str | Path | None = None,
) -> Path:
    """强制隔离 val 与 holdout 评测及落表路径，防止盲测集被无意调参或跨表覆盖。"""
    norm_split = (split or "val").strip().lower()
    if norm_split not in ("val", "holdout"):
        raise ValueError(f"Unsupported split {split!r}; expected 'val' or 'holdout'")
    video_is_holdout = (
        is_holdout_video(video_path, splits_path=splits_path)
        if video_path is not None
        else False
    )
    effective_holdout = video_is_holdout or (norm_split == "holdout")
    if effective_holdout and not allow_holdout:
        label = Path(video_path).name if video_path is not None else norm_split
        raise PermissionError(
            f"Holdout protection triggered for {label!r} (belongs to holdout split). "
            "Do NOT tune hyperparameters on holdout data; pass --allow-holdout only for final locked evaluation."
        )
    if ablation_csv is None:
        return DEFAULT_ABLATION_CSV if effective_holdout else DEFAULT_VAL_ABLATION_CSV
    resolved_csv = project_path(ablation_csv).resolve()
    if effective_holdout and resolved_csv == DEFAULT_VAL_ABLATION_CSV.resolve():
        raise ValueError(
            "Refusing to write holdout evaluation metrics into reports/ablation_val.csv; "
            "use reports/ablation_summary.csv to keep val and holdout strictly isolated."
        )
    if not effective_holdout and resolved_csv == DEFAULT_ABLATION_CSV.resolve():
        raise ValueError(
            "Refusing to write val evaluation metrics into holdout reports/ablation_summary.csv; "
            "use reports/ablation_val.csv for validation runs."
        )
    return resolved_csv


def _format_cell(value) -> str | None:
    """Convert non-None scalar to CSV cell text; return None if value should not overwrite."""
    if value is None:
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return str(round(value, 4))
    if isinstance(value, (int, bool)):
        return str(value)
    text = str(value)
    return text


def read_ablation_rows(csv_path: str | Path | None = None) -> list[dict[str, str]]:
    """Read ablation_summary.csv (UTF-8 / UTF-8-BOM safe) into normalized 13-column dicts."""
    target = project_path(csv_path) if csv_path is not None else DEFAULT_ABLATION_CSV
    if not target.is_file():
        return []
    raw = target.read_text(encoding="utf-8").lstrip("\ufeff")
    if not raw.strip():
        return []
    reader = csv.DictReader(io.StringIO(raw))
    if reader.fieldnames:
        reader.fieldnames = strip_bom_headers(reader.fieldnames)
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        cleaned = strip_bom_headers(raw_row)
        exp_id = (cleaned.get("exp_id") or "").strip()
        if not exp_id:
            continue
        row = {col: (cleaned.get(col) or "").strip() for col in ABLATION_COLUMNS}
        row["exp_id"] = exp_id
        rows.append(row)
    return rows


def get_ablation_row(
    exp_id: str, csv_path: str | Path | None = None
) -> dict[str, str] | None:
    """Lookup a single row by exp_id, or return None if absent."""
    key = str(exp_id).strip()
    for row in read_ablation_rows(csv_path):
        if row["exp_id"] == key:
            return row
    return None


def write_ablation_rows(
    rows: list[dict[str, str]], csv_path: str | Path | None = None
) -> Path:
    """Atomically write 13-column ablation summary CSV in UTF-8."""
    target = project_path(csv_path) if csv_path is not None else DEFAULT_ABLATION_CSV
    target.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(ABLATION_COLUMNS),
        lineterminator="\n",
        extrasaction="ignore",
    )
    writer.writeheader()
    for item in rows:
        normalized = {col: (item.get(col) or "") for col in ABLATION_COLUMNS}
        writer.writerow(normalized)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(buffer.getvalue(), encoding="utf-8")
    tmp.replace(target)
    return target


def upsert_ablation_row(
    exp_id: str | None = None,
    updates: dict | None = None,
    *,
    csv_path: str | Path | None = None,
    **kwargs,
) -> dict[str, str]:
    """Idempotently insert or partially update an exp_id row in ablation_summary.csv.

    Only fields explicitly provided with non-None (and finite numeric) values are updated;
    omitted fields or None values never overwrite existing non-empty cells.
    """
    merged = {}
    if updates is not None:
        merged.update(strip_bom_headers(dict(updates)))
    if kwargs:
        merged.update(kwargs)

    resolved_id = exp_id if exp_id is not None else merged.pop("exp_id", None)
    if resolved_id is None or not str(resolved_id).strip():
        raise ValueError("exp_id must be a non-empty string")
    resolved_id = str(resolved_id).strip()
    merged.pop("exp_id", None)

    unknown = set(merged) - ABLATION_COLUMN_SET
    if unknown:
        raise KeyError(
            f"Unknown ablation_summary.csv columns: {sorted(unknown)}; "
            f"allowed: {list(ABLATION_COLUMNS)}"
        )

    rows = read_ablation_rows(csv_path)
    target_row = None
    for row in rows:
        if row["exp_id"] == resolved_id:
            target_row = row
            break

    if target_row is None:
        target_row = {col: "" for col in ABLATION_COLUMNS}
        target_row["exp_id"] = resolved_id
        rows.append(target_row)

    for col, raw_val in merged.items():
        formatted = _format_cell(raw_val)
        if formatted is not None:
            target_row[col] = formatted

    write_ablation_rows(rows, csv_path)
    return dict(target_row)
