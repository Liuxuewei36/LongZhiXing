"""Convert VisDrone2019-DET (1-based 8-col raw OR 0-based 5-col YOLO) to COCO-80 vehicle YOLO format.

Strict class mappings (keeping nc=80 COCO IDs 2=car, 5=bus, 7=truck):
  - raw (8-col comma-separated):
      First skip score == 0, object_category == 0 (ignored), width <= 0, height <= 0.
      Map {4 (car): 2, 5 (van): 2, 6 (truck): 7, 9 (bus): 5}; discard all others (incl. 3=bicycle, 8=awning-tricycle).
  - yolo (5-col whitespace-separated 0-based):
      Map {3 (car): 2, 4 (van): 2, 5 (truck): 7, 8 (bus): 5}; discard all others.
  - auto:
      Auto-detects 8-col comma-separated ('raw') vs 5-col normalized whitespace-separated ('yolo');
      raises ValueError on unrecognized or malformed lines.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import sys

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import COCO80_NAMES
from core.evaluation import SMALL_NORM_AREA_THRESHOLD
from utils.paths import portable_data, project_path

RAW_VISDRONE_TO_COCO80 = {
    4: 2,  # car -> car
    5: 2,  # van -> car
    6: 7,  # truck -> truck
    9: 5,  # bus -> bus
}

YOLO_VISDRONE_TO_COCO80 = {
    3: 2,  # car (0-based) -> car
    4: 2,  # van (0-based) -> car
    5: 7,  # truck (0-based) -> truck
    8: 5,  # bus (0-based) -> bus
}

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

DOWNLOAD_GUIDE_TEXT = """VisDrone2019-DET Download & Preparation Guide:
Option A (Ultralytics auto-mirror on GPU machine):
  .venv/bin/python -c "from ultralytics.data.utils import check_det_dataset; check_det_dataset('VisDrone.yaml')"
  .venv/bin/python scripts/prepare_visdrone_vehicle.py --source-dir datasets/VisDrone --input-format auto

Option B (Official VisDrone2019-DET raw zips):
  1. Unpack VisDrone2019-DET-train.zip and VisDrone2019-DET-val.zip into a folder (e.g. data/VisDrone2019-DET_raw/)
     so it contains VisDrone2019-DET-train/{images,annotations} and VisDrone2019-DET-val/{images,annotations}.
  2. Run:
     .venv/bin/python scripts/prepare_visdrone_vehicle.py --source-dir data/VisDrone2019-DET_raw --input-format raw
"""


def detect_line_format(line: str) -> str:
    """Classify a single non-empty annotation line as 'raw' (8-col comma) or 'yolo' (5-col normalized)."""
    stripped = line.strip()
    if not stripped:
        raise ValueError("Cannot detect format of an empty line")
    if "," in stripped:
        parts = [p.strip() for p in stripped.rstrip(",").split(",")]
        if len(parts) != 8:
            raise ValueError(
                f"Unrecognized comma-separated annotation (expected 8 columns, got {len(parts)}): {line!r}"
            )
        try:
            vals = [float(v) for v in parts]
        except ValueError as exc:
            raise ValueError(f"Non-numeric field in 8-column raw VisDrone line: {line!r}") from exc
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite value in 8-column raw VisDrone line: {line!r}")
        return "raw"

    parts = stripped.split()
    if len(parts) != 5:
        raise ValueError(
            f"Unrecognized annotation format (expected 8 comma-separated or 5 whitespace-separated columns, "
            f"got {len(parts)} tokens): {line!r}"
        )
    try:
        cls_float = float(parts[0])
        coords = [float(v) for v in parts[1:]]
    except ValueError as exc:
        raise ValueError(f"Non-numeric field in 5-column YOLO line: {line!r}") from exc
    if not cls_float.is_integer() or int(cls_float) < 0:
        raise ValueError(f"Invalid integer class ID in 5-column YOLO line: {line!r}")
    if not all(math.isfinite(v) and -1e-4 <= v <= 1.0001 for v in coords):
        raise ValueError(
            f"5-column line has non-normalized coordinates outside [0, 1] (cannot treat as YOLO): {line!r}"
        )
    return "yolo"


def convert_annotation_lines(
    lines: list[str],
    *,
    input_format: str = "auto",
    img_size: tuple[int, int] | None = None,
) -> tuple[list[tuple[int, float, float, float, float]], str | None]:
    """Convert annotation lines for one image into (coco_cls, cx, cy, nw, nh) tuples.

    Returns (converted_boxes, resolved_format).
    """
    fmt_choice = (input_format or "auto").strip().lower()
    if fmt_choice not in ("auto", "raw", "yolo"):
        raise ValueError(f"Unsupported input_format {input_format!r}; expected auto/raw/yolo")

    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if not non_empty:
        return [], (None if fmt_choice == "auto" else fmt_choice)

    resolved_fmt = detect_line_format(non_empty[0]) if fmt_choice == "auto" else fmt_choice

    converted: list[tuple[int, float, float, float, float]] = []
    if resolved_fmt == "raw":
        if img_size is None or img_size[0] <= 0 or img_size[1] <= 0:
            raise ValueError("img_size=(img_w, img_h) is required to normalize raw 8-column VisDrone boxes")
        img_w, img_h = float(img_size[0]), float(img_size[1])
        for raw_line in non_empty:
            parts = [p.strip() for p in raw_line.rstrip(",").split(",")]
            if len(parts) != 8:
                raise ValueError(f"Expected 8 columns in raw VisDrone format, got {len(parts)}: {raw_line!r}")
            left, top, width, height = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
            score = int(float(parts[4]))
            category = int(float(parts[5]))
            if score == 0 or category == 0 or width <= 0.0 or height <= 0.0:
                continue
            coco_cls = RAW_VISDRONE_TO_COCO80.get(category)
            if coco_cls is None:
                continue
            x1 = max(0.0, min(img_w, left))
            y1 = max(0.0, min(img_h, top))
            x2 = max(0.0, min(img_w, left + width))
            y2 = max(0.0, min(img_h, top + height))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0.0 or bh <= 0.0:
                continue
            cx = ((x1 + x2) * 0.5) / img_w
            cy = ((y1 + y2) * 0.5) / img_h
            nw = bw / img_w
            nh = bh / img_h
            converted.append((coco_cls, cx, cy, nw, nh))
    else:
        for raw_line in non_empty:
            if "," in raw_line:
                raise ValueError(f"Comma-separated line encountered under 'yolo' format: {raw_line!r}")
            parts = raw_line.split()
            if len(parts) != 5:
                raise ValueError(f"Expected 5 columns in YOLO format, got {len(parts)}: {raw_line!r}")
            cls_float = float(parts[0])
            if not cls_float.is_integer() or int(cls_float) < 0:
                raise ValueError(f"Invalid class ID in YOLO line: {raw_line!r}")
            src_cls = int(cls_float)
            cx, cy, nw, nh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            if not all(math.isfinite(v) for v in (cx, cy, nw, nh)):
                raise ValueError(f"Non-finite coordinate in YOLO line: {raw_line!r}")
            if any(v < -1e-4 or v > 1.0001 for v in (cx, cy, nw, nh)):
                raise ValueError(f"Out-of-range normalized coordinate in YOLO line: {raw_line!r}")
            if nw <= 0.0 or nh <= 0.0:
                continue
            coco_cls = YOLO_VISDRONE_TO_COCO80.get(src_cls)
            if coco_cls is None:
                continue
            cx = min(1.0, max(0.0, cx))
            cy = min(1.0, max(0.0, cy))
            nw = min(1.0, max(0.0, nw))
            nh = min(1.0, max(0.0, nh))
            converted.append((coco_cls, cx, cy, nw, nh))

    return converted, resolved_fmt


def discover_split_dirs(source_dir: Path, split: str) -> tuple[Path, Path]:
    """Locate (images_dir, labels_or_annotations_dir) for 'train' or 'val' across common VisDrone layouts."""
    candidates = [
        # Official unpacked zip layout: VisDrone2019-DET-train/{images,annotations}
        (
            source_dir / f"VisDrone2019-DET-{split}" / "images",
            source_dir / f"VisDrone2019-DET-{split}" / "annotations",
        ),
        (
            source_dir / f"VisDrone2019-DET-{split}" / "images",
            source_dir / f"VisDrone2019-DET-{split}" / "labels",
        ),
        # Ultralytics YOLO layout: images/{train,val} + labels/{train,val} (or annotations/{train,val})
        (source_dir / "images" / split, source_dir / "labels" / split),
        (source_dir / "images" / split, source_dir / "annotations" / split),
        # Split-first layout: {train,val}/images + {train,val}/{annotations,labels}
        (source_dir / split / "images", source_dir / split / "annotations"),
        (source_dir / split / "images", source_dir / split / "labels"),
    ]
    for img_dir, ann_dir in candidates:
        if img_dir.is_dir() and ann_dir.is_dir():
            return img_dir, ann_dir
    raise FileNotFoundError(
        f"Could not locate VisDrone {split!r} images & annotations/labels under {source_dir}"
    )


def _link_or_copy_image(src: Path, dst: Path, copy_images: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if not copy_images:
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def prepare_visdrone_dataset(
    source_dir: str | Path,
    output_dir: str | Path = ROOT / "data" / "visdrone_vehicle",
    *,
    input_format: str = "auto",
    copy_images: bool = False,
) -> dict:
    """Convert train/val splits and write visdrone_vehicle_coco80.yaml with nc=80 COCO IDs."""
    src_root = project_path(source_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(
            f"VisDrone source directory does not exist: {src_root}\n\n{DOWNLOAD_GUIDE_TEXT}"
        )
    out_root = project_path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    split_reports = {}
    detected_formats = set()

    for split in ("train", "val"):
        img_src_dir, ann_src_dir = discover_split_dirs(src_root, split)
        img_dst_dir = out_root / "images" / split
        lbl_dst_dir = out_root / "labels" / split
        img_dst_dir.mkdir(parents=True, exist_ok=True)
        lbl_dst_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted(
            p for p in img_src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not image_files:
            raise RuntimeError(f"No images found in {img_src_dir}")

        class_counts: Counter[int] = Counter()
        small_boxes = 0
        total_boxes = 0
        split_fmt: str | None = None

        for img_path in image_files:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
            ann_path = ann_src_dir / f"{img_path.stem}.txt"
            lines = (
                ann_path.read_text(encoding="utf-8").lstrip("\ufeff").splitlines()
                if ann_path.is_file()
                else []
            )
            effective_fmt = split_fmt if (input_format == "auto" and split_fmt) else input_format
            boxes, resolved = convert_annotation_lines(
                lines, input_format=effective_fmt, img_size=(img_w, img_h)
            )
            if resolved:
                split_fmt = resolved
                detected_formats.add(resolved)

            _link_or_copy_image(img_path, img_dst_dir / img_path.name, copy_images=copy_images)
            label_rows = []
            for coco_cls, cx, cy, nw, nh in boxes:
                label_rows.append(f"{coco_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                class_counts[coco_cls] += 1
                total_boxes += 1
                if (nw * nh) < SMALL_NORM_AREA_THRESHOLD:
                    small_boxes += 1
            (lbl_dst_dir / f"{img_path.stem}.txt").write_text(
                ("\n".join(label_rows) + "\n") if label_rows else "",
                encoding="utf-8",
            )

        split_reports[split] = {
            "format_detected": split_fmt or input_format,
            "images": len(image_files),
            "total_boxes": total_boxes,
            "class_counts": {
                "2_car": int(class_counts[2]),
                "5_bus": int(class_counts[5]),
                "7_truck": int(class_counts[7]),
            },
            "small_boxes": small_boxes,
            "small_ratio": round(small_boxes / max(1, total_boxes), 4),
            "small_pct": round(100.0 * small_boxes / max(1, total_boxes), 2),
        }

    yaml_payload = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "nc": 80,
        "names": {int(k): str(v) for k, v in COCO80_NAMES.items()},
    }
    yaml_path = out_root / "visdrone_vehicle_coco80.yaml"
    yaml_path.write_text(
        yaml.safe_dump(yaml_payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    summary = portable_data(
        {
            "source_dir": str(src_root),
            "output_dir": str(out_root),
            "dataset_yaml": str(yaml_path),
            "input_format_requested": input_format,
            "formats_detected": sorted(detected_formats),
            "small_norm_area_threshold": SMALL_NORM_AREA_THRESHOLD,
            "splits": split_reports,
        }
    )
    (out_root / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", help="Path to unpacked VisDrone2019-DET root directory")
    p.add_argument(
        "--output-dir",
        default="data/visdrone_vehicle",
        help="Destination YOLO dataset folder (default: data/visdrone_vehicle)",
    )
    p.add_argument(
        "--input-format",
        choices=["auto", "raw", "yolo"],
        default="auto",
        help="Input label format: 'raw' (1-based 8-col), 'yolo' (0-based 5-col), or 'auto' (default)",
    )
    p.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy image files instead of creating symlinks",
    )
    p.add_argument(
        "--download-guide",
        action="store_true",
        help="Print offline/mirror download instructions and exit",
    )
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.download_guide:
        print(DOWNLOAD_GUIDE_TEXT, flush=True)
        return 0
    if not args.source_dir:
        parser.error("--source-dir is required (or pass --download-guide for instructions)")
    summary = prepare_visdrone_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        input_format=args.input_format,
        copy_images=args.copy_images,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
