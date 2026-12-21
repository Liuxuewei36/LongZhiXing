"""Download a public traffic clip; always provide a deterministic offline fixture.

Synthetic footage is a functional test, never evidence of real-world accuracy.
Its labels are exported separately; the demo detector reads pixels, not labels.
"""

# Support both python -m utils.prepare_demo_data and direct script execution.
if __package__ in (None, ""):
    import sys
    import pathlib

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from utils.paths import ROOT, read_json, portable_data, project_path
from utils.image_io import read_image, write_image
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import time
import zipfile
from collections import Counter
import cv2
import numpy as np
import requests

PUBLIC_URL = "https://media.roboflow.com/supervision/video-examples/vehicles.mp4"
COLORS = {2: (65, 70, 225), 5: (225, 135, 45), 7: (40, 190, 225)}
COCO_LABEL_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
)
COCO_IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/"


def build_real_patch_library(folder=None, per_class=12):
    """按照标注几何和源图片隔离规则构建真实车辆纹理库，不使用预测分数筛选。

    Source-image-disjoint real crops selected ONLY from annotation geometry.

    COCO128 is retained as a small source download, but has too few usable car
    crops. Use official COCO train/val labels and download selected images only.
    No detector is run here; test selection cannot depend on its predictions."""
    folder = project_path(folder) if folder else ROOT / "data" / "source"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / Path("real_patches", "manifest.json")
    if manifest_path.exists():
        cached = read_json(manifest_path)
        if cached.get("version") == 1 and all(
            Path(p["path"]).exists() for p in cached["patches"]
        ):
            return cached
    from ultralytics.utils.downloads import safe_download

    archive = folder / "coco2017labels.zip"
    if not archive.exists() or not zipfile.is_zipfile(archive):
        safe_download(COCO_LABEL_URL, dir=folder, unzip=False, delete=False)
    candidates = {2: [], 5: [], 7: []}

    def overlap(a, b):
        """计算两个轴对齐矩形的相交面积。"""
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )

    with zipfile.ZipFile(archive) as zipped:
        for member in sorted(zipped.namelist()):
            member_path = PurePosixPath(member)
            if (
                "labels" not in member_path.parts
                or member_path.parent.name not in ("train2017", "val2017")
                or member_path.suffix != ".txt"
            ):
                continue
            rows = [
                list(map(float, line.split()))
                for line in zipped.read(member).decode("utf-8").splitlines()
                if line.strip()
            ]
            boxes = [
                [x - w / 2, y - h / 2, x + w / 2, y + h / 2] for c, x, y, w, h in rows
            ]
            for i, (cls, x, y, w, h) in enumerate(rows):
                cls = int(cls)
                if cls not in candidates or not (
                    0.2 <= w <= 0.9 and 0.18 <= h <= 0.9 and 0.5 <= w / h <= 4
                ):
                    continue
                box = boxes[i]
                if min(box[:2]) < 0.015 or max(box[2:]) > 0.985:
                    continue
                context = [
                    box[0] - w * 0.08,
                    box[1] - h * 0.08,
                    box[2] + w * 0.08,
                    box[3] + h * 0.08,
                ]
                if any(
                    int(other[0]) in candidates
                    and j != i
                    and overlap(context, boxes[j]) > 0.03 * other[3] * other[4]
                    for j, other in enumerate(rows)
                ):
                    continue
                candidates[cls].append(
                    {
                        "image_id": PurePosixPath(member).stem,
                        "label_index": i,
                        "source_subset": PurePosixPath(member).parent.name,
                        "class_id": cls,
                        "normalized_box": box,
                    }
                )
    image_dir, patch_dir = folder / "coco_val_images", folder / "real_patches"
    image_dir.mkdir(exist_ok=True)
    patch_dir.mkdir(exist_ok=True)
    patches, used_images, rejected = [], set(), Counter()
    session = requests.Session()
    for cls, rows in candidates.items():
        # Fixed hash order independent of either model's behavior.
        rows.sort(
            key=lambda r: hashlib.sha256(
                ("traffic-v1:" + r["image_id"]).encode("utf-8")
            ).hexdigest()
        )
        selected = 0
        for record in rows:
            image_id = record["image_id"]
            if image_id in used_images:
                continue
            image_path = image_dir / f"{image_id}.jpg"
            if not image_path.exists():
                try:
                    response = session.get(
                        COCO_IMAGE_URL
                        + record["source_subset"]
                        + "/"
                        + image_path.name,
                        timeout=(8, 20),
                    )
                    response.raise_for_status()
                    image_path.write_bytes(response.content)
                except requests.RequestException:
                    rejected["download_error"] += 1
                    continue
            image = read_image(str(image_path))
            if image is None:
                rejected["decode_error"] += 1
                continue
            ih, iw = image.shape[:2]
            box = np.array(record["normalized_box"]) * [iw, ih, iw, ih]
            bw, bh = box[2:] - box[:2]
            if min(bw, bh) < 96 or max(bw, bh) < 160:
                rejected["insufficient_texture_resolution"] += 1
                continue
            left, top = np.maximum(
                0, np.floor(box[:2] - [bw * 0.08, bh * 0.08])
            ).astype(int)
            right, bottom = np.minimum(
                [iw, ih], np.ceil(box[2:] + [bw * 0.08, bh * 0.08])
            ).astype(int)
            crop = image[top:bottom, left:right]
            ch, cw = crop.shape[:2]
            # Feather context border, not the annotated vehicle itself.
            xx = np.minimum(np.arange(cw), np.arange(cw)[::-1])[None, :]
            yy = np.minimum(np.arange(ch), np.arange(ch)[::-1])[:, None]
            alpha = np.minimum(
                np.clip(xx / max(1, bw * 0.045), 0, 1),
                np.clip(yy / max(1, bh * 0.045), 0, 1),
            )
            rgba = np.dstack([crop, (alpha * 255).astype(np.uint8)])
            patch_path = patch_dir / f"{cls}_{image_id}_{record['label_index']}.png"
            write_image(str(patch_path), rgba)
            split = (
                "train"
                if selected < per_class - 6
                else ("val" if selected < per_class - 3 else "test")
            )
            patches.append(
                {
                    **record,
                    "split": split,
                    "path": str(patch_path.resolve()),
                    "source_path": str(image_path.resolve()),
                    "source_url": COCO_IMAGE_URL
                    + record["source_subset"]
                    + "/"
                    + image_path.name,
                    "source_sha256": hashlib.sha256(
                        image_path.read_bytes()
                    ).hexdigest(),
                    "patch_sha256": hashlib.sha256(patch_path.read_bytes()).hexdigest(),
                    "crop_xyxy": [int(left), int(top), int(right), int(bottom)],
                    "box_in_patch": (box - [left, top, left, top]).tolist(),
                }
            )
            used_images.add(image_id)
            selected += 1
            if selected == per_class:
                break
        if selected < per_class:
            raise RuntimeError(
                f"Only {selected}/{per_class} eligible class-{cls} source images. Refusing split leakage."
            )
        print(f"Real patches: class {cls}, {selected} source images", flush=True)
    result = {
        "version": 1,
        "source": "COCO train/val2017, official Ultralytics bounding-box labels",
        "source_labels_url": COCO_LABEL_URL,
        "labels_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "patches": patches,
        "rejections": dict(rejected),
        "source_images_disjoint": True,
        "selection": "Annotation geometry, resolution and no additional vehicle in crop; never prediction-based",
        "limitations": "Some source images are in upstream COCO pretraining data. Source-disjoint only for this fine-tuning experiment, not independent of pretrained weights.",
    }
    manifest_path.write_text(
        json.dumps(portable_data(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def generate_textured_traffic(output, library, split, seed, seconds=12, fps=24):
    """按确定性运动轨迹合成真实纹理视频，并独立导出仿射框与越线真值。

    Paste real RGB textures with exact affine transforms of source GT boxes.

    This controlled fixture covers fully visible vehicles, not occlusion or
    photo-realistic viewpoint synthesis. Appearance is never rotated/stretched.
    Source IDs are disjoint across splits; trajectories and speeds are seeded."""
    output = project_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1280, 720
    rng = np.random.default_rng(seed)
    pools = {
        cls: [
            p
            for p in library["patches"]
            if p["split"] == split and p["class_id"] == cls
        ]
        for cls in (2, 5, 7)
    }
    if any(not pool for pool in pools.values()):
        raise ValueError("Each split must contain car, bus and truck patches")
    yy, xx = np.mgrid[:height, :width]
    asphalt = np.clip(65 + rng.normal(0, 1.4, (height, width)), 0, 255).astype(np.uint8)
    background = np.dstack([asphalt] * 3)
    background[:, :128] = (42, 63, 43)
    background[:, 1152:] = (42, 63, 43)
    for x in [128, 1152]:
        cv2.line(background, (x, 0), (x, height), (220, 220, 220), 3)
    for x in [384, 896]:
        for y in range(0, height, 70):
            cv2.line(background, (x, y), (x, y + 35), (195, 195, 195), 2)
    for x in [636, 644]:
        cv2.line(background, (x, 0), (x, height), (50, 170, 210), 3)
    vehicles, class_use = [], Counter()
    lane_names = ["上行1", "上行2", "下行1", "下行2"]
    for n in range(6):
        for lane in range(4):
            cls = [2, 5, 7][(n + lane) % 3]
            record = pools[cls][class_use[cls] % len(pools[cls])]
            class_use[cls] += 1
            patch = read_image(record["path"], cv2.IMREAD_UNCHANGED)
            box = np.array(record["box_in_patch"])
            bw, bh = box[2:] - box[:2]
            scale = min(float(rng.uniform(185, 205)) / bw, 112 / bh, 1.0)
            ph, pw = patch.shape[:2]
            rw, rh = max(1, round(pw * scale)), max(1, round(ph * scale))
            resized = cv2.resize(patch, (rw, rh), interpolation=cv2.INTER_AREA)
            actual_scale = np.array([rw / pw, rh / ph, rw / pw, rh / ph])
            vehicles.append(
                {
                    "id": len(vehicles) + 1,
                    "lane": lane,
                    "class_id": cls,
                    "record": record,
                    "patch": resized,
                    "box": box * actual_scale,
                    "start": n * 36 + lane * 4,
                    "speed": float(rng.uniform(4.2, 4.6)),
                    "x_jitter": float(rng.uniform(-8, 8)),
                }
            )
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("Cannot create texture-video encoder")
    frames, events, crossed = [], [], set()
    try:
        for index in range(int(seconds * fps)):
            frame = background.copy()
            objects = []
            for v in vehicles:
                if index < v["start"]:
                    continue
                direction = -1 if v["lane"] < 2 else 1
                cy = (620 if direction < 0 else 100) + direction * v["speed"] * (
                    index - v["start"]
                )
                if not 100 <= cy <= 620:
                    continue
                cx = width * (0.2 + 0.2 * v["lane"]) + v["x_jitter"]
                patch, box = v["patch"], v["box"]
                left, top = np.rint(
                    [cx - (box[0] + box[2]) / 2, cy - (box[1] + box[3]) / 2]
                ).astype(int)
                ph, pw = patch.shape[:2]
                if left < 0 or top < 0 or left + pw > width or top + ph > height:
                    raise ValueError(
                        "Fixture geometry must keep complete patches in frame"
                    )
                alpha = patch[:, :, 3:4].astype(np.float32) / 255
                roi = frame[top : top + ph, left : left + pw]
                roi[:] = (patch[:, :, :3] * alpha + roi * (1 - alpha)).astype(np.uint8)
                target_box = box + [left, top, left, top]
                objects.append(
                    {
                        "track_id": v["id"],
                        "class_id": v["class_id"],
                        "lane": lane_names[v["lane"]],
                        "xyxy": target_box.tolist(),
                        "source_image_id": v["record"]["image_id"],
                    }
                )
                old_y = cy - direction * v["speed"]
                if (
                    v["id"] not in crossed
                    and (old_y - height * 0.52) * (cy - height * 0.52) <= 0
                ):
                    crossed.add(v["id"])
                    events.append(
                        {
                            "frame": index,
                            "track_id": v["id"],
                            "lane": lane_names[v["lane"]],
                            "class_id": v["class_id"],
                        }
                    )
            cv2.putText(
                frame,
                "REAL PHOTO PATCHES / CONTROLLED COMPOSITE TEST",
                (15, 25),
                0,
                0.58,
                (230, 230, 230),
                1,
            )
            writer.write(frame)
            frames.append({"frame": index, "objects": objects})
    finally:
        writer.release()
    result = {
        "kind": "real_texture_composite",
        "split": split,
        "seed": seed,
        "fps": fps,
        "width": width,
        "height": height,
        "frames": frames,
        "crossing_events": events,
        "source_image_ids": sorted({v["record"]["image_id"] for v in vehicles}),
        "ground_truth": "Exact affine transformation of source COCO annotated bbox, not detector-generated boxes",
        "protocol": "Fully visible non-overlapping patches; car/bus/truck; no test-set model-based patch selection",
        "limitations": "Controlled composite scenario, not unmodified real-road video; source annotation errors remain possible.",
    }
    output.with_suffix(".json").write_text(
        json.dumps(portable_data(result), ensure_ascii=False), encoding="utf-8"
    )
    return result


def video_info(path):
    """读取视频分辨率、帧率和总帧数，拒绝无法解码的输入。"""
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    result = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    if not ok or result["frames"] < 2 or not result["fps"]:
        raise ValueError(f"Unreadable or empty video: {path}")
    return result


def generate_synthetic(output, seconds=12, fps=24, width=1280, height=720, seed=42):
    """生成带精确标注的几何测试夹具，仅用于功能单元测试。"""
    output = project_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot initialize MP4 encoder")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 2, (height, width, 1))
    background = np.clip(
        np.full((height, width, 3), (47, 56, 47)) + noise, 0, 255
    ).astype(np.uint8)
    cv2.rectangle(
        background, (int(0.1 * width), 0), (int(0.9 * width), height), (62, 64, 66), -1
    )
    for x in [0.1, 0.9]:
        cv2.line(
            background,
            (int(x * width), 0),
            (int(x * width), height),
            (210, 210, 210),
            4,
        )
    for x in [0.3, 0.7]:
        for y in range(-20, height, 90):
            cv2.rectangle(
                background,
                (int(x * width) - 2, y),
                (int(x * width) + 2, y + 45),
                (190, 190, 190),
                -1,
            )
    for x in [0.496, 0.504]:
        cv2.line(
            background, (int(x * width), 0), (int(x * width), height), (70, 180, 215), 3
        )
    for lane, center in enumerate([0.2, 0.4, 0.6, 0.8]):
        direction = -1 if lane < 2 else 1
        for y in [int(height * 0.23), int(height * 0.82)]:
            cv2.arrowedLine(
                background,
                (int(center * width), y - direction * 22),
                (int(center * width), y + direction * 22),
                (130, 130, 130),
                4,
                tipLength=0.35,
            )
    for y in range(30, height, 110):
        for x in [int(0.045 * width), int(0.955 * width)]:
            cv2.circle(background, (x + 4, y + 4), 25, (24, 30, 22), -1)
            cv2.circle(background, (x, y), 22, (45, 86, 51), -1)
    vehicles = []
    for lane in range(4):
        for n in range(6):
            cls = [2, 2, 5, 2, 7, 2][n]
            vehicles.append(
                {
                    "id": lane * 6 + n + 1,
                    "lane": lane,
                    "class_id": cls,
                    "start": n * 34 + lane * 5 + int(rng.integers(-3, 4)),
                    "speed": 4.6 + lane * 0.22 + float(rng.uniform(-0.2, 0.2)),
                }
            )
    labels, events, crossed = [], [], set()
    lane_names = ["上行1", "上行2", "下行1", "下行2"]
    line_y = height * 0.52
    try:
        for frame_id in range(int(seconds * fps)):
            image = background.copy()
            boxes = []
            for v in vehicles:
                lane, cls = v["lane"], v["class_id"]
                direction = -1 if lane < 2 else 1
                start_y = height + 65 if direction == -1 else -65
                cy = start_y + direction * v["speed"] * (frame_id - v["start"])
                cx = width * [0.2, 0.4, 0.6, 0.8][lane] + 8 * np.sin(
                    frame_id / 33 + lane
                )
                bw, bh = {2: (50, 83), 5: (61, 128), 7: (64, 112)}[cls]
                x1, y1, x2, y2 = [
                    int(z) for z in (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
                ]
                if y2 < 0 or y1 >= height:
                    continue
                color = COLORS[cls]
                cv2.rectangle(
                    image, (x1 + 5, y1 + 5), (x2 + 7, y2 + 6), (32, 33, 34), -1
                )
                for xx in [x1 - 3, x2 - 3]:
                    for yy in [y1 + 12, y2 - 23]:
                        cv2.rectangle(
                            image, (xx, yy), (xx + 6, yy + 13), (22, 23, 25), -1
                        )
                cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(
                    image,
                    (x1 + 5, y1 + 5),
                    (x2 - 5, y2 - 5),
                    tuple(min(255, c + 12) for c in color),
                    2,
                )
                for yy in [y1 + 12, y2 - 24]:
                    cv2.rectangle(
                        image, (x1 + 7, yy), (x2 - 7, yy + 12), (55, 59, 62), -1
                    )
                if cls == 7:
                    for yy in range(y1 + 35, y2 - 25, 9):
                        cv2.line(image, (x1 + 7, yy), (x2 - 7, yy), (90, 120, 145), 1)
                if cls == 5:
                    for yy in range(y1 + 33, y2 - 25, 17):
                        cv2.rectangle(
                            image, (x1 + 2, yy), (x1 + 9, yy + 10), (50, 55, 60), -1
                        )
                        cv2.rectangle(
                            image, (x2 - 9, yy), (x2 - 2, yy + 10), (50, 55, 60), -1
                        )
                head_y = y1 + 3 if direction == -1 else y2 - 4
                for xx in [x1 + 5, x2 - 11]:
                    cv2.rectangle(
                        image, (xx, head_y), (xx + 6, head_y + 2), (215, 232, 238), -1
                    )
                boxes.append(
                    {
                        "track_id": v["id"],
                        "class_id": cls,
                        "lane": lane_names[lane],
                        "xyxy": [
                            max(0, x1 - 3),
                            max(0, y1),
                            min(width, x2 + 4),
                            min(height, y2 + 1),
                        ],
                    }
                )
                prev_y = cy - direction * v["speed"]
                if v["id"] not in crossed and (prev_y - line_y) * (cy - line_y) <= 0:
                    crossed.add(v["id"])
                    events.append(
                        {
                            "frame": frame_id,
                            "track_id": v["id"],
                            "lane": lane_names[lane],
                            "class_id": cls,
                        }
                    )
            cv2.putText(
                image,
                "SYNTHETIC / FUNCTIONAL TEST ONLY",
                (20, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (225, 225, 225),
                1,
            )
            writer.write(image)
            labels.append({"frame": frame_id, "objects": boxes})
    finally:
        writer.release()
    metadata = {
        "kind": "synthetic",
        "seed": seed,
        "fps": fps,
        "width": width,
        "height": height,
        "box_convention": "Whole-vehicle geometric extent (body + wheels), before occlusion, excluding shadow; image-clipped half-open xyxy.",
        "frames": labels,
        "crossing_events": events,
        "limitations": "Stylized top-down fixture; does not measure real-world YOLO accuracy.",
    }
    output.with_suffix(".json").write_text(
        json.dumps(portable_data(metadata), ensure_ascii=False), encoding="utf-8"
    )
    return metadata


def prepare(output=None, offline=False, force=False):
    """下载公开视频或提供明确标记的离线几何功能演示。"""
    output = project_path(output) if output else ROOT / "data" / "demo_traffic.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    synthetic = output.parent / "demo_synthetic.mp4"
    if force or not synthetic.exists() or not synthetic.with_suffix(".json").exists():
        generate_synthetic(synthetic)
    manifest = output.parent / "demo_manifest.json"
    if not force and output.exists() and manifest.exists():
        cached = read_json(manifest)
        info = video_info(output)
        if (cached.get("kind") == "synthetic" and offline) or (
            cached.get("kind") == "public_video"
            and min(info["width"], info["height"]) >= 720
        ):
            return cached
    result = {"path": str(output), "synthetic_path": str(synthetic)}
    temp = output.with_suffix(".download.mp4")
    if not offline:
        try:
            started = time.monotonic()
            with requests.get(PUBLIC_URL, stream=True, timeout=(8, 10)) as response:
                response.raise_for_status()
                size = 0
                with temp.open("wb") as file:
                    for chunk in response.iter_content(256 * 1024):
                        size += len(chunk)
                        if size > 100 * 1024 * 1024 or time.monotonic() - started > 45:
                            raise RuntimeError(
                                "Demo download exceeded size/time budget"
                            )
                        file.write(chunk)
            info = video_info(temp)
            if min(info["width"], info["height"]) < 720:
                raise ValueError("Downloaded sample is not HD (minimum dimension <720)")
            temp.replace(output)
            result.update(
                kind="public_video",
                source=PUBLIC_URL,
                video=info,
                calibration_required=True,
                note="Public sample is not guaranteed to match the default four-lane calibration.",
            )
        except (requests.RequestException, OSError, ValueError, RuntimeError) as exc:
            result["download_error"] = str(exc)
        finally:
            temp.unlink(missing_ok=True)
    if result.get("kind") != "public_video":
        shutil.copy2(synthetic, output)
        result.update(
            kind="synthetic", video=video_info(output), calibration_required=False
        )
    result["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest.write_text(
        json.dumps(portable_data(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output", type=project_path)
    parser.add_argument(
        "--legacy-geometric",
        action="store_true",
        help="Explicitly request old geometric unit-test/demo data",
    )
    args = parser.parse_args()
    if args.legacy_geometric:
        result = prepare(args.output, args.offline, args.force)
    else:
        if (
            args.offline
            and not (
                ROOT / Path("data", "source", "real_patches", "manifest.json")
            ).exists()
        ):
            parser.error(
                "Real texture cache is missing; run online once. Geometry is available only with --legacy-geometric."
            )
        library = build_real_patch_library()
        output = args.output or ROOT / Path("data", "demo_textured.mp4")
        labels = generate_textured_traffic(output, library, "test", seed=20261102)
        result = {
            "path": str(output),
            "kind": labels["kind"],
            "frames": len(labels["frames"]),
            "crossing_events": len(labels["crossing_events"]),
            "source_image_ids": labels["source_image_ids"],
        }
    print(json.dumps(portable_data(result), ensure_ascii=False, indent=2))
