from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import gc
import json
import math
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from core.detector import YOLODetector
from core.evaluation import compute_dataset_small_recall, is_small_gt_box
from core.hardware_accel import HardwareAccelerator
from models.custom_modules import register_custom_modules, model_complexity, collect_custom_branch
from train import validate_coco_vehicle_dataset
from utils.image_io import read_image

import os
import argparse
os.chdir(Path(__file__).resolve().parent)
parser = argparse.ArgumentParser()
parser.add_argument("--val-batch", type=int, choices=(16,8,4), default=16)
args = parser.parse_args()
device = "cuda:0"
expected = 548
data = Path("data/visdrone_vehicle").resolve()
weights = {
    "exp0": Path("weights/yolov8n.pt"),
    "exp1": Path("data/training/exp1/weights/best.pt"),
    "exp2": Path("data/training/exp2/weights/best.pt"),
}
out = Path("reports/visdrone_val_5060.json")
if args.val_batch != 16:
    out = out.with_name(out.stem + f"_b{args.val_batch}.json")
partial = out.with_suffix(".partial.json")
if out.exists() or partial.exists():
    raise FileExistsError(f"Choose a new output path: {out} or {partial}")
if device.startswith("cuda"):
    assert torch.cuda.is_available() and "5060" in torch.cuda.get_device_name(0)
register_custom_modules()
source = data / "visdrone_vehicle_coco80.yaml"
cfg = validate_coco_vehicle_dataset(source)
root = (source.parent / cfg.get("path", ".")).resolve()
assert root == data and (root / cfg["val"]).resolve() == data / "images/val"
assert len(cfg["names"]) == 80 and cfg.get("nc", 80) == 80
cfg["path"] = str(root)
images = sorted(p for p in (data / "images/val").iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
assert len(images) == len({p.stem for p in images}) == expected, len(images)
for path in weights.values():
    assert path.is_file(), path
hashes = {k: sha256(p.read_bytes()).hexdigest() for k, p in weights.items()}
assert len(set(hashes.values())) == len(hashes), "Duplicate model weights"
assert hashes["exp0"] == "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36", "Check baseline SHA256"
labels, missing, counts = {}, [], Counter()
for image in images:
    label = data / "labels/val" / (image.stem + ".txt")
    text = label.read_text(encoding="utf-8") if label.is_file() else ""
    if not label.is_file():
        missing.append(label.name)
    labels[image] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, cx, cy, bw, bh = map(float, line.split())
        assert cls in (2, 5, 7) and 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1, label
        labels[image].append((int(cls), cx, cy, bw, bh))
        counts[int(cls)] += 1
summary = json.loads((data / "conversion_summary.json").read_text(encoding="utf-8"))["splits"]["val"]
assert summary["images"] == expected and summary["total_boxes"] == sum(counts.values())
assert summary["class_counts"] == {"2_car": counts[2], "5_bus": counts[5], "7_truck": counts[7]}
assert all(counts[c] for c in (2, 5, 7)), counts
if missing:
    print("Missing label files treated as empty; verify against source:", missing, flush=True)

val_args = dict(split="val", imgsz=640, batch=args.val_batch, workers=0, device=device,
                half=False, plots=False, save=False, save_json=False, augment=False)
report = dict(device=torch.cuda.get_device_name(0) if device.startswith("cuda") else device,
              torch=str(torch.__version__), cuda=torch.version.cuda, imgsz=640,
              batch=1, half=False, tf32=False, conf=0.25, iou_match=0.5,
              small_area_fraction_lt=0.0025, warmup=10, images=len(images),
              missing_labels=missing, class_counts=dict(counts), val_args=val_args,
              dataset=source.name, dataset_yaml_sha256=sha256(source.read_bytes()).hexdigest(),
              map_classes=[2, 5, 7], gflops_scope="Conv/Linear only, multiply+add=2",
              timed_scope="YOLODetector.detect incl. preprocessing, NMS and CPU return",
              models={})
out.parent.mkdir(exist_ok=True, parents=True)

def snapshot():
    partial.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

def strict_fp32():
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

def release():
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

def speed(path):
    accel = HardwareAccelerator(device, 640)
    accel.config.half = False
    strict_fp32()
    det = YOLODetector(accel, path.resolve(), warmup=False, lane_tiles=False, allow_cpu_fallback=False)
    det.warmup(steps=10, image=read_image(images[0]))
    param = next(det.model.model.parameters())
    assert param.device == torch.device(device) and param.dtype == torch.float32
    assert not det.model.predictor.model.fp16
    rows, small_gt = [], 0
    for image in images:
        frame = read_image(image)
        h, w = frame.shape[:2]
        gt = []
        for cls, cx, cy, bw, bh in labels[image]:
            box = [(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h]
            gt.append([*box, cls])
            small_gt += int(is_small_gt_box(box, (w, h)))
        with accel.measure():
            pred = det.detect(frame, conf=0.25)
        rows.append((pred.astype(np.float32), gt, (w, h)))
    recall = compute_dataset_small_recall(rows, conf_thres=0.25, iou_thres=0.5, class_aware=True)
    timing = accel.summary()
    assert recall is not None and timing["samples"] == len(images)
    return dict(small_gt=small_gt, matched_small=round(recall*small_gt), small_recall=float(recall),
                samples=timing["samples"], mean_ms=timing["mean_ms"], p95_ms=timing["p95_ms"],
                fps=1000/timing["mean_ms"])

# Phase 1: finish all synchronized measurements before running any validation.
for name, path in weights.items():
    row = dict(weights=str(path), sha256=hashes[name], **speed(path))
    report["models"][name] = row
    snapshot()
    print(name, row, flush=True)
    release()
assert len({m["small_gt"] for m in report["models"].values()}) == 1

# Phase 2: use fresh unfused checkpoint instances for the train.py complexity definition.
def validate(name, path, runtime, work):
    strict_fp32()
    assert sha256(path.read_bytes()).hexdigest() == hashes[name], path
    model = YOLO(str(path.resolve()), task="detect")
    assert bool(collect_custom_branch(model.model)[0]) == (name == "exp2"), name
    profile = model_complexity(model.model, 640)
    result = model.val(data=str(runtime), project=str(work), name=name, **val_args)
    box = result.box
    ids = [int(c) for c in box.ap_class_index]
    wanted = [i for i, cid in enumerate(ids) if cid in (2, 5, 7)]
    assert {ids[i] for i in wanted} == {2, 5, 7}, ids
    return dict(params=int(profile["parameters"]), gflops=float(profile["gflops_conv_linear"]),
                map50=sum(float(box.ap50[i]) for i in wanted)/len(wanted),
                map50_95=sum(float(box.ap[i]) for i in wanted)/len(wanted))

with TemporaryDirectory(prefix="lzx_val_") as folder:
    work = Path(folder).resolve()
    runtime = work / source.name
    runtime.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    for name, path in weights.items():
        row = report["models"][name]
        row.update(validate(name, path, runtime, work))
        assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("params", "gflops", "mean_ms", "p95_ms", "fps"))
        assert all(0 <= row[k] <= 1 for k in ("map50", "map50_95", "small_recall"))
        snapshot()
        print(name, row, flush=True)
        release()
with out.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
partial.unlink()
print(out, flush=True)
