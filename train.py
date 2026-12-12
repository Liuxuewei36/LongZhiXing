"""Train baseline or custom architecture with explicit pretrained weight transfer and COCO-80 vehicle IDs.

Ensures:
1. Custom YAMLs (e.g. configs/yolov8n_slim_bifpn.yaml) explicitly transfer pretrained YOLOv8n backbone,
   neck, and shifted Detect head weights and print matched layer/parameter ratios.
2. Strictly forbids --freeze > 0 on untransferred / randomly initialized weights.
3. Saves Ultralytics' true validation-fitness best.pt (isolated from legacy synthetic operating-point selector).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import yaml

from configs import (
    BASELINE_WEIGHTS,
    SLIM_MODEL_YAML,
    TRAINING_RUNS,
    dataloader_workers,
)
from core.detector import baseline_weights
from core.hardware_accel import HardwareAccelerator
from core.training import TrafficTransferTrainer
from models.custom_modules import (
    build_custom_model,
    collect_custom_branch,
    model_complexity,
    register_custom_modules,
)
from utils.ablation_io import DEFAULT_VAL_ABLATION_CSV, upsert_ablation_row
from utils.dataset_config import runtime_dataset_yaml
from utils.paths import portable_data, project_path


def resolve_yaml_spec(raw_yaml: str | Path) -> str | Path:
    """Resolve local project YAML path, or pass through builtin Ultralytics YAML name (e.g. yolov8n.yaml)."""
    text = str(raw_yaml).strip()
    candidate = project_path(text)
    if candidate.is_file():
        return candidate
    if "/" not in text and "\\" not in text and text.endswith(".yaml"):
        return text
    raise FileNotFoundError(f"Model YAML does not exist: {candidate}")


def resolve_pretrained_spec(raw_pretrained: str | None) -> Path | None:
    """Resolve pretrained .pt path; allow 'none' only when explicitly training from scratch."""
    if raw_pretrained is None:
        return baseline_weights()
    token = str(raw_pretrained).strip()
    if not token or token.lower() in ("none", "false", "null", "scratch"):
        return None
    candidate = project_path(token)
    if candidate.is_file():
        return candidate
    if token == "yolov8n.pt" or candidate.resolve() == BASELINE_WEIGHTS.resolve():
        return baseline_weights()
    raise FileNotFoundError(f"Pretrained checkpoint does not exist: {candidate}")


def validate_coco_vehicle_dataset(dataset_yaml_path: Path) -> dict:
    """Ensure dataset YAML preserves COCO class IDs 2:car, 5:bus, 7:truck."""
    raw = dataset_yaml_path.read_text(encoding="utf-8").lstrip("\ufeff")
    data = yaml.safe_load(raw) or {}
    names = data.get("names", {})
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if any(names.get(i) != name for i, name in {2: "car", 5: "bus", 7: "truck"}.items()):
        raise ValueError(
            f"Dataset {dataset_yaml_path} must use COCO-compatible class IDs (2: car, 5: bus, 7: truck); "
            f"got subset {{2: {names.get(2)!r}, 5: {names.get(5)!r}, 7: {names.get(7)!r}}}"
        )
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=project_path, required=True, help="Dataset YAML (COCO-80 vehicle IDs)")
    parser.add_argument(
        "--yaml",
        default=str(SLIM_MODEL_YAML),
        help="Model architecture YAML (default: configs/yolov8n_slim_bifpn.yaml; accepts yolov8n.yaml)",
    )
    parser.add_argument(
        "--pretrained",
        default="weights/yolov8n.pt",
        help="Pretrained .pt weights for explicit transfer (default: weights/yolov8n.pt; 'none' for scratch)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--freeze",
        type=int,
        default=4,
        help="Number of prefix backbone layers to freeze (default: 4; forbidden without pretrained transfer)",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.002,
        help="Gentle initial fine-tuning learning rate (default: 0.002)",
    )
    parser.add_argument(
        "--pretrained-lr-scale",
        type=float,
        default=0.25,
        help="Relative LR multiplier for pretrained layers when custom branch exists (default: 0.25)",
    )
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability (default: 1.0)")
    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=10,
        help="Disable mosaic in final N epochs for clean box regression (default: 10)",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", type=project_path, default=TRAINING_RUNS)
    parser.add_argument("--name", help="Optional run folder name (defaults to --exp-id or YAML stem)")
    parser.add_argument("--exp-id", help="Optional experiment ID for run naming and ablation_val.csv registration")
    parser.add_argument("--model-name", help="Optional display model_name for ablation CSV")
    parser.add_argument("--notes", help="Optional notes for ablation CSV")
    parser.add_argument(
        "--ablation-csv",
        type=project_path,
        default=DEFAULT_VAL_ABLATION_CSV,
        help="Validation ablation CSV path when --exp-id is supplied (default: reports/ablation_val.csv)",
    )
    parser.add_argument("--exist-ok", action="store_true")
    return parser


def main(argv=None):
    """解析入口参数并执行显式权重迁移、训练及验证集 best.pt 归档。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.data.is_file():
        parser.error(f"Dataset YAML does not exist: {args.data}")
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or args.freeze < 0:
        parser.error("Require epochs>=1, batch>=1, imgsz>=32, freeze>=0")
    if args.lr0 <= 0 or not (0.0 <= args.mosaic <= 1.0) or args.close_mosaic < 0:
        parser.error("Invalid lr0, mosaic, or close_mosaic")

    try:
        validate_coco_vehicle_dataset(args.data)
        yaml_spec = resolve_yaml_spec(args.yaml)
        pretrained_path = resolve_pretrained_spec(args.pretrained)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    register_custom_modules()
    accel = HardwareAccelerator(args.device, args.imgsz)
    model = build_custom_model(
        pretrained=pretrained_path,
        model_yaml=yaml_spec,
        freeze=args.freeze,
        verbose=True,
    )
    complexity = model_complexity(model.model, args.imgsz)
    custom_mods, _ = collect_custom_branch(model.model)
    has_custom = bool(custom_mods)

    class ConfiguredTransferTrainer(TrafficTransferTrainer):
        pretrained_lr_scale = float(args.pretrained_lr_scale)
        freeze_pretrained_bn = float(args.pretrained_lr_scale) <= 0.05

    run_name = args.name or args.exp_id or Path(str(yaml_spec)).stem
    model.train(
        data=str(runtime_dataset_yaml(args.data)),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=accel.config.device,
        workers=dataloader_workers(args.workers),
        amp=accel.config.device.startswith("cuda"),
        seed=42,
        deterministic=True,
        pretrained=bool(pretrained_path is not None),
        freeze=args.freeze if args.freeze > 0 else None,
        lr0=args.lr0,
        cos_lr=True,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        project=str(args.project),
        name=run_name,
        exist_ok=args.exist_ok,
        trainer=ConfiguredTransferTrainer,
    )

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    if not best_pt.is_file():
        if last_pt.is_file():
            best_pt = last_pt
        else:
            raise RuntimeError(f"Training completed without saving best.pt in {save_dir}")

    val_box = getattr(getattr(model.trainer, "validator", None), "metrics", None)
    box_metrics = getattr(val_box, "box", None)
    val_map50 = None
    val_map50_95 = None
    if box_metrics is not None and hasattr(box_metrics, "ap_class_index"):
        cls_ids = [int(c) for c in box_metrics.ap_class_index]
        wanted = [i for i, cid in enumerate(cls_ids) if cid in (2, 5, 7)]
        if wanted:
            val_map50 = float(sum(float(box_metrics.ap50[i]) for i in wanted) / len(wanted))
            val_map50_95 = float(sum(float(box_metrics.ap[i]) for i in wanted) / len(wanted))

    summary = portable_data(
        {
            "exp_id": args.exp_id,
            "yaml": str(yaml_spec),
            "pretrained": str(pretrained_path) if pretrained_path else None,
            "has_custom_branch": has_custom,
            "transfer_summary": getattr(model, "transfer_summary", None),
            "best_weights": str(best_pt),
            "save_dir": str(save_dir),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "freeze": args.freeze,
            "lr0": args.lr0,
            "pretrained_lr_scale": args.pretrained_lr_scale if has_custom else 1.0,
            "mosaic": args.mosaic,
            "close_mosaic": args.close_mosaic,
            "parameters": complexity["parameters"],
            "gflops_conv_linear": complexity["gflops_conv_linear"],
            "val_vehicle_map50": val_map50,
            "val_vehicle_map50_95": val_map50_95,
            "checkpoint_selector": "ultralytics_val_fitness_best_pt",
        }
    )
    (save_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.exp_id:
        upsert_ablation_row(
            args.exp_id,
            csv_path=args.ablation_csv,
            model_name=args.model_name or Path(str(yaml_spec)).stem,
            imgsz=args.imgsz,
            params_m=complexity["parameters"] / 1e6,
            gflops=complexity["gflops_conv_linear"],
            map50=val_map50,
            map50_95=val_map50_95,
            notes=args.notes or f"best={best_pt.as_posix()}",
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
