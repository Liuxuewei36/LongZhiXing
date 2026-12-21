"""Train the custom network; dataset must use COCO class IDs (car=2,bus=5,truck=7)."""

from utils.paths import project_path
import argparse
from configs import TRAINING_RUNS, dataloader_workers
from utils.dataset_config import runtime_dataset_yaml
from core.detector import baseline_weights
from core.hardware_accel import HardwareAccelerator
from models.custom_modules import build_custom_model, register_custom_modules


def main():
    """解析入口参数并执行相应训练、评测或交互界面流程。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=project_path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Dataset YAML does not exist")
    import yaml

    data = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    names = data.get("names", {})
    names = dict(enumerate(names)) if isinstance(names, list) else names
    if any(
        names.get(i) != name for i, name in {2: "car", 5: "bus", 7: "truck"}.items()
    ):
        parser.error("Use COCO-compatible class names/IDs: 2 car, 5 bus, 7 truck")
    register_custom_modules()
    accel = HardwareAccelerator(args.device, args.imgsz)
    model = build_custom_model(baseline_weights())
    model.train(
        data=str(runtime_dataset_yaml(args.data)),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=accel.config.device,
        workers=dataloader_workers(),
        amp=accel.config.device.startswith("cuda"),
        seed=42,
        deterministic=True,
        project=str(TRAINING_RUNS),
        name="bifpn_cbam",
        exist_ok=False,
    )


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
