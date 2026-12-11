"""统一项目目录、检测阈值与训练并发配置。"""

import platform
from utils.paths import ROOT

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights"
REPORTS = ROOT / "reports"
MODEL_YAML = CONFIGS / "yolov8n_bifpn_cbam.yaml"
BASELINE_WEIGHTS = WEIGHTS / "yolov8n.pt"
CUSTOM_WEIGHTS = WEIGHTS / "bifpn_cbam.pt"
PROVENANCE = WEIGHTS / "provenance"
TRAINING_RUNS = DATA / "training"
EVALUATION_DATA = DATA / "evaluation_textured_v1"
CLASS_NAMES = {2: "轿车", 5: "公交", 7: "货车"}
CLASS_ENGLISH = {2: "car", 5: "bus", 7: "truck"}
CONFIDENCE = 0.25
NMS_IOU = 0.5
MAX_DETECTIONS = 120
UI_REFRESH_SECONDS = 0.25
UI_FRAMES_PER_REFRESH = 6


def dataloader_workers(requested=0):
    """Windows 强制关闭 DataLoader 子进程，其他系统遵循非负请求值。"""
    return 0 if platform.system() == "Windows" else max(0, int(requested))


def checkpoint_metadata_dir(weights):
    """定位归档权重或临时训练权重对应的可复现实验元数据目录。"""
    from pathlib import Path

    path = Path(weights).resolve()
    return PROVENANCE if path == CUSTOM_WEIGHTS else path.parent.parent
