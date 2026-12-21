"""统一项目目录、检测阈值与训练并发配置。"""

import platform
from utils.paths import ROOT

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights"
REPORTS = ROOT / "reports"
MODEL_YAML = CONFIGS / "yolov8n_bifpn_cbam.yaml"
SLIM_MODEL_YAML = CONFIGS / "yolov8n_slim_bifpn.yaml"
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

TRACKER_PRESETS = {
    "baseline": {
        "det_conf": CONFIDENCE,
        "track_high_thresh": CONFIDENCE,
        "track_low_thresh": 0.10,
        "new_track_thresh": CONFIDENCE,
        "track_buffer": 30,
        "match_thresh": 0.80,
        "fuse_score": True,
    },
    "tuned": {
        "det_conf": 0.08,
        "track_high_thresh": 0.20,
        "track_low_thresh": 0.08,
        "new_track_thresh": 0.20,
        "track_buffer": 30,
        "match_thresh": 0.80,
        "fuse_score": True,
    },
}

COCO80_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}


def get_tracker_config(preset="baseline", overrides=None):
    """获取集中式 ByteTrack 与检测置信度底线配置副本，支持局部覆盖与合法性校验。"""
    key = (preset or "baseline").strip().lower() if isinstance(preset, str) else ""
    if key not in TRACKER_PRESETS:
        raise ValueError(
            f"Unknown tracker preset {preset!r}; available: {sorted(TRACKER_PRESETS)}"
        )
    cfg = dict(TRACKER_PRESETS[key])
    if overrides:
        unknown = set(overrides) - set(cfg)
        if unknown:
            raise KeyError(
                f"Unknown tracker override keys: {sorted(unknown)}; allowed: {sorted(cfg)}"
            )
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
    cfg["det_conf"] = float(cfg["det_conf"])
    cfg["track_high_thresh"] = float(cfg["track_high_thresh"])
    cfg["track_low_thresh"] = float(cfg["track_low_thresh"])
    cfg["new_track_thresh"] = float(cfg["new_track_thresh"])
    cfg["track_buffer"] = int(cfg["track_buffer"])
    cfg["match_thresh"] = float(cfg["match_thresh"])
    cfg["fuse_score"] = bool(cfg["fuse_score"])
    if not (0.0 < cfg["det_conf"] <= 1.0):
        raise ValueError(f"det_conf must be in (0, 1], got {cfg['det_conf']}")
    if not (0.0 < cfg["track_low_thresh"] <= cfg["track_high_thresh"] <= 1.0):
        raise ValueError(
            "Require 0 < track_low_thresh <= track_high_thresh <= 1, "
            f"got low={cfg['track_low_thresh']}, high={cfg['track_high_thresh']}"
        )
    if not (0.0 < cfg["new_track_thresh"] <= 1.0):
        raise ValueError(
            f"new_track_thresh must be in (0, 1], got {cfg['new_track_thresh']}"
        )
    if cfg["track_buffer"] < 1:
        raise ValueError(f"track_buffer must be >= 1, got {cfg['track_buffer']}")
    if not (0.0 < cfg["match_thresh"] <= 1.0):
        raise ValueError(f"match_thresh must be in (0, 1], got {cfg['match_thresh']}")
    cfg["preset"] = key
    return cfg


def dataloader_workers(requested=0):
    """Windows 强制关闭 DataLoader 子进程，其他系统遵循非负请求值。"""
    return 0 if platform.system() == "Windows" else max(0, int(requested))


def checkpoint_metadata_dir(weights):
    """定位归档权重或临时训练权重对应的可复现实验元数据目录。"""
    from pathlib import Path

    path = Path(weights).resolve()
    return PROVENANCE if path == CUSTOM_WEIGHTS else path.parent.parent
