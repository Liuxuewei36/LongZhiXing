"""项目路径及元数据序列化：磁盘保存相对路径，运行时以项目根目录解析。"""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PATHS_CONFIG = ROOT / "configs" / "local_paths.yaml"
DEFAULT_LOCAL_PATHS = {
    "aic21_dataset": "data/AIC21_Track1_Vehicle_Counting",
    "aic21_processed_stage1": "data/aic21_processed/stage1",
    "aicc22_video": "data/real/AICC22-Custom/AICC22-Custom_Original-video.mp4",
    "aicc22_gt": "data/real/AICC22-Custom/AICC22-Custom_GroundTruth.json",
    "textured_eval_dir": "data/evaluation_textured_v1",
    "demo_video": "data/demo_traffic.mp4",
    "weights_dir": "weights",
    "baseline_weights": "weights/yolov8n.pt",
    "custom_weights": "weights/bifpn_cbam.pt",
    "onnx_weights": "weights/exports/yolov8n_416.onnx",
}
PATH_KEYS = frozenset(
    {
        "path",
        "video",
        "labels",
        "dataset_yaml",
        "source_path",
        "weights",
        "results_csv",
        "annotated_video",
        "lane_config",
        "synthetic_path",
    }
)


def project_path(value):
    """将项目相对路径解析为绝对路径；用户显式提供的绝对路径保持原义。"""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def strip_bom_headers(headers):
    """清理表头列表或映射键名中可能带有的 UTF-8 BOM 前缀。"""
    if isinstance(headers, dict):
        return {
            (k.lstrip("\ufeff") if isinstance(k, str) else k): v
            for k, v in headers.items()
        }
    return [h.lstrip("\ufeff") if isinstance(h, str) else h for h in headers]


def read_text_utf8(path):
    """以显式 UTF-8 读取文本并剥离前导 UTF-8 BOM。"""
    return Path(path).read_text(encoding="utf-8").lstrip("\ufeff")


def portable_data(value):
    """递归将项目内绝对路径序列化为可跨操作系统搬迁的 POSIX 相对路径。"""
    if isinstance(value, dict):
        return {key: portable_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_data(item) for item in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str) and Path(value).is_absolute():
        try:
            return Path(value).relative_to(ROOT).as_posix()
        except ValueError:
            pass
    return value


def resolve_data(value, key=None):
    """仅解析约定的路径字段，避免把 URL、类别名称或说明文字误认为文件名。"""
    if isinstance(value, dict):
        cleaned = strip_bom_headers(value)
        return {name: resolve_data(item, name) for name, item in cleaned.items()}
    if isinstance(value, list):
        return [resolve_data(item) for item in value]
    if key in PATH_KEYS and isinstance(value, str) and value:
        return str(project_path(value))
    return value


def read_json(path):
    """以 UTF-8 读取 JSON（兼容 UTF-8 BOM），并恢复相对于当前项目位置的运行时路径。"""
    raw = Path(path).read_text(encoding="utf-8").lstrip("\ufeff")
    return resolve_data(json.loads(raw))


def write_json(path, data):
    """原子写入 UTF-8 JSON，项目内路径始终以相对形式保存。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(portable_data(data), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def load_local_paths(config_path=None):
    """可选读取 configs/local_paths.yaml；缺失或为空时静默回退默认项目路径。"""
    import yaml

    resolved = {k: project_path(v) for k, v in DEFAULT_LOCAL_PATHS.items()}
    target = project_path(config_path) if config_path is not None else LOCAL_PATHS_CONFIG
    if not target.is_file():
        return resolved
    raw = target.read_text(encoding="utf-8").lstrip("\ufeff")
    if not raw.strip():
        return resolved
    loaded = yaml.safe_load(raw)
    if loaded is None:
        return resolved
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {target}, got {type(loaded).__name__}")
    overrides = {}
    for key, val in strip_bom_headers(loaded).items():
        if isinstance(val, dict):
            for sub_key, sub_val in strip_bom_headers(val).items():
                if isinstance(sub_val, (str, Path)) and str(sub_val).strip():
                    overrides[sub_key] = project_path(str(sub_val).strip())
        elif isinstance(val, (str, Path)) and str(val).strip():
            overrides[key] = project_path(str(val).strip())
    resolved.update(overrides)
    return resolved


def get_local_path(key, default=None, config_path=None):
    """获取指定键的本机路径覆盖；未配置时静默回退至默认项目路径。"""
    mapping = load_local_paths(config_path=config_path)
    if key in mapping:
        return mapping[key]
    if default is not None:
        return project_path(default)
    raise KeyError(f"Unknown local path key: {key}")
