"""项目路径及元数据序列化：磁盘保存相对路径，运行时以项目根目录解析。"""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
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
        return {name: resolve_data(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [resolve_data(item) for item in value]
    if key in PATH_KEYS and isinstance(value, str) and value:
        return str(project_path(value))
    return value


def read_json(path):
    """以 UTF-8 读取 JSON，并恢复相对于当前项目位置的运行时路径。"""
    return resolve_data(json.loads(Path(path).read_text(encoding="utf-8")))


def write_json(path, data):
    """原子写入 UTF-8 JSON，项目内路径始终以相对形式保存。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(portable_data(data), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)
