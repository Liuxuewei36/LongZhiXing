"""将便携数据集 YAML 转换为当前机器的 Ultralytics 运行时配置。"""

import hashlib
from pathlib import Path
import yaml
from configs import DATA
from utils.paths import project_path


def runtime_dataset_yaml(source):
    """数据集根目录相对 YAML 所在目录解析，临时绝对路径配置不随项目分发。"""
    source = project_path(source)
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    directory = Path(data.get("path", "."))
    data["path"] = str(
        directory if directory.is_absolute() else (source.parent / directory).resolve()
    )
    folder = DATA / "cache" / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (
        hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:12] + ".yaml"
    )
    destination.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return destination
