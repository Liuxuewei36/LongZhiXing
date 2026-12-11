"""兼容 Windows 中文路径的 OpenCV 图像文件读写。"""

from pathlib import Path
import cv2
import numpy as np


def read_image(path, flags=cv2.IMREAD_COLOR):
    """先用 Python 读取文件字节，再由 OpenCV 解码，避免 Windows 窄字符路径。"""
    try:
        return cv2.imdecode(
            np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), flags
        )
    except (OSError, cv2.error):
        return None


def write_image(path, image):
    """通过内存编码及 Python 文件接口写图，失败时抛出可定位的异常。"""
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())
    return True
