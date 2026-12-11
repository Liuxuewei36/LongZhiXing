"""跨平台设备选择、精度兼容保护及包含设备同步的真实耗时监控。"""

from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
import os
import platform
import re
from time import perf_counter
import warnings
import cv2
import numpy as np
import torch
from configs import CONFIDENCE, NMS_IOU, MAX_DETECTIONS, CLASS_NAMES


def mps_available():
    """兼容未编译 MPS 后端的 Windows/Linux PyTorch 安装。"""
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def select_device(requested="auto"):
    """自动模式依次选择 CUDA、MPS、CPU；显式请求不可用设备时明确报错。"""
    if not isinstance(requested, str):
        raise ValueError(f"Unsupported device: {requested}")
    requested = requested.strip().lower()
    if requested == "auto":
        return (
            "cuda:0"
            if torch.cuda.is_available()
            else ("mps" if mps_available() else "cpu")
        )
    cuda_match = re.fullmatch(r"cuda(?::(\d+))?", requested)
    if cuda_match:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use device=auto or cpu")
        index = int(cuda_match.group(1) or 0)
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError("CUDA device index is outside the available device range")
        requested = f"cuda:{index}"
    elif requested == "mps":
        if not mps_available():
            raise RuntimeError("MPS unavailable; use device=auto or cpu")
    elif requested != "cpu":
        raise ValueError(f"Unsupported device: {requested}")
    return requested


@lru_cache(maxsize=8)
def supports_fp16(device):
    """在 GPU 上小规模探测半精度算子；CPU 和旧 CUDA 架构直接使用 FP32。"""
    if device == "cpu":
        return False
    if device.startswith("cuda") and torch.cuda.get_device_capability(device)[0] < 7:
        return False
    try:
        with torch.inference_mode():
            x = torch.ones(1, 4, 8, 8, device=device, dtype=torch.float16)
            weights = torch.ones(4, 4, 3, 3, device=device, dtype=torch.float16)
            y = torch.nn.functional.conv2d(x, weights)
            return bool(torch.isfinite(y).all().item())
    except (RuntimeError, NotImplementedError):
        return False


def is_precision_error(error):
    """识别精度/后端算子不支持错误，不吞掉文件、形状或显存不足等真实故障。"""
    message = str(error).lower()
    precision = any(word in message for word in ("half", "float16", "fp16", "mps"))
    unsupported = any(
        word in message
        for word in (
            "not implemented",
            "not supported",
            "unsupported",
            "does not support",
        )
    )
    return precision and unsupported


def processing_frame(frame, max_width=1280):
    """按长宽比限制视频处理宽度，避免超高清输入导致跟踪和绘图耗时失控。"""
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    return cv2.resize(
        frame,
        (max_width, round(height * max_width / width)),
        interpolation=cv2.INTER_AREA,
    )


@dataclass
class InferenceConfig:
    """已确认可用的设备、精度、输入分辨率及 CPU 线程配置。"""

    device: str
    half: bool
    imgsz: int
    cpu_threads: int
    backend: str = "pytorch"


class HardwareAccelerator:
    """统一管理设备选择与延迟样本；GPU 计时包含同步等待。"""

    def __init__(self, device="auto", imgsz=416):
        """检测本地设备，探测 FP16 支持，并限制 CPU 推理线程数。"""
        if (
            isinstance(imgsz, bool)
            or not isinstance(imgsz, (int, float))
            or not np.isfinite(imgsz)
            or imgsz <= 0
        ):
            raise ValueError(f"imgsz must be a positive finite number, got {imgsz!r}")
        device = select_device(device)
        threads = max(1, min(4, os.cpu_count() or 1))
        torch.set_num_threads(threads)
        if device.startswith("cuda"):
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.config = InferenceConfig(
            device, supports_fp16(device), int(np.ceil(imgsz / 32) * 32), threads
        )
        self.samples = deque(maxlen=10000)
        self.last_ms = 0.0
        self.fallback_reason = None

    def fallback_fp32(self, error):
        """记录完整模型遇到的 FP16 算子限制，并将后续推理切换到 FP32。"""
        self.config.half = False
        self.fallback_reason = str(error)
        warnings.warn(
            f"FP16 unavailable for this model; retrying FP32: {error}",
            RuntimeWarning,
            stacklevel=2,
        )

    def synchronize(self):
        """等待当前 GPU 上已提交的运算完成；CPU 无需额外同步。"""
        if self.config.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(self.config.device)
        elif self.config.device == "mps" and mps_available():
            torch.mps.synchronize()

    def predict_kwargs(self):
        """提供检测器共享的推理阈值、类别及设备参数。"""
        return dict(
            device=self.config.device,
            half=self.config.half,
            imgsz=self.config.imgsz,
            verbose=False,
            conf=CONFIDENCE,
            iou=NMS_IOU,
            max_det=MAX_DETECTIONS,
            classes=list(CLASS_NAMES),
        )

    @contextmanager
    def measure(self):
        """测量代码块的同步墙钟耗时，保留每一帧而非仅保存均值。"""
        self.synchronize()
        start = perf_counter()
        try:
            yield
        finally:
            self.synchronize()
            self.last_ms = (perf_counter() - start) * 1000
            self.samples.append(self.last_ms)

    def summary(self):
        """汇总均值、P95、最大延迟及所有超过 100ms 的样本数量。"""
        values = np.asarray(self.samples, dtype=float)
        return {
            "samples": len(values),
            "mean_ms": float(values.mean()) if len(values) else None,
            "p95_ms": float(np.percentile(values, 95)) if len(values) else None,
            "max_ms": float(values.max()) if len(values) else None,
            "over_100ms": int((values > 100).sum()),
            "all_frames_under_100ms": bool(len(values) and (values <= 100).all()),
        }

    def info(self):
        """返回可写入评测报告的设备、精度和回退原因。"""
        return {
            **asdict(self.config),
            "platform": platform.platform(),
            "postprocess": "cpu_fp32_nms_head_only"
            if self.config.device == "mps"
            else "native",
            "stage_synchronization": self.config.device == "mps",
            "processor": platform.processor(),
            "torch": torch.__version__,
            "mps_available": mps_available(),
            "cuda_available": torch.cuda.is_available(),
            "fallback_reason": self.fallback_reason,
        }


def export_cpu_onnx(model, imgsz=416):
    """导出 CPU 可运行的 FP32 ONNX 模型，不在 CPU 强制使用半精度。"""
    return model.export(
        format="onnx",
        imgsz=imgsz,
        dynamic=False,
        simplify=False,
        opset=17,
        device="cpu",
        half=False,
    )
