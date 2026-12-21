"""Real YOLO inference and explicitly labeled pixel-based synthetic demo detector."""

from utils.paths import project_path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from models.custom_modules import register_custom_modules
from configs import BASELINE_WEIGHTS
from core.hardware_accel import is_precision_error


class MPSCPUNMSPredictor(DetectionPredictor):
    """MPS 前向与 CPU NMS 分离，显式同步并避免复制未使用的特征图。

    Keep convolutions on MPS; run variable-length filtering/NMS on CPU.

    Content-dependent candidate tensor shapes can trigger MPS compilation and
    synchronization spikes. Transfer the fixed-shape head output once, then use
    the upstream CPU postprocessor without changing thresholds or class logic."""

    def preprocess(self, images):
        """完成输入预处理并同步 MPS，限制待执行命令积累。"""
        tensor = super().preprocess(images)
        # Bound outstanding MPS commands at stage boundaries. On unified-memory
        # hardware this avoids overlapping conversion and network allocations.
        torch.mps.synchronize()
        return tensor

    def inference(self, images, *args, **kwargs):
        """在目标设备执行网络前向并等待完成。"""
        predictions = super().inference(images, *args, **kwargs)
        torch.mps.synchronize()
        return predictions

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        # YOLO returns (decoded head, three raw feature maps). Detection NMS only
        # consumes the head; copying the feature maps adds three GPU fences and
        # unnecessary bandwidth. CPU torchvision NMS requires FP32 for half heads.
        """只传回解码检测头，以 FP32 在 CPU 执行非极大值抑制。"""
        head = preds[0] if isinstance(preds, (list, tuple)) else preds
        return super().postprocess(
            head.detach().to(device="cpu", dtype=torch.float32),
            img,
            orig_imgs,
            **kwargs,
        )


def baseline_weights():
    """定位项目基线权重，缺失时从 Ultralytics 官方资源下载。"""
    path = BASELINE_WEIGHTS
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        attempt_download_asset(str(path))
    if not path.exists():
        raise FileNotFoundError(
            "YOLO weights unavailable. Use synthetic demo or place yolov8n.pt in weights/."
        )
    return path


class YOLODetector:
    """统一封装 YOLO 检测、车道裁剪批处理与精度降级。"""

    def __init__(self, accelerator, weights=None, warmup=True, lane_tiles=False):
        """初始化统一封装 YOLO 检测、车道裁剪批处理与精度降级所需的参数与状态。"""
        register_custom_modules()
        self.accelerator = accelerator
        self.lane_tiles = lane_tiles
        path = project_path(weights) if weights else baseline_weights()
        if not path.is_file():
            raise FileNotFoundError(f"Model does not exist: {path}")
        self.model = YOLO(str(path), task="detect")
        self.name = path.name
        if path.suffix == ".onnx":
            accelerator.config.backend = "onnxruntime"
            accelerator.config.device = "cpu"
            accelerator.config.half = False
        if warmup:
            self.warmup()

    def warmup(self, steps=5, image=None):
        """使用固定输入预热完整推理路径，初始化开销不计入正式帧统计。"""
        image = np.zeros((720, 1280, 3), dtype=np.uint8) if image is None else image
        for _ in range(steps):
            self.detect(image)
        self.accelerator.synchronize()

    def detect(self, frame, conf=None):
        """检测整帧或四车道批次，并将局部检测框映射回原图。"""
        predictor = (
            MPSCPUNMSPredictor if self.accelerator.config.device == "mps" else None
        )
        kwargs = self.accelerator.predict_kwargs()
        if conf is not None:
            kwargs["conf"] = conf
        if self.lane_tiles:
            # Calibrated vertical four-lane fixture: increase effective object
            # resolution with ONE batch of four 640-input lane crops.
            h, w = frame.shape[:2]
            intervals = [
                (round(w * (0.1 + i * 0.2)), round(w * (0.3 + i * 0.2)))
                for i in range(4)
            ]
            crops = [frame[:, left:right] for left, right in intervals]
            results = self._predict(crops, predictor, kwargs)
            rows = []
            for result, (left, right) in zip(results, intervals):
                boxes = result.boxes.data.detach().cpu().numpy()[:, :6].copy()
                boxes[:, [0, 2]] += left
                rows.append(boxes)
            return np.concatenate(rows, axis=0)
        result = self._predict(frame, predictor, kwargs)[0]
        return result.boxes.data.detach().cpu().numpy()[:, :6]

    def _predict(self, source, predictor, kwargs):
        """仅对不支持的半精度算子重试 FP32，保留所有无关异常。"""
        try:
            return self.model.predict(source, predictor=predictor, **kwargs)
        except (RuntimeError, NotImplementedError) as error:
            if not self.accelerator.config.half or not is_precision_error(error):
                raise
            self.accelerator.fallback_fp32(error)
            self.model.model.float()
            self.model.predictor = None
            return self.model.predict(
                source, predictor=predictor, **{**kwargs, "half": False}
            )


class SyntheticDetector:
    """仅用于几何单元测试的颜色检测器，不参与真实模型精度评测。

    HSV connected components for color-coded generated footage ONLY.

    No ground-truth metadata is accessed by this detector. It deliberately cannot
    be selected for uploaded/public real video in the UI."""

    name = "Synthetic color segmentation (not YOLO)"

    def detect(self, frame):
        """根据颜色连通区域返回测试车辆框，不读取真值文件。"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        ranges = {
            2: [((0, 120, 120), (10, 255, 255)), ((172, 120, 120), (180, 255, 255))],
            5: [((95, 110, 130), (120, 255, 255))],
            7: [((18, 120, 130), (35, 255, 255))],
        }
        rows = []
        for cls, intervals in ranges.items():
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for low, high in intervals:
                mask |= cv2.inRange(hsv, np.array(low), np.array(high))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if 500 < w * h < 18000 and w >= 28 and h >= 22 and h / w > 0.45:
                    rows.append([x, y, x + w, y + h, 0.95, cls])
        return np.asarray(rows, dtype=np.float32).reshape(-1, 6)
