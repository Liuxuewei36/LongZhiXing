"""设备降级、路径搬迁、中文编码、无字体和 Windows 并发回归。"""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import torch
from configs import ROOT, dataloader_workers
from core import hardware_accel as hardware
from core.detector import YOLODetector
from utils import fonts, paths
from utils.dataset_config import runtime_dataset_yaml
from utils.image_io import read_image, write_image


@pytest.mark.parametrize(
    "cuda,mps,expected",
    [(True, True, "cuda:0"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device_priority(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(hardware, "mps_available", lambda: mps)
    assert hardware.select_device() == expected


def test_missing_mps_backend_and_cpu_precision(monkeypatch):
    monkeypatch.setattr(torch.backends, "mps", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    accelerator = hardware.HardwareAccelerator()
    assert accelerator.config.device == "cpu" and not accelerator.config.half
    assert not accelerator.info()["mps_available"]


def test_unsupported_half_probe(monkeypatch):
    hardware.supports_fp16.cache_clear()

    def unavailable(*args, **kwargs):
        raise NotImplementedError("float16 not supported")

    monkeypatch.setattr(torch, "ones", unavailable)
    try:
        assert not hardware.supports_fp16("mps")
    finally:
        hardware.supports_fp16.cache_clear()


def test_model_retries_fp32_only_for_precision_errors():
    detector = YOLODetector.__new__(YOLODetector)
    detector.accelerator = hardware.HardwareAccelerator("cpu")
    detector.accelerator.config.half = True
    network = SimpleNamespace(float=Mock())
    predict = Mock(side_effect=[RuntimeError("nms not implemented for Half"), []])
    detector.model = SimpleNamespace(model=network, predictor=object(), predict=predict)
    with pytest.warns(RuntimeWarning, match="FP32"):
        assert detector._predict([], None, {"half": True}) == []
    assert network.float.call_count == 1
    assert predict.call_args.kwargs["half"] is False
    assert detector.model.predictor is None
    detector.accelerator.config.half = True
    detector.model.predict = Mock(side_effect=RuntimeError("out of memory"))
    with pytest.raises(RuntimeError, match="out of memory"):
        detector._predict([], None, {"half": True})
    assert detector.model.predict.call_count == 1


def test_windows_workers_are_zero(monkeypatch):
    import configs

    monkeypatch.setattr(configs.platform, "system", lambda: "Windows")
    assert dataloader_workers(8) == 0
    monkeypatch.setattr(configs.platform, "system", lambda: "Linux")
    assert dataloader_workers(2) == 2


def test_metadata_survives_move_and_changed_cwd(tmp_path, monkeypatch):
    old = tmp_path / "原始 项目"
    old.mkdir()
    monkeypatch.setattr(paths, "ROOT", old)
    target = old / "weights" / "中文.pt"
    target.parent.mkdir()
    target.write_bytes(b"weight fixture")
    manifest = old / "metadata.json"
    paths.write_json(manifest, {"weights": str(target), "name": "车水马龙"})
    raw = manifest.read_text(encoding="utf-8")
    assert str(old) not in raw and "车水马龙" in raw
    new = tmp_path / "搬迁 project"
    old.rename(new)
    monkeypatch.setattr(paths, "ROOT", new)
    monkeypatch.chdir(tmp_path)
    record = paths.read_json(new / "metadata.json")
    assert Path(record["weights"]).read_bytes() == b"weight fixture"


def test_dataset_yaml_is_anchored_to_its_directory(tmp_path, monkeypatch):
    import utils.dataset_config as module

    monkeypatch.setattr(module, "DATA", tmp_path)
    folder = tmp_path / "数据集"
    folder.mkdir()
    source = folder / "dataset.yaml"
    source.write_text(
        "path: .\ntrain: images\nval: images\nnames: [car]\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path.parent)
    import yaml

    config = yaml.safe_load(runtime_dataset_yaml(source).read_text(encoding="utf-8"))
    assert Path(config["path"]) == folder


def test_no_chinese_font_uses_ascii_labels(monkeypatch):
    monkeypatch.setattr(fonts, "chinese_font_path", lambda: None)
    fonts.font_for_text.cache_clear()
    frame = np.zeros((80, 200, 3), np.uint8)
    calls = []
    original = fonts.cv2.putText

    def observe(image, text, *args, **kwargs):
        calls.append(text)
        return original(image, text, *args, **kwargs)

    monkeypatch.setattr(fonts.cv2, "putText", observe)
    try:
        result = fonts.draw_labels(
            frame, [("上行1: 6", "UP 1: 6", (10, 40), (255, 255, 255))]
        )
        assert calls == ["UP 1: 6"] and result.any()
    finally:
        fonts.font_for_text.cache_clear()


def test_unicode_image_file_roundtrip(tmp_path):
    path = tmp_path / "中文 空格" / "测试.png"
    image = np.full((8, 12, 3), 127, dtype=np.uint8)
    assert write_image(path, image)
    assert np.array_equal(read_image(path), image)


def test_entry_guards_and_explicit_text_encoding():
    entries = [
        ROOT / name
        for name in ("app.py", "train.py", "benchmark.py", "run_full_evaluation.py")
    ]
    entries.append(ROOT / "utils" / "prepare_demo_data.py")
    for path in entries:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert any(
            isinstance(n, ast.If)
            and isinstance(n.test, ast.Compare)
            and isinstance(n.test.left, ast.Name)
            and n.test.left.id == "__name__"
            for n in tree.body
        )
    for folder in (ROOT, ROOT / "core", ROOT / "models", ROOT / "utils"):
        for path in folder.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("read_text", "write_text")
                ):
                    assert any(
                        k.arg == "encoding"
                        and isinstance(k.value, ast.Constant)
                        and k.value.value == "utf-8"
                        for k in node.keywords
                    ), str(path)


def test_select_device_strict_validation_and_imgsz_guard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert hardware.select_device("  CUDA ") == "cuda:0"
    assert hardware.select_device(" CUDA:1 ") == "cuda:1"
    assert hardware.select_device(" CPU ") == "cpu"

    for invalid in ("cuda:abc", "cuda:-1", "cuda:0:1", "cuda:", "cuda0", "tpu", 0):
        with pytest.raises(ValueError, match="Unsupported device"):
            hardware.select_device(invalid)

    with pytest.raises(ValueError, match="outside the available device range"):
        hardware.select_device("cuda:2")

    for bad_imgsz in (0, -416, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="imgsz"):
            hardware.HardwareAccelerator("cpu", imgsz=bad_imgsz)


def test_bom_parsing_and_local_paths_fallback(tmp_path):
    bom_json = tmp_path / "with_bom.json"
    bom_json.write_bytes(
        '\ufeff{"\ufeffvideo": "data/demo_traffic.mp4", "count": 3}'.encode("utf-8")
    )
    parsed = paths.read_json(bom_json)
    assert parsed["count"] == 3
    assert Path(parsed["video"]) == (paths.ROOT / "data" / "demo_traffic.mp4").resolve()

    bom_text = tmp_path / "note.txt"
    bom_text.write_bytes("\ufeffhello traffic".encode("utf-8"))
    assert paths.read_text_utf8(bom_text) == "hello traffic"
    assert paths.strip_bom_headers(["\ufeffframe", "lane"]) == ["frame", "lane"]

    missing_cfg = tmp_path / "nonexistent_local_paths.yaml"
    defaults = paths.load_local_paths(missing_cfg)
    assert defaults["weights_dir"] == (paths.ROOT / "weights").resolve()

    empty_cfg = tmp_path / "empty_local_paths.yaml"
    empty_cfg.write_bytes("\ufeff# comment only\n".encode("utf-8"))
    assert paths.load_local_paths(empty_cfg) == defaults

    override_dir = tmp_path / "custom_weights_dir"
    override_cfg = tmp_path / "local_paths.yaml"
    override_cfg.write_bytes(
        f"\ufeffweights:\n  weights_dir: \"{override_dir.as_posix()}\"\n".encode("utf-8")
    )
    assert paths.get_local_path("weights_dir", config_path=override_cfg) == override_dir.resolve()


def test_onnx_does_not_mutate_shared_accelerator_and_enforces_gpu_provider(
    tmp_path, monkeypatch
):
    import core.detector as det_mod
    import onnxruntime

    fake_onnx = tmp_path / "dummy.onnx"
    fake_onnx.write_bytes(b"fake-onnx")

    class DummyBoxResult:
        def __init__(self):
            self.boxes = SimpleNamespace(data=torch.zeros((0, 6), dtype=torch.float32))

    class DummyYOLO:
        def __init__(self, model_path, task="detect", providers=("CPUExecutionProvider",)):
            self.model = model_path
            self.predictor = None
            self._providers = list(providers)
            self.last_kwargs = None

        def predict(self, source, predictor=None, **kwargs):
            self.last_kwargs = kwargs
            session = SimpleNamespace(get_providers=lambda: list(self._providers))
            self.predictor = SimpleNamespace(model=SimpleNamespace(session=session))
            return [DummyBoxResult()]

    # 1. Default interactive load on MPS/CPU must NOT mutate shared accelerator.config
    accel = hardware.HardwareAccelerator("cpu", imgsz=416)
    accel.config.device = "mps"
    accel.config.half = True
    accel.config.backend = "pytorch"
    monkeypatch.setattr(det_mod, "YOLO", lambda p, task="detect": DummyYOLO(p, task))

    detector = YOLODetector(accel, weights=fake_onnx, warmup=True)
    assert accel.config.device == "mps"
    assert accel.config.half is True
    assert accel.config.backend == "pytorch"
    assert detector.effective_config.backend == "onnxruntime"
    assert detector.effective_config.device == "cpu"
    assert detector.effective_config.half is False

    # 2. CPU / macOS MPS is NOT blocked even when allow_cpu_fallback=False
    detector_strict_mps = YOLODetector(
        accel, weights=fake_onnx, warmup=True, allow_cpu_fallback=False
    )
    assert detector_strict_mps.effective_config.device == "cpu"

    # 3. CUDA target with allow_cpu_fallback=False MUST fail when ORT lacks GPU provider
    cuda_accel = hardware.HardwareAccelerator("cpu", imgsz=416)
    cuda_accel.config.device = "cuda:0"
    cuda_accel.config.half = True
    monkeypatch.setattr(
        onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    with pytest.raises(RuntimeError, match="silent CPU fallback is disabled"):
        YOLODetector(
            cuda_accel, weights=fake_onnx, warmup=False, allow_cpu_fallback=False
        )
    assert cuda_accel.config.device == "cuda:0"
    assert cuda_accel.config.backend == "pytorch"

    # 4. CUDA target where get_available_providers has CUDA, but InferenceSession fell back to CPU
    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        det_mod,
        "YOLO",
        lambda p, task="detect": DummyYOLO(
            p, task, providers=("CPUExecutionProvider",)
        ),
    )
    with pytest.raises(RuntimeError, match="ONNX GPU provider assertion failed"):
        YOLODetector(
            cuda_accel, weights=fake_onnx, warmup=True, allow_cpu_fallback=False
        )

    # 5. CUDA target where InferenceSession active leading provider is CUDAExecutionProvider
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        det_mod,
        "YOLO",
        lambda p, task="detect": DummyYOLO(
            p, task, providers=("CUDAExecutionProvider", "CPUExecutionProvider")
        ),
    )
    gpu_detector = YOLODetector(
        cuda_accel, weights=fake_onnx, warmup=True, allow_cpu_fallback=False
    )
    assert gpu_detector.effective_config.device == "cuda:0"
    assert gpu_detector.model.last_kwargs["device"] == "cuda:0"
    assert cuda_accel.config.backend == "pytorch"


def test_eval_splits_camera_disjoint_and_relative_paths():
    splits = paths.read_json(ROOT / "configs" / "eval_splits.json")
    val_cams = set(splits["val"]["aic21_cameras"])
    holdout_cams = set(splits["holdout"]["aic21_cameras"])
    assert not (val_cams & holdout_cams)
    assert val_cams | holdout_cams == set(range(1, 21))

    val_files, holdout_files = set(), set()
    for section, bucket in (("val", val_files), ("holdout", holdout_files)):
        for item in splits[section]["videos"]:
            for rel in item["files"]:
                assert not Path(rel).is_absolute(), rel
                bucket.add(rel)
            if item.get("counting_gt_file"):
                assert not Path(item["counting_gt_file"]).is_absolute()
    assert not (val_files & holdout_files)

