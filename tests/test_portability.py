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
