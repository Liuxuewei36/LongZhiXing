import numpy as np
import torch
from pathlib import Path
import pytest
from models.custom_modules import (
    CBAM,
    EMA,
    BiFPN,
    ResidualBiFPN,
    build_custom_model,
    model_complexity,
    register_custom_modules,
)


def test_attention_and_bifpn_gradients():
    torch.set_num_threads(2)
    x = torch.randn(2, 32, 24, 24, requires_grad=True)
    y = EMA(32)(CBAM(32)(x))
    assert y.shape == x.shape
    fusion = BiFPN([32, 64, 128], 32)
    outputs = fusion([y, torch.randn(2, 64, 12, 12), torch.randn(2, 128, 6, 6)])
    assert [o.shape[-1] for o in outputs] == [24, 12, 6]
    sum(o.square().mean() for o in outputs).backward()
    assert torch.isfinite(x.grad).all()
    assert fusion.p4_top.weights.grad.abs().sum() > 0
    assert fusion.p4_out.weights.grad.abs().sum() > 0


def test_custom_detection_loss_checkpoint_and_profile(tmp_path):
    from ultralytics import YOLO

    torch.set_num_threads(2)
    model = build_custom_model()
    from ultralytics.cfg import get_cfg

    model.model.args = get_cfg()  # the trainer normally attaches this namespace
    model.model.train()
    batch = {
        "img": torch.rand(2, 3, 128, 128),
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[2.0], [7.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.3], [0.4, 0.6, 0.2, 0.3]]),
    }
    loss, items = model.model(batch)
    loss.sum().backward()
    assert torch.isfinite(items).all()
    branch = next(m for m in model.model.modules() if isinstance(m, ResidualBiFPN))
    assert branch.fusion.p4_out.weights.grad is not None
    assert branch.gates.grad.abs().sum() > 0
    checkpoint = tmp_path / "custom.pt"
    model.save(str(checkpoint))
    register_custom_modules()
    loaded = YOLO(str(checkpoint))
    result = loaded.predict(
        np.zeros((128, 128, 3), np.uint8), imgsz=128, device="cpu", verbose=False
    )
    assert len(result) == 1
    complexity = model_complexity(loaded.model, 128)
    assert complexity["parameters"] > 0 and complexity["gflops_conv_linear"] > 0


def test_cpu_nms_preserves_class_filter_and_suppression():
    from types import SimpleNamespace
    from core.detector import MPSCPUNMSPredictor
    from ultralytics.models.yolo.detect.predict import DetectionPredictor

    raw = torch.zeros(1, 84, 4)
    raw[0, :4] = torch.tensor(
        [[40, 41, 90, 20], [40, 41, 90, 80], [20, 20, 10, 10], [20, 20, 10, 10]]
    )
    raw[0, 6, 0:2] = torch.tensor([0.9, 0.8])  # overlapping car candidates
    raw[0, 11, 2] = 0.85  # truck
    raw[0, 4, 3] = 0.99  # person, must be filtered
    outputs = []
    for cls in [DetectionPredictor, MPSCPUNMSPredictor]:
        predictor = cls(
            overrides={"task": "detect", "conf": 0.15, "iou": 0.5, "classes": [2, 5, 7]}
        )
        predictor.model = SimpleNamespace(names={i: str(i) for i in range(80)})
        predictor.batch = (["fixture.jpg"],)
        device = (
            "mps"
            if cls is MPSCPUNMSPredictor and torch.backends.mps.is_available()
            else "cpu"
        )
        outputs.append(
            predictor.postprocess(
                raw.clone().to(device),
                torch.zeros(1, 3, 100, 100),
                [np.zeros((100, 100, 3), np.uint8)],
            )[0].boxes.data
        )
    assert outputs[0].shape == (2, 6)
    assert torch.allclose(outputs[0], outputs[1])
    # The unused feature pyramid must never be transferred or interpreted by
    # NMS. Half-precision decoded outputs are promoted for CPU torchvision NMS.
    half_result = predictor.postprocess(
        (raw.half(), [object(), object(), object()]),
        torch.zeros(1, 3, 100, 100),
        [np.zeros((100, 100, 3), np.uint8)],
    )[0].boxes.data
    assert half_result.dtype == torch.float32
    assert torch.allclose(outputs[0], half_result, atol=5e-4)


def test_pretrained_neck_and_head_are_preserved():
    from ultralytics import YOLO

    path = Path(__file__).resolve().parents[1] / Path("weights", "yolov8n.pt")
    if not path.exists():
        pytest.skip("pretrained weights are not downloaded")
    torch.set_num_threads(2)
    base = YOLO(str(path)).model.eval()
    model = build_custom_model(path).model.eval()
    branch = next(m for m in model.modules() if isinstance(m, ResidualBiFPN))
    with torch.no_grad():
        branch.gates.zero_()
        x = torch.rand(1, 3, 128, 128)
        assert torch.allclose(base(x)[0], model(x)[0], atol=1e-5, rtol=1e-5)


def test_register_custom_modules_idempotent_and_onnx_gate(tmp_path, monkeypatch):
    import onnxruntime
    import ultralytics.nn.modules as ultralytics_modules
    import ultralytics.nn.tasks as tasks
    from models.custom_modules import CUSTOM_BRANCH_MODULES
    import scripts.check_onnx_export as gate

    register_custom_modules()
    first_parser = tasks.parse_model
    register_custom_modules()
    assert tasks.parse_model is first_parser
    for cls in CUSTOM_BRANCH_MODULES:
        assert getattr(tasks, cls.__name__) is cls
        assert getattr(ultralytics_modules, cls.__name__) is cls

    # Candidate + baseline ONNX pure forward gate (no .pt required, temp files auto-cleaned)
    code, report = gate.run_onnx_gate(
        yaml_spec="configs/yolov8n_bifpn_cbam.yaml",
        baseline_yaml="yolov8n.yaml",
        imgsz=160,
        runs=2,
        max_ratio=10.0,
        device="cpu",
    )
    assert code == 0 and report["gate_passed"] is True
    assert report["retained_onnx"] is None
    assert report["candidate"]["output_shapes"] == [[1, 84, 525]]
    assert report["candidate"]["all_outputs_finite"] is True
    assert report["latency_ratio"] > 0

    # Strict max_ratio threshold failure returns non-zero exit code 2
    fail_code, fail_report = gate.run_onnx_gate(
        yaml_spec="configs/yolov8n_bifpn_cbam.yaml",
        baseline_yaml="yolov8n.yaml",
        imgsz=160,
        runs=2,
        max_ratio=0.01,
        device="cpu",
    )
    assert fail_code == 2 and fail_report["gate_passed"] is False

    # CUDA device must never silently fall back to CPU when CUDA provider is absent
    saved_onnx = tmp_path / "exported.onnx"
    gate.export_yaml_to_onnx("yolov8n.yaml", saved_onnx, imgsz=160)
    monkeypatch.setattr(
        onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    with pytest.raises(RuntimeError, match="silent CPU fallback is forbidden"):
        gate.create_ort_session(saved_onnx, "cuda")

