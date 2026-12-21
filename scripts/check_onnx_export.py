"""Pre-merge ONNX export & pure forward-latency gate for custom YOLO architectures.

Constructs random-initialized models strictly from YAML (no local .pt required,
no network download), exports to ONNX, validates output shape & finiteness in
ONNX Runtime, and measures pure session.run() forward latency (never NMS).
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from models.custom_modules import register_custom_modules
from utils.paths import portable_data, project_path

GPU_ONNX_PROVIDERS = ("CUDAExecutionProvider", "TensorrtExecutionProvider")


def parse_gate_device(device: str) -> tuple[str, int]:
    """Validate --device ('cpu', 'cuda', or 'cuda:<index>') and return (kind, index)."""
    if not isinstance(device, str):
        raise ValueError(f"Unsupported device: {device!r}")
    normalized = device.strip().lower()
    if normalized == "cpu":
        return "cpu", 0
    match = re.fullmatch(r"cuda(?::(\d+))?", normalized)
    if match:
        return "cuda", int(match.group(1) or 0)
    raise ValueError(f"Unsupported ONNX gate device: {device!r} (use 'cpu' or 'cuda[:index]')")


def resolve_yaml_spec(spec: str | Path) -> str:
    """Resolve a project YAML file or built-in Ultralytics YAML name; reject .pt files."""
    raw = str(spec).strip()
    suffix = Path(raw).suffix.lower()
    if suffix not in (".yaml", ".yml"):
        raise ValueError(
            f"Expected a .yaml/.yml model config (not weights), got: {spec!r}"
        )
    candidate = project_path(raw)
    if candidate.is_file():
        return str(candidate)
    # Allow built-in Ultralytics YAML names such as 'yolov8n.yaml' when no slash is used
    if "/" not in raw and "\\" not in raw:
        return raw
    raise FileNotFoundError(f"YAML configuration does not exist: {candidate}")


def export_yaml_to_onnx(yaml_spec: str | Path, onnx_path: Path, imgsz: int) -> Path:
    """Build random-initialized model from YAML, enable Detect export mode, and export ONNX."""
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect

    register_custom_modules()
    resolved_spec = resolve_yaml_spec(yaml_spec)
    yolo = YOLO(resolved_spec, task="detect")
    network = yolo.model.cpu().eval()
    for param in network.parameters():
        param.requires_grad_(False)
    for module in network.modules():
        if isinstance(module, Detect):
            module.export = True
            module.format = "onnx"

    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["images"],
        "output_names": ["output0"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(network, (dummy,), str(onnx_path), **export_kwargs)
    if not onnx_path.is_file() or onnx_path.stat().st_size <= 0:
        raise RuntimeError(f"ONNX export did not produce a valid file: {onnx_path}")
    return onnx_path


def create_ort_session(onnx_path: Path, device: str):
    """Create ONNX Runtime InferenceSession; strictly enforce GPU provider when device=cuda."""
    import onnxruntime

    kind, index = parse_gate_device(device)
    if kind == "cpu":
        return onnxruntime.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )

    available = list(onnxruntime.get_available_providers())
    if not any(p in available for p in GPU_ONNX_PROVIDERS):
        raise RuntimeError(
            f"ONNX gate requested {device}, but onnxruntime has no GPU ExecutionProvider "
            f"(available: {available}); silent CPU fallback is forbidden"
        )
    providers = []
    if "TensorrtExecutionProvider" in available:
        providers.append(("TensorrtExecutionProvider", {"device_id": index}))
    if "CUDAExecutionProvider" in available:
        providers.append(("CUDAExecutionProvider", {"device_id": index}))
    providers.append("CPUExecutionProvider")

    session = onnxruntime.InferenceSession(str(onnx_path), providers=providers)
    active = list(session.get_providers())
    if not active or active[0] not in GPU_ONNX_PROVIDERS:
        raise RuntimeError(
            f"ONNX GPU provider assertion failed on {device}: "
            f"InferenceSession active providers={active}, expected leading provider in {GPU_ONNX_PROVIDERS}"
        )
    return session


def benchmark_onnx_forward(onnx_path: Path, imgsz: int, runs: int, device: str) -> dict:
    """Validate ONNX outputs and measure pure session.run() forward latency (no NMS)."""
    session = create_ort_session(onnx_path, device)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    output_names = [o.name for o in session.get_outputs()]

    rng = np.random.default_rng(42)
    sample = rng.standard_normal((1, 3, imgsz, imgsz), dtype=np.float32)

    warmup_steps = min(5, max(2, runs))
    outputs = None
    for _ in range(warmup_steps):
        outputs = session.run(output_names, {input_name: sample})

    if not outputs:
        raise RuntimeError("ONNX session returned no output tensors")
    shapes = []
    for idx, tensor in enumerate(outputs):
        arr = np.asarray(tensor)
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"ONNX output[{idx}] is empty or contains non-finite values")
        shapes.append(list(arr.shape))
    primary = np.asarray(outputs[0])
    if primary.ndim != 3 or primary.shape[0] != 1 or primary.shape[1] < 5 or primary.shape[2] <= 0:
        raise ValueError(
            f"Unexpected primary ONNX detection head shape {primary.shape}; expected (1, C>=5, N>0)"
        )

    timings_ms = []
    for _ in range(runs):
        t0 = perf_counter()
        session.run(output_names, {input_name: sample})
        timings_ms.append((perf_counter() - t0) * 1000.0)

    values = np.asarray(timings_ms, dtype=float)
    return {
        "providers": list(session.get_providers()),
        "input_shape": [1, 3, imgsz, imgsz],
        "output_shapes": shapes,
        "all_outputs_finite": True,
        "runs": int(runs),
        "mean_ms": round(float(values.mean()), 4),
        "p95_ms": round(float(np.percentile(values, 95)), 4),
        "min_ms": round(float(values.min()), 4),
        "max_ms": round(float(values.max()), 4),
    }


def run_onnx_gate(
    yaml_spec: str | Path = "configs/yolov8n_bifpn_cbam.yaml",
    baseline_yaml: str | Path | None = None,
    baseline_onnx: str | Path | None = None,
    imgsz: int = 640,
    runs: int = 20,
    max_ratio: float = 1.15,
    device: str = "cpu",
    output: str | Path | None = None,
) -> tuple[int, dict]:
    """Execute ONNX export + pure forward latency gate; return (exit_code, report_dict)."""
    if imgsz <= 0 or imgsz % 32 != 0:
        raise ValueError(f"--imgsz must be a positive multiple of 32, got {imgsz}")
    if runs < 1:
        raise ValueError(f"--runs must be >= 1, got {runs}")
    if max_ratio <= 0 or not np.isfinite(max_ratio):
        raise ValueError(f"--max-ratio must be a positive finite number, got {max_ratio}")
    if baseline_yaml and baseline_onnx:
        raise ValueError("Specify at most one of --baseline-yaml or --baseline-onnx")
    parse_gate_device(device)
    register_custom_modules()

    with tempfile.TemporaryDirectory(prefix="onnx_gate_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        cand_tmp = tmp_root / "candidate.onnx"
        export_yaml_to_onnx(yaml_spec, cand_tmp, imgsz=imgsz)

        retained_path = None
        if output is not None:
            dest = project_path(output)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand_tmp, dest)
            retained_path = str(dest)
            eval_cand_path = dest
        else:
            eval_cand_path = cand_tmp

        candidate_metrics = benchmark_onnx_forward(
            eval_cand_path, imgsz=imgsz, runs=runs, device=device
        )
        report = {
            "candidate_yaml": str(yaml_spec),
            "device": device.strip().lower(),
            "imgsz": imgsz,
            "retained_onnx": retained_path,
            "latency_scope": "pure onnxruntime InferenceSession.run() forward pass only; NMS excluded",
            "candidate": candidate_metrics,
            "gate_passed": True,
        }

        if baseline_yaml or baseline_onnx:
            if baseline_onnx:
                base_path = project_path(baseline_onnx)
                if not base_path.is_file():
                    raise FileNotFoundError(f"Baseline ONNX not found: {base_path}")
                base_source = str(base_path)
            else:
                base_path = tmp_root / "baseline.onnx"
                export_yaml_to_onnx(baseline_yaml, base_path, imgsz=imgsz)
                base_source = str(baseline_yaml)

            baseline_metrics = benchmark_onnx_forward(
                base_path, imgsz=imgsz, runs=runs, device=device
            )
            ratio = candidate_metrics["mean_ms"] / max(baseline_metrics["mean_ms"], 1e-9)
            passed = bool(ratio <= max_ratio)
            report.update(
                baseline_source=base_source,
                baseline=baseline_metrics,
                latency_ratio=round(float(ratio), 4),
                max_ratio=float(max_ratio),
                gate_passed=passed,
            )
            return (0 if passed else 2), portable_data(report)

        return 0, portable_data(report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yaml",
        default="configs/yolov8n_bifpn_cbam.yaml",
        help="Candidate model architecture YAML (default: configs/yolov8n_bifpn_cbam.yaml)",
    )
    parser.add_argument(
        "--baseline-yaml",
        help="Optional baseline model architecture YAML for forward-latency ratio gate (e.g. yolov8n.yaml)",
    )
    parser.add_argument(
        "--baseline-onnx",
        help="Optional pre-exported baseline ONNX file for forward-latency ratio gate",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Square export/eval size (default: 640)")
    parser.add_argument("--runs", type=int, default=20, help="Timed forward runs (default: 20)")
    parser.add_argument(
        "--max-ratio",
        type=float,
        default=1.15,
        help="Max allowed candidate/baseline mean forward latency ratio (default: 1.15)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Target inference device: cpu or cuda[:index] (default: cpu)",
    )
    parser.add_argument(
        "--output",
        help="Optional output path to keep exported candidate .onnx (cleaned up automatically if omitted)",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code, report = run_onnx_gate(
            yaml_spec=args.yaml,
            baseline_yaml=args.baseline_yaml,
            baseline_onnx=args.baseline_onnx,
            imgsz=args.imgsz,
            runs=args.runs,
            max_ratio=args.max_ratio,
            device=args.device,
            output=args.output,
        )
    except Exception as exc:
        print(json.dumps({"gate_passed": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
