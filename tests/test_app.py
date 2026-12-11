from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from streamlit.testing.v1 import AppTest
import app as app_module
from core.lane_tracker import LaneCounter


def test_start_pause_resume_and_eof_does_not_count_as_a_frame():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=60
    ).run()

    assert not app.exception

    # 新增：显式选择几何测试视频
    video_source = next(
        s for s in app.selectbox if s.label == "视频源"
    )
    video_source.select("几何单元测试（颜色检测）").run()

    # 新增：固定使用 CPU，避免依赖 GPU 环境
    device = next(
        s for s in app.selectbox if s.label == "推理设备"
    )
    device.select("cpu").run()

    assert not app.exception
    assert not app.button[0].disabled

    # 测试开始运行
    app.button[0].click().run()
    assert not app.exception and app.session_state["running"]

    # 测试暂停
    assert not app.button[1].disabled
    app.button[1].click().run()
    assert not app.exception and not app.session_state["running"]

    # 测试继续运行
    app.button[2].click().run()
    assert not app.exception and app.session_state["running"]

    # 测试视频结束及帧数统计
    pipeline = app.session_state["pipeline"]
    previous_samples = len(pipeline["accel"].samples)

    last = pipeline["info"]["frames"] - 1
    pipeline["capture"].set(cv2.CAP_PROP_POS_FRAMES, last)
    pipeline["tracker"].frame_index = last

    app.run()

    assert not app.exception
    assert not app.session_state["running"]
    assert len(pipeline["accel"].samples) == previous_samples + 1
    assert pipeline["tracker"].frame_index == pipeline["info"]["frames"]
    assert app.button[2].disabled


def test_build_events_dataframe_non_moi_populates_direction_from_movement():
    counter = LaneCounter()
    counter.update(np.array([[180, 570, 220, 630, 1, 0.95, 2]], np.float32), 0, (1000, 1000), 0.0)
    counter.update(np.array([[180, 370, 220, 430, 1, 0.95, 2]], np.float32), 1, (1000, 1000), 0.04)
    assert len(counter.events) == 1
    assert "movement" in counter.events[0] and "direction" not in counter.events[0]

    df = app_module.build_events_dataframe(counter.events, is_moi=False)
    assert list(df.columns) == [
        "frame",
        "timestamp_s",
        "track_id",
        "lane",
        "direction",
        "vehicle",
        "confidence",
    ]
    assert len(df) == 1
    assert df.loc[0, "lane"] == "上行1"
    assert df.loc[0, "direction"] == "上行"
    assert "direction" not in counter.events[0]


def test_build_events_dataframe_moi_preserves_direction_and_moi_columns():
    moi_event = {
        "frame": 10,
        "frame_id": 11,
        "timestamp_s": 1.0,
        "confirmed_frame": 10,
        "track_id": 7,
        "lane": "画面左转",
        "direction": "画面左转",
        "movement_id": 1,
        "official_movement": "右转",
        "vehicle_class_id": 1,
        "vehicle": "Car",
        "confidence": 0.88,
        "exit_kind": "observed_roi_exit",
        "exit_edge": "left",
        "last_seen_frame": 10,
    }
    df = app_module.build_events_dataframe([moi_event], is_moi=True)
    assert len(df) == 1
    assert df.loc[0, "direction"] == "画面左转"
    assert df.loc[0, "official_movement"] == "右转"
    assert df.loc[0, "movement_id"] == 1
    assert df.loc[0, "exit_kind"] == "observed_roi_exit"


def test_can_resume_pipeline_requires_paused_and_open_capture():
    open_cap = SimpleNamespace(isOpened=lambda: True)
    closed_cap = SimpleNamespace(isOpened=lambda: False)

    assert app_module.can_resume_pipeline(False, {"capture": open_cap}, "已暂停；保留计数与跟踪状态")
    assert not app_module.can_resume_pipeline(True, {"capture": open_cap}, "运行中")
    assert not app_module.can_resume_pipeline(False, {"capture": closed_cap}, "处理失败：decode error")
    assert not app_module.can_resume_pipeline(False, {"capture": open_cap}, "视频已结束")
    assert not app_module.can_resume_pipeline(False, None, "等待启动")


def test_discard_eof_sample_guards_empty_queue():
    empty_accel = SimpleNamespace(samples=[], last_ms=15.0)
    app_module.discard_eof_sample(empty_accel)
    assert empty_accel.samples == []
    assert empty_accel.last_ms == 0.0

    single_accel = SimpleNamespace(samples=[3.2], last_ms=3.2)
    app_module.discard_eof_sample(single_accel)
    assert single_accel.samples == []
    assert single_accel.last_ms == 0.0

    multi_accel = SimpleNamespace(samples=[12.0, 18.5, 0.4], last_ms=0.4)
    app_module.discard_eof_sample(multi_accel)
    assert multi_accel.samples == [12.0, 18.5]
    assert multi_accel.last_ms == 18.5


def test_save_ui_runtime_writes_once_when_frame_count_differs_from_nominal(tmp_path):
    counter = SimpleNamespace(counts={"上行1": {"轿车": 1}}, events=[{"track_id": 1}])
    pipeline = {
        "accel": SimpleNamespace(
            info=lambda: {"device": "cpu"},
            summary=lambda: {"samples": 299, "mean_ms": 12.0},
            samples=[12.0] * 299,
        ),
        "detector": SimpleNamespace(name="yolov8n.pt"),
        "tracker": SimpleNamespace(frame_index=299, counter=counter),
        "info": {"frames": 300},
        "moi_mode": False,
        "path": "data/demo_traffic.mp4",
    }
    assert app_module.save_ui_runtime(pipeline, root=tmp_path) is True
    assert (tmp_path / "reports" / "ui_runtime.json").is_file()
    # Second call on same stopped pipeline must not write duplicate run files
    assert app_module.save_ui_runtime(pipeline, root=tmp_path) is False
    assert len(list((tmp_path / "reports" / "ui_runs").glob("*.json"))) == 1

    zero_frame_pipeline = {
        **pipeline,
        "runtime_saved": False,
        "tracker": SimpleNamespace(frame_index=0, counter=counter),
    }
    assert app_module.save_ui_runtime(zero_frame_pipeline, root=tmp_path) is False


def test_aic21_page_eof_message_and_relative_custom_weights():
    import importlib.util

    page_path = Path(__file__).resolve().parents[1] / "pages" / "01_AIC21_Auto_Movement.py"
    spec = importlib.util.spec_from_file_location("aic21_page", page_path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)

    msg = page.completion_message(decoded=599, target=600, nominal=3000, eof=True)
    assert "自然 EOF" in msg and "599" in msg and "3000" in msg

    import pytest

    with pytest.raises(RuntimeError, match="首帧解码失败"):
        page.completion_message(decoded=0, target=600, nominal=3000, eof=True)

    resolved = page.resolve_custom_weights("weights/bifpn_cbam.pt")
    assert resolved == (Path(__file__).resolve().parents[1] / "weights" / "bifpn_cbam.pt").resolve()


def test_stage9_extract_natural_eof_succeeds_and_zero_frame_raises(monkeypatch, tmp_path):
    import pytest
    import run_aic21_stage9 as stage9
    import core.detector as det_mod
    import core.hardware_accel as hw_mod
    import utils.prepare_aic21_dataset as prep_mod

    class FakeCap:
        def __init__(self, frames_to_yield, nominal=10):
            self._remaining = frames_to_yield
            self._nominal = nominal

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 10.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(self._nominal)
            return 0.0

        def read(self):
            if self._remaining <= 0:
                return False, None
            self._remaining -= 1
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(
        hw_mod,
        "HardwareAccelerator",
        lambda device, imgsz: SimpleNamespace(
            synchronize=lambda: None, info=lambda: {"device": "cpu"}
        ),
    )
    monkeypatch.setattr(
        det_mod,
        "YOLODetector",
        lambda acc, weights, warmup=False, lane_tiles=False: SimpleNamespace(
            name="yolov8n.pt",
            detect=lambda frame, conf=0.1: np.empty((0, 6), dtype=np.float32),
        ),
    )
    monkeypatch.setattr(prep_mod, "new_bytetrack", lambda fps, h, l: object())
    monkeypatch.setattr(
        prep_mod,
        "update_bytetrack",
        lambda tracker, dets, frame: np.empty((0, 8), dtype=float),
    )

    args = SimpleNamespace(device="cpu", imgsz=416, weights=None, seconds=0)
    video_file = tmp_path / "cam_10.mp4"
    video_file.write_bytes(b"stub")

    monkeypatch.setattr(stage9.cv2, "VideoCapture", lambda _: FakeCap(8, nominal=10))
    data = stage9.extract(video_file, args)
    assert data["metadata"]["processed_frames"] == 8
    assert data["metadata"]["nominal_frames"] == 10
    assert data["metadata"]["frame_count_diff"] == -2
    assert "自然 EOF" in data["metadata"]["decode_state"]

    monkeypatch.setattr(stage9.cv2, "VideoCapture", lambda _: FakeCap(0, nominal=10))
    with pytest.raises(RuntimeError, match="No decoded frames"):
        stage9.extract(video_file, args)


