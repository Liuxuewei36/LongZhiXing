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
