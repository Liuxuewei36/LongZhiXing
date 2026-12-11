from pathlib import Path
import cv2
from streamlit.testing.v1 import AppTest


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