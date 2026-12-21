from pathlib import Path
import cv2
from streamlit.testing.v1 import AppTest


def test_start_pause_resume_and_eof_does_not_count_as_a_frame():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60
    ).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception and app.session_state["running"]
    assert not app.button[1].disabled
    app.button[1].click().run()
    assert not app.exception and not app.session_state["running"]
    app.button[2].click().run()
    assert not app.exception and app.session_state["running"]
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
