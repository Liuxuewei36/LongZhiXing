"""Exercise the local review tool over HTTP with an isolated review pack."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from functools import partial
from hashlib import sha256
from http.client import HTTPConnection
import io
import json
import socket
import tempfile
from threading import Thread
import time
from urllib.error import HTTPError
from urllib.request import HTTPHandler, ProxyHandler, Request, build_opener

import cv2
import pytest
import uvicorn

from scripts.gt_review_web import FrameIndex, create_app


COLUMNS = (
    "track_id", "notes", "review_status", "last_frame_1based", "pred_roi_exit_frame_1based",
    "pred_roi_exit_status", "manual_roi_exit_frame_1based", "final_moi_id", "final_vehicle_class",
    "operator_tag",
)
PREAMBLE = "# 复核中文注释\r\n\r\n# 保留第二条注释与列顺序\r\n"


def write_clip(path, *, frames, offset=20, fps=15):
    size = (128, 96)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    frame = cv2.UMat(size[1], size[0], cv2.CV_8UC3)
    try:
        for index in range(frames):
            level = offset + (index % 30) * 6
            cv2.rectangle(frame, (0, 0), (127, 95), (level, level, level), -1)
            stamp = offset + (index // 30) * 6
            cv2.rectangle(frame, (92, 44), (110, 53), (stamp, stamp, stamp), -1)
            writer.write(frame)
    finally:
        writer.release()


@pytest.fixture
def pack(tmp_path):
    paths = {
        "review_csv": tmp_path / "events_reviewed.csv",
        "overlay_video": tmp_path / "review_cam_4_60s.mp4",
        "raw_video": tmp_path / "cam_4.mp4",
        "hint_csv": tmp_path / "uncounted_roi_tracks_hint.csv",
        "output_csv": tmp_path / "configs" / "val_counting_gt.csv",
    }
    write_clip(paths["raw_video"], frames=901, offset=20)
    write_clip(paths["overlay_video"], frames=900, offset=70)
    manifest = {
        "camera": 4,
        "fps": 15.0,
        "source_video": "Dataset_A/cam_4.mp4",
        "review_video": paths["overlay_video"].name,
        "window_seconds_half_open": [0, 60],
        "rendered_video_frames": 900,
        "frame_indexing": {"first_frame_1based": 1, "last_frame_1based": 900},
    }
    (tmp_path / "review_manifest.json").write_text(
        "\ufeff" + json.dumps(manifest), encoding="utf-8",
    )
    paths["review_csv"].write_text(
        "\ufeff" + PREAMBLE + ",".join(COLUMNS) + "\r\n"
        "12,尾部遮挡,pending,96,97,inferred_border_roi_exit,,4,Car,原表附加列\r\n"
        "15,跟踪中断,pending,418,500,lost_inside_roi,,5,Truck,\r\n",
        encoding="utf-8",
        newline="",
    )
    paths["hint_csv"].write_text(
        "\ufefftrack_id,last_frame_1based,pred_roi_exit_frame_1based,pred_roi_exit_status,"
        "pred_vehicle_class,state_machine_status,zone_sequence\n"
        "28,612,613,inferred_border_roi_exit,Truck,unknown_entry_or_exit_arm,NE\n",
        encoding="utf-8",
    )
    return paths


class BackgroundServer(uvicorn.Server):
    async def startup(self, sockets=None):
        self.loop = asyncio.get_running_loop()
        await super().startup(sockets=sockets)


class PairedHTTPHandler(HTTPHandler):
    """Keep real urllib/Uvicorn HTTP coverage when a sandbox denies TCP binds."""

    def __init__(self, server):
        super().__init__()
        self.server = server

    def http_open(self, request):
        server = self.server

        class Connection(HTTPConnection):
            def connect(self):
                client, peer = socket.socketpair()
                protocol = partial(
                    server.config.http_protocol_class,
                    config=server.config,
                    server_state=server.server_state,
                    app_state=server.lifespan.state,
                )
                try:
                    connected = server.loop.connect_accepted_socket(protocol, peer)
                    asyncio.run_coroutine_threadsafe(connected, server.loop).result(timeout=self.timeout)
                except BaseException:
                    client.close()
                    peer.close()
                    raise
                client.settimeout(self.timeout)
                self.sock = client

        return self.do_open(Connection, request)


@contextmanager
def http_server(app):
    config = uvicorn.Config(app, loop="asyncio", http="h11", ws="none", log_level="warning", lifespan="on")
    server = BackgroundServer(config)
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", 0))
        except PermissionError:
            sockets = []
            base_url = "http://127.0.0.1"
            opener = build_opener(ProxyHandler({}), PairedHTTPHandler(server))
        else:
            sockets = [listener]
            base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
            opener = build_opener(ProxyHandler({}))

        thread = Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 20
            while not server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started, "Uvicorn 启动失败"

            def call(path, payload=None):
                request = Request(base_url + path)
                if payload is not None:
                    request.add_header("Content-Type", "application/json")
                    request.data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                try:
                    response = opener.open(request, timeout=15)
                except HTTPError as error:
                    response = error
                with response:
                    data = response.read()
                    content_type = response.headers.get_content_type()
                    if content_type == "application/json":
                        data = json.loads(data.decode("utf-8").lstrip("\ufeff"))
                    return response.code, content_type, data

            yield call
        finally:
            server.should_exit = True
            thread.join(timeout=20)
            assert not thread.is_alive(), "Uvicorn 未退出"


@pytest.fixture
def request_http(pack):
    with http_server(create_app(**pack)) as request:
        yield request


def test_load_review_and_exact_frame_jpegs(tmp_path, pack, request_http):
    status, kind, html = request_http("/")
    assert (status, kind) == (200, "text/html")
    assert "抓取当前帧 (G)" in html.decode("utf-8").lstrip("\ufeff")

    status, _, review = request_http("/api/review")
    assert status == 200
    assert review["comments"] == ["# 复核中文注释", "# 保留第二条注释与列顺序"]
    assert review["version"] == sha256(pack["review_csv"].read_bytes()).hexdigest()
    assert review["columns"] == list(COLUMNS)
    assert review["rows"][0]["notes"] == "尾部遮挡"
    assert (review["fps"], review["last_frame_1based"]) == (15, 900)
    assert review["routes"][0] == ["NW", "SW", 1, "right"]

    def get_jpeg(path):
        status, media, data = request_http(path)
        assert (status, media) == (200, "image/jpeg")
        assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
        image_path = tmp_path / "response.jpg"
        image_path.write_bytes(data)
        image = cv2.imread(str(image_path))
        assert image is not None and image.shape == (96, 128, 3)
        return data, image

    for source, offset in (("raw", 20), ("overlay", 70)):
        # Read out of order, including the last frame and a rewind, to catch off-by-one errors.
        for frame in (900, 1, 430, 429):
            roi = 1 if source == "raw" else 0
            _, image = get_jpeg(f"/api/frame/{source}/{frame}?roi={roi}")
            assert int(image[48, 64, 1]) == pytest.approx(offset + (frame - 1) % 30 * 6, abs=3)
            assert int(image[48, 100, 1]) == pytest.approx(offset + (frame - 1) // 30 * 6, abs=3)
        for frame in (0, 901):
            assert request_http(f"/api/frame/{source}/{frame}")[0] == 400

    default, yellow = get_jpeg("/api/frame/raw/1")
    assert default == get_jpeg("/api/frame/raw/1?roi=1")[0]
    _, plain = get_jpeg("/api/frame/raw/1?roi=0")
    blue, green, red = yellow[8, 75]
    assert blue < 110 and min(green, red) > 170
    assert max(plain[8, 75]) < 45


def test_save_utf8_backup_conflicts_and_atomic_publication(pack, request_http):
    review_path = pack["review_csv"]
    original = review_path.read_bytes()
    backup = review_path.with_suffix(".csv.bak")
    _, _, first = request_http("/api/review")
    _, _, other_tab = request_http("/api/review")
    rows = first["rows"]
    rows[0]["notes"] = '中文，"车尾已出框"\n第二行'
    status, _, saved = request_http("/api/save", {"version": first["version"], "rows": rows})
    assert status == 200 and backup.read_bytes() == original
    updated = review_path.read_bytes()
    assert saved["version"] == sha256(updated).hexdigest() != first["version"]
    assert updated.startswith((PREAMBLE + ",".join(COLUMNS) + "\r\n").encode("utf-8"))
    assert request_http("/api/review")[2]["rows"] == rows

    status, _, error = request_http("/api/save", {"version": other_tab["version"], "rows": other_tab["rows"]})
    assert status == 409 and "刷新" in error["error"]
    assert review_path.read_bytes() == updated

    # Exactly one of two concurrent writers with the same baseline can win.
    versions = [
        {"version": saved["version"], "rows": [{**rows[0], "notes": note}, *rows[1:]]}
        for note in ("并发标签页甲", "并发标签页乙")
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda payload: request_http("/api/save", payload), versions))
    assert sorted(response[0] for response in responses) == [200, 409]
    winner = versions[0 if responses[0][0] == 200 else 1]
    assert request_http("/api/review")[2]["rows"] == winner["rows"]
    assert backup.read_bytes() == original

    current = request_http("/api/review")[2]
    # A changed comment alone invalidates the base version.
    with review_path.open(encoding="utf-8", newline="") as file:
        external = file.read().lstrip("\ufeff")
    review_path.write_text("# 外部批注\r\n" + external, encoding="utf-8", newline="")
    external_bytes = review_path.read_bytes()
    assert request_http("/api/save", {"version": current["version"], "rows": rows})[0] == 409
    assert review_path.read_bytes() == external_bytes
    assert backup.read_bytes() == original


def test_manual_additions_and_save_then_compile(pack, request_http):
    _, _, review = request_http("/api/review")
    assert review["hints"][0]["last_frame_1based"] == "612"
    _, _, manual = request_http("/api/new-row", {})
    _, _, hinted = request_http("/api/new-row", {"hint_index": 0})
    assert request_http("/api/new-row", {"hint_index": 1})[0] == 400
    for entry in (manual, hinted):
        assert entry["row"]["review_status"] == "pending"
        for field in ("track_id", "manual_roi_exit_frame_1based", "final_moi_id", "final_vehicle_class"):
            assert entry["row"][field] == ""
    assert manual["row"]["last_frame_1based"] == ""
    assert hinted["row"]["last_frame_1based"] == "612"
    assert hinted["row"]["pred_roi_exit_frame_1based"] == ""
    assert "28" in hinted["row"]["notes"]
    assert request_http("/api/review")[2]["version"] == review["version"]

    rows = review["rows"] + [manual["row"], hinted["row"]]
    status, _, saved_pending = request_http("/api/save", {"version": review["version"], "rows": rows})
    assert status == 200
    status, _, pending = request_http("/api/compile", {"version": saved_pending["version"]})
    assert status == 422 and "4 unresolved pending" in pending["error"]
    output = pack["output_csv"]
    assert not output.exists()

    rows[0].update(review_status="confirmed", manual_roi_exit_frame_1based="900")
    rows[1].update(review_status="confirmed", manual_roi_exit_frame_1based="421")
    rows[2].update(review_status="confirmed", manual_roi_exit_frame_1based="810",
                   final_moi_id="6", final_vehicle_class="Truck")
    rows[3].update(review_status="confirmed", manual_roi_exit_frame_1based="618",
                   final_moi_id="3", final_vehicle_class="Car")
    status, _, saved = request_http("/api/save", {"version": saved_pending["version"], "rows": rows})
    assert status == 200
    assert request_http("/api/compile", {"version": saved_pending["version"]})[0] == 409
    assert not output.exists()
    status, _, summary = request_http("/api/compile", {"version": saved["version"]})
    assert status == 200
    assert summary["confirmed_vehicles_total"] == 4
    assert summary["manual_added_vehicles"] == 2
    assert summary["counts_by_moi_class"] == {"3_Car": 1, "4_Car": 1, "5_Truck": 1, "6_Truck": 1}
    gt_bytes = output.read_bytes()
    gt_text = gt_bytes.decode("utf-8").lstrip("\ufeff")
    records = list(csv.DictReader(io.StringIO(gt_text.partition("\n")[2])))
    assert len(records) == 24
    assert {row["video"] for row in records} == {"cam_4.mp4"}
    assert {row["frame_window_1based"] for row in records} == {"1..900"}
    assert sum(int(row["count"]) for row in records) == 4

    rows[3]["review_status"] = "pending"
    status, _, saved = request_http("/api/save", {"version": saved["version"], "rows": rows})
    assert status == 200
    status, _, error = request_http("/api/compile", {"version": saved["version"]})
    assert status == 422 and "unresolved pending" in error["error"]
    assert output.read_bytes() == gt_bytes


@pytest.mark.parametrize(
    "source,fps,count,match",
    [("raw", 14, 900, "15 fps"), ("raw", 15, 899, "1..900"), ("overlay", 15, 901, "1..900")],
)
def test_index_rejects_mismatched_video(tmp_path, source, fps, count, match):
    video = tmp_path / "clip.mp4"
    write_clip(video, frames=count, fps=fps)
    with tempfile.TemporaryFile(dir=tmp_path) as cache:
        with pytest.raises(ValueError, match=match):
            FrameIndex(cache, 15.0, 900).index_video(source, video)
