"""Local, integer-frame reviewer for the cam_4 validation clip."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager, contextmanager
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
from threading import Lock

import cv2
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
PACK = Path("reports/gt_review/cam_4_60s")
REVIEW_CSV = PACK / "events_reviewed.csv"
OVERLAY_VIDEO = PACK / "review_cam_4_60s.mp4"
RAW_VIDEO = Path("data/AIC21_Track1_Vehicle_Counting/Dataset_A/cam_4.mp4")
HINT_CSV = PACK / "uncounted_roi_tracks_hint.csv"
OUTPUT_CSV = Path("configs/val_counting_gt.csv")
REVIEW_FIELDS = {
    "review_status", "track_id", "last_frame_1based", "manual_roi_exit_frame_1based",
    "final_moi_id", "final_vehicle_class", "notes",
}
CONFLICT_MESSAGE = "磁盘上的复核表已更新。请刷新页面后重新加载再保存。"
NO_STORE = {"Cache-Control": "no-store"}

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8").lstrip("\ufeff"))


def load_manifest(path: Path, raw_video: Path) -> dict:
    manifest = read_json(path)
    try:
        indexing = manifest["frame_indexing"]
        window = (
            manifest["camera"], manifest["fps"], indexing["first_frame_1based"],
            indexing["last_frame_1based"], manifest["rendered_video_frames"],
            manifest["window_seconds_half_open"],
        )
        source_name = Path(manifest.get("video_name") or manifest["source_video"]).name
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: 缺少复核窗口或片源信息") from exc
    if window != (4, 15.0, 1, 900, 900, [0, 60]):
        raise ValueError(f"{path}: 需要 cam_4、15 fps、1..900 帧和 [0, 60)s 窗口")
    if raw_video.name != source_name:
        raise ValueError(f"{raw_video.name}: 原片应与清单中的 {source_name} 一致")
    return manifest


class FrameIndex:
    """Offset table over an ephemeral JPEG cache populated in decode order."""

    def __init__(self, cache, fps: float, last_frame: int):
        self.cache = cache
        self.fps = fps
        self.last_frame = last_frame
        self.offsets = {("raw", False): [], ("raw", True): [], ("overlay", False): []}
        self.lock = Lock()

    def index_video(self, source: str, path: Path, roi=()) -> None:
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"无法打开视频 {path}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isclose(fps, self.fps, rel_tol=0, abs_tol=1e-3):
                raise ValueError(f"{path.name}: {fps:g} fps，清单要求 {self.fps:g} fps")
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            too_short = 0 < count < self.last_frame
            extra_overlay_frames = source == "overlay" and count > self.last_frame
            if too_short or extra_overlay_frames:
                raise ValueError(f"{path.name}: 帧数 {count:g} 与复核窗口 1..{self.last_frame} 不匹配")

            vertices = []
            dimensions = None
            for number in range(1, self.last_frame + 1):
                ok, image = capture.read()
                if not ok or image is None:
                    raise ValueError(f"{path.name}: 无法顺序解码源帧 {number}")
                height, width = image.shape[:2]
                if dimensions is None:
                    dimensions = (height, width)
                    vertices = [
                        (min(width - 1, round(x * width)), min(height - 1, round(y * height)))
                        for x, y in roi
                    ]
                elif image.shape[:2] != dimensions:
                    raise ValueError(f"{path.name}: 源帧 {number} 的分辨率发生变化")

                self._append(source, False, number, image)
                if vertices:
                    for start, end in zip(vertices, vertices[1:] + vertices[:1]):
                        cv2.line(image, start, end, (0, 255, 255), 2, cv2.LINE_AA)
                    self._append(source, True, number, image)
            if source == "overlay" and capture.grab():
                raise ValueError(f"{path.name}: 叠加片在源帧 {self.last_frame} 后还有画面")
        finally:
            capture.release()

    def _append(self, source: str, roi: bool, number: int, image) -> None:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError(f"{source}: 无法编码源帧 {number} 的 JPEG")
        start = self.cache.tell()
        size = self.cache.write(memoryview(encoded))
        self.offsets[source, roi].append((start, size))

    def jpeg(self, source: str, roi: bool, number: int) -> bytes:
        start, size = self.offsets[source, roi][number - 1]
        with self.lock:
            self.cache.seek(start)
            return self.cache.read(size)


@dataclass
class CSVTable:
    preamble: str
    columns: list[str]
    rows: list[dict[str, str]]
    newline: str

    @classmethod
    def parse(cls, content: bytes) -> CSVTable:
        body = io.StringIO(content.decode("utf-8").lstrip("\ufeff"), newline="")
        preamble = []
        while True:
            offset = body.tell()
            line = body.readline()
            if not line or (line.strip() and not line.lstrip().startswith("#")):
                body.seek(offset)
                break
            preamble.append(line)
        reader = csv.DictReader(body, strict=True)
        columns = reader.fieldnames
        if not columns or len(set(columns)) != len(columns) or "" in columns:
            raise ValueError("CSV 缺少有效的列名，或含有重复列名")
        rows = []
        for row in reader:
            if None in row:
                raise ValueError(f"CSV 第 {len(preamble) + reader.line_num} 行的字段多于表头")
            rows.append({key: value if value is not None else "" for key, value in row.items()})
        return cls("".join(preamble), columns, rows, "\r\n" if line.endswith("\r\n") else "\n")

    def serialize(self, rows: list[dict[str, str]]) -> bytes:
        columns = set(self.columns)
        for number, row in enumerate(rows, 1):
            if (
                not isinstance(row, dict) or set(row) != columns
                or any(not isinstance(value, str) for value in row.values())
            ):
                raise ValueError(f"第 {number} 条记录与 CSV 表头不匹配，字段值须为文本")

        buffer = io.StringIO(newline="")
        buffer.write(self.preamble)
        newline = "\r\n" if any("\r" in value for row in rows for value in row.values()) else self.newline
        writer = csv.DictWriter(buffer, self.columns, lineterminator=newline)
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")


@contextmanager
def staged_bytes(target: Path, content: bytes):
    # Byte-for-byte staging also keeps the original BOM and line endings in the backup.
    path = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as file:
            path = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        yield path
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


class ReviewFiles:
    def __init__(self, path: Path, output: Path, manifest: dict, hints: list[dict[str, str]]):
        self.path = path
        self.output = output
        self.manifest = manifest
        self.hints = hints
        self.lock = Lock()

    def load(self) -> dict:
        content = self.path.read_bytes()
        table = self.parse_review(content)
        return {
            "version": sha256(content).hexdigest(),
            "comments": [line for line in table.preamble.splitlines() if line.lstrip().startswith("#")],
            "columns": table.columns,
            "rows": table.rows,
        }

    @staticmethod
    def parse_review(content: bytes) -> CSVTable:
        table = CSVTable.parse(content)
        missing = REVIEW_FIELDS - set(table.columns)
        if missing:
            raise ValueError(f"复核 CSV 缺少列 {', '.join(sorted(missing))}")
        return table

    def new_row(self, hint_index: int | None) -> dict:
        table = self.parse_review(self.path.read_bytes())
        row = dict.fromkeys(table.columns, "")
        row["review_status"] = "pending"
        if hint_index is not None:
            if type(hint_index) is not int or not 0 <= hint_index < len(self.hints):
                raise ValueError("漏检提示索引无效")
            hint = self.hints[hint_index]
            row["last_frame_1based"] = hint.get("last_frame_1based", "")
            row["notes"] = f"漏检提示 track_id={hint.get('track_id', '')}"
        return row

    def _checked_bytes(self, version: str) -> bytes:
        if not isinstance(version, str) or not version:
            raise ValueError("缺少复核表的基线版本，请重新加载页面")
        try:
            content = self.path.read_bytes()
        except FileNotFoundError as exc:
            raise HTTPException(409, CONFLICT_MESSAGE) from exc
        if sha256(content).hexdigest() != version:
            raise HTTPException(409, CONFLICT_MESSAGE)
        return content

    def save(self, version: str, rows: list[dict[str, str]]) -> dict:
        with self.lock:
            original = self._checked_bytes(version)
            if not isinstance(rows, list):
                raise ValueError("保存请求须包含记录列表 rows")
            updated = self.parse_review(original).serialize(rows)
            backup = self.path.with_suffix(self.path.suffix + ".bak")
            with staged_bytes(self.path, updated) as staged:
                if not backup.exists():
                    with staged_bytes(backup, original) as backup_stage:
                        try:
                            os.link(backup_stage, backup)
                        except FileExistsError:
                            pass
                self._checked_bytes(version)
                os.replace(staged, self.path)
        return {"version": sha256(updated).hexdigest()}

    def compile(self, version: str) -> dict:
        with self.lock:
            content = self._checked_bytes(version)
            from scripts.gt_review_pack import compile_reviewed_gt

            self.output.parent.mkdir(parents=True, exist_ok=True)
            with (
                staged_bytes(self.path, content) as snapshot,
                tempfile.TemporaryDirectory(dir=self.output.parent, prefix=".gt-review-") as directory,
            ):
                target = Path(directory) / self.output.name
                try:
                    result = compile_reviewed_gt(
                        snapshot,
                        manifest=self.path.parent / "review_manifest.json",
                        video=self.manifest.get("video_name") or Path(self.manifest["source_video"]).name,
                        camera=self.manifest["camera"],
                        max_frames=self.manifest["frame_indexing"]["last_frame_1based"],
                        duration_sec=self.manifest["window_seconds_half_open"][1],
                        output_csv=target,
                    )
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                self._checked_bytes(version)
                os.replace(target, self.output)
        return {**result, "review_csv": str(self.path), "output_csv": str(self.output)}


def create_app(
    *,
    review_csv: str | Path = REVIEW_CSV,
    overlay_video: str | Path = OVERLAY_VIDEO,
    raw_video: str | Path = RAW_VIDEO,
    hint_csv: str | Path = HINT_CSV,
    output_csv: str | Path = OUTPUT_CSV,
) -> Starlette:
    review_path, overlay_path, raw_path, hint_path, output_path = (
        (ROOT / path).resolve() for path in (review_csv, overlay_video, raw_video, hint_csv, output_csv)
    )
    manifest_path = review_path.parent / "review_manifest.json"
    if output_path in {review_path, manifest_path, overlay_path, raw_path, hint_path}:
        raise ValueError("GT 输出路径须与复核输入文件不同")

    @asynccontextmanager
    async def lifespan(app):
        manifest = load_manifest(manifest_path, raw_path)
        camera = str(manifest["camera"])
        fps = manifest["fps"]
        last = manifest["frame_indexing"]["last_frame_1based"]
        scene = read_json(ROOT / "configs/aic21_scene_library.json")["scenes"][camera]
        topology = read_json(ROOT / "configs/aic21_verified_topology.json")["scenes"][camera]
        hints = CSVTable.parse(hint_path.read_bytes()).rows
        files = ReviewFiles(review_path, output_path, manifest, hints)
        files.load()
        app.state.files = files
        app.state.metadata = {
            "fps": fps,
            "last_frame_1based": last,
            "routes": sorted(topology["routes"], key=lambda route: route[2]),
            "hints": hints,
            "output_csv": str(output_path.relative_to(ROOT)) if output_path.is_relative_to(ROOT) else str(output_path),
        }
        with tempfile.TemporaryFile(dir=review_path.parent) as cache:
            frames = FrameIndex(cache, fps, last)
            logger = logging.getLogger("uvicorn.error")
            logger.info("Indexing %s, frames 1..%d", raw_path.name, last)
            frames.index_video("raw", raw_path, scene["roi_normalized"])
            logger.info("Indexing %s, frames 1..%d", overlay_path.name, last)
            frames.index_video("overlay", overlay_path)
            app.state.frames = frames
            yield

    def page(request):
        return HTMLResponse(PAGE, headers=NO_STORE)

    def review(request):
        return json_response({**request.app.state.files.load(), **request.app.state.metadata})

    def frame(request):
        source = request.path_params["source"]
        roi = request.query_params.get("roi", "1")
        frames = request.app.state.frames
        try:
            number = int(request.path_params["frame_1based"])
        except ValueError:
            number = 0
        if not 1 <= number <= frames.last_frame:
            raise ValueError(f"源帧号须为 1..{frames.last_frame} 的整数")
        if source not in ("raw", "overlay") or roi not in ("0", "1"):
            raise ValueError("片源须为 raw 或 overlay，ROI 开关须为 0 或 1")
        return Response(
            frames.jpeg(source, source == "raw" and roi == "1", number),
            media_type="image/jpeg",
            headers=NO_STORE,
        )

    async def new_row(request):
        body = await request_object(request)
        row = await run_in_threadpool(request.app.state.files.new_row, body.get("hint_index"))
        return json_response({"row": row})

    async def save(request):
        body = await request_object(request)
        result = await run_in_threadpool(request.app.state.files.save, body.get("version"), body.get("rows"))
        return json_response(result)

    async def compile_gt(request):
        body = await request_object(request)
        result = await run_in_threadpool(request.app.state.files.compile, body.get("version"))
        return json_response(result)

    async def problems(request, error):
        if isinstance(error, HTTPException):
            return json_response({"error": error.detail}, error.status_code)
        return json_response({"error": str(error)}, 500 if isinstance(error, OSError) else 400)

    return Starlette(
        routes=[
            Route("/", page),
            Route("/api/review", review),
            Route("/api/frame/{source}/{frame_1based}", frame),
            Route("/api/new-row", new_row, methods=["POST"]),
            Route("/api/save", save, methods=["POST"]),
            Route("/api/compile", compile_gt, methods=["POST"]),
        ],
        lifespan=lifespan,
        exception_handlers={HTTPException: problems, ValueError: problems, csv.Error: problems, OSError: problems},
    )


async def request_object(request) -> dict:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(415, "请求须使用 application/json")
    body = await request.json()
    if not isinstance(body, dict):
        raise ValueError("请求内容须为 JSON 对象")
    return body


def json_response(content: dict, status: int = 200) -> JSONResponse:
    return JSONResponse(content, status_code=status, headers=NO_STORE)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cam_4 人工复核</title>
<style>
  :root {
    color: #1c2927; background: #f3f5f2; font: 14px/1.45 system-ui, sans-serif;
    --surface: #fff; --line: #d7dfd9; --muted: #52635c; --accent: #155b4c;
    --confirmed: #18744d; --drop: #a23b36; --pending: #8b5a18;
  }
  * { box-sizing: border-box; }
  body { margin: 0; }
  h1, h2, p { margin: 0; }
  h1 { font-size: 21px; }
  h2 { font-size: 15px; }
  button, input, select, textarea { font: inherit; color: inherit; }
  button, select, input[type=number], textarea {
    border: 1px solid var(--line); border-radius: 6px; padding: 5px 9px; background: white;
  }
  button:not(:disabled), select, input[type=checkbox], input[type=range] { cursor: pointer; }
  button:enabled:hover, button[aria-pressed=true] { background: #e2f0ea; border-color: #79a694; }
  button.primary { background: var(--accent); color: white; border-color: var(--accent); }
  button.primary:enabled:hover { background: #0b4438; }
  button:disabled { opacity: .48; }
  :focus-visible { outline: 2px solid #307462; outline-offset: 2px; }
  [hidden] { display: none !important; }
  .topbar, .toolbar, .controls, .choices, .section-head, .totals {
    display: flex; align-items: center; flex-wrap: wrap; gap: 7px 10px;
  }
  .topbar, .section-head { justify-content: space-between; }
  .topbar {
    padding: 10px 18px; border-bottom: 1px solid var(--line); background: var(--surface);
  }
  .toolbar { font-size: 13px; }
  .muted { color: var(--muted); }
  .layout {
    padding: 12px; display: grid; align-items: start; gap: 12px;
    grid-template-columns: minmax(0, 1fr) minmax(355px, 402px);
  }
  .panel { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }
  .viewer { position: sticky; top: 12px; overflow: hidden; }
  .hud {
    display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
    gap: 2px 12px; padding: 9px 12px; color: #d6eee5; background: #19342e;
  }
  #hud { font-weight: 650; font-variant-numeric: tabular-nums; }
  #frame-state { font-size: 12px; color: #bde1d3; }
  .stage {
    display: grid; grid-template: minmax(0, 1fr) / minmax(0, 1fr); place-items: center;
    overflow: hidden; color: #bfcac5; background: #101715;
    height: clamp(230px, calc(100dvh - 292px), 770px);
  }
  .stage img { display: block; width: 100%; height: 100%; min-height: 0; object-fit: contain; }
  .player-controls, .directions { padding: 8px 11px; }
  .player-controls { display: grid; gap: 7px; }
  .controls form { display: inline-flex; gap: 4px; }
  #number { width: 65px; font-variant-numeric: tabular-nums; }
  input[type=range] { min-width: 82px; flex: 1; accent-color: var(--accent); }
  input[type=checkbox] { accent-color: var(--accent); }
  .key-help { font-size: 12px; }
  .directions { border-top: 1px solid var(--line); }
  .route-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 5px; }
  .directions .route-grid { margin-top: 5px; }
  .route-group { background: #f2f7f4; border-radius: 6px; padding: 5px 7px; }
  .route-group strong { display: block; margin-bottom: 3px; color: var(--accent); }
  .route-group span { display: inline-block; margin-right: 8px; font-size: 12px; white-space: nowrap; }
  .review { padding: 10px; display: grid; gap: 9px; }
  .review > section, #editor, .review > details { border-top: 1px solid var(--line); padding-top: 8px; }
  .totals { font-size: 12px; justify-content: space-between; font-variant-numeric: tabular-nums; }
  .progress { display: flex; height: 6px; border-radius: 4px; overflow: hidden; background: #e5ebe6; margin-top: 5px; }
  .progress [data-state=confirmed] { background: var(--confirmed); }
  .progress [data-state=drop] { background: var(--drop); }
  .progress [data-state=pending] { background: #c8994d; }
  .scroll { max-height: min(29vh, 250px); overflow: auto; margin-top: 5px; }
  table { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { padding: 4px 5px; border-bottom: 1px solid #e5ebe6; text-align: left; }
  th { position: sticky; top: 0; z-index: 1; background: #f2f7f4; }
  #rows tr { cursor: pointer; }
  #rows tr:hover, #rows tr[data-selected=true] { background: #e2f0ea; }
  #rows button { padding: 2px 5px; }
  [data-state=confirmed] { color: var(--confirmed); }
  [data-state=drop] { color: var(--drop); }
  [data-state=pending] { color: var(--pending); }
  #editor { min-width: 0; margin: 0; border-width: 1px 0 0; padding-inline: 0; }
  .editor-body { display: grid; gap: 7px; }
  #moi-buttons button { display: block; width: 100%; text-align: left; margin-top: 2px; font-size: 12px; }
  #notes { display: block; margin-top: 2px; width: 100%; min-height: 48px; resize: vertical; }
  summary { cursor: pointer; font-weight: 650; }
  #hints th:last-child, #hints td:last-child { text-align: right; }
  #hints button { font-size: 12px; padding: 2px 5px; }
  #message { overflow-wrap: anywhere; font-size: 13px; }
  #message.error { color: #8b2822; background: #fcedeb; border-radius: 6px; padding: 6px 8px; }
  kbd { padding: 0 3px; background: #edf1ee; border-radius: 3px; font-size: .95em; }
  @media (max-width: 870px) {
    .layout { grid-template-columns: minmax(0, 1fr); }
    .viewer { position: static; }
    .stage { height: auto; aspect-ratio: 4 / 3; }
  }
  @media (max-width: 460px) { .route-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
<body>
<header class="topbar">
  <h1>cam_4 人工复核</h1>
  <div class="toolbar">
    <span id="save-state" class="muted">正在加载</span>
    <button id="save" type="button" disabled>保存草稿</button>
    <button id="compile" class="primary" type="button" disabled>校验并生成 configs/val_counting_gt.csv</button>
  </div>
</header>
<main class="layout">
  <section class="panel viewer" aria-label="逐帧画面">
    <div class="hud">
      <span id="hud">正在加载画面</span>
      <span id="frame-state" role="status"></span>
    </div>
    <div id="stage" class="stage"></div>
    <div class="player-controls">
      <div class="controls">
        <button id="raw" type="button" aria-pressed="true">原片</button>
        <button id="overlay" type="button" aria-pressed="false">叠加片</button>
        <label><input id="roi" type="checkbox" checked> ROI 细线</label>
        <button id="play" type="button">播放</button>
        <label>倍速
          <select id="speed">
            <option value="0.25">0.25x</option><option value="0.5">0.5x</option>
            <option value="0.75">0.75x</option><option value="1" selected>1x</option>
            <option value="1.5">1.5x</option>
          </select>
        </label>
      </div>
      <div class="controls">
        <button id="first" type="button">首帧</button>
        <input id="timeline" type="range" aria-label="目标帧" min="1" max="900" value="1">
        <button id="last" type="button">末帧</button>
        <form id="jump">
          <input id="number" type="number" aria-label="跳转帧号" min="1" max="900" step="1" value="1" required>
          <button type="submit">跳转</button>
        </form>
      </div>
      <p class="muted key-help"><kbd>←</kbd> <kbd>→</kbd> ±1 帧 ·
        <kbd>Shift</kbd> + 方向键 ±10 帧 · <kbd>Space</kbd> 播放/暂停 · <kbd>G</kbd> 抓取显示帧</p>
    </div>
    <section class="directions" aria-label="MOI 方向速查">
      <h2>方向速查</h2>
      <div id="legend" class="route-grid"></div>
    </section>
  </section>
  <aside class="panel review" aria-label="复核记录">
    <div>
      <div id="totals" class="totals" aria-label="复核进度"></div>
      <div id="progress" class="progress" aria-hidden="true"></div>
    </div>
    <section>
      <div class="section-head">
        <h2>复核记录</h2>
        <button id="add" type="button" disabled>+ 新增漏检车</button>
      </div>
      <div class="scroll">
        <table>
          <thead><tr><th>记录</th><th>定位帧</th><th>MOI</th><th>车型</th><th>状态</th></tr></thead>
          <tbody id="rows"></tbody>
        </table>
      </div>
    </section>
    <p id="choose-row" class="muted">选择一条记录开始复核。</p>
    <fieldset id="editor" hidden>
      <div class="editor-body">
        <div class="section-head">
          <h2 id="edit-title">编辑记录</h2>
          <span id="exit-frame">退出帧 —</span>
        </div>
        <button id="capture" type="button" disabled>抓取当前帧 (G)</button>
        <div id="moi-buttons" class="route-grid" aria-label="选择 MOI"></div>
        <div id="classes" class="choices" aria-label="车型">
          <button type="button" data-value="Car">Car</button>
          <button type="button" data-value="Truck">Truck</button>
        </div>
        <div id="statuses" class="choices" aria-label="复核状态">
          <button type="button" data-state="confirmed">confirmed</button>
          <button type="button" data-state="drop">drop</button>
          <button type="button" data-state="pending">pending</button>
        </div>
        <p id="confirm-help" class="muted key-help" hidden>抓取实际退出帧并核对 MOI、车型后可确认。</p>
        <label>备注 <textarea id="notes" rows="2"></textarea></label>
      </div>
    </fieldset>
    <details>
      <summary id="hint-title">漏检提示</summary>
      <div class="scroll">
        <table>
          <thead><tr><th>轨迹</th><th>末帧</th><th>提示</th><th></th></tr></thead>
          <tbody id="hints"></tbody>
        </table>
      </div>
    </details>
    <p id="message" role="status" hidden></p>
    <section id="summary" hidden>
      <h2>MOI 汇总</h2>
      <p id="summary-total" class="muted"></p>
      <div class="scroll">
        <table>
          <thead><tr><th>MOI</th><th>Car</th><th>Truck</th><th>合计</th></tr></thead>
          <tbody id="summary-rows"></tbody>
        </table>
      </div>
    </section>
  </aside>
</main>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const states = ["confirmed", "drop", "pending"];
const moveLabel = {right: "右转", straight: "直行", left: "左转"};
const frameLabel = (frame) => String(frame).padStart(4, "0");
let review = null;
let selected = -1;
let dirty = false;
let busy = false;
let source = "raw";
let requested = null;
let rendered = null;
let loadFailed = false;
let playing = false;
let timer;

const node = (tag, text) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
};

function button(label, action) {
  const element = node("button", label);
  element.type = "button";
  if (action) element.addEventListener("click", action);
  return element;
}

function cells(row, values) {
  for (const value of values) {
    const td = node("td");
    if (value instanceof Node) td.append(value);
    else td.textContent = value;
    row.append(td);
  }
  return row;
}

async function api(path, data) {
  const options = data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  };
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || String(response.status));
  return body;
}

function message(text, error = false) {
  $("message").textContent = text;
  $("message").hidden = !text;
  $("message").classList.toggle("error", error);
}

function setBusy(value) {
  busy = value;
  for (const id of ["save", "compile", "add"]) $(id).disabled = busy || !review;
  for (const control of $("hints").querySelectorAll("[data-add]")) control.disabled = busy;
  $("editor").disabled = busy;
  $("save-state").textContent = busy ? "处理中" : dirty ? "未保存" : "已加载磁盘版本";
  syncCapture();
}

function markDirty() {
  dirty = true;
  $("save-state").textContent = "未保存";
  $("summary").hidden = true;
}

function syncCapture() {
  $("capture").disabled = busy || selected < 0 || rendered === null || rendered !== requested;
}

function updateHud() {
  if (rendered) {
    const time = ((rendered.frame - 1) / review.fps).toFixed(3);
    const name = rendered.source === "overlay" ? "叠加片" : rendered.roi ? "原片 + ROI" : "原片";
    $("hud").textContent = "显示帧: " + frameLabel(rendered.frame) + " / " + review.last_frame_1based
      + " (1-based) | 时间: " + time + "s | 片源: " + name;
  }
  $("frame-state").textContent = rendered === requested ? "" : loadFailed
    ? "目标帧加载失败，请重试跳转" : "正在加载 F" + frameLabel(requested.frame);
  syncCapture();
}

function requestFrame(frame) {
  if (!review) return;
  clearTimeout(timer);
  const pending = requested !== rendered ? requested : null;
  const candidate = new Image();
  const target = {
    frame: Math.max(1, Math.min(review.last_frame_1based, frame)),
    source, roi: source === "raw" && $("roi").checked, started: performance.now(), image: candidate,
  };
  requested = target;
  if (pending) pending.image.removeAttribute("src");
  loadFailed = false;
  $("timeline").value = target.frame;
  $("number").value = target.frame;
  updateHud();

  candidate.alt = "源帧 " + frameLabel(target.frame);
  candidate.onload = () => requestAnimationFrame(() => {
    if (requested !== target) return;
    $("stage").replaceChildren(candidate);
    rendered = target;
    updateHud();
    schedulePlayback(target.started);
  });
  candidate.onerror = () => {
    if (requested !== target) return;
    loadFailed = true;
    pause();
    updateHud();
  };
  candidate.src = "/api/frame/" + target.source + "/" + target.frame + "?roi=" + Number(target.roi);
}

function pause() {
  playing = false;
  clearTimeout(timer);
  $("play").textContent = "播放";
}

function schedulePlayback(started) {
  clearTimeout(timer);
  if (!playing || requested !== rendered) return;
  if (rendered.frame === review.last_frame_1based) return pause();
  const interval = 1000 / (review.fps * Number($("speed").value));
  timer = setTimeout(() => requestFrame(rendered.frame + 1), Math.max(0, started + interval - performance.now()));
}

function togglePlay() {
  if (!requested) return;
  if (playing) return pause();
  playing = true;
  $("play").textContent = "暂停";
  if (requested.frame === review.last_frame_1based) requestFrame(1);
  else if (loadFailed) requestFrame(requested.frame);
  else schedulePlayback(performance.now());
}

function jump(frame) {
  pause();
  requestFrame(frame);
}

function step(delta) {
  if (requested) jump(requested.frame + delta);
}

function switchSource(value) {
  source = value;
  $("raw").setAttribute("aria-pressed", source === "raw");
  $("overlay").setAttribute("aria-pressed", source === "overlay");
  $("roi").disabled = source === "overlay";
  if (requested) jump(requested.frame);
}

function frameNumber(value) {
  const number = Number(value);
  return Number.isInteger(number) && number >= 1 && number <= review.last_frame_1based ? number : 0;
}

function rowAnchor(row) {
  const predicted = row.pred_roi_exit_status === "lost_inside_roi" ? 0 : frameNumber(row.pred_roi_exit_frame_1based);
  return frameNumber(row.manual_roi_exit_frame_1based) || predicted || frameNumber(row.last_frame_1based);
}

function rowStatus(row) {
  const value = row.review_status.trim().toLowerCase();
  if (["confirmed", "keep", "kept", "added", "valid", "ok"].includes(value)) return "confirmed";
  if (["drop", "dropped", "delete", "deleted", "reject", "rejected", "ignore"].includes(value)) return "drop";
  return "pending";
}

function vehicleClass(row) {
  const value = row.final_vehicle_class.trim().toLowerCase();
  if (value === "car" || value === "1") return "Car";
  if (value === "truck" || value === "2") return "Truck";
  return "";
}

function rowLabel(row, index) {
  return row.track_id ? "#" + row.track_id : "人工 " + (index + 1);
}

function renderRows() {
  const counts = {confirmed: 0, drop: 0, pending: 0};
  const rows = review.rows.map((row, index) => {
    const tr = node("tr");
    tr.dataset.selected = index === selected;
    tr.addEventListener("click", () => selectRow(index));
    const status = rowStatus(row);
    counts[status]++;
    const label = node("span", status);
    label.dataset.state = status;
    const anchor = rowAnchor(row);
    return cells(tr, [button(rowLabel(row, index)), anchor ? "F" + frameLabel(anchor) : "—",
      row.final_moi_id ? "M" + row.final_moi_id : "—", vehicleClass(row) || "—", label]);
  });
  $("rows").replaceChildren(...rows);
  $("totals").replaceChildren(...states.map((status) => {
    const label = node("span", status + " " + counts[status]);
    label.dataset.state = status;
    return label;
  }));
  $("progress").replaceChildren(...states.map((status) => {
    const segment = node("span");
    segment.dataset.state = status;
    segment.style.flexGrow = counts[status];
    return segment;
  }));
}

function renderEditor() {
  const row = review.rows[selected];
  $("editor").hidden = !row;
  $("choose-row").hidden = Boolean(row);
  syncCapture();
  if (!row) return;
  $("edit-title").textContent = "编辑 " + rowLabel(row, selected);
  const exit = frameNumber(row.manual_roi_exit_frame_1based);
  $("exit-frame").textContent = "人工退出帧 " + (exit ? "F" + frameLabel(exit) : "—");
  const moi = Number(row.final_moi_id);
  const car = vehicleClass(row);
  const status = rowStatus(row);
  const ready = exit && car && review.routes.some((route) => route[2] === moi);
  for (const control of $("moi-buttons").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", Number(control.dataset.moi) === moi);
  }
  for (const control of $("classes").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", control.dataset.value === car);
  }
  for (const control of $("statuses").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", control.dataset.state === status);
    control.disabled = control.dataset.state === "confirmed" && !ready;
  }
  $("confirm-help").hidden = Boolean(ready);
  if ($("notes").value !== row.notes) $("notes").value = row.notes;
}

function selectRow(index) {
  selected = index;
  const anchor = rowAnchor(review.rows[index]);
  if (anchor) jump(anchor - 5);
  else pause();
  renderRows();
  renderEditor();
}

function updateRow(field, value) {
  if (busy || selected < 0 || review.rows[selected][field] === value) return;
  review.rows[selected][field] = value;
  markDirty();
  if (field !== "notes") {
    renderRows();
    renderEditor();
  }
}

function captureFrame() {
  if ($("capture").disabled || rendered !== requested) return;
  pause();
  updateRow("manual_roi_exit_frame_1based", String(rendered.frame));
}

function buildDirections() {
  for (const arm of ["NW", "NE", "SE", "SW"]) {
    const legend = node("div");
    const choices = node("div");
    legend.className = choices.className = "route-group";
    legend.append(node("strong", arm));
    choices.append(node("strong", arm));
    for (const [origin, destination, id, movement] of review.routes) {
      if (origin !== arm) continue;
      const route = "M" + id + " → " + destination;
      const full = route + " " + moveLabel[movement];
      legend.append(node("span", full));
      const choice = button(route, () => updateRow("final_moi_id", String(id)));
      choice.dataset.moi = id;
      choice.title = origin + " " + full;
      choices.append(choice);
    }
    $("legend").append(legend);
    $("moi-buttons").append(choices);
  }
}

function buildHints() {
  $("hint-title").textContent = "漏检提示 (" + review.hints.length + ")";
  $("hints").replaceChildren(...review.hints.map((hint, index) => {
    const frame = frameNumber(hint.last_frame_1based);
    const locate = frame ? button("F" + frameLabel(frame), () => jump(frame - 5)) : "—";
    const add = button("转入", () => addRow(index));
    add.dataset.add = "";
    add.setAttribute("aria-label", "转入轨迹 " + hint.track_id);
    const detail = node("span", [hint.pred_vehicle_class, hint.pred_roi_exit_status].filter(Boolean).join(" · "));
    detail.title = [hint.state_machine_status, hint.zone_sequence].filter(Boolean).join(" · ");
    return cells(node("tr"), ["#" + hint.track_id, locate, detail, add]);
  }));
}

async function addRow(hintIndex) {
  if (!review || busy) return;
  setBusy(true);
  message("");
  try {
    const {row} = await api("/api/new-row", {hint_index: hintIndex});
    review.rows.push(row);
    markDirty();
    selectRow(review.rows.length - 1);
  } catch (error) {
    message(error.message, true);
  } finally {
    setBusy(false);
  }
}

function showSummary(result) {
  $("summary-total").textContent = "已确认 " + result.confirmed_vehicles_total
    + " 辆，含人工新增 " + result.manual_added_vehicles + " 辆，丢弃 " + result.dropped_rows + " 条";
  $("summary-rows").replaceChildren(...review.routes.map(([, , id]) => {
    const car = result.counts_by_moi_class[id + "_Car"] || 0;
    const truck = result.counts_by_moi_class[id + "_Truck"] || 0;
    return cells(node("tr"), ["M" + id, car, truck, car + truck]);
  }));
  $("summary").hidden = false;
}

async function saveReview(compile) {
  if (!review || busy) return;
  setBusy(true);
  message("");
  if (compile) $("summary").hidden = true;
  let saved = false;
  try {
    const result = await api("/api/save", {version: review.version, rows: review.rows});
    review.version = result.version;
    dirty = false;
    saved = true;
    if (compile) {
      const summary = await api("/api/compile", {version: result.version});
      showSummary(summary);
      message("已生成 " + review.output_csv);
    } else {
      message("草稿已保存。");
    }
  } catch (error) {
    message((saved ? "草稿已保存。编译失败。 " : "") + error.message, true);
  } finally {
    setBusy(false);
  }
}

$("play").onclick = togglePlay;
$("speed").onchange = () => schedulePlayback(performance.now());
$("raw").onclick = () => switchSource("raw");
$("overlay").onclick = () => switchSource("overlay");
$("roi").onchange = () => switchSource(source);
$("first").onclick = () => jump(1);
$("last").onclick = () => { if (review) jump(review.last_frame_1based); };
$("timeline").oninput = (event) => jump(Number(event.target.value));
$("number").onfocus = pause;
$("jump").onsubmit = (event) => {
  event.preventDefault();
  jump(Number($("number").value));
  $("number").blur();
};
$("capture").onclick = captureFrame;
$("add").onclick = () => addRow(null);
$("save").onclick = () => saveReview(false);
$("compile").onclick = () => saveReview(true);
$("notes").oninput = (event) => updateRow("notes", event.target.value);
for (const control of $("classes").querySelectorAll("button")) {
  control.onclick = () => updateRow("final_vehicle_class", control.dataset.value);
}
for (const control of $("statuses").querySelectorAll("button")) {
  control.onclick = () => updateRow("review_status", control.dataset.state);
}
document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.isComposing
      || event.target.closest?.("textarea, input[type=number], [contenteditable]")) return;
  if (event.key.toLowerCase() === "g") {
    event.preventDefault();
    if (!event.repeat) captureFrame();
  } else if (event.target.tagName !== "SELECT") {
    const direction = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (direction) {
      event.preventDefault();
      step(direction * (event.shiftKey ? 10 : 1));
    } else if (event.code === "Space" && event.target.type !== "checkbox") {
      event.preventDefault();
      if (!event.repeat) togglePlay();
    }
  }
});
window.addEventListener("beforeunload", (event) => {
  if (dirty) {
    event.preventDefault();
    event.returnValue = true;
  }
});

api("/api/review").then((data) => {
  review = data;
  $("timeline").max = $("number").max = review.last_frame_1based;
  $("compile").textContent = "校验并生成 " + review.output_csv;
  buildDirections();
  buildHints();
  renderRows();
  renderEditor();
  setBusy(false);
  requestFrame(1);
}).catch((error) => {
  $("save-state").textContent = "加载失败";
  message(error.message, true);
});
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-csv", type=Path, default=REVIEW_CSV)
    parser.add_argument("--overlay-video", type=Path, default=OVERLAY_VIDEO)
    parser.add_argument("--raw-video", type=Path, default=RAW_VIDEO)
    parser.add_argument("--hint-csv", type=Path, default=HINT_CSV)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app = create_app(
        review_csv=args.review_csv,
        overlay_video=args.overlay_video,
        raw_video=args.raw_video,
        hint_csv=args.hint_csv,
        output_csv=args.output_csv,
    )
    uvicorn.run(app, host=args.host, port=args.port, loop="asyncio", http="h11", ws="none", access_log=False)


if __name__ == "__main__":
    main()
