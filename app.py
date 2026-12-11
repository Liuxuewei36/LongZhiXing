"""车水马龙 — local Streamlit traffic monitoring prototype."""

from utils.paths import ROOT, read_json, portable_data
from pathlib import Path
from configs import CUSTOM_WEIGHTS, UI_REFRESH_SECONDS, UI_FRAMES_PER_REFRESH
import hashlib
import json
import time
import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.detector import YOLODetector, SyntheticDetector
from core.hardware_accel import HardwareAccelerator, processing_frame
from core.lane_tracker import TrafficTracker, load_lanes
from core.movement_tracker import MovementCounter, MovementTracker, load_moi_config, draw_geometry
from utils.prepare_demo_data import prepare, video_info


def build_events_dataframe(events, is_moi=False):
    """组装越线/MOI 事件导出表，兼容非 MOI 的 movement 与 MOI 的 direction 字段。"""
    event_columns = [
        "frame",
        "timestamp_s",
        "track_id",
        "lane",
        "direction",
        "vehicle",
        "confidence",
    ]
    if is_moi:
        event_columns += [
            "frame_id",
            "movement_id",
            "official_movement",
            "vehicle_class_id",
            "exit_kind",
            "exit_edge",
            "last_seen_frame",
            "confirmed_frame",
        ]
    rows = []
    for event in events:
        row = dict(event)
        if not row.get("direction") and row.get("movement") is not None:
            row["direction"] = row["movement"]
        rows.append(row)
    return pd.DataFrame(rows, columns=event_columns)


def can_resume_pipeline(running, pipeline, message):
    """仅当管线处于暂停态、未结束且视频 capture 仍打开时启用继续按钮。"""
    if running or not pipeline or message == "视频已结束":
        return False
    capture = pipeline.get("capture") if isinstance(pipeline, dict) else None
    return bool(capture is not None and capture.isOpened())


def discard_eof_sample(accel):
    """移除 EOF 读取产生的无效耗时样本，并防御空队列。"""
    if accel.samples:
        accel.samples.pop()
    accel.last_ms = accel.samples[-1] if accel.samples else 0.0


def save_ui_runtime(pipeline, root=ROOT):
    """仅在运行结束（自然 EOF 或手动停止）且已处理 frame_index > 0 时单次落盘。"""
    if not pipeline or pipeline.get("runtime_saved"):
        return False
    tracker = pipeline.get("tracker")
    if tracker is None or tracker.frame_index <= 0:
        return False
    counter = tracker.counter
    is_moi = bool(pipeline.get("moi_mode"))
    runtime = {
        "hardware": pipeline["accel"].info(),
        "model": pipeline["detector"].name,
        "video": str(pipeline["path"]),
        "processed_frames": tracker.frame_index,
        "nominal_frames": pipeline["info"]["frames"],
        "latency": pipeline["accel"].summary(),
        "frame_latencies_ms": list(pipeline["accel"].samples),
        "counts": counter.counts,
        "total": len(counter.events),
        "count_mode": "moi" if is_moi else "lane_or_tracking",
        "events": counter.events,
        "moi_diagnostics": counter.status() if is_moi else None,
        "supplemental_upward": counter.supplemental_report() if is_moi else None,
        "latency_scope": "decode + preprocess + detection + tracking + counting; draw measured separately",
        "refresh_interval_seconds": UI_REFRESH_SECONDS,
        "frames_per_fragment": UI_FRAMES_PER_REFRESH,
    }
    folder = root / Path("reports", "ui_runs")
    folder.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(portable_data(runtime), ensure_ascii=False, indent=2)
    (folder / f"{time.time_ns()}.json").write_text(payload, encoding="utf-8")
    (root / Path("reports", "ui_runtime.json")).write_text(payload, encoding="utf-8")
    pipeline["runtime_saved"] = True
    return True


def main():
    """启动 Streamlit 大屏；导入模块时不执行页面或模型初始化。"""
    st.set_page_config(page_title="车水马龙 · 智能交通", page_icon="🚦", layout="wide")
    st.markdown(
        """<style>
    .stApp {background: #0a111c; color: #e4ebf5;}
    [data-testid="stSidebar"] {background:#111c2d;}
    [data-testid="stMetric"] {background:#132238; padding:15px; border:1px solid #243a54; border-radius:12px;}
    h1 {letter-spacing: .04em;} .stCaption {color:#9eafc6;}
    .eyebrow {color:#55d4c8;font-size:12px;letter-spacing:3px;font-weight:600;}
    </style>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="eyebrow">TRAFFIC INTELLIGENCE / LOCAL VISION LAB</div>',
        unsafe_allow_html=True,
    )
    st.title("车水马龙 · 智能交通车流量检测系统")
    st.caption("真实视频检测与跟踪 · ByteTrack ID · 车道越线 / AIC21 MOI 统计")

    evaluation_path = ROOT / Path("reports", "full_evaluation.json")
    evaluation = read_json(evaluation_path) if evaluation_path.exists() else None
    evaluation_models = evaluation.get("models") if isinstance(evaluation, dict) else None
    if evaluation and evaluation_models:
        passed = sum(m["acceptance"] == "实测达标" for m in evaluation_models)
        with st.expander(
            f"历史合成场景评测 · {passed}/{len(evaluation_models)} 模型达标",
            expanded=True,
        ):
            textured_evaluation = (
                evaluation.get("dataset", {}).get("kind", "").startswith("real_texture")
            )
            dataset_label = (
                "真实车辆纹理合成 · 原始图片划分隔离"
                if textured_evaluation
                else "几何合成测试视频"
            )
            selected_epoch = evaluation.get("training", {}).get("best_epoch")
            selection_note = (
                f"（验证集选用第 {selected_epoch} 轮）" if selected_epoch else ""
            )
            evaluated_at = evaluation["generated_at"].split(".")[0].replace("T", " ")
            st.caption(
                f"{dataset_label} · 全部 {evaluation_models[0]['processed_frames']} 帧 · 训练 {evaluation.get('training', {}).get('epochs', 0)} Epoch{selection_note} · {evaluated_at}"
            )
            result_rows = [
                "| 模型 | Precision | mAP50 | 计数误差 | 推理最大 |",
                "|---|---:|---:|---:|---:|",
            ]
            for m in evaluation_models:
                short_name = "BiFPN+CBAM" if "BiFPN" in m["model"] else "YOLOv8n"
                result_rows.append(
                    f"| {short_name} | {m['precision_pct']:.2f}% | {m['map50_pct']:.2f}% | {m['count_error_pct']:.2f}% | {m['inference_max_ms']:.1f}ms |"
                )
            st.markdown("\n".join(result_rows))
            st.caption(
                "使用真实 YOLO 权重 + ByteTrack 计算。数值仅反映合成场景；不等同于真实道路精度。未达标项保留原始结果。"
            )
            evaluation_csv_path = ROOT / Path("reports", "full_evaluation.csv")
            if evaluation_csv_path.is_file():
                st.download_button(
                    "下载完整闭环评测 CSV",
                    evaluation_csv_path.read_bytes(),
                    "full_evaluation.csv",
                    "text/csv",
                    on_click="ignore",
                )

    ss = st.session_state
    for key, default in {
        "running": False,
        "pipeline": None,
        "last_frame": None,
        "history": [],
        "message": "等待启动",
        "ui_ms": 0.0,
    }.items():
        if key not in ss:
            ss[key] = default

    def release_pipeline():
        """释放视频资源并停止处理，保留可继续的会话状态。"""
        if ss.pipeline:
            ss.pipeline["capture"].release()
        ss.running = False

    sample_candidates = [
        ROOT / Path("data", "real", "AICC22-Custom", "AICC22-Custom_Original-video.mp4"),
        ROOT / Path("data", "real", "Vehicle_Tracking", "AICC22-Custom", "AICC22-Custom_Original-video.mp4"),
    ]
    # Support both the user's actual extraction path and the older README layout.
    sample_path = next((candidate for candidate in sample_candidates if candidate.is_file()), sample_candidates[0])
    local_sample_mode = "AICC22-Custom 真实道路"
    moi_mode_name = "AIC21 Track1 · cam_10（双向统计）"
    moi_candidates = [
        ROOT / Path("data", "AIC21_Track1_Vehicle_Counting", "Dataset_A", "cam_10.mp4"),
        ROOT / Path("data", "real", "AIC21_Track1_Vehicle_Counting", "Dataset_A", "cam_10.mp4"),
        ROOT / Path("data", "real", "AICity21_Track1_Vehicle_Counting", "Dataset_A", "cam_10.mp4"),
        ROOT / Path("data", "real", "Dataset_A", "cam_10.mp4"),
        ROOT / Path("data", "real", "cam_10.mp4"),
    ]
    moi_path = next((p for p in moi_candidates if p.is_file()), moi_candidates[0])
    moi_config_path = ROOT / Path("configs", "moi_cam_10.json")
    with st.sidebar:
        st.header("监控控制台")
        has_textures = bool(
            evaluation
            and evaluation.get("dataset", {}).get("kind", "").startswith("real_texture")
            and Path(evaluation["dataset"]["splits"]["test"]["video"]).is_file()
        )
        modes = [moi_mode_name, local_sample_mode, "上传本地视频", "公开道路视频"]
        if has_textures:
            modes.append("真实纹理四车道")
        modes.append("几何单元测试（颜色检测）")
        mode = st.selectbox("视频源", modes, disabled=ss.running)
        upload = (
            st.file_uploader(
                "道路监控视频", type=["mp4", "avi", "mov", "mkv"], disabled=ss.running
            )
            if mode == "上传本地视频"
            else None
        )
        moi_mode = mode == moi_mode_name
        is_local_video_source = mode in (moi_mode_name, local_sample_mode, "上传本地视频")
        input_path = moi_path if moi_mode else (sample_path if mode == local_sample_mode else None)
        if moi_mode:
            st.caption("官方 MOI：M1 画面左转（车辆右转）、M2 下行直行、M3 画面右转（车辆左转）。上行通行单独统计，不属于官方 MOI。")
            if not moi_path.is_file():
                st.warning(f"请将 cam_10.mp4 放在：{moi_candidates[0]}")
            if not moi_config_path.is_file():
                st.error("缺少 configs/moi_cam_10.json，请安装完整补丁。")
            elif moi_path.is_file() and not ss.running:
                with st.expander("官方 ROI 与辅助进口线预览", expanded=False):
                    cap_preview = cv2.VideoCapture(str(moi_path))
                    try:
                        preview_ok, preview = cap_preview.read()
                    finally:
                        cap_preview.release()
                    if preview_ok:
                        cfg = load_moi_config(moi_config_path)
                        preview = draw_geometry(processing_frame(preview), MovementCounter(cfg), False)
                        st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), width="stretch")
                        st.caption("黄色外框为官方 ROI；三段进口线为估计标定；紫色双线为上行入口与计数线（独立辅助统计）。")
        if mode == local_sample_mode and not sample_path.is_file():
            st.info(
                f"未找到 AICC22-Custom_Original-video.mp4。请检查：{sample_path}，"
                "或使用上传本地视频。"
            )
        if upload is not None:
            folder = ROOT / Path("data", "uploads")
            folder.mkdir(parents=True, exist_ok=True)
            payload = upload.getvalue()
            input_path = folder / (
                hashlib.sha256(payload).hexdigest() + Path(upload.name).suffix.lower()
            )
            if not input_path.exists():
                input_path.write_bytes(payload)

        # AICC22 / uploaded videos support tracking-only mode without a lane file.
        analysis_mode = (
            st.radio(
                "分析模式",
                ["车辆检测与跟踪（无需车道标定）", "车道统计（需要车道标定）"],
                index=0,
                disabled=ss.running,
                help="先选择纯检测与跟踪即可运行真实视频；完成真实道路 polygon/line 标定后再启用车道统计。",
            )
            if is_local_video_source and not moi_mode
            else None
        )
        tracking_only = (
            is_local_video_source
            and analysis_mode == "车辆检测与跟踪（无需车道标定）"
        )
        needs_calibration = (
            is_local_video_source
            and analysis_mode == "车道统计（需要车道标定）"
        )
        real_mode = mode != "几何单元测试（颜色检测）"
        model_choice = (
            st.selectbox(
                "检测模型",
                ["YOLOv8n · COCO 预训练", "BiFPN+CBAM · 已训练权重"],
                disabled=ss.running,
            )
            if real_mode
            else "synthetic"
        )
        default_weights = (
            evaluation["training"]["weights"]
            if isinstance(evaluation, dict) and evaluation.get("training", {}).get("epochs")
            else str(CUSTOM_WEIGHTS)
        )
        custom_weights = (
            st.text_input(
                "本地已训练 .pt / .onnx 权重路径", default_weights, disabled=ss.running
            )
            if "已训练" in model_choice
            else None
        )
        device = st.selectbox(
            "推理设备", ["auto", "mps", "cuda:0", "cpu"], disabled=ss.running
        )
        imgsz = st.select_slider(
            "推理分辨率",
            options=[256, 320, 416, 512, 640],
            value=640,
            disabled=ss.running,
        )
        st.caption(
            "auto 优先使用可用 GPU。CPU 使用紧凑输入、线程限制；可加载导出的 ONNX。"
        )
        calibration = (
            st.file_uploader(
                "车道标定 JSON（只在车道统计模式下上传）",
                type=["json"],
                disabled=ss.running,
                help="请上传包含顶层 lanes 字段的车道配置；GroundTruth.json 是车辆标注文件，不是车道配置。",
            )
            if needs_calibration
            else None
        )
        if moi_mode:
            st.info("无需上传车道 JSON。M1? / M2? / M3? 为候选 MOI，ROI 出口确认后计数；UP? 为上行候选，依次穿过紫色双线后计数。上行不加入官方 MOI。")
        elif tracking_only:
            st.info("当前为纯检测与跟踪模式：不加载 lanes.json，不计算分车道流量。")
        elif needs_calibration:
            st.caption(
                "请为当前路口视频单独绘制 polygon、line 和 direction；坐标归一化至 0–1。"
            )
        if real_mode:
            st.warning(
                "COCO 的 car 类作为“轿车”近似；真实精度和车型映射需现场数据验证。"
            )
        if needs_calibration and input_path and input_path.is_file() and not ss.running:
            with st.expander("首帧标定预览", expanded=True):
                preview_cap = cv2.VideoCapture(str(input_path))
                try:
                    preview_ok, preview_frame = preview_cap.read()
                finally:
                    preview_cap.release()
                if preview_ok:
                    preview_frame = processing_frame(preview_frame)
                    h, w = preview_frame.shape[:2]
                    for i in range(1, 10):
                        x, y = round(i*w/10), round(i*h/10)
                        cv2.line(preview_frame, (x, 0), (x, h-1), (180,180,180), 1)
                        cv2.line(preview_frame, (0, y), (w-1, y), (180,180,180), 1)
                        cv2.putText(preview_frame, f"x={i/10:.1f}", (x+2, 18), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
                        cv2.putText(preview_frame, f"y={i/10:.1f}", (2, y-2), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
                    st.image(cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB), width="stretch")
                else:
                    st.error("无法解码所选视频。")
        if needs_calibration and calibration is None:
            st.warning("车道统计模式需要独立的真实道路 lanes.json；不要上传 GroundTruth.json。")
        missing_local_video = is_local_video_source and (
            input_path is None or not input_path.is_file()
        )
        missing_lane_config = (needs_calibration and calibration is None) or (moi_mode and not moi_config_path.is_file())
        start = st.button(
            "▶ 开始 / 从头运行",
            type="primary",
            disabled=ss.running or missing_local_video or missing_lane_config,
            width="stretch",
        )
        stop = st.button("■ 暂停处理", disabled=not ss.running, width="stretch")
        resume = st.button(
            "▷ 继续",
            disabled=not can_resume_pipeline(ss.running, ss.pipeline, ss.message),
            width="stretch",
        )
        if stop:
            ss.running = False
            save_ui_runtime(ss.pipeline)
            ss.message = "已暂停；保留计数与跟踪状态"
            st.rerun()
        if resume:
            if ss.pipeline:
                ss.pipeline["runtime_saved"] = False
            ss.running = True
            ss.message = "运行中"
            st.rerun()

    if start:
        release_pipeline()
        ss.pipeline = None
        ss.last_frame = None
        ss.history = []
        try:
            with st.spinner("正在准备视频、加载模型并预热…"):
                # Local AICC22 / uploaded videos must not trigger synthetic-data preparation.
                manifest = (
                    {}
                    if mode == "真实纹理四车道" or is_local_video_source
                    else prepare(offline=mode != "公开道路视频")
                )

                moi_config = load_moi_config(moi_config_path) if moi_mode else None
                if moi_mode or tracking_only:
                    # MOI uses an independent counter; pure tracking uses empty lanes.
                    lanes = []
                elif needs_calibration:
                    if calibration is None:
                        raise ValueError("车道统计模式需要上传真实道路 lanes.json。")
                    folder = ROOT / Path("data", "uploads")
                    folder.mkdir(parents=True, exist_ok=True)
                    lane_path = folder / (
                        hashlib.sha256(calibration.getvalue()).hexdigest() + ".json"
                    )
                    lane_path.write_bytes(calibration.getvalue())
                    lanes = load_lanes(lane_path)
                elif mode == "公开道路视频":
                    lanes = load_lanes(ROOT / Path("configs", "lanes_public_demo.json"))
                else:
                    # Keep the original default lanes for synthetic and real-texture demo modes.
                    lanes = load_lanes()

                if mode == "真实纹理四车道":
                    path = Path(evaluation["dataset"]["splits"]["test"]["video"])
                elif is_local_video_source:
                    if input_path is None or not input_path.is_file():
                        raise ValueError("找不到所选真实道路视频。")
                    path = input_path
                elif real_mode:
                    if manifest["kind"] != "public_video":
                        raise ValueError(
                            "公开视频下载不可用；请选择离线演示或上传本地视频。"
                        )
                    path = Path(manifest["path"])
                else:
                    path = Path(manifest["synthetic_path"])
                info = video_info(path)
                accel = HardwareAccelerator(device, imgsz)
                if custom_weights and "UNTRAINED" in custom_weights.upper():
                    raise ValueError(
                        "初始化权重未训练，不能作为已训练模型使用。请运行 train.py。"
                    )
                detector = (
                    YOLODetector(
                        accel,
                        custom_weights,
                        warmup=False,
                        lane_tiles=mode == "真实纹理四车道",
                    )
                    if real_mode
                    else SyntheticDetector()
                )
                capture = cv2.VideoCapture(str(path))
                ok, first = capture.read()
                if not ok:
                    capture.release()
                    raise ValueError("无法读取视频首帧。")
                if moi_mode and (first.shape[1], first.shape[0]) != tuple(moi_config["source_size"]):
                    capture.release()
                    raise ValueError("cam_10 原始画面尺寸不匹配，请使用原始 1920×1080 视频。")
                warm_frame = processing_frame(first)
                def make_tracker():
                    return MovementTracker(info["fps"], moi_config) if moi_mode else TrafficTracker(info["fps"], lanes)
                warm_tracker = make_tracker()
                for _ in range(5):
                    detections = detector.detect(warm_frame, conf=0.1) if moi_mode else detector.detect(warm_frame)
                    tracks = warm_tracker.update(detections, warm_frame)
                    warm_tracker.annotate(warm_frame, tracks)
                accel.synchronize()
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ss.pipeline = {
                    "capture": capture,
                    "accel": accel,
                    "detector": detector,
                    "tracker": make_tracker(),
                    "moi_mode": moi_mode,
                    "info": info,
                    "synthetic": not real_mode,
                    "path": str(path),
                }
                ss.running = True
                ss.message = "运行中"
            st.rerun()
        except Exception as exc:
            release_pipeline()
            st.error(f"启动失败：{exc}")

    @st.fragment(run_every=UI_REFRESH_SECONDS if ss.running else None)
    def monitor():
        """按有限帧批次更新监控图像、延迟、分车道统计和数据导出。"""
        pipeline = ss.pipeline
        if pipeline and ss.running:
            try:
                # Bounded work per fragment keeps pause controls responsive.
                # Process every source frame; refresh the four Plotly charts less
                # often so browser rendering does not contend with MPS each frame.
                # Run detection/tracking on every source frame, but draw only the
                # final frame of this UI refresh batch. The UI displays only one
                # frame per refresh, so annotating every intermediate frame wastes CPU.
                ok = True
                last_raw_frame = None
                last_tracks = None
                for _ in range(UI_FRAMES_PER_REFRESH):
                    with pipeline["accel"].measure():
                        ok, frame = pipeline["capture"].read()
                        if not ok:
                            break
                        frame = processing_frame(frame)
                        detections = (
                            pipeline["detector"].detect(frame, conf=0.1)
                            if pipeline.get("moi_mode") else pipeline["detector"].detect(frame)
                        )
                        tracks = pipeline["tracker"].update(detections, frame)
                        last_raw_frame = frame
                        last_tracks = tracks
                    if not ok:
                        break
                if last_raw_frame is not None:
                    annotation_start = time.perf_counter()
                    ss.last_frame = pipeline["tracker"].annotate(
                        last_raw_frame, last_tracks
                    )
                    pipeline["annotation_ms"] = (
                        time.perf_counter() - annotation_start
                    ) * 1000.0
                if last_raw_frame is not None:
                    counter = pipeline["tracker"].counter
                    if counter.lanes:
                        ss.history.append({
                            "视频时间/s": pipeline["tracker"].frame_index / pipeline["info"]["fps"],
                            **{name: sum(values.values()) for name, values in (counter.display_counts() if pipeline.get("moi_mode") else counter.counts).items()},
                        })
                        ss.history = ss.history[-2000:]
                if not ok:
                    # EOF is not a processed video frame and must not appear as a
                    # spuriously fast sample on the final dashboard.
                    discard_eof_sample(pipeline["accel"])
                    save_ui_runtime(pipeline)
                    release_pipeline()
                    ss.message = "视频已结束"
                    st.rerun()

            except Exception as exc:
                release_pipeline()
                ss.message = f"处理失败：{exc}"
                st.rerun()
        render_start = time.perf_counter()
        stats = pipeline["accel"].summary() if pipeline else {}
        counter = pipeline["tracker"].counter if pipeline else None
        lane_enabled = bool(counter and counter.lanes)
        is_moi = bool(pipeline and pipeline.get("moi_mode"))
        stat_axis = "行驶方向" if is_moi else "车道"
        total = len(counter.events) if lane_enabled else 0
        active_tracks = len(counter.states) if counter and not lane_enabled else 0
        metrics = st.columns(4)
        metrics[0].metric(
            ("下行进口累计（MOI）" if is_moi else "累计越线车辆") if lane_enabled else "当前活动轨迹",
            total if lane_enabled else active_tracks,
        )
        metrics[1].metric(
            ("上行通行（辅助）" if is_moi else "有效车道") if lane_enabled else "车道统计",
            len(counter.up_events) if is_moi else (len(counter.lanes) if lane_enabled else ("未启用" if pipeline else "—")),
        )
        metrics[2].metric(
            "处理延迟 P95",
            f"{stats['p95_ms']:.1f} ms" if stats.get("p95_ms") is not None else "—",
        )
        metrics[3].metric("超 100ms 帧数", stats.get("over_100ms", 0))
        left, right = st.columns([1.8, 1], gap="large")
        with left:
            st.subheader("实时道路监控")
            if pipeline:
                badge = (
                    "合成演示 / 颜色检测 + ByteTrack（非 YOLO 精度验证）"
                    if pipeline["synthetic"]
                    else f"YOLO / {pipeline['accel'].config.device.upper()} / {pipeline['detector'].name}"
                )
                st.caption(f"{badge} · {ss.message}")
            if ss.last_frame is not None:
                st.image(
                    cv2.cvtColor(ss.last_frame, cv2.COLOR_BGR2RGB), width="stretch"
                )
                progress = min(
                    1.0, pipeline["tracker"].frame_index / pipeline["info"]["frames"]
                )
                st.progress(
                    progress,
                    text=f"{pipeline['tracker'].frame_index} / {pipeline['info']['frames']} 帧",
                )
            else:
                st.info(
                    "在左侧点击「开始 / 从头运行」。AICC22 纯跟踪模式无需上传车道标定 JSON。"
                )
                preview = (
                    ROOT / Path("reports", "YOLOv8n_preview.jpg")
                    if has_textures
                    else ROOT / Path("reports", "synthetic_preview.jpg")
                )
                if mode == moi_mode_name and moi_path.is_file() and moi_config_path.is_file():
                    cap_preview = cv2.VideoCapture(str(moi_path))
                    try:
                        ok_preview, img_preview = cap_preview.read()
                    finally:
                        cap_preview.release()
                    if ok_preview:
                        img_preview = draw_geometry(processing_frame(img_preview), MovementCounter(load_moi_config(moi_config_path)))
                        st.image(cv2.cvtColor(img_preview, cv2.COLOR_BGR2RGB), caption="cam_10 官方 ROI 与初始辅助进口标定", width="stretch")
                elif preview.exists():
                    st.image(str(preview), caption="四车道历史预览", width="stretch")
            if ss.history:
                table = pd.DataFrame(ss.history).melt(
                    id_vars="视频时间/s", var_name=stat_axis, value_name="累计车辆"
                )
                if not table.empty:
                    fig = px.line(
                        table,
                        x="视频时间/s",
                        y="累计车辆",
                        color=stat_axis,
                        title="分方向累计流量（上行为辅助统计）" if is_moi else "分车道累计流量趋势",
                        color_discrete_map={"画面左转":"#ffd250","下行直行":"#82dc5a","画面右转":"#6496eb","上行通行（辅助）":"#dc69eb"} if is_moi else {},
                        color_discrete_sequence=[
                            "#55d4c8",
                            "#569bf8",
                            "#f5bc63",
                            "#f07d8a",
                        ],
                    )
                    fig.update_layout(
                        height=250,
                        margin=dict(l=10, r=10, t=40, b=10),
                        template="plotly_dark",
                    )
                    st.plotly_chart(fig, width="stretch", key="flow_trends")
        with right:
            st.subheader("实时运行指标")
            last = pipeline["accel"].last_ms if pipeline else 0
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=last,
                    number={"suffix": " ms"},
                    title={"text": "单帧处理延迟"},
                    gauge={
                        "axis": {"range": [0, max(150, last * 1.2)]},
                        "bar": {"color": "#55d4c8" if last < 100 else "#f07d8a"},
                        "steps": [{"range": [0, 100], "color": "#173c3b"}],
                        "threshold": {
                            "line": {"color": "#f5bc63", "width": 3},
                            "value": 100,
                        },
                    },
                )
            )
            gauge.update_layout(
                height=210, margin=dict(l=25, r=25, t=45, b=10), template="plotly_dark"
            )
            st.plotly_chart(gauge, width="stretch", key="latency")
            if stats.get("samples"):
                if last < 100:
                    st.success("当前帧 <100ms · 达标")
                else:
                    st.error("当前帧 ≥100ms · 未达标，请降低推理分辨率")
                annotation_ms = pipeline.get("annotation_ms") if pipeline else None
                annotation_note = (
                    f"最近一次绘图 {annotation_ms:.1f}ms（每批仅绘制最后一帧）。"
                    if annotation_ms is not None
                    else ""
                )
                st.caption(
                    f"均值 {stats['mean_ms']:.1f}ms / 最大 {stats['max_ms']:.1f}ms。"
                    f"逐帧计时包含解码、预处理、检测和跟踪；绘图单独计时。{annotation_note}不含网页传输与渲染。"
                )
            if pipeline:
                if lane_enabled:
                    counts = pd.DataFrame(counter.display_rows() if is_moi else counter.rows()).rename(columns={"车道": stat_axis})
                    bars = px.bar(
                        counts,
                        x=stat_axis,
                        y="累计流量",
                        color="车型",
                        barmode="stack",
                        color_discrete_sequence=["#55d4c8", "#569bf8", "#f5bc63"],
                    )
                    bars.update_layout(
                        height=220,
                        margin=dict(l=10, r=10, t=10, b=10),
                        template="plotly_dark",
                    )
                    st.plotly_chart(bars, width="stretch", key="lane_counts")
                    if is_moi:
                        d=counter.status()
                        st.caption("画面左转 = M1（车辆右转）；画面右转 = M3（车辆左转）；下行直行 = M2。紫色上行辅助计数不属于官方 MOI。")
                        st.caption(f"出口观察: {d.get('observed_roi_exit',0)}；边缘消失推断: {d.get('inferred_border_exit',0)}；未决: {d.get('pending',0)}。没有 cam_10 真值，不报告计数准确率。")
                    types = (pd.DataFrame(counter.rows()) if is_moi else counts).groupby("车型", as_index=False)["累计流量"].sum()
                    if total:
                        pie = px.pie(
                            types,
                            names="车型",
                            values="累计流量",
                            hole=0.65,
                            title="下行进口 MOI 车型占比" if is_moi else "车型占比",
                            color_discrete_sequence=["#55d4c8", "#569bf8", "#f5bc63"],
                        )
                        pie.update_layout(
                            height=200,
                            margin=dict(l=10, r=10, t=10, b=10),
                            template="plotly_dark",
                        )
                        st.plotly_chart(pie, width="stretch", key="vehicle_share")
                    else:
                        st.caption("车辆离开 ROI 后显示车型占比。" if is_moi else "车辆越线后显示车型占比。")
                else:
                    st.info("当前为纯检测与跟踪模式。车辆 ID 和轨迹正常运行；完成真实道路标定后可启用分车道统计。")
        if pipeline:
            if lane_enabled:
                a, b, c = st.columns(3)
                a.download_button(
                    "下载 MOI 统计 CSV" if is_moi else "下载分车道统计 CSV",
                    (pd.DataFrame(counter.official_rows()) if is_moi else pd.DataFrame(counter.rows()).rename(columns={"车道": stat_axis}))
                    .to_csv(index=False)
                    .encode("utf-8-sig"),
                    "moi_counts.csv" if is_moi else "traffic_counts.csv",
                    "text/csv",
                    on_click="ignore",
                )
                events = build_events_dataframe(
                    pipeline["tracker"].counter.events, is_moi=is_moi
                )
                b.download_button(
                    "下载 MOI 通行事件 CSV" if is_moi else "下载越线事件 CSV",
                    events.to_csv(index=False).encode("utf-8-sig"),
                    "moi_events.csv" if is_moi else "crossing_events.csv",
                    "text/csv",
                    on_click="ignore",
                )
                runtime_column = c
                if is_moi:
                    up_a,up_b=st.columns(2)
                    up_a.download_button(
                        "下载上行统计 CSV（辅助）",
                        pd.DataFrame([{"direction":counter.up_name,"vehicle":v,"count":n} for v,n in counter.up_counts.items()]).to_csv(index=False).encode("utf-8-sig"),
                        "upward_counts.csv", "text/csv", on_click="ignore",
                    )
                    up_b.download_button(
                        "下载上行事件 CSV（辅助）",
                        pd.DataFrame(counter.up_events,columns=["frame","frame_id","timestamp_s","track_id","direction","vehicle","vehicle_class_id","entry_frame","confidence","protocol"]).to_csv(index=False).encode("utf-8-sig"),
                        "upward_events.csv", "text/csv", on_click="ignore",
                    )
            else:
                runtime_column = st.container()
            runtime_column.download_button(
                "下载运行指标 JSON",
                json.dumps(
                    portable_data(
                        {
                            "hardware": pipeline["accel"].info(),
                            "latency": stats,
                            "mode": "moi" if is_moi else ("tracking_only" if not lane_enabled else "lane_counting"),
                            "moi_diagnostics": counter.status() if is_moi else None,
                            "supplemental_upward": counter.supplemental_report() if is_moi else None,
                            "counts": counter.counts if lane_enabled else None,
                            "active_tracks": len(pipeline["tracker"].counter.states),
                        }
                    ),
                    ensure_ascii=False,
                    indent=2,
                ),
                "runtime_metrics.json",
                "application/json",
                on_click="ignore",
            )
        ss.ui_ms = (time.perf_counter() - render_start) * 1000
        st.caption(
            "系统为研究原型。完整评测结论见顶部实测表；合成场景成绩不代表真实道路精度。"
            if evaluation and evaluation_models
            else "系统为研究原型；请运行完整评测脚本生成带真值的指标报告。"
        )

    monitor()
    with st.expander("车道标定与实测报告"):
        st.markdown(
            "AIC21 cam_10 模式自动使用 configs/moi_cam_10.json（官方 ROI、三类 MOI 辅助进口标定及独立上行双线）。原车道统计模式仍使用 lanes.json；纯检测跟踪无需标定。不同统计协议不可混合。"
        )
        st.download_button(
            "下载默认四车道标定",
            (ROOT / Path("configs", "lanes.json")).read_text(encoding="utf-8"),
            "lanes.json",
            "application/json",
        )
        if ss.last_frame is not None:
            import numpy as np

            grid = ss.last_frame.copy()
            h, w = grid.shape[:2]
            for value in np.arange(0.1, 1, 0.1):
                x, y = int(value * w), int(value * h)
                cv2.line(grid, (x, 0), (x, h), (150, 150, 150), 1)
                cv2.line(grid, (0, y), (w, y), (150, 150, 150), 1)
                cv2.putText(
                    grid,
                    f"x={value:.1f}",
                    (x + 3, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )
                cv2.putText(
                    grid,
                    f"y={value:.1f}",
                    (5, y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )
            st.image(
                cv2.cvtColor(grid, cv2.COLOR_BGR2RGB),
                caption="归一化坐标网格",
                width="stretch",
            )
        report = ROOT / Path("reports", "report.md")
        if report.exists():
            st.markdown(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
