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
from utils.prepare_demo_data import prepare, video_info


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
    st.caption("双向四车道 · 车辆检测 · ByteTrack ID 跟踪 · 分车型越线统计")

    evaluation_path = ROOT / Path("reports", "full_evaluation.json")
    evaluation = read_json(evaluation_path) if evaluation_path.exists() else None
    if evaluation:
        passed = sum(m["acceptance"] == "实测达标" for m in evaluation["models"])
        with st.expander(
            f"最新闭环评测 · {passed}/{len(evaluation['models'])} 模型达标",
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
            selected_epoch = evaluation["training"].get("best_epoch")
            selection_note = (
                f"（验证集选用第 {selected_epoch} 轮）" if selected_epoch else ""
            )
            evaluated_at = evaluation["generated_at"].split(".")[0].replace("T", " ")
            st.caption(
                f"{dataset_label} · 全部 {evaluation['models'][0]['processed_frames']} 帧 · 训练 {evaluation['training']['epochs']} Epoch{selection_note} · {evaluated_at}"
            )
            result_rows = [
                "| 模型 | Precision | mAP50 | 计数误差 | 推理最大 |",
                "|---|---:|---:|---:|---:|",
            ]
            for m in evaluation["models"]:
                short_name = "BiFPN+CBAM" if "BiFPN" in m["model"] else "YOLOv8n"
                result_rows.append(
                    f"| {short_name} | {m['precision_pct']:.2f}% | {m['map50_pct']:.2f}% | {m['count_error_pct']:.2f}% | {m['inference_max_ms']:.1f}ms |"
                )
            st.markdown("\n".join(result_rows))
            st.caption(
                "使用真实 YOLO 权重 + ByteTrack 计算。数值仅反映合成场景；不等同于真实道路精度。未达标项保留原始结果。"
            )
            st.download_button(
                "下载完整闭环评测 CSV",
                (ROOT / Path("reports", "full_evaluation.csv")).read_bytes(),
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

    with st.sidebar:
        st.header("监控控制台")
        has_textures = bool(
            evaluation
            and evaluation.get("dataset", {}).get("kind", "").startswith("real_texture")
            and Path(evaluation["dataset"]["splits"]["test"]["video"]).is_file()
        )
        modes = (["真实纹理四车道"] if has_textures else []) + [
            "公开道路视频",
            "上传本地视频",
            "几何单元测试（颜色检测）",
        ]
        if not has_textures:
            modes = [modes[-1], *modes[:-1]]
        mode = st.selectbox("视频源", modes, disabled=ss.running)
        upload = (
            st.file_uploader(
                "道路监控视频", type=["mp4", "avi", "mov", "mkv"], disabled=ss.running
            )
            if mode == "上传本地视频"
            else None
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
            if evaluation and evaluation["training"]["epochs"]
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
        calibration = st.file_uploader(
            "车道标定 JSON（可选）", type=["json"], disabled=ss.running
        )
        st.caption(
            "默认标定匹配合成视频。真实道路请用下方坐标预览校准四条线；锚点为检测框中心。"
        )
        if real_mode:
            st.warning(
                "COCO 的 car 类作为“轿车”近似；真实精度和车型映射需现场数据验证。"
            )
        start = st.button(
            "▶ 开始 / 从头运行", type="primary", disabled=ss.running, width="stretch"
        )
        stop = st.button("■ 暂停处理", disabled=not ss.running, width="stretch")
        resume = st.button(
            "▷ 继续",
            disabled=ss.running or not ss.pipeline or ss.message == "视频已结束",
            width="stretch",
        )
        if stop:
            ss.running = False
            ss.message = "已暂停；保留计数与跟踪状态"
            st.rerun()
        if resume:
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
                manifest = (
                    {}
                    if mode == "真实纹理四车道"
                    else prepare(offline=mode != "公开道路视频")
                )
                lanes = load_lanes(
                    ROOT / Path("configs", "lanes_public_demo.json")
                    if mode == "公开道路视频"
                    else None
                )
                if calibration:
                    folder = ROOT / Path("data", "uploads")
                    folder.mkdir(parents=True, exist_ok=True)
                    lane_path = folder / (
                        hashlib.sha256(calibration.getvalue()).hexdigest() + ".json"
                    )
                    lane_path.write_bytes(calibration.getvalue())
                    lanes = load_lanes(lane_path)
                if mode == "真实纹理四车道":
                    path = Path(evaluation["dataset"]["splits"]["test"]["video"])
                elif mode == "上传本地视频":
                    if upload is None:
                        raise ValueError("请先选择需要处理的视频文件。")
                    folder = ROOT / Path("data", "uploads")
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / (
                        hashlib.sha256(upload.getvalue()).hexdigest()
                        + Path(upload.name).suffix.lower()
                    )
                    path.write_bytes(upload.getvalue())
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
                warm_frame = processing_frame(first)
                warm_tracker = TrafficTracker(info["fps"], lanes)
                for _ in range(5):
                    tracks = warm_tracker.update(
                        detector.detect(warm_frame), warm_frame
                    )
                    warm_tracker.annotate(warm_frame, tracks)
                accel.synchronize()
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ss.pipeline = {
                    "capture": capture,
                    "accel": accel,
                    "detector": detector,
                    "tracker": TrafficTracker(info["fps"], lanes),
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
                for _ in range(UI_FRAMES_PER_REFRESH):
                    with pipeline["accel"].measure():
                        ok, frame = pipeline["capture"].read()
                        if not ok:
                            break
                        frame = processing_frame(frame)
                        detections = pipeline["detector"].detect(frame)
                        tracks = pipeline["tracker"].update(detections, frame)
                        ss.last_frame = pipeline["tracker"].annotate(frame, tracks)
                    if not ok:
                        break
                if not ok:
                    # EOF is not a processed video frame and must not appear as a
                    # spuriously fast sample on the final dashboard.
                    pipeline["accel"].samples.pop()
                    pipeline["accel"].last_ms = (
                        pipeline["accel"].samples[-1]
                        if pipeline["accel"].samples
                        else 0.0
                    )
                    if len(pipeline["accel"].samples) == pipeline["info"]["frames"]:
                        runtime = {
                            "hardware": pipeline["accel"].info(),
                            "model": pipeline["detector"].name,
                            "video": str(pipeline["path"]),
                            "processed_frames": pipeline["tracker"].frame_index,
                            "latency": pipeline["accel"].summary(),
                            "frame_latencies_ms": list(pipeline["accel"].samples),
                            "counts": pipeline["tracker"].counter.counts,
                            "total": len(pipeline["tracker"].counter.events),
                            "refresh_interval_seconds": UI_REFRESH_SECONDS,
                            "frames_per_fragment": UI_FRAMES_PER_REFRESH,
                        }
                        folder = ROOT / Path("reports", "ui_runs")
                        folder.mkdir(parents=True, exist_ok=True)
                        payload = json.dumps(
                            portable_data(runtime), ensure_ascii=False, indent=2
                        )
                        (folder / f"{time.time_ns()}.json").write_text(
                            payload, encoding="utf-8"
                        )
                        (ROOT / Path("reports", "ui_runtime.json")).write_text(
                            payload, encoding="utf-8"
                        )
                    release_pipeline()
                    ss.message = "视频已结束"
                    st.rerun()
                counter = pipeline["tracker"].counter
                ss.history.append(
                    {
                        "视频时间/s": pipeline["tracker"].frame_index
                        / pipeline["info"]["fps"],
                        **{
                            name: sum(values.values())
                            for name, values in counter.counts.items()
                        },
                    }
                )
                ss.history = ss.history[-2000:]
            except Exception as exc:
                release_pipeline()
                ss.message = f"处理失败：{exc}"
                st.rerun()
        render_start = time.perf_counter()
        stats = pipeline["accel"].summary() if pipeline else {}
        total = len(pipeline["tracker"].counter.events) if pipeline else 0
        metrics = st.columns(4)
        metrics[0].metric("累计越线车辆", total)
        metrics[1].metric(
            "有效车道", len(pipeline["tracker"].counter.lanes) if pipeline else 4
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
                    "在左侧点击「开始 / 从头运行」。真实纹理视频使用 YOLO 检测与 ByteTrack 计数。"
                )
                preview = (
                    ROOT / Path("reports", "YOLOv8n_preview.jpg")
                    if has_textures
                    else ROOT / Path("reports", "synthetic_preview.jpg")
                )
                if preview.exists():
                    st.image(str(preview), caption="四车道实测预览", width="stretch")
            if ss.history:
                table = pd.DataFrame(ss.history).melt(
                    id_vars="视频时间/s", var_name="车道", value_name="累计车辆"
                )
                fig = px.line(
                    table,
                    x="视频时间/s",
                    y="累计车辆",
                    color="车道",
                    title="分车道累计流量趋势",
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
                st.caption(
                    f"均值 {stats['mean_ms']:.1f}ms / 最大 {stats['max_ms']:.1f}ms。包含解码、检测、跟踪和绘图；不含网页传输与渲染。"
                )
            if pipeline:
                counts = pd.DataFrame(pipeline["tracker"].counter.rows())
                bars = px.bar(
                    counts,
                    x="车道",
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
                types = counts.groupby("车型", as_index=False)["累计流量"].sum()
                if total:
                    pie = px.pie(
                        types,
                        names="车型",
                        values="累计流量",
                        hole=0.65,
                        color_discrete_sequence=["#55d4c8", "#569bf8", "#f5bc63"],
                    )
                    pie.update_layout(
                        height=200,
                        margin=dict(l=10, r=10, t=10, b=10),
                        template="plotly_dark",
                    )
                    st.plotly_chart(pie, width="stretch", key="vehicle_share")
                else:
                    st.caption("车辆越线后显示车型占比。")
        if pipeline:
            a, b, c = st.columns(3)
            a.download_button(
                "下载分车道统计 CSV",
                pd.DataFrame(pipeline["tracker"].counter.rows())
                .to_csv(index=False)
                .encode("utf-8"),
                "traffic_counts.csv",
                "text/csv",
                on_click="ignore",
            )
            events = pd.DataFrame(
                pipeline["tracker"].counter.events,
                columns=[
                    "frame",
                    "timestamp_s",
                    "track_id",
                    "lane",
                    "direction",
                    "vehicle",
                    "confidence",
                ],
            )
            b.download_button(
                "下载越线事件 CSV",
                events.to_csv(index=False).encode("utf-8"),
                "crossing_events.csv",
                "text/csv",
                on_click="ignore",
            )
            c.download_button(
                "下载运行指标 JSON",
                json.dumps(
                    portable_data(
                        {"hardware": pipeline["accel"].info(), "latency": stats}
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
            if evaluation
            else "系统为研究原型；请运行完整评测脚本生成带真值的指标报告。"
        )

    monitor()
    with st.expander("车道标定与实测报告"):
        st.markdown(
            "在 JSON 中配置归一化 polygon 与 line 坐标（0–1）；检测线端点从左到右，direction=-1 表示向上越线，+1 表示向下。每个 ID 在一次运行中最多计数一次。"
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
