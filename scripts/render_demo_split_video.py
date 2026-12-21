#!/usr/bin/env python3
"""双路 MOI 回放。只读项目，先独立计算两路事件，再用一次解码同步绘制。
默认按原速输出，--reel 将首分钟压到 45 秒，保留原始帧号与时间。
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from functools import lru_cache
import glob
import math
import os
from pathlib import Path
import re
import sys
import tempfile

sys.dont_write_bytecode = True
HOME = Path.home()
ROOT = Path(os.environ.get("LZX_ROOT", HOME / "Projects/longzhixing")).resolve()
BASE = ROOT / "weights/yolov8n.pt"
VIDEO = ROOT / "data/AIC21_Track1_Vehicle_Counting/Dataset_A/cam_4.mp4"


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, default=VIDEO)
    p.add_argument("--camera", type=int, default=4, help="机位编号，显式读取静态几何，禁用盲测机位 5")
    for side, version in (("left", "v1"), ("right", "v2")):
        p.add_argument(f"--{side}-weights", type=Path, default=BASE)
        p.add_argument(f"--{side}-tracker", choices=("baseline", "tuned"), default="baseline")
        for key in ("topology", "rules"):
            p.add_argument(f"--{side}-{key}", choices=("v1", "v2"), default=version)
        p.add_argument(f"--{side}-label", default=None)
    p.add_argument("--max-seconds", type=float, default=60)
    p.add_argument("--output", type=Path, default=HOME / "Downloads/LongZhiXing_cam4_split.mp4")
    p.add_argument("--device", default="auto")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--arms", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reel", action="store_true", help="60 秒输入，45 秒成片，按左屏轨迹安排慢放")
    p.add_argument("--highlight", default="102,596,835", help="逗号分隔的左屏轨迹 ID，空串关闭")
    p.add_argument("--font", type=Path, help="指定中文字体文件")
    a = p.parse_args()
    a.ids = [int(x) for x in a.highlight.split(",") if x.strip()]
    for k in ("output", "video", "left_weights", "right_weights"):
        setattr(a, k, getattr(a, k).expanduser().resolve())
    if a.camera == 5 or re.search(r"cam[_-]?0*5(?!\d)", str(a.video), re.I):
        p.error("不读取 cam_5 盲测素材")
    cam = re.match(r"cam_(\d+)", a.video.stem, re.I)
    if cam and int(cam[1]) != a.camera:
        p.error("文件名与 --camera 不一致")
    if a.output.is_relative_to(ROOT) or a.output.exists() or a.output.suffix.lower() != ".mp4":
        p.error("请选择仓库外尚不存在的 .mp4 输出文件")
    if not (0 < a.max_seconds < math.inf) or a.imgsz < 32 or (a.reel and a.max_seconds != 60):
        p.error("时长必须为正，--reel 需要 --max-seconds 60，imgsz 至少 32")
    for f in (a.video, a.left_weights, a.right_weights, ROOT / "scripts/eval_moi_ablation.py"):
        if not f.is_file():
            p.error(f"文件不存在 {f}")
    return a


@contextmanager
def capture(path):
    c = cv2.VideoCapture(str(path))
    try:
        if not c.isOpened():
            raise RuntimeError(f"无法打开 {path}")
        yield c
    finally:
        c.release()


def read(c, i):
    ok, frame = c.read()
    if not ok:
        raise RuntimeError(f"视频在 F{i+1} 前提前结束")
    return frame


def analyze(a, side, fps, n, size):
    """每一路新建 ByteTrack，避免两个实例交错使用全局轨迹编号。"""
    get = lambda k: getattr(a, side + "_" + k)
    w, h = size
    _, roi, routes, topo = ev.resolve_scene_geometry(
        a.video, w/h, camera=a.camera, topology_variant=get("topology"))
    cfg = ev.get_tracker_config(get("tracker"))
    conf = min(cfg["det_conf"], cfg["track_low_thresh"])
    accel = ev.HardwareAccelerator(a.device, a.imgsz)
    det = ev.YOLODetector(accel, get("weights"), warmup=False, lane_tiles=False)
    trk = ev.new_bytetrack(fps, cfg["track_high_thresh"], cfg["track_low_thresh"], preset=get("tracker"))
    grace = max(31, math.ceil(fps/2), int(getattr(trk, "max_time_lost", 30))+1)
    obs = defaultdict(list)
    boxes = []
    with capture(a.video) as c:
        for i in range(n):
            raw = read(c, i)
            if raw.shape[:2] != (h, w):
                raise ValueError("视频帧尺寸发生变化")
            frame = ev.processing_frame(raw, max_width=1920)
            fh, fw = frame.shape[:2]
            if i == 0:
                ctr = ev.OnlineSceneCounter(roi, routes, fw, fh, fps, policy="zone_transition",
                       lost_grace=grace, topology=topo, zone_rules=get("rules"))
                for _ in range(3):
                    det.detect(frame, conf=conf)
                accel.synchronize()
            tracks = ev.update_bytetrack(trk, det.detect(frame, conf=conf), frame)
            active = {}
            for row in tracks:
                if not np.isfinite(row[:7]).all() or int(row[6]) not in ev.VEHICLE_IDS:
                    continue
                tid = int(row[4])
                b = np.clip(row[:4].astype(float) / [fw, fh, fw, fh], 0, 1)
                if b[2] <= b[0] or b[3] <= b[1]:
                    continue
                obs[tid].append((i, *b.tolist(), bool(ev.overlap(b, roi))))
                active[tid] = b
            boxes.append(active)
            ctr.update(tracks, frame.shape)
            if (i+1) % 150 == 0:
                print(side, i+1, "/", n, flush=True)
    ctr.finish()
    events = [e for e in ctr.events if e.get("event_scope") != "auxiliary" and e.get("moi_id") is not None]
    records, counts, _, _ = ev.build_evaluated_events(events, obs, roi, fps, n,
        eval_mode="roi_exit", border_exit_policy="verified_border", source_size=size,
        effective_max_seconds=a.max_seconds, half_open_duration=True)
    # 使用完整窗口核实事件，回放到确认及驶出均已发生时才增加读数。
    delta = defaultdict(Counter)
    for e in records:
        if e["counted_in_eval_mode"]:
            j = max(e["confirm_frame_0based"], e["roi_exit_frame_0based"])
            delta[min(n-1, j)][e["moi_id"]] += 1
    total, series = Counter(), []
    for i in range(n):
        total.update(delta[i])
        series.append((sum(total.values()), total[4], total[5]))
    assert series[-1][0] == sum(counts.values())
    label = get("label") or (get("weights").stem + " / " + get("tracker"))
    label += "   G" + get("topology")[-1] + "R" + get("rules")[-1]
    print(side, label, "确认", len(events), "计入/M4/M5", series[-1], "分组", counts, flush=True)
    return dict(arms=topo["arms"], label=label, boxes=boxes, series=series,
                ids={k: obs[k][-1][0] for k in a.ids if obs.get(k)}, trails=defaultdict(lambda: deque(maxlen=28)))


def timeline(a, left, n, fps):
    # 冲突时平移慢放窗口。右侧仅在同帧几何重合时高亮，绝不直接复用左侧 ID。
    focus = {}
    if a.camera == 4:
        for tid in a.ids:
            if tid not in left["ids"]:
                print(f"左侧未发现 #{tid}，略过此高亮")
                continue
            end = left["ids"][tid]
            width = min(n, max(1, round(fps * (0.75 if a.reel else 1.5))))
            start = max(0, min(n-width, end-width+1))
            while start > 0 and any(j in focus for j in range(start, start+width)):
                start -= 1
            for i in range(start, start+width):
                focus.setdefault(i, tid)
            print(f"候选 #{tid} 末次观测 F{end+1}，请与原预实验复核")
    if not a.reel:
        return focus, Counter(range(n))
    # 累积舍入避免 15 fps 下 1.5 秒对应半帧所产生的总时长漂移。
    target = round(45*fps)
    weights = np.ones(n)
    if focus:
        slow = 1.5 * fps * len(set(focus.values()))
        if slow >= target or len(focus) >= n:
            raise ValueError("高亮过多，请减少 --highlight")
        weights[list(focus)] = slow * (n-len(focus)) / ((target-slow)*len(focus))
    edges = np.cumsum(weights)
    idx = np.searchsorted(edges, (np.arange(target)+.5)*edges[-1]/target)
    idx[0], idx[-1] = 0, n-1
    return focus, Counter(idx.tolist())


def match(box, candidates):
    best, score = None, .45
    for tid, b in candidates.items():
        inter = np.maximum(0, np.minimum(box[2:], b[2:])-np.maximum(box[:2], b[:2])).prod()
        iou = inter / ((box[2:]-box[:2]).prod()+(b[2:]-b[:2]).prod()-inter)
        if iou > score:
            best, score = tid, iou
    return best


def right_highlight(left_boxes, current_right, i, tid):
    """仅用同帧或紧邻的上一帧锚框，绝不补画缺失框或改变计数。"""
    if tid is None:
        return None
    ref = left_boxes[i].get(tid)
    if ref is None and i > 0:
        ref = left_boxes[i-1].get(tid)
    return match(ref, current_right) if ref is not None else None


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT, size, index=FONT_INDEX)


def panel(img, a, d, side, i, fps, hi, slow):
    h, w = img.shape[:2]
    accent = ("#FFB087", "#61E6C8")[side]
    if a.arms:
        layer = img.copy()
        for name, pts in d["arms"].items():
            poly = np.rint(pts * [w,h]).astype(np.int32)
            col = {"NW": (63,101,238), "SW": (153,195,18)}.get(name, (243,181,95))
            cv2.fillPoly(layer, [poly], col)
            cv2.polylines(img, [poly], True, col, 2, cv2.LINE_AA)
        cv2.addWeighted(layer,.13,img,.87,0,img)
    for tid, b in d["boxes"][i].items():
        x,y,r,t = np.rint(b * [w,h,w,h]).astype(int)
        trail = d["trails"][tid]
        trail.append(((x+r)//2,t))
        color = (29,237,255) if hi==tid else (163,238,99)
        cv2.polylines(img,[np.int32(trail)],False,color,3 if hi==tid else 1,cv2.LINE_AA)
        cv2.rectangle(img,(x,y),(r,t),color,4 if hi==tid else 1)
        label = "#"+str(tid)
        scale = .64 if hi==tid else .44
        tw,th = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0]
        xx, yy = min(x,w-tw-6), max(th+5,y-3)
        cv2.rectangle(img,(xx,yy-th-4),(xx+tw+5,yy+2),(32,30,16),-1)
        cv2.putText(img,label,(xx+2,yy),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    hud = Image.new("RGB",(w,96),"#102B38")
    pen = ImageDraw.Draw(hud)
    pen.rectangle((0,0,5,95),fill=accent)
    title = d["label"]
    fs = 25
    while fs>12 and font(fs).getlength(title)>w-280:
        fs -= 1
    if font(fs).getlength(title)>w-280:
        raise ValueError("请缩短屏幕标签")
    pen.text((21,23),title,font=font(fs),fill=accent,anchor="lm")
    pen.text((w-18,23),f"F{i+1:04d}   {i/fps:06.2f} s",font=font(21),fill="white",anchor="rm")
    all_,m4,m5=d["series"][i]
    text = f"总计入  {all_}     M4 右转  {m4}     M5 直行  {m5}" if a.camera == 4 else f"总计入  {all_}"
    pen.text((21,68),text,font=font(24),fill="white",anchor="lm")
    if hi is not None:
        pen.text((w-18,68),("慢放  " if slow else "")+f"#{hi}"+(" 缺观测" if hi not in d["boxes"][i] else ""),font=font(23),fill="#FFE940",anchor="rm")
    return np.vstack((np.asarray(hud)[:,:,::-1],img))


def render(a, temp):
    global FONT, FONT_INDEX
    fonts = glob.glob("/System/Library/AssetsV2/*/*/AssetData/PingFang.ttc") + [
        "/System/Library/Fonts/PingFang.ttc", "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    FONT = str(a.font or next((p for p in fonts if Path(p).is_file()), ""))
    FONT_INDEX = 11 if FONT.endswith("PingFang.ttc") else 0
    if not FONT:
        raise RuntimeError("请用 --font 指定可显示中文的字体")
    font(24)
    with capture(a.video) as c:
        fps = c.get(cv2.CAP_PROP_FPS)
        h,w = read(c,0).shape[:2]
    if not math.isfinite(fps) or fps<=0:
        raise ValueError("无效帧率")
    n = math.ceil(fps*a.max_seconds-1e-8)
    left,right = [analyze(a,s,fps,n,(w,h)) for s in ("left","right")]
    focus, repeats = timeline(a,left,n,fps)
    W,H = 960, 2*round(480*h/w)
    dest = Path(temp)/"split.mp4"
    writer = cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*"mp4v"),fps,(2*W,H+96))
    if not writer.isOpened():
        raise RuntimeError("当前 OpenCV 无可用 mp4v 编码器")
    try:
        with capture(a.video) as c:
            for i in range(n):
                raw=read(c,i)
                if not repeats[i]:
                    continue
                frame=cv2.resize(raw,(W,H),interpolation=cv2.INTER_AREA)
                tid=focus.get(i)
                other = right_highlight(left["boxes"], right["boxes"][i], i, tid)
                joined=np.hstack([panel(frame.copy(),a,d,k,i,fps,id_,a.reel)
                                  for k,(d,id_) in enumerate(((left,tid),(right,other)))])
                for _ in range(repeats[i]):
                    writer.write(joined)
    finally:
        writer.release()
    with capture(dest) as c:
        if abs(c.get(cv2.CAP_PROP_FPS)-fps)>.01:
            raise RuntimeError("帧率校验失败")
        for j in range(sum(repeats.values())):
            if read(c,j).shape[:2]!=(H+96,2*W):
                raise RuntimeError("分屏尺寸校验失败")
        if c.read()[0]:
            raise RuntimeError("输出超出预定帧数")
    # 独占创建，防止后台渲染期间同名文件被覆盖。
    import shutil
    with dest.open("rb") as src, a.output.open("xb") as dst:
        shutil.copyfileobj(src,dst)
    print(f"{a.output}  {sum(repeats.values())} frames @ {fps:g} fps  {2*W}x{H+96}")


if __name__=="__main__":
    args=options()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lzx_split_",dir=args.output.parent) as tmp:
        os.environ.update(YOLO_CONFIG_DIR=tmp, MPLCONFIGDIR=tmp, YOLO_AUTOINSTALL="false",
                          XDG_CACHE_HOME=tmp, TORCH_HOME=tmp, TMPDIR=tmp)
        tempfile.tempdir=tmp
        os.chdir(tmp)
        sys.path.insert(0,str(ROOT))
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from scripts import eval_moi_ablation as ev
        ev.register_custom_modules()
        render(args,tmp)
