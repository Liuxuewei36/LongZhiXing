"""Stage 10 — extra Streamlit page, preserves the existing main app."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import gzip,hashlib,json,math,time
import cv2,numpy as np,pandas as pd,streamlit as st
import plotly.express as px
from core.scene_moi import SceneLibrary,overlay,CLASSES
from core.online_scene_moi import OnlineSceneCounter
from core.verified_moi import load_topology, draw_topology
from run_aic21_stage9 import keyframes
from core.detector import YOLODetector
from core.hardware_accel import HardwareAccelerator,processing_frame
from utils.paths import project_path
from utils.prepare_aic21_dataset import new_bytetrack,update_bytetrack

CN={'left':'左转','straight':'直行','right':'右转'}
PALETTE={'左转':'#ffa43a','直行':'#54d682','右转':'#409cff'}
DATA=ROOT/'data/AIC21_Track1_Vehicle_Counting'
LIB=ROOT/'configs/aic21_scene_library.json'
STATE='stage10_6_zone_movement_session'


def json_bytes(v):return json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')
def csv_bytes(rows,columns=None):return pd.DataFrame(rows,columns=columns).to_csv(index=False).encode('utf-8-sig')

def release(s):
    cap=s.get('capture')
    if cap is not None:cap.release();s['capture']=None
    s['running']=False

def resolve_custom_weights(custom):
    raw=(custom or '').strip().strip('"').strip("'")
    return project_path(raw) if raw else None

def completion_message(decoded,target,nominal=None,eof=False):
    if decoded<=0:raise RuntimeError('视频首帧解码失败')
    nominal=target if nominal is None else nominal
    if eof and decoded<target:
        return f'视频处理完成（自然 EOF：实际解码 {decoded} 帧，目标 {target} 帧 / 标称 {nominal} 帧，差 {decoded-nominal:+d} 帧）'
    if decoded!=nominal:
        return f'视频处理完成（实际解码 {decoded} 帧，标称 {nominal} 帧，差 {decoded-nominal:+d} 帧）'
    return '视频处理完成'

def report(s):
    c=s.get('counter');times=s.get('times',[]);nominal=s.get('nominal_frames')
    decoded=c.frames if c else 0
    return dict(scope='Stage 10.6 causal known-camera MOI; zone transitions and constrained ROI fallback; includes separate auxiliary passages when configured; predicted counts, not GT or official score; no physical lane IDs; delayed lost-track resolution, no EOF flush',video=s.get('video'),recognition=s.get('recognition'),match_policy=s.get('policy'),model=s.get('model'),hardware=s.get('hardware'),fps_source=s.get('fps'),nominal_frames=nominal,target_frames=s.get('target'),decoded_frames=decoded,frame_count_diff=(decoded-nominal) if (c and nominal is not None) else None,state=s.get('message'),latency_scope='decode + preprocess + detection + ByteTrack + online counting + device synchronization; drawing/UI excluded',latency=dict(samples=len(times),mean_ms=float(np.mean(times)) if times else None,p95_ms=float(np.percentile(times,95)) if times else None,max_ms=max(times) if times else None,over_100ms=sum(x>100 for x in times)),**(c.diagnostics() if c else {}))

def export(s):
    c=s.get('counter');folder=ROOT/'reports'/'aic21_stage10_6_ui'/s['run_id'];folder.mkdir(parents=True,exist_ok=True)
    (folder/'metrics.json').write_bytes(json_bytes(report(s)))
    if c:
        (folder/'events.csv').write_bytes(csv_bytes(c.events) if c.events else csv_bytes([],['track_id','event_frame','movement','vehicle_class','moi_id','completion']))
        (folder/'tracks.csv').write_bytes(csv_bytes(c.rows()))
        if c.policy in ('verified','turn_gate','zone_transition'):
            (folder/'moi_review_paths.json.gz').write_bytes(gzip.compress(json.dumps(c.review_data(),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')))
        (folder/'counts.csv').write_bytes(csv_bytes([dict(movement=k,vehicle_class=v,count=n) for k,vs in c.counts.items() for v,n in vs.items()]))
        (folder/'frame_latencies.csv').write_bytes(csv_bytes([dict(frame_index=i,processing_ms=x) for i,x in enumerate(s['times'])]))
    s['saved']=str(folder)


def initialize(path,device,imgsz,policy,seconds,weights,tracker_preset='baseline'):
    from configs import get_tracker_config
    s=dict(running=False,video=str(path),policy=policy,tracker_preset=tracker_preset,message='正在识别',run_id=str(time.time_ns()),times=[])
    try:
        frames=keyframes(path)
        lib=SceneLibrary(LIB,DATA/'screen_shot_with_roi_and_movement');r=lib.recognize(frames);s['recognition']=r
        if r['status']!='recognized':
            s['message']='Unknown：场景拒识，未启动计数';return s
        h,w=frames[0].shape[:2];roi,routes=lib.calibrated(r,w/h);s['preview']=overlay(frames[0],roi,routes)
        cap=cv2.VideoCapture(str(path));s['capture']=cap
        fps=float(cap.get(cv2.CAP_PROP_FPS));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps<=0 or n<=0:raise RuntimeError('无法读取视频信息')
        target=min(n,round(seconds*fps)) if seconds else n
        if target<1:raise ValueError('处理时长过短')
        resolved_weights=project_path(weights) if weights else None
        tcfg=get_tracker_config(tracker_preset)
        det_conf=min(tcfg['det_conf'],tcfg['track_low_thresh'])
        acc=HardwareAccelerator(device,imgsz);det=YOLODetector(acc,resolved_weights,warmup=False,lane_tiles=False)
        tr=new_bytetrack(fps,tcfg['track_high_thresh'],tcfg['track_low_thresh'],preset=tracker_preset)
        grace=max(31,math.ceil(.5*fps),int(getattr(tr,'max_time_lost',30))+1)
        topology=load_topology(ROOT/'configs/aic21_verified_topology.json',r,routes) if policy in ('verified','turn_gate','zone_transition') else None
        counter=OnlineSceneCounter(roi,routes,w,h,fps,policy,grace,topology=topology)
        if topology:s['preview']=draw_topology(s['preview'],topology)
        warm=processing_frame(frames[0],max_width=1920)
        for _ in range(5):det.detect(warm,conf=det_conf)
        acc.synchronize()
        s.update(running=True,counter=counter,acc=acc,detector=det,tracker=tr,det_conf=det_conf,model=det.name,hardware=acc.info(),fps=fps,nominal_frames=n,target=target,size=(w,h),message='运行中',last_image=s['preview'])
        return s
    except Exception as exc:
        release(s);s['message']=f'启动失败：{exc}';return s


def main():
    st.set_page_config(page_title='AIC21 自动运动统计',page_icon='🚦',layout='wide')
    st.markdown('''<style>[data-testid="stMetric"] {border:1px solid #2c465e;border-radius:12px;padding:12px;}</style>''',unsafe_allow_html=True)
    st.title('车水马龙 · AIC21 自动运动统计')
    st.caption('20 个已知场景自动识别 · YOLO + ByteTrack + Zone-transition · 左转 / 直行 / 右转（车辆自身方向）')
    st.warning('实验性预测计数。无需推理时人工标定，但依赖20个已知摄像头的参考模板；未知场景拒识。暂不代表真实计数准确率。')
    if STATE not in st.session_state:st.session_state[STATE]=dict(running=False,message='等待启动',times=[])
    s=st.session_state[STATE];running=s.get('running',False)
    with st.sidebar:
        st.header('自动统计控制台')
        source=st.radio('视频来源',['已有 AIC21 视频','本地视频路径','上传 MP4'],disabled=running)
        path=None;upload=None
        if source=='已有 AIC21 视频':
            paths=sorted((DATA/'Dataset_A').glob('*.mp4'));selection=st.selectbox('选择原始视频',paths,format_func=lambda p:p.name,disabled=running) if paths else None
            path=selection
            if not paths:st.warning(f'没有找到 {DATA/"Dataset_A"}')
        elif source=='本地视频路径':
            raw=st.text_input('MP4 完整路径',disabled=running);path=Path(raw.strip().strip('"')) if raw.strip() else None
        else:
            upload=st.file_uploader('上传原始 MP4（不是标注结果视频）',type=['mp4'],disabled=running)
        device=st.selectbox('推理设备',['cuda:0','auto','cpu','mps'],disabled=running)
        imgsz=st.select_slider('推理尺寸',[320,416,512,640,960],value=640,disabled=running)
        policy='zone_transition'
        st.caption('计数策略：zone_transition（固定）')
        st.info('自动匹配道路蓝区：按时序驶入另一道路区域且运动证据充分即可计数。黄线退出仅作受约束补充。')
        seconds=st.number_input('处理秒数（0=完整视频）',min_value=0,max_value=86400,value=60,step=10,disabled=running)
        tracker_preset=st.selectbox('跟踪预设',['baseline','tuned'],index=0,disabled=running)
        custom=st.text_input('自定义 .pt / .onnx 权重（留空=YOLOv8n）',disabled=running)
        show_routes=st.checkbox('显示全部 MOI 参考箭头',value=True)
        start=st.button('开始 / 从头运行',type='primary',disabled=running or (path is None and upload is None))
        pause=st.button('暂停',disabled=not running)
        resume=st.button('继续',disabled=running or s.get('capture') is None or s.get('message')!='已暂停')
        end=st.button('结束本次并保存',disabled=s.get('capture') is None)
        if source=='上传 MP4':st.caption('大视频建议选择本地路径。上传超过默认 200 MB 时可用 --server.maxUploadSize 1024 启动。')
    if start:
        release(s)
        if upload is not None:
            try:
                folder=ROOT/'data'/'uploads';folder.mkdir(parents=True,exist_ok=True);buf=upload.getbuffer();path=folder/(hashlib.sha256(buf).hexdigest()+'.mp4')
                if not path.exists():path.write_bytes(buf)
            except Exception as exc:
                st.error(f'上传保存失败：{exc}');return
        if path is None or not path.is_file():st.error('视频不存在，请检查路径。');return
        custom_path=resolve_custom_weights(custom)
        if custom_path is not None and ('UNTRAINED' in custom_path.name.upper() or not custom_path.is_file()):st.error('请输入实际存在的已训练权重路径。');return
        with st.spinner('场景识别与模型预热'):
            st.session_state[STATE]=initialize(path,device,imgsz,policy,seconds,custom_path,tracker_preset=tracker_preset)
        st.rerun()
    if pause:s['running']=False;s['message']='已暂停';st.rerun()
    if resume:s['running']=True;s['message']='运行中';st.rerun()
    if end:
        s['counter'].finish();release(s);s['message']='手动结束（部分视频）';export(s);st.rerun()

    @st.fragment(run_every=.12 if s.get('running') else None)
    def monitor():
        c=s.get('counter')
        if s.get('running') and c is not None:
            last=None;eof=False
            try:
                for _ in range(3):
                    if c.frames>=s['target']:break
                    acc=s['acc'];acc.synchronize();t=time.perf_counter()
                    ok,raw=s['capture'].read()
                    if not ok:
                        if c.frames==0:raise RuntimeError('视频首帧解码失败')
                        eof=True;break
                    if raw.shape[:2][::-1]!=s['size']:raise RuntimeError('视频几何发生变化')
                    frame=processing_frame(raw,max_width=1920)
                    tracks=update_bytetrack(s['tracker'],s['detector'].detect(frame,conf=s.get('det_conf',.10)),frame)
                    c.update(tracks,frame.shape);acc.synchronize();s['times'].append((time.perf_counter()-t)*1000)
                    last=frame
                if last is not None:
                    t=time.perf_counter();s['last_raw']=last;s['last_image']=c.annotate(last,show_routes);s['draw_ms']=(time.perf_counter()-t)*1000
                if eof or c.frames>=s['target']:
                    s['message']=completion_message(c.frames,s['target'],s.get('nominal_frames'),eof=eof)
                    c.finish();release(s);export(s);st.rerun()
            except Exception as exc:
                release(s);s['message']=f'处理失败（结果不完整）：{exc}';st.rerun()
        r=s.get('recognition',{})
        if r.get('status')=='recognized':st.success(f"自动识别：cam_{r['camera']} · {r.get('agreeing_frames','—')} 个一致关键帧 · {len(c.routes) if c else '—'} 条参考路线")
        if c is not None:
            st.info(f"蓝区时序转移（10.6）：{len(c.topology['arms'])} 个道路区域 · {len(c.topology['lookup'])} 个目标 MOI。")
        elif r and r.get('status')!='recognized':st.error(f"场景未识别：{r.get('reason','Unknown')}。未启用自动统计。")
        st.caption(s.get('message','等待启动'))
        if s.get('saved'):st.caption('结果已保存：'+s['saved'])
        if c is None:
            if s.get('preview') is not None:st.image(cv2.cvtColor(s['preview'],cv2.COLOR_BGR2RGB))
            return
        stats=report(s);counts=c.counts;cols=st.columns(4)
        for i,k in enumerate(CLASSES):cols[i].metric(CN[k],sum(counts[k].values()),help=f"Car {counts[k]['Car']} / Truck {counts[k]['Truck']}")
        cols[3].metric('累计预测计数',len(c.events))
        if c.aux_engine is not None:
            st.caption(f"直行含对向道路辅助通行：{stats['auxiliary_counts']['straight']['Car']+stats['auxiliary_counts']['straight']['Truck']} 辆；官方 MOI 范围内预测事件 {stats['official_moi_total']} 辆。辅助事件不属于官方 MOI。")
        st.caption(f"蓝区转移事件：{sum(stats['zone_transition_counts'].values())}；ROI 退出或边缘推断：{stats['roi_exit_or_edge_total']}（非官方计数）")
        left,right=st.columns([1.7,1])
        with left:
            st.subheader('实时道路监控')
            st.caption(f"{s.get('model')} / {s.get('hardware',{}).get('device','')} · {s['policy']}")
            if s.get('last_image') is not None:st.image(cv2.cvtColor(s['last_image'],cv2.COLOR_BGR2RGB),width='stretch')
            st.progress(min(1.,c.frames/s['target']),text=f"{c.frames} / {s['target']} 帧")
            # Real event times, online confirmation only. Never draw future labels.
            series=[{'视频时间/s':0.,'运动':CN[k],'累计车辆':0} for k in CLASSES];running_counts={k:0 for k in CLASSES}
            for e in c.events:
                k=e['movement'];running_counts[k]+=1;series.append({'视频时间/s':e['event_seconds'],'运动':CN[k],'累计车辆':running_counts[k]})
            for k in CLASSES:series.append({'视频时间/s':c.frames/s['fps'],'运动':CN[k],'累计车辆':running_counts[k]})
            st.plotly_chart(px.line(pd.DataFrame(series),x='视频时间/s',y='累计车辆',color='运动',line_shape='hv',color_discrete_map=PALETTE),width='stretch',key='stage10_flow')
        with right:
            st.subheader('运行指标与诊断')
            times=stats['latency'];a,b=st.columns(2);a.metric('P95 延迟',f"{times['p95_ms']:.1f} ms" if times['samples'] else '—');b.metric('超 100ms',times['over_100ms'])
            if times['samples']:st.caption(f"均值 {times['mean_ms']:.1f}ms · 最大 {times['max_ms']:.1f}ms · 绘图另计 {s.get('draw_ms',0):.1f}ms。非网页端到端 FPS。")
            rows=[{'运动':CN[k],'车型':v,'累计':n} for k,vs in counts.items() for v,n in vs.items()]
            st.plotly_chart(px.bar(pd.DataFrame(rows),x='运动',y='累计',color='车型',barmode='stack'),width='stretch',key='stage10_bars')
            st.caption(f"观察退出 {stats['completion_types'].get('observed_roi_exit',0)} · 边缘推断 {stats['completion_types'].get('inferred_image_edge_exit',0)} · 蓝区转移 {stats['completion_types'].get('observed_zone_transition',0)} · 当前待定 {len(c.pending)}")
            if c.policy in ('verified','turn_gate','zone_transition'):
                rejected=stats['status'].get('stationary_or_jitter',0)+stats['status'].get('stationary_at_exit',0)
                st.metric('静止/抖动轨迹拒识',rejected,help='已完成拒识判断的预测轨迹数，不是画面中的当前停车数。')
            with st.expander('拒识 / 未完成轨迹诊断'):
                reasons={'stationary_or_jitter':'位移不足或检测框抖动','stationary_at_exit':'退出前未持续运动','association_jump':'疑似跟踪跳变','unknown_entry_or_exit_arm':'进口/出口证据不足','same_arm_or_uturn':'原路返回或同一道路','missing_intersection_traversal':'缺少完整路口通行证据','corner_transition_unconfirmed':'短转弯进口/出口顺序不足','corner_route_unconfirmed':'短转弯与参考路线不一致或歧义','no_verified_route':'出口路线不匹配','ambiguous_verified_moi':'路线歧义','no_outward_roi_motion':'未观察到向外运动','turn_vs_straight_ambiguous':'转向与直行冲突，拒识','gate_exit_conflict':'检查点与出口冲突','gate_other_arm_conflict':'第三道路冲突','zone_roi_conflict':'蓝区证据与ROI判定冲突','counted':'已计数','pending':'仍在观察','never_in_roi':'未进入 ROI','right_censored_at_end':'视频结束，通行未确认'}
                st.markdown('| 状态 | 代码 | 轨迹数 |\n|---|---|---:|\n'+'\n'.join(f'| {reasons.get(k,k)} | `{k}` | {v} |' for k,v in stats['status'].items()))
                st.caption('灰白色框、箭头和 ? 表示运动尚未分类，不是直行；只有确认计数后才显示左转/直行/右转颜色。运行结束后自动保存 moi_review_paths.json.gz，便于定位漏计车辆。')
        a,b,d=st.columns(3)
        a.download_button('下载计数事件 CSV',csv_bytes(c.events) if c.events else csv_bytes([],['track_id','event_frame','movement','vehicle_class','moi_id','completion']),'moi_events.csv','text/csv',on_click='ignore')
        b.download_button('下载轨迹诊断 CSV',csv_bytes(c.rows()),'moi_tracks.csv','text/csv',on_click='ignore')
        d.download_button('下载运行指标 JSON',json_bytes(stats),'metrics.json','application/json',on_click='ignore')
    monitor()

if __name__=='__main__':main()
