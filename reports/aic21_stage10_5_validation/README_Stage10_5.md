# Stage 10.5 — 多场景 Zone-transition

## 安装（适用于已经安装 Stage 10.4 的原项目）
1. 停止 Streamlit；备份 pages/01_AIC21_Auto_Movement.py、core/online_scene_moi.py、core/verified_moi.py、configs/aic21_verified_topology.json 及 tests/test_aic21_stage10_verified.py。
2. 解压补丁到项目根目录，覆盖上述文件。不要删除其他原文件。原 app.py、YOLO、ByteTrack、CUDA、GRU 均不修改。
3. `python -m unittest discover -s tests -p "test_aic21_stage10*.py" -v`（此前全部测试已安装时，62 项）。旧版 test_topology_config_consistency 的“cam_4 不存在”断言改为“cam_999 不存在”，因为本版扩展了 cam_4。
4. `python -m streamlit run app.py --server.maxUploadSize 1024`（如仅使用本地视频路径，可以不加上传限制参数）。在 AIC21 Auto Movement 页面仅显示固定的 zone_transition 策略。
5. 选择已有视频、本地路径或上传原始 MP4；建议 cam_5.mp4、cuda:0、640、60 秒。大视频使用本地路径更节省内存。勿输入带检测框/标注的结果视频。
6. 输出保存到 reports/aic21_stage10_5_ui/运行编号/，包含 metrics.json、events.csv、tracks.csv、counts.csv、frame_latencies.csv、moi_review_paths.json.gz。

## 实现
- 保留 cam_6 的 Stage 10.4 区域、映射、运动阈值以及计数机制，不改变其原有行为。
- 在 configs/aic21_verified_topology.json 添加 19 个摄像头区域，根据官方示意图人工转录为归一化多边形，并根据官方 MOI 编号明确指定合法有向道路对。所有几何和映射在缓存回放前完成。
- 全库 20 摄像头，98 个目标 MOI：cam_1–3 主路直行（排除 6 个匝道 MOI 的映射）；cam_4–7/9 四向；cam_8 三向；cam_10–13 单进口；cam_14–20 城市直行道路。蓝区为道路进口/出口而不是精确物理车道。匝道、非目标进口、停车场等排除仍依赖几何有效性，不保证全部正确。
- 原 SIFT/RANSAC 多帧识别、参考图到输入图的坐标变换及 Unknown 拒识保持不变。不从文件名获取摄像头编号。需要原数据集的 20 张官方参考图以及 Stage 9 的场景库。
- 同一 Track ID 首次稳定源区域 -> 稳定目标区域 + 持续有向运动，确认一次；禁止静止抖动、区域重叠、跳变等。ROI 退出作为受约束补充；无证据不默认直行。灰白色表示未确认。其他策略仅保留底层代码用于回归实验，不在大屏提供选择。

## 缓存回放复现
`python benchmark_multiscene_zone.py --input data/aic21_processed/stage1 --videos cam_5 cam_15 cam_20 --seconds 60 --output reports/aic21_stage10_5_replay`

`python benchmark_multiscene_zone.py --input data/aic21_processed/stage1 --videos cam_6 --seconds 300 --output reports/aic21_stage10_5_cam6_check`

脚本也可接受 --input stage1.zip。缓存回放直接读取已知 camera ID、假设参考图对齐（单位矩阵），不运行 YOLO、ByteTrack 或多帧场景识别，不能当成原始视频端到端测试。

## 验证结果与限制
- 62 项规则/回归测试通过（51 项旧测试，其中一项更新场景库覆盖断言；新增 11 项）。使用实际 Stage 1 缓存对 20 个普通版摄像头前 60 秒回放，18 个场景产生计数，cam_7、cam_13 为零，需排查轨迹和区域完整性。
- cam_6 前 300 秒保持 21 左转、67 直行、24 右转，共 112，与 Stage 10.4 相同。
- test 划分中的 cam_5：10/32/20 共62；cam_15：0/9/0；cam_20：0/12/0。后三类指左/直/右。三个摄像头的缓存预览单帧匹配均识别正确；不是独立原视频多帧测试。
- cam_5 的官方示例曾统计 14/68/14 共96；当前是蓝区通过口径，且样例 clip ID 与清单不一致，不能直接计算正式计数准确率。cam_15/20 官方仅定义直行，不能作为转弯分类测试。
- 所谓 test 是此前划分的分类训练保留场景，但场景库使用了它们的官方示意图，不能称为完全未见摄像头泛化。真正未知场景拒识；清晨/雨雪/视角变化仍可能拒识。新增 19 个场景的工程标定尚需实际视频核验；本环境没有运行新的 Streamlit/GPU 端到端流程。全量规则和缓存回放并不保证真实车辆计数准确率。
