# 车水马龙 · 智能交通车流量检测系统

> 当前版本：Stage 10.6（多场景 Zone-transition 自动运动统计）

基于 YOLOv8n / BiFPN+CBAM、ByteTrack 和 Streamlit 的交通视频分析系统。面向真实固定摄像头道路视频，提供车辆检测、跨帧跟踪、自动场景识别、左转 / 直行 / 右转统计及实时可视化。原有检测与跟踪主页面保留；AIC21 自动运动统计是当前推荐的交通流量分析入口。

## 归档版快速复现

本分支保存课程提交版的程序、路口配置、测试，以及标注复核、RTX 5060 评测和分屏演示工具。原始代码对应主线 `20eabb0`。源数据、手工标注、权重、视频和实验输出均在 Git 之外。程序默认在本机回环地址提供服务。

在 macOS 或 Linux 上使用 64 位 Python 3.11 和 curl。以下命令从一个新目录开始，已有源码时跳过前两行。使用 NVIDIA GPU 时请先按第 2 节安装相应的 PyTorch。

```sh
git clone --single-branch --branch archive/course-20261221 https://github.com/Liuxuewei36/LongZhiXing.git
cd LongZhiXing
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q -rs
./download_data.sh yolo demo
python -m streamlit run app.py --server.address 127.0.0.1 --server.maxUploadSize 1024
```

浏览器打开 <http://127.0.0.1:8501>。主界面可用 `data/demo_traffic.mp4` 试跑检测。自动转向计数需另取 AIC21，先阅读[数据来源、许可、恢复和训练说明](DATASETS.md)。Windows 在 PowerShell 中用 `py -3.11 -m venv .venv`、`.venv\Scripts\Activate.ps1` 和 `python scripts/restore_data.py yolo demo`。启动前可运行下列最小验证。

```sh
./download_data.sh aic21
./download_data.sh --check aic21 yolo
python utils/prepare_aic21_dataset.py --scan-only
python utils/prepare_aic21_dataset.py --videos cam_4 --max-frames 16 --device cpu --weights weights/yolov8n.pt --output reports/smoke
```

纯源码运行测试时，依赖外部 ROI、预训练权重和合成样本的 4 项会跳过。恢复 `yolo aic21 labels` 并运行 `python run_full_evaluation.py --prepare-only --output reports/rebuild` 后再执行 `python -m pytest -q -rs` 可覆盖这些测试。

| 入口 | 用途 |
|---|---|
| `app.py`、`pages/` | 主界面和 AIC21 自动计数 |
| `core/`、`models/`、`configs/` | 检测、跟踪、路口几何、模型定义和分组 |
| `utils/`、`scripts/` | 数据准备、标注复核、评测与演示生成 |
| `train.py`、`stage6_5060.py`、`benchmark*.py` | 训练、指定显卡评测与基线对照 |
| `tests/`、`requirements.txt` | 回归测试与依赖版本 |
| `download_data.sh`、`scripts/restore_data.py`、`scripts/data_checksums.json` | 下载、选择性解压和逐文件校验 |

## 1. 主要功能

- **车辆检测与跟踪**：使用 YOLOv8n COCO 预训练权重，支持项目已有的 BiFPN+CBAM 检测权重及兼容的自定义模型；ByteTrack 为车辆分配 Track ID，并维护连续轨迹。
- **自动场景识别**：基于 SIFT 特征与 RANSAC 几何验证，自动匹配 AIC21 Track 1 的 20 个已知摄像头，不依赖输入视频文件名。
- **自动运动统计**：根据车辆先后通过的道路区域（Zone-transition）识别车辆自身的左转、直行和右转；推理时不需要用户重新绘制车道或计数线。
- **可靠性检查**：排除静止抖动、异常跳变、无效区域转移及证据不足的轨迹；同一预测 Track ID 最多计数一次。
- **可视化与导出**：检测框、车辆 ID、随车移动箭头、道路区域、MOI 参考路线、累计流量趋势、车型统计、延迟与逐车诊断记录。
- **GPU 加速**：支持 CUDA、MPS、CPU，兼容时启用 FP16。

当前 AIC21 页面只提供 `zone_transition` 计数策略。上行和下行不再作为独立运动类别；符合条件的双向直行均归入直行统计。系统依赖预先构建的已知场景库，不能保证对任意陌生摄像头自动计数。

## 2. 环境配置与启动

### 2.1 推荐环境

| 组件 | 配置 |
|---|---|
| Python | 64 位 Python 3.11 |
| PyTorch / TorchVision | NVIDIA RTX 5060 已用 PyTorch 2.8.0 + cu128，配套 TorchVision 0.23.0 |
| Ultralytics | 8.3.221（原工程固定版本） |
| NumPy | 1.26.4（已有环境使用的兼容版本） |
| Streamlit | 支持 `st.fragment` 的版本 |
| 其他依赖 | OpenCV（含 SIFT）、Pandas、Plotly、SciPy 等，见项目 `requirements.txt` |
| 推荐设备 | NVIDIA CUDA GPU；也支持 `auto`、CPU、MPS |

Windows 用户已配置 `py311` 环境时，在项目根目录运行：

```powershell
conda activate py311
python -c "import torch, cv2, numpy, streamlit, ultralytics; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('NumPy:', numpy.__version__); print('SIFT:', hasattr(cv2, 'SIFT_create'))"
python -m streamlit run app.py --server.maxUploadSize 1024
```

浏览器打开 <http://localhost:8501>，在侧栏导航中选择 **AIC21 Auto Movement**。如果不显示多页面导航，可以直接启动该页面：

```powershell
python -m streamlit run pages/01_AIC21_Auto_Movement.py --server.maxUploadSize 1024
```

`--server.maxUploadSize 1024` 将单文件上传限制设为 1024 MB。大视频建议使用本地视频路径，减少上传和内存开销。

### 2.2 首次安装

如果尚未建立项目环境，可使用原项目的 `run_app.bat`（Windows）或 `sh run_app.sh`（macOS / Linux）安装和启动；也可以手动创建虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux 的激活命令为 `source .venv/bin/activate`。已有可正常运行的 CUDA 环境不需要重新创建或重复安装全部依赖。

NVIDIA 用户应安装与显卡兼容的 CUDA 版 PyTorch，参见 [官方安装选择器](https://pytorch.org/get-started/locally/) 和 [历史版本安装说明](https://pytorch.org/get-started/previous-versions/)。RTX 5060 的现有环境使用 `cu128`；只有 CPU 版 PyTorch 时，`auto` 将回退至 CPU。CPU 使用 FP32，GPU 在支持的情况下使用 FP16。

### 2.3 常见环境问题

| 现象 | 处理方法 |
|---|---|
| 选择 `auto` 后仍显示 CPU | 检查 `nvidia-smi`、`torch.version.cuda` 和 `torch.cuda.is_available()`；确认当前 Python 来自正确环境。 |
| `pyarrow requires NumPy 2.0 or newer` | 对现有 NumPy 1.26.4 环境，可尝试 `python -m pip install --force-reinstall --no-deps pyarrow==19.0.1`，再执行 `python -m pip check` 与导入测试；不要为此盲目升级 NumPy 或重装 CUDA。 |
| 无法识别新上传的 AIC21 视频 | 确认输入为原始 MP4，20 张参考图与场景库完整；严重雨雪、清晨或视角变化仍可能被拒识。 |
| 中文路径 / 中文标签 | 工程支持中文及空格路径，文本和 CSV 使用 UTF-8；缺少可用中文字形时，部分视频标签使用英文。 |
| 上传文件过大 | 使用上述 1024 MB 启动参数，或选择“本地视频路径”。 |

## 3. 项目结构与数据准备

以下是当前运行与评测所需的主要目录（省略历史实验及临时文件）。目录名中的 `stage1` 和脚本名中的 `stage9` 是仍在使用的实际路径，不需要重命名。

```text
traffic_flow_project/
├── app.py                              # 原 Streamlit 主入口
├── pages/
│   └── 01_AIC21_Auto_Movement.py        # 自动运动统计页面
├── core/
│   ├── detector.py                     # YOLO 检测
│   ├── hardware_accel.py               # 设备、推理精度及预处理
│   ├── lane_tracker.py                 # 原主页面的车道计数与跟踪
│   ├── movement_tracker.py             # 原主页面已有的运动统计模块
│   ├── scene_moi.py                    # 场景识别及参考路线对齐
│   ├── zone_transition.py              # 有向道路区域转移
│   ├── verified_moi.py                 # 拓扑与运动 / 退出验证
│   ├── online_scene_moi.py             # 逐帧计数状态与事件管理
│   └── turn_gate.py                    # 底层依赖及历史回归兼容
├── configs/
│   ├── aic21_scene_library.json        # 20 个摄像头的 ROI / MOI 参考库
│   ├── aic21_verified_topology.json    # 道路蓝区及合法转移关系
│   ├── yolov8n_bifpn_cbam.yaml         # 自定义检测网络
│   └── lanes.json                     # 原有手动标定页面使用
├── models/                            # 自定义检测网络模块
├── utils/
│   ├── prepare_aic21_dataset.py       # 批量轨迹提取及 ByteTrack 辅助接口
│   ├── match_aic21_moi.py              # 当前匹配模块依赖的轨迹工具
│   ├── prepare_real_dataset.py         # AICC22 标注解析与帧对齐检查
│   ├── paths.py / image_io.py / fonts.py
│   └── ...
├── run_aic21_stage9.py                 # 当前页面使用其关键帧提取接口
├── benchmark_multiscene_zone.py        # 多场景缓存轨迹回放
├── benchmark_aicc.py                   # 真实检测与跟踪离线评测
├── train.py                            # 原有检测模型训练入口
├── run_full_evaluation.py              # 原有合成道路对照评测
├── data/
│   ├── AIC21_Track1_Vehicle_Counting/
│   │   ├── Dataset_A/
│   │   ├── ROIs/
│   │   ├── movement_description/
│   │   ├── screen_shot_with_roi_and_movement/
│   │   └── counting_gt_sample/
│   ├── aic21_processed/
│   │   └── stage1/                     # 可选：缓存轨迹，供离线回放
│   ├── real/AICC22-Custom/             # 可选：真实检测跟踪评测数据
│   ├── source/                         # 可选：原有训练素材
│   ├── evaluation_textured_v1/         # 可选：合成评测数据
│   └── uploads/                        # 页面上传视频缓存
├── weights/
│   ├── yolov8n.pt
│   ├── bifpn_cbam.pt                   # 可选：已有改进检测权重
│   └── exports/                       # 可选：兼容的 ONNX 权重
├── reports/                           # 运行结果与评测报告
├── tests/                             # 单元及回归测试
├── requirements.txt
└── README.md
```

### 3.1 AIC21 数据集

使用 [AI City Challenge 2021](https://www.aicitychallenge.org/2021-data-and-evaluation/) Track 1 Vehicle Counting 公开的 Dataset A：31 段原始视频、20 个摄像头、185,446 帧，约 4.98 小时，源视频帧率为 8–15 FPS。数据集自身提供场景 ROI、MOI 文字描述和带箭头的参考图片，但没有完整公开的逐帧车辆框、逐车轨迹与通行标签。

将数据集原样放入 `data/AIC21_Track1_Vehicle_Counting/`。实时自动统计至少需要两个场景配置 JSON、`screen_shot_with_roi_and_movement/` 中完整的 20 张官方参考图片（`cam_1.jpg` 至 `cam_20.jpg`，保持原始尺寸）、待分析的原始 MP4，以及可用的检测权重。使用“已有 AIC21 视频”时，MP4 应位于 `Dataset_A/`。全量提取及官方计数示例核查需要保留完整的数据集元信息。

### 3.2 版本说明

归档版已整合早期的增量补丁。用于演示和评测的程序可从当前分支直接运行。数据、训练成果和人工标注的存放位置见 [DATASETS.md](DATASETS.md)。

## 4. 实时使用方法

进入 **AIC21 Auto Movement**，选择已有 AIC21 视频、本地路径或上传原始 MP4，设置参数后点击“开始 / 从头运行”。

| 参数 | 推荐值 |
|---|---|
| 视频 | `cam_6.mp4`（四向路口）或 `cam_10.mp4`（单进口及对向道路） |
| 推理设备 | `cuda:0`；无独显时选 `auto` 或 `cpu` |
| 推理尺寸 | 640 |
| 计数策略 | `zone_transition`（固定） |
| 处理秒数 | 60；较完整的路口观察用 300；0 表示完整视频 |
| 自定义权重 | 留空使用 YOLOv8n；需要时填写兼容的 `.pt` / `.onnx` 路径 |
| 显示全部 MOI 参考箭头 | 可按需开关 |

支持暂停、继续、结束本次并保存。切换页面或视频前建议先结束当前任务。输入应是未叠加检测框、轨迹或统计文字的原始视频，而不是 GroundTruth-video 或 comparison.mp4。

### 4.1 测试上传视频

建议先用保留的 `cam_5` 场景检验自动识别与三类运动统计。可直接上传该原始视频或将其重命名为 `test.mp4`：

```powershell
Copy-Item "data/AIC21_Track1_Vehicle_Counting/Dataset_A/cam_5.mp4" "test.mp4"
```

系统应通过图像特征而非文件名识别场景。`cam_15`、`cam_20` 主要用于直行统计验证。场景库已经使用这三个摄像头的官方参考图，因此该实验属于已知场景自动标定，不是完全未见摄像头的零样本泛化。

### 4.2 可视化含义

| 标记 | 含义 |
|---|---|
| 黄色多边形 | 官方 ROI，限定官方运动范围 |
| 蓝色道路区块 | 道路进口 / 出口区域，不是精确的物理车道边界 |
| 固定 MOI 箭头 | 官方运动语义的工程参考路线，不是已计数车辆 |
| 灰白色车辆框、箭头与 `?` | 车辆尚未确认运动，不代表直行 |
| 橙色 / 绿色 / 蓝色车辆标记 | 已确认左转 / 直行 / 右转 |

运动类别按照车辆自身的行驶方向定义，而不是屏幕的左、右、上、下。随车箭头依据当前图像中的车辆位移绘制。等待红灯的车辆可以持续跟踪，但只有符合有效通行条件后才累计计数。

## 5. 算法流程与统计规则

```mermaid
graph TD
    A[原始 MP4] --> B[关键帧 SIFT / RANSAC 场景识别]
    B --> C{已知场景且对齐可靠}
    C -->|否| D[Unknown 拒识]
    C -->|是| E[加载并对齐 ROI / MOI / 蓝区]
    A --> F[YOLO 车辆检测]
    F --> G[ByteTrack 连续跟踪]
    E --> H[有向 Zone-transition]
    G --> H
    H --> I[持续运动及区域转移验证]
    I --> J{通行证据充分}
    J -->|否| K[继续观察或拒识]
    J -->|是| L[按 Track ID 去重并确认 MOI]
    L --> M[左转 / 直行 / 右转累计统计]
```

### 5.1 场景识别与道路拓扑

抽取视频 0、1、3 秒附近的关键帧，使用 SIFT 匹配和 RANSAC 检查几何一致性，至少两个关键帧支持同一场景且视角变换通过检查，才加载对应配置。参考图到输入图的近似变换用于对齐 ROI、MOI 路线及道路区域。

场景库包含 20 个摄像头、104 条 MOI 参考路线；其中 98 条为左转、直行、右转的目标官方运动，6 条高速公路匝道运动不纳入三类统计。除此之外，cam_10 有一条独立的项目辅助直行规则。

| 摄像头 | 道路类型 | 运动统计范围 |
|---|---|---|
| cam_1–3 | 高速公路及匝道 | 主路直行，不将匝道强行分类为左右转 |
| cam_4–7、cam_9 | 四向交叉路口 | 多进口、12 种 MOI |
| cam_8 | 三向交叉路口 | 6 种 MOI |
| cam_10–13 | 单进口交叉路口 | 官方目标进口的三类运动；仅 cam_10 额外统计对向直行 |
| cam_14–20 | 城市道路 | 已定义的直行运动 |

这些道路区域和参考折线根据官方示意图进行人工工程转录，推理时自动加载，不需要用户再次标定。它们不等于逐车真值或自动学习得到的物理车道边界。

### 5.2 Zone-transition 计数

1. 使用检测框底部中心作为道路位置锚点，将轨迹与蓝色道路区域关联。
2. 车辆先在源区域获得稳定观测，再按时间顺序进入另一合法目标区域；重叠区域或边缘抖动不作为稳定区域证据。
3. 检查净位移、持续运动、观测间隔、目标区域内的定向进展以及异常跳变。
4. 依据有向道路区域对确定 MOI 和左转、直行、右转类别，每个预测 ID 只计数一次。不强制经过路口中央空白区，也不必等待完全驶出黄色 ROI。
5. 当蓝区证据不足时，允许使用受约束的 ROI 退出确认作为补充，但不得与已观察的区域转移冲突或绕过异常轨迹验证。未知运动不默认归入直行。

cam_6 的道路映射示例：

| 源区域 | 右转 | 直行 | 左转 |
|---|---|---|---|
| NW | SW（M1） | SE（M2） | NE（M3） |
| NE | NW（M4） | SW（M5） | SE（M6） |
| SE | NE（M7） | NW（M8） | SW（M9） |
| SW | SE（M10） | NE（M11） | NW（M12） |

典型阈值（cam_6 默认配置）：10 FPS 时源区与目标区均至少连续观测 3 帧；最小净位移为图像对角线的 2.5%；目标区内最小定向进展为 0.4%；允许的最大观测间隔为 0.4 秒。实际参数可在 `configs/aic21_verified_topology.json` 的各场景 `zone_settings` 中查看。它们是图像空间启发式阈值，不是物理距离或车辆速度。

### 5.3 cam_10 对向道路直行

cam_10 官方只定义目标进口的 M1（右转）、M2（直行）、M3（左转）。当前版本在画面右侧道路增加 `UP_NEAR` 与 `UP_FAR` 两个区域，车辆沿 `UP_NEAR → UP_FAR` 有效行驶时计入直行。不要求离开官方 ROI，也不依赖跟踪消失推断。

该扩展采用内部编号 1001、`event_scope=auxiliary`，不会修改官方 M1–M3 编号。界面只显示左转、直行和右转，不单独显示上行类别。其他 19 个摄像头保留原有统计范围。

### 5.4 计数完成与去重

逐帧处理原始视频，不以跳帧换取跟踪速度。边缘退出推断至少等待 31 帧，并满足跟踪器丢失等待条件及向外运动证据；视频结束时尚未完成的车辆不会被强制补计。Track ID 仅在单次运行内有效，跨运行的 ID 不能直接对应。身份切换仍可能导致真实车辆的重复计数或漏计。

## 6. 输出文件与结果解释

每次运行独立保存至：

```text
reports/aic21_stage10_6_ui/<run_id>/
├── metrics.json
├── events.csv
├── tracks.csv
├── counts.csv
├── frame_latencies.csv
└── moi_review_paths.json.gz
```

| 文件 | 内容 |
|---|---|
| `metrics.json` | 场景识别、硬件、处理延迟、三类计数、官方与辅助统计、完成类型及拒识原因 |
| `events.csv` | 已确认的逐车辆通行事件、Track ID、MOI、车型、区域序列与计数帧 |
| `tracks.csv` | 逐轨迹的判断结果与未计数原因 |
| `counts.csv` | 左转、直行、右转 × Car / Truck 的累计数量 |
| `frame_latencies.csv` | 每帧处理延迟 |
| `moi_review_paths.json.gz` | 归一化车辆框、底部锚点、帧号和抽样历史轨迹，以及蓝区计数后的部分后续轨迹，用于定位误计与漏计 |

页面还支持下载计数事件 CSV、轨迹诊断 CSV 和运行指标 JSON。排查某辆车时，建议同时保存该次运行的 `moi_review_paths.json.gz`，并记录视频时间及 Track ID，仅凭汇总数量无法定位具体的转向错误。

### 6.1 计数口径

- `counts` / `total`：大屏显示的全部预测通行事件，包含辅助直行。
- `moi_counts` / `official_moi_total`：仅统计官方 MOI 范围内的预测事件。
- `official_moi_counts_by_class`、`auxiliary_counts`、`auxiliary_total`：分开保存官方范围及辅助事件的分类统计；辅助事件不应提交至官方评测。
- `completion=observed_zone_transition`：实际观测到有向蓝区转移；`observed_roi_exit` 或 `inferred_image_edge_exit`：ROI 退出或边缘退出推断。三者应区分。

车型沿用 COCO 的近似映射：car / bus → Car，truck → Truck；摩托车、自行车不属于目标计数车型。该映射并非独立的车型分类精度验证。

### 6.2 延迟口径

当前 AIC21 页面逐帧延迟包含视频解码、预处理、YOLO 检测、ByteTrack、在线计数和设备同步；绘图单独计时，网页传输与浏览器渲染不计入。输出 Mean、P95、Max 及超过 100 ms 的帧数。不要将该计时直接当作整个网页系统的端到端 FPS，也不要与测量口径不同的检测基准直接比较。

## 7. 验证与复现

### 7.1 单元及回归测试

在项目根目录执行：

```powershell
python -m py_compile core/zone_transition.py core/verified_moi.py core/online_scene_moi.py pages/01_AIC21_Auto_Movement.py
python -m unittest discover -s tests -p "test_aic21_stage10*.py" -v
```

最新版补丁记录为 82 项规则及回归测试通过（包含已有测试文件时）；本地测试文件数量可能不同。测试通过不等于真实车辆计数准确率达标。原工程全量测试可使用 `python -m pytest -q`。

### 7.2 批量轨迹提取（仅评测或后续研发需要）

实时大屏不需要提前提取整个数据集。需要离线回放或研究轨迹质量时，可复用现有批量处理程序：

```powershell
python utils/prepare_aic21_dataset.py --scan-only
python utils/prepare_aic21_dataset.py --device cuda:0 --imgsz 640 --keep-going --output data/aic21_processed/stage1
```

默认使用原工程 COCO 基线、逐帧检测，检测候选阈值 0.10、ByteTrack 高置信度阈值 0.25，每段视频独立初始化跟踪器。输出 `dataset_manifest.json`、`summary.csv`、`extraction_report.json`、`trajectories/*.json.gz`、`video_summaries/` 和 `previews/`。重复相同命令会跳过已完成且配置一致的视频；调整权重或分辨率后应使用新输出目录。

历史全量提取与训练研究采用摄像头级划分（非官方划分）：train 为 1、2、3、6、7、8、9、11、12、13、14、16、17、19；val 为 4、10、18；test 为 5、15、20。同一摄像头的天气变体不跨集合。当前场景库覆盖所有摄像头，不能以此划分宣称当前模板法对未见摄像头泛化。

### 7.3 多场景缓存轨迹回放

使用现有轨迹，无需重新运行 YOLO 或使用 GPU：

```powershell
python benchmark_multiscene_zone.py --input data/aic21_processed/stage1 --videos cam_5 cam_15 cam_20 cam_10 --seconds 60 --output reports/zone_replay_test
python benchmark_multiscene_zone.py --input data/aic21_processed/stage1 --videos cam_6 --seconds 300 --output reports/zone_replay_cam6
```

脚本也支持 `--input stage1.zip`。缓存回放直接读取已知摄像头编号并假定参考坐标对齐，不包含新的检测、跟踪和多帧场景识别；它用于比较计数逻辑，不是原始视频端到端测试。

已有实际缓存回放记录：

| 场景 | 视频时长 | 左转 | 直行 | 右转 | 合计 |
|---|---:|---:|---:|---:|---:|
| cam_6 | 300 s | 21 | 67 | 24 | 112 |
| cam_10（含对向直行） | 60 s | 0 | 50 | 0 | 50 |
| cam_5 | 60 s | 10 | 32 | 20 | 62 |
| cam_15 | 60 s | 0 | 9 | 0 | 9 |
| cam_20 | 60 s | 0 | 12 | 0 | 12 |

cam_10 的 50 次预测通行包含官方范围 M2 的 28 次和辅助直行的 22 次，车型合计为 42 Car / 8 Truck。cam_6 的 112 次预测计数保持不变。多场景版本在 20 个普通版摄像头的前 60 秒回放中，有 18 个场景产生计数；cam_7、cam_13 尚未确认有效事件。后续需核验真实通行轨迹，而非仅追求计数数量。

已下载的 `AIC21_stage10_5_validation.zip` 可选解压至 `reports/aic21_stage10_5_validation/`，仅用于查看既有实验和标定预览，不是最新版运行的必要输入。

### 7.4 AICC22 真实车辆检测与跟踪评测（可选）

该评测独立于 AIC21 转向统计，使用车辆检测框和跨帧 ID 进行检测及跟踪定量对照。数据放在 `data/real/AICC22-Custom/`：

```powershell
$d = 'data/real/AICC22-Custom'
$v = "$d/AICC22-Custom_Original-video.mp4"
$g = "$d/AICC22-Custom_GroundTruth.json"
$t = "$d/AICC22-Custom_GroundTruth.txt"
python utils/prepare_real_dataset.py --gt "$g" --compare-txt "$t" --video "$v" --first-source-frame 1
Invoke-Item reports/aicc_prepare/alignment_preview.jpg
```

在确认检测框与视频帧基本对齐后，执行：

```powershell
python benchmark_aicc.py --video "$v" --gt "$g" --first-source-frame 1 --alignment-confirmed --allow-holdout --device auto --imgsz 640
```

如需对照已训练的改进检测器，可追加 `--custom-weights weights/bifpn_cbam.pt`。此前该视频采用视频索引 0 对应源帧 1 的映射，共评测 198 个标注帧；对于其他视频需重新核对帧号。JSON 是车辆标注真值，不是车道标定 JSON。输出 Precision、Recall、AP50、IDF1 等指标；标注没有逐车车型标签，应按类别无关的车辆检测口径解释。

原有 `train.py` 和 `run_full_evaluation.py` 仍可用于检测模型训练及受控合成道路对照评测。若保留原始合成数据及权重，可运行 `python run_full_evaluation.py`。原有评测为 288 帧真实车辆纹理合成场景，不代表真实道路精度；25 轮训练中由验证集选出的最佳权重来自第 1 轮。当前 AIC21 运行不依赖此训练流程。

## 8. 使用边界与后续评测

1. 本系统是已知固定摄像头的自动运动统计研究原型。无需推理时人工标定，不等于不使用场景先验；无法可靠识别的陌生摄像头应拒绝计数。
2. 蓝区通过是工程通行事件，与 AIC21 官方要求的车辆完全退出 ROI 的事件定义不同。观察退出、边缘推断和辅助通行不能混为官方真值。
3. 当前没有覆盖全部摄像头的独立逐车转向与计数真值，缓存预测数量和回归测试不能证明计数准确率或转向召回率。跟踪中断、身份切换、过短轨迹、视角变换、区域边界及极端天气仍可能导致漏计或误计。
4. cam_5 第一分钟官方示例 `counting_gt_sample/counting_example_cam_5_1min.csv` 曾用于初步计数诊断（左/直/右为 14/68/14，共 96）；CSV 的 `video_clip_id=10` 与视频清单中 cam_5 的编号 11 尚待核实。正式比较前必须核实视频及帧号对应关系，并统一官方 ROI 退出事件定义、MOI 和车型范围。不要直接计算蓝区事件的官方准确率或擅自改写真值。
5. 当前版本的多场景配置与新增 cam_10 辅助规则经过规则测试和缓存回放，最新版补丁尚无新的完整 Windows GPU 端到端验证记录。实际延迟和逐车计数效果应以本机运行及独立真值评测为准。
6. 当前系统输出的是运动级统计（MOI / 左转 / 直行 / 右转），不是精确物理车道级别的自动识别。对于其他摄像头未定义的对向道路，也不能默认已经纳入统计。

---

维护说明：本 README 汇总原项目及后续 17 份阶段说明，以当前 Stage 10.6 为使用口径。已淘汰的手动 cam_10 双线统计、旧版计数策略，以及轨迹分类 GRU 的中间训练和对照流程不再列为部署步骤。仍被当前程序调用的底层模块、原有检测模型评测功能和历史实验记录可以保留。此处只更新文档，不表示已删除或重构项目源码。
