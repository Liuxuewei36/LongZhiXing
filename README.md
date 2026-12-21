# 车水马龙 · 智能交通车流量检测系统

YOLOv8n / BiFPN+CBAM、ByteTrack、双向四车道越线计数与 Streamlit 本地监控大屏。
本文件所在目录就是项目根目录，可命名为 `traffic_flow_project`，也支持中文与空格。无需放到固定磁盘或用户目录。

## 快速启动

推荐安装 **64 位 Python 3.11**；启动脚本接受 Python 3.10–3.12。首次安装依赖需要网络。

Windows：双击 `run_app.bat`，或在命令提示符执行：

```bat
run_app.bat
```

macOS / Linux：

```sh
sh run_app.sh
```

脚本会定位自身所在目录、创建 `.venv`、启用 UTF-8、安装 `requirements.txt` 并启动大屏。
打开 <http://127.0.0.1:8501>。可追加 `--server.port 8502` 改端口。
已有环境也可以直接运行 `python -m streamlit run app.py`。旧 `run.sh` 仍作为兼容入口。

手动安装（先创建并激活虚拟环境）：

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

若 Linux 缺少 venv 模块，先通过系统包管理器安装对应 Python 的 venv 包。
极简 Linux 镜像若提示缺少 `libGL.so.1`，还需系统提供 OpenCV 的图形运行库（例如 Debian/Ubuntu 的 `libgl1`、`libglib2.0-0`）。
依赖仅使用公共包名与跨平台版本范围，没有本机路径、macOS 专有包或架构专有 wheel。
Ultralytics 固定在已验证的 8.3.221，因为自定义解析器需要保持其模型格式与接口稳定。
NumPy 使用兼容旧版 Intel Mac PyTorch 的 1.x；本机环境快照仅归档到 `reports/archive/`，不作为安装依赖。

## 硬件与运行边界

`auto` 按 **CUDA → MPS → CPU** 选择设备。不依赖操作系统名称判断是否存在 GPU。
CPU 始终采用 FP32；GPU 先探测 FP16 算子支持，完整模型遇到不支持的半精度算子时重建预测器并以 FP32 重试。
显存不足、损坏模型和形状错误会正常报错，不会被精度回退掩盖。显式选择不存在的设备会给出提示，应使用 `auto` 或 `cpu`。

NVIDIA 需要兼容驱动及 CUDA 版 PyTorch；只安装 CPU 版 PyTorch 时系统会使用 CPU。
请根据 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 与 [对应版本安装说明](https://pytorch.org/get-started/previous-versions/)
安装满足本项目版本范围的 torch/torchvision 组合。没有独显无需安装 CUDA。
Mac 的 MPS 需要系统和 PyTorch 后端支持；Intel Mac 可使用 CPU。

MPS 采用显式阶段同步、仅检测头传回 CPU 的 FP32 NMS。CPU 可另用 `weights/exports/` 中的 FP32 ONNX，界面分辨率需与导出尺寸一致。
性能取决于设备、分辨率和系统负载；Mac 上的延迟成绩不代表所有 Windows/Linux CPU 都能达到相同延迟。

Windows 的训练/验证 DataLoader 强制 `workers=0`。所有脚本入口有 `__main__` 保护；训练入口另调用 `freeze_support()`。
项目文本统一 UTF-8，CSV 亦为 UTF-8；旧 Excel 请通过“数据 → 从文本/CSV”选择 UTF-8 导入。
OpenCV 图片文件通过内存编解码支持 Windows 中文路径。视频使用 OpenCV 的 FFmpeg 后端，不能解码或编码时明确报错。

视频中文字体按 PingFang SC、Heiti TC、SimHei、Microsoft YaHei、WenQuanYi Zen Hei、Noto Sans CJK SC 顺序匹配，并检查实际字形。
没有所需字形时使用英文车道标签。`utils/fonts.py` 同时提供 Matplotlib 配置和 PIL 批量文字绘制接口，不强制下载系统字体。

## 标准目录

```text
traffic_flow_project/
├── app.py                       # Streamlit 主入口
├── run_full_evaluation.py        # 全视频定量评测；可选重新微调
├── train.py                     # 自有 COCO 类别格式数据训练入口
├── benchmark.py                 # 任意道路视频运行时基准
├── run_app.bat / run_app.sh      # 跨平台安装与启动
├── requirements.txt
├── configs/                     # 模型 YAML、车道标定、共享常量
├── models/                      # CBAM、EMA、BiFPN 与模型解析器
├── core/                        # 硬件、检测、训练、跟踪、计数、指标
├── utils/                       # 路径、字体、图像读写、数据准备
├── data/
│   ├── source/                  # COCO 标签及真实车辆纹理缓存
│   ├── evaluation_textured_v1/   # 固定 train/val/test 视频及标注
│   ├── cache/                   # 本机临时数据集配置（可删除）
│   └── training/                # 重新训练时产生的中间结果（可删除）
├── weights/
│   ├── yolov8n.pt               # 基线预训练权重
│   ├── bifpn_cbam.pt            # 已达标的最佳权重
│   ├── provenance/              # 哈希、25 轮训练记录与验证选择依据
│   └── exports/                 # 可选 ONNX 导出
├── reports/                     # 最新报告、CSV、截图及标注视频
│   ├── evaluation_history/      # 历史评测证据
│   ├── ui_runs/                 # 完整大屏运行逐帧记录
│   └── archive/                 # 旧实验日志、配置、环境快照
└── tests/                       # 原有回归与跨平台保护测试
```

没有再嵌套第二份项目副本；现有根目录已按此布局整理。
根目录 `runs/`、未训练权重和重复评测视频已清理，旧实验的文本证据保存在归档中。
最终权重 SHA256：`01ccca0100f8753eb9aad79df4f315a99ed38dfeae96373918c85118695f2b6f`。

## 路径与搬迁

所有项目路径集中由 `utils/paths.py` 中基于 `__file__` 的根目录解析，命令行相对路径也相对于该根目录。
磁盘 JSON 保存项目相对路径，读取时恢复为当前机器路径；URL 与 ZIP 内路径遵循各自格式，不使用本机文件分隔符。
模型结构已移到 `configs/yolov8n_bifpn_cbam.yaml`。
数据集 YAML 的 `path: .` 相对于该 YAML 文件所在目录；训练前生成当前机器的临时绝对路径配置，放在忽略版本控制的 `data/cache/`。

离线分发时复制整个项目，尤其是 **weights/**、**data/source/** 和 **data/evaluation_textured_v1/**；不要复制 `.venv`，应在目标系统重新安装依赖。
Git 默认忽略大型权重、视频和缓存，单独 clone 源码不会自动获得已微调权重。外部自定义文件仍须由用户在新机器重新选择。
没有纹理数据时大屏提供明确标记的几何功能演示；它不用于精度验收。

## 评测与验证

激活虚拟环境后，在任意工作目录通过脚本路径执行，或在根目录运行：

```sh
python -m pytest -q
python run_full_evaluation.py
```

默认加载 `weights/bifpn_cbam.pt` 完成 **YOLO + ByteTrack 全部 288 帧**评测，避免目录迁移验证不必要地改变已验证权重。
若归档权重不存在，会执行训练；主动重新运行完整 25 轮微调：

```sh
python run_full_evaluation.py --retrain --epochs 25 --imgsz 640
```

微调使用迁移主干、freeze=10、warmup_epochs=1、lr0=0.01、mosaic=0；已有颈部/检测头采用 0.0001 学习率，冻结其 BN 运行统计。
完整 25 轮已执行，验证集选出的权重来自第 1 轮，不应将其称为第 25 轮权重。
源图片 train/val/test 不重复，测试集不用于选择 checkpoint。新增分支通过残差接入预训练颈部，始终参与推理。

每个测试帧对四条已标定车道做一次 batch 推理，输入长边 640，检测框映射回原图。
Precision/Recall/ByteTrack 使用 conf=0.25、NMS IoU=0.5；AP50 使用 conf=0.001 候选及同类 IoU≥0.5 的 101 点插值。
总数误差为 `abs(预测−真值)/真值`，另输出分车道/车型绝对误差。
延迟含预处理、网络、NMS、同步；全管线另含解码、跟踪、计数、绘图，不含初始化、预热、指标计算、视频编码与网页传输。

输出：`reports/report.md`、`full_evaluation.json`、`full_evaluation.csv`、`frame_latencies.csv` 与标注视频。
大屏每批处理六帧后刷新图表，所有源帧仍逐帧检测；完整结束后保存 `reports/ui_runtime.json` 与历史记录。
`reports/portability_verification.md` 记录本次测试环境和兼容性验证范围。

**数据范围：真实车辆纹理合成道路，无遮挡受控场景。部分源图来自 COCO 预训练来源；本次成绩不能外推为原始真实道路泛化精度。**
历史失败与超时记录保留，脚本不篡改指标或强制输出达标。

重新准备素材：

```sh
python -m utils.prepare_demo_data
# 已缓存来源素材时可离线生成
python -m utils.prepare_demo_data --offline
```

公开视频或上传视频需要重新标定车道；默认标定适配合成测试视频。
几何功能基准只能显式选择，且应写到单独目录：

```sh
python benchmark.py --synthetic-only --output reports/offline
```

项目提供 `.github/workflows/compatibility.yml` 的 Windows/macOS/Linux CPU 测试矩阵。
它是可执行的后续 CI 配置，本机执行不能替代三种操作系统上的真实 CI 结果。
