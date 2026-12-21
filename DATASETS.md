# 数据、权重与复现

所有相对路径从应用根目录开始。用 Python 3.11、curl 和已激活的环境执行。按需选组下载，下载前阅读数据提供方的许可。脚本只处理校验清单中指定的文件，自动移除临时下载，不覆盖内容不符的同名文件。再次执行会核对已有文件、补齐缺失文件。Windows 把 `./download_data.sh` 替换为 `python scripts/restore_data.py`。仅验证时加 `--check`。

## AIC21 Track 1 和 YOLOv8n

- [AI City Challenge 2021 Track 1 下载页](https://www.aicitychallenge.org/2021-track1-download/)提供 [Dataset A 压缩包](https://drive.google.com/file/d/1xGaOlCwz7Zn7SbDZiWsfG0m2UGs7eqpO/view)。ZIP 为 5,834,158,499 字节。解压根目录为 `data/AIC21_Track1_Vehicle_Counting/`，99 个文件，含 31 段视频、20 张参考图及 ROI、MOI、示例和许可。临时下载及解压建议预留至少 13 GB。若 Google Drive 要求网页确认、出现限额或返回 HTML，请用网页取得原 ZIP 后走本地导入命令。
- [Ultralytics 官方 YOLOv8n 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)来自 assets v8.3.0，存入 `weights/yolov8n.pt`，SHA-256 为 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`。

```sh
./download_data.sh yolo aic21
# 如已手工下载，可用此行代替 aic21 的网络下载
# ./download_data.sh --archive "$HOME/Downloads/AICity21_Track1_Vehicle_Counting.zip" aic21
./download_data.sh --check yolo aic21
python utils/prepare_aic21_dataset.py --scan-only
python utils/prepare_aic21_dataset.py --device auto --imgsz 640 --weights weights/yolov8n.pt --output data/aic21_processed/stage1
python benchmark_multiscene_zone.py --input data/aic21_processed/stage1 --videos cam_4 --seconds 60 --output reports/zone_replay
```

全量轨迹仅用于回放。历史设置为 Torch 2.8.0+cu128、Ultralytics 8.3.221、OpenCV 4.11.0、CUDA FP16，完整扫描为 185,446 帧。换设备或用 CPU 时结果可能有微小差异。若已有其他设置的输出，请另选空目录。

**答辩实验** 使用单独保管的 `configs/val_counting_gt.csv`。先复制人工标注到对应位置，禁止用 example 表替代。对照组用 v1 和 v1，改进组用 v2 和 v2。

```sh
python scripts/eval_moi_ablation.py --video data/AIC21_Track1_Vehicle_Counting/Dataset_A/cam_4.mp4 --weights weights/yolov8n.pt --camera 4 --max-seconds 60 --gt-csv configs/val_counting_gt.csv --split val --eval-mode roi_exit --border-exit-policy verified_border --topology-variant v2 --zone-rules v2 --output-json reports/cam4_v2.json
LZX_ROOT="$PWD" python scripts/render_demo_split_video.py --output "$HOME/Downloads/cam4-replay.mp4"
```

分屏视频须写到工程外的新文件。标注复核用 `scripts/gt_review_pack.py` 和 `scripts/gt_review_web.py`，具体参数见各自的 `--help`。

## AICC22-Custom

从 [Zenodo 记录 18195750](https://zenodo.org/records/18195750) 的 [Vehicle_Tracking.zip](https://zenodo.org/records/18195750/files/Vehicle_Tracking.zip?download=1) 仅解出 `AICC22-Custom/` 到 `data/real/`。四个文件含原片、真值视频、JSON、TXT。使用 JSON 评测，TXT 仅做比对。先检查预览首、中、尾帧。

```sh
./download_data.sh aicc22 yolo
d=data/real/AICC22-Custom/AICC22-Custom
python utils/prepare_real_dataset.py --gt "${d}_GroundTruth.json" --compare-txt "${d}_GroundTruth.txt" --video "${d}_Original-video.mp4" --first-source-frame 1
# 检查 reports/aicc_prepare/alignment_preview.jpg 后，仅在最终留出集评测时运行
python benchmark_aicc.py --video "${d}_Original-video.mp4" --gt "${d}_GroundTruth.json" --first-source-frame 1 --alignment-confirmed --allow-holdout --device auto --imgsz 640
```

## 演示、COCO 与合成评测

| 下载命令 | 上游来源 | 目标 |
|---|---|---|
| `./download_data.sh demo` | [Roboflow vehicles.mp4](https://media.roboflow.com/supervision/video-examples/vehicles.mp4) | `data/demo_traffic.mp4` |
| `./download_data.sh labels` | [Ultralytics COCO 2017 labels](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip) | `data/source/coco2017labels.zip`，程序直接读 ZIP |
| `./download_data.sh coco128` | [Ultralytics COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) | 原 `data/source/coco128.zip` 解至 `data/source/coco128/`，仅作独立样例 |

```sh
./download_data.sh demo labels yolo
python utils/prepare_demo_data.py --legacy-geometric
python utils/prepare_demo_data.py
python run_full_evaluation.py --prepare-only --output reports/rebuild
python -m pytest -q -rs
```

第一条 Python 命令生成 `data/demo_synthetic.*` 和演示清单，检查清单中视频类型。第二条根据 [COCO 2017](https://cocodataset.org/#download) 的 train/val 图像生成 `data/demo_textured.*`。脚本从 `https://s3.amazonaws.com/images.cocodataset.org/` 取所选图片。原实验的 `data/source/coco_val_images/` 与 `data/source/real_patches/` 在本地单独保留，复制这两目录可固定纹理来源。网络失败会影响候选集。评测集生成到 `data/evaluation_textured_v1/`，清单和数据要配套。若持有已训练的 `weights/bifpn_cbam.pt`，可用 `python run_full_evaluation.py --custom-weights weights/bifpn_cbam.pt --output reports/replay`。此权重和来源记录 `weights/provenance/` 无公开下载。

### 可选 CPU ONNX

```sh
./download_data.sh yolo
python - <<'PY'
from pathlib import Path
import onnx
from ultralytics import YOLO
from core.hardware_accel import export_cpu_onnx
target = Path("weights/exports/yolov8n_416.onnx")
if target.exists() or Path("weights/yolov8n.onnx").exists():
    raise FileExistsError("Move previous exports aside first")
target.parent.mkdir(parents=True, exist_ok=True)
out = Path(export_cpu_onnx(YOLO("weights/yolov8n.pt"), 416))
onnx.checker.check_model(str(out))
out.rename(target)
PY
```

## VisDrone2019-DET 和 RTX 5060

原数据未随项目提交。[VisDrone 官方项目](https://github.com/VisDrone/VisDrone-Dataset#task-1-object-detection-in-images)提供 DET train 和 val，以下使用 Ultralytics 发布的镜像。在新工作副本中执行，保留原图供软链接读取。

```sh
mkdir -p data/VisDrone2019-DET_raw
for part in train val; do
  file="VisDrone2019-DET-$part.zip"
  curl -fL --retry 3 "https://github.com/ultralytics/assets/releases/download/v0.0.0/$file" -o "data/$file" || exit 1
  python -m zipfile -e "data/$file" data/VisDrone2019-DET_raw || exit 1
done
python scripts/prepare_visdrone_vehicle.py --source-dir data/VisDrone2019-DET_raw --input-format raw
```

历史实验使用 Ultralytics 转换后的 YOLO 数据。要沿用该格式，运行 `python -c "from ultralytics.data.utils import check_det_dataset; print(check_det_dataset('VisDrone.yaml')['path'])"`，将打印的目录传给 `--source-dir` 并用 `--input-format auto`。核对转换汇总，历史 train 为 6,471 图和 188,623 框，val 为 548 图和 17,040 框。随后在 CUDA 12.8 对应环境按以下命令复现。

```sh
./download_data.sh yolo
yaml=data/visdrone_vehicle/visdrone_vehicle_coco80.yaml
python train.py --data "$yaml" --yaml yolov8n.yaml --exp-id exp1 --batch 8 --workers 0 --device cuda:0 --pretrained-lr-scale 1.0
python train.py --data "$yaml" --yaml configs/yolov8n_slim_bifpn.yaml --exp-id exp2 --batch 8 --workers 0 --device cuda:0 --pretrained-lr-scale 0.25
python stage6_5060.py --val-batch 16
```

训练默认 50 轮、640 像素、冻结前 4 层。复用原实验可跳过训练，将本地 `LongZhiXing_RTX5060_Training/exp1/weights/best.pt` 和 exp2 对应权重放到 `data/training/exp1/weights/best.pt`、`data/training/exp2/weights/best.pt`。专用评测会检查显卡和已有输出。请使用新工作目录，勿覆盖原报告或训练结果。手工标注、上传文件和项目自训模型均不由下载脚本恢复。
