# 跨平台重构验证记录

完整评测时间：2026-11-03T18:50:51.042419+08:00
实际执行环境：macOS-27.0.1-arm64-arm-64bit / Python 3.11.18

## 已完成的本机验证

- 全部原有 24 项测试及新增 12 项兼容性测试通过：36 passed。
- `python -m pip install -r requirements.txt` 成功；`python -m pip check` 无冲突。
- 默认 `python run_full_evaluation.py` 从归档权重执行两个模型各 288 帧完整检测、ByteTrack 和计数，没有重训练或替换权重。
- 两套模型在 CPU / FP32 下实际加载并完成推理。
- 项目复制到带中文和空格的临时目录，从无关 cwd 验证配置、纹理库、视频、权重与 Streamlit 页面；随后删除临时副本。
- `run_full_evaluation.py --help` 与直接执行 `utils/prepare_demo_data.py --help` 均通过搬迁测试。
- Mac/Linux 启动脚本从项目外目录成功安装依赖并启动本地 8501 服务，健康检查返回 ok。
- 所有入口有主模块保护；项目文本文件读写显式使用 UTF-8。
- 模拟覆盖 CUDA→MPS→CPU 顺序、无 MPS 后端、CPU FP32、FP16 不支持时重试、Windows workers=0、缺失中文字体、Unicode 图像路径。
- 根目录 runs/、未训练权重、旧依赖快照、重复视频、Python 缓存与临时引导环境已整理；历史文本证据保存在 reports/archive/。

## 完整评测结果

| 模型 | Precision | mAP50 | 计数 | 误差 | 推理最大 ms | 全流程最大 ms |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 95.76% | 99.54% | 24/24 | 0.00% | 29.78 | 33.38 |
| YOLOv8n-BiFPN-CBAM | 97.17% | 99.79% | 24/24 | 0.00% | 55.89 | 60.53 |

## 验证范围与复现证据

Windows 和 Linux 兼容分支已测试，但本机没有这两种操作系统，不能声称已完成其原生安装和 GPU 验证。已提供 GitHub Actions 三系统 CPU 测试矩阵，尚未在远端运行。
指标仅适用于当前真实纹理合成测试视频及本次本机运行，不代表所有硬件延迟或原始真实道路准确率。
模型权重、微调记录和数据标签未变；配置文件和持久化路径已迁移。
权重 SHA256：`01ccca0100f8753eb9aad79df4f315a99ed38dfeae96373918c85118695f2b6f`。
日志：`refactor_tests.log`、`refactor_evaluation.log`、`relocation_verification.log`、`dependency_install.log`、`startup_verification.log`。

## 大屏浏览器验收

已通过一键脚本启动并在浏览器运行归档后的 BiFPN+CBAM，完整处理 288 帧、计数 24/24；最大处理延迟 74.43ms，超时帧 0。页面显示最新评测 2/2 达标。
