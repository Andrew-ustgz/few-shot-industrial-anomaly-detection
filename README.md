# Few-Shot Industrial Anomaly Detection

AIAA 3201 Project 2：比较 RGB 模板差分、Sketch 边缘比较与官方 AnomalyDINO，在 VisA 上分析参考数量、异常定位和 OK/NG 阈值判定。

## 当前成果与阅读入口

课程六类的 RGB 与 AnomalyDINO 完成 144 个方法设置，另有 72 个 Sketch 设置的汇总表与案例图。扩展六类完成三方法共 720 个设置和 18 项无缓存成本测量。扩展实验使用已暴露测试数据，按探索性比较解释；Sketch 尚未成为有效的 AnomalyDINO 改进，新的 Part 3 改进、最终报告和 demo 仍待完成。

先读 [中文报告材料](project/material/00_README.md)，再查看 [实验结果报告](project/project2_experiments/ORAL_EXPERIMENT_RESULTS.md)、[现有基线分析](project/project2_experiments/BENCHMARK_DIAGNOSIS.md) 和 [文献阅读矩阵](project/papers/LITERATURE_READING_MATRIX.md)。[研究计划](project/PROJECT2_PLAN.md) 与 [历史交接记录](project/PROJECT2_STATUS.md) 保留各阶段的状态，早期未完成事项以最新记录为准。

代码、协议、参考名单和汇总表在 `project/project2_experiments/`；课程 RGB/DINO 的全部 144 组 metrics/scores/selection 已从原始紧凑归档恢复；扩展实验的全部 720 组记录在 [extension_20261207](project/project2_experiments/results/extension_20261207/)。旧课程 Sketch 的逐设置原始 JSON 未在本地找到，公开版提供已有汇总，不能据此声称原始记录已全部发布。完整预测图、数据、权重与缓存不在仓库内。部分 scores.json 中的热图路径是历史运行位置，无法在此直接打开。

## 环境与检查

科学运行器使用 Linux、Python 3.10 和 CUDA；Windows 可运行不依赖 GPU 的协议测试。原实验使用 PyTorch 2.5.1+cu124、torchvision 0.20.1、GPU FAISS 1.9.0.post1、CUDA 12.4。依赖版本参考 [公开环境记录](project/project2_experiments/provenance/pip_freeze.txt)，本机 wheel 路径已换成包版本，该文件不等同于可移植环境锁。

```sh
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-cpu.txt
cd project/project2_experiments
python -m unittest test_protocol test_extension_protocol test_execution_identity test_resource_monitor
```

GPU 环境还需安装 PyTorch cu124、torchvision 和 `faiss-gpu-cu12==1.9.0.post1`，并确认 torch 与 FAISS 可使用 GPU。原服务器复用了系统 CUDA 库，本仓库不把该服务器设置视为所有机器的默认配置。

## 获取上游代码、数据与权重

在仓库根目录运行 `python scripts/restore_upstreams.py`，将两个上游 Git 仓库恢复到记录的固定 commit。脚本仅克隆缺失目录，已有目录必须版本一致且无修改。

从 [VisA 官方入口](https://github.com/amazon-science/spot-diff) 下载数据，按原始结构放入 `project/project2_experiments/data/VisA/`，使 `data/VisA/cashew/Data/Images/Normal/` 等路径存在。将仓库内 `project/project2_resources/data_protocol/1cls.csv` 复制到实验目录的 `data/1cls.csv`。课程六类与扩展六类覆盖全部十二类。

在实验目录设置 `TORCH_HOME` 指向 `$PWD/cache/torch`，运行 `python download_weights.py`。权重预期 SHA256 为 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`，运行前与 `provenance/model_weight.json` 核对。

## 重新运行实验

先建立独立的运行副本，移走该副本中已有的 `results/`、`manifests/` 和 `provenance/before_test_freeze.json`，保留公开仓库的历史结果。不得在旧结果旁绕过身份检查续跑，新环境应生成自己的冻结记录。

在 Linux 实验目录设置 `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg` 和 `TORCH_HOME="$PWD/cache/torch"`，再运行：

```sh
python run_experiments.py prepare
python run_experiments.py run --stage smoke --methods template
# CUDA 与上游环境准备好后
python run_experiments.py run --stage smoke
python run_experiments.py run --stage full
python run_sketch.py --stage full
python run_extension.py prepare
python run_extension.py run --stage smoke
python run_extension.py run --stage full
python run_extension.py summarize
python run_extension.py benchmark
```

扩展运行器会复用原六类预热图，必须先准备课程六类数据。运行前按存储与 GPU 条件检查资源；完整原尺寸热图可能占用大量空间。课程协议使用 20 张正常校准图，扩展协议使用 100 张，参考抽样与随机种子也不同，两组应分别报告。新的环境验证与完整 GPU 矩阵尚未在该公开副本重跑。

## 公开版本与协作

[发布记录](PUBLICATION.md) 解释内容筛选和历史证据边界，[发布清单](PUBLICATION_MANIFEST.json) 列出源文件与公开文件的 SHA256。Git 关闭自动换行转换，以保持证据文件字节一致。

两人使用分支和 Pull Request 编辑，见 [协作约定](CONTRIBUTING.md)。第三方数据、图形及代码来源见 [归属与许可说明](THIRD_PARTY_NOTICES.md)。
