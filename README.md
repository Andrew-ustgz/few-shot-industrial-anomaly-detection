# Few-Shot Industrial Anomaly Detection

AIAA 3201 Project 2 的代码与实验记录。本项目在 VisA 数据集上对比了 RGB 模板差分、Sketch 边缘比较和官方 AnomalyDINO 三种方法，以 Sketch 表示对照为主要探索，研究参考预算、表示与评分对异常识别、缺陷定位和 OK/NG 判定的影响；另完成固定 3×3 局部池化的 AnomalyDINO 评分对照。

[局部池化复现](project/project2_experiments/SPATIAL_POOLING.md) · [早期报告材料](project/material/00_README.md) · [实验报告](project/project2_experiments/ORAL_EXPERIMENT_RESULTS.md) · [基线分析](project/project2_experiments/BENCHMARK_DIAGNOSIS.md) · [文献阅读矩阵](project/papers/LITERATURE_READING_MATRIX.md)

## 方法概述

| 方法 | 实现方式 |
| --- | --- |
| RGB 模板差分 | 选取全图 RGB L1 距离最近的正常参考图作为模板，计算局部像素差异并聚合为异常分数。 |
| Sketch 边缘比较 | 使用固定参数的 Canny 算子提取边缘，比较待测图与最近正常参考图的边缘差异。 |
| 官方 AnomalyDINO | 基于冻结的 DINOv2 提取特征，通过参考 patch 检索计算异常分数。 |
| AnomalyDINO 局部池化 | 保持特征、参考和热图不变，以最高有效 3×3 patch 窗口均值替换图像评分，并与官方 Top1% 和单点 Max 对照。 |

三个基础检测器均以少量正常参考图和待测产品图作为输入，输出图像级异常分数与像素级热图。OK/NG 判定阈值由各方法在正常校准集上的分数确定；AUROC 衡量排序能力，阈值决定实际判定结果，评估时两者分开讨论。

## 实验结果

课程实验覆盖 6 个类别（candle、capsules、cashew、chewinggum、fryum、pipe_fryum），包含 1/2/4/8-shot 与参考设置 0/1/2。课程参考设置沿用官方排序连续切片，具体名单已保存，不是三次独立随机抽样。RGB 与 AnomalyDINO 共完成 144 组配置，另有 72 组 Sketch 配置的汇总表与案例图。

扩展实验覆盖其余 6 个类别（macaroni1、macaroni2、pcb1、pcb2、pcb3、pcb4），采用相同的四档 shot 设置与 seed 0–9，三方法共完成 720 组配置及 18 项无缓存推理耗时测试。下表仅汇报扩展 6 类的结果（AUROC 单位为 %，取 6 类等权、10 组随机种子的均值；箭头表示 1-shot 到 8-shot 的变化）：

| 方法 | Image AUROC (1 → 8-shot) | Pixel AUROC (1 → 8-shot) | 无缓存推理 (ms/图) |
| --- | ---: | ---: | ---: |
| RGB 模板差分 | 57.30 → 60.74 | 84.86 → 86.95 | 56.07 |
| Sketch 边缘比较 | 40.42 → 39.27 | 77.41 → 77.80 | 50.76 |
| 官方 AnomalyDINO | 81.79 → 89.82 | 97.13 → 98.03 | 161.30 |

原始均值与标准差见 [macro.csv](project/project2_experiments/results/extension_20261207/macro.csv)，耗时数据见 [costs.json](project/project2_experiments/results/extension_20261207/costs.json)。推理时延为 6 类在 1-shot（seed 0）下的类别等权平均，测试时关闭特征与 PCA 缓存，计时包含图像读取、预处理、评分及原尺寸热图重建，不含写盘与 AUROC 计算；RGB 与 Sketch 运行在 CPU 上，AnomalyDINO 的特征提取与检索使用 GPU。批量运行中的带缓存耗时不能替代这组基准数据。

在扩展 6 类上，Sketch 的平均 Image AUROC 和 Pixel AUROC 均低于 RGB。从 1-shot 到 8-shot，Sketch 的 Image AUROC 从 40.42% 降至 39.27%，Pixel AUROC 从 77.41% 小幅升至 77.80%。AnomalyDINO 的两项 AUROC 均高于 RGB 和 Sketch，但较高的 Pixel AUROC 仍不足以保证整图 OK/NG 判定可靠。具体阈值误差分析见[报告材料](project/material/08_Experimental_Results.md)。

> [!NOTE]
> 测试图像和标签已用于前期的错误分析，因此 Sketch 与扩展实验的结果仅作探索性对比。课程实验使用 20 张正常校准图，扩展实验使用 100 张，两者的参考集抽样与重复次数不同，结果分开报告。Sketch 与 AnomalyDINO 局部池化对照均已完成，最终课程 PDF 已定稿。局部池化只在课程六类评估，未在扩展六类验证。此次提交按要求将演示视频或项目页列为可选，当前不提供独立演示。中文 `project/material/` 保留为早期草稿，其中未实施 Part 3 的叙述已过时；最新方法和结果以本页及局部池化复现说明为准。

## Part 3 局部池化结果与复现

固定 3×3 局部窗口只修改 AnomalyDINO 图像评分，沿用课程六类全部 72 个参考设置；三个评分共 216 项结果已在原实验完成，本次公开代码与复现说明。1/2/4/8-shot 的官方 Image AUROC 为 94.61/95.33/96.15/96.62%，局部池化为 94.77/95.71/96.44/96.86%。8-shot 漏检率从 9.39% 降到 7.61%，误报率从 15.96% 升到 19.41%；这是操作点取舍，不代表固定误报率下可靠性提升。像素热图和 Pixel AUROC 保持不变。

从仓库根目录可直接运行评分与回放测试，无需数据、GPU 或 patch 缓存：

```sh
cd project/project2_experiments
python -m unittest test_spatial_scoring
```

测试使用合成数据，不等于重现正式指标。独立复算正式指标需要自己的回放输出或本地原归档，重新从 patch 图计算评分需要恢复未上传的缓存；本次没有公开逐图空间池化结果归档。方法定义、缓存生成及回放命令、完整路径成本口径见[局部池化复现说明](project/project2_experiments/SPATIAL_POOLING.md)。最终报告的重点是 Sketch 假设的检验及其失效条件，局部池化作为补充评分探索。

## 仓库结构与内容

实验代码、冻结协议、参考集清单、统计表和案例图位于 [project/project2_experiments](project/project2_experiments/)，早期中文报告草稿位于 [project/material](project/material/00_README.md)。课程实验 RGB 与 AnomalyDINO 的全部 144 组 `metrics.json`、`scores.json`、`selection.json` 已从原归档恢复；扩展实验三方法的全部 720 组记录位于 [extension_20261207](project/project2_experiments/results/extension_20261207/)。

[研究计划](project/PROJECT2_PLAN.md) 与 [历史交接记录](project/PROJECT2_STATUS.md) 保留了各阶段状态；早期记录中的待办事项以最新进展及本页为准。

## 环境配置

完整实验脚本依赖 Linux、Python 3.10 与 CUDA；仅运行不依赖 GPU 的协议测试时可使用 Windows。原 GPU 环境为 PyTorch 2.5.1+cu124、torchvision 0.20.1、GPU FAISS 1.9.0.post1 与 CUDA 12.4。环境依赖记录见 [pip_freeze.txt](project/project2_experiments/provenance/pip_freeze.txt)（本地 wheel 路径已替换为包版本，仅供参考，不等同于跨平台环境锁文件）。

在仓库根目录创建并激活虚拟环境：

```sh
git clone https://github.com/Andrew-ustgz/few-shot-industrial-anomaly-detection.git
cd few-shot-industrial-anomaly-detection
python -m venv .venv
```

Linux 使用 `source .venv/bin/activate`，Windows PowerShell 使用 `.venv/Scripts/Activate.ps1`，随后安装 CPU 依赖并运行协议测试：

```sh
python -m pip install -r requirements-cpu.txt
cd project/project2_experiments
python -m unittest test_protocol test_extension_protocol test_execution_identity test_resource_monitor
```

若需运行完整 GPU 实验，还需安装匹配的 PyTorch（cu124）、torchvision 和 `faiss-gpu-cu12==1.9.0.post1`，并确认 PyTorch 与 FAISS 均能正常调用 GPU。原服务器直接复用了系统 CUDA 动态库，跨机器部署时需同步核对系统级 CUDA 环境，不能仅依赖 `pip list`。

## 准备上游代码、数据与权重

在仓库根目录运行：

```sh
python scripts/restore_upstreams.py
```

该脚本用于恢复固定 commit 的 AnomalyDINO 与 DINOv2 代码，仅克隆缺失目录；如目录已存在，则要求版本一致且无本地修改。版本与第三方来源见[归属说明](THIRD_PARTY_NOTICES.md)。

从 [VisA 官方入口](https://github.com/amazon-science/spot-diff) 下载数据集，按原始目录结构放入 `project/project2_experiments/data/VisA/`，确保 `data/VisA/cashew/Data/Images/Normal/` 等路径存在。同时将仓库内的 `project/project2_resources/data_protocol/1cls.csv` 复制到实验目录的 `data/1cls.csv`。课程 6 类与扩展 6 类合计覆盖 VisA 全部 12 个类别。

在 Linux 实验目录设置 Torch 缓存路径并下载权重：

```sh
export TORCH_HOME="$PWD/cache/torch"
python download_weights.py
```

权重预期 SHA256 为 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`，下载完成后可与 `provenance/model_weight.json` 核对。仅运行协议测试时无需下载权重。

## 复现实验

建议在独立的工作副本中重新运行实验：先将该副本中原有的 `results/`、`manifests/` 和 `provenance/before_test_freeze.json` 移至备份目录，以免覆盖公开仓库的历史结果。新环境会生成各自的冻结记录，请勿绕过一致性检查直接续跑旧结果。

在 Linux 实验目录设置线程数与缓存路径：

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
export TORCH_HOME="$PWD/cache/torch"
```

准备课程 6 类数据并先运行 RGB smoke 测试；待 GPU 与上游环境就绪后再运行完整三方法实验：

```sh
python run_experiments.py prepare
python run_experiments.py run --stage smoke --methods template
# CUDA 与上游环境准备好后
python run_experiments.py run --stage smoke
python run_experiments.py run --stage full
python run_sketch.py --stage full
```

随后运行扩展实验与无缓存成本测试：

```sh
python run_extension.py prepare
python run_extension.py run --stage smoke
python run_extension.py run --stage full
python run_extension.py summarize
python run_extension.py benchmark
```

扩展实验脚本会复用课程 6 类的预热图像，因此需先准备课程 6 类数据。运行前请确认显存、内存与磁盘空间充足，完整的原尺寸热图会占用较大存储。当前公开仓库已通过不依赖数据与 GPU 的协议测试，上游固定版本恢复脚本也已验证，未在该公开副本上重跑完整的 GPU 实验矩阵。

文件筛选规则与历史记录边界见[发布记录](PUBLICATION.md)，源文件与公开文件的 SHA256 校验见[初次发布清单](PUBLICATION_MANIFEST.json)。仓库已关闭 Git 自动换行转换以保证记录文件字节一致。团队通过分支与 Pull Request 协作，规范见[协作约定](CONTRIBUTING.md)；第三方数据、图表与代码来源见[归属与许可说明](THIRD_PARTY_NOTICES.md)。
