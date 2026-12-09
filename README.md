# Few-Shot Industrial Anomaly Detection

给模型几张正常产品照片，让它找出异常。给研究生同样的任务，他会先检查 CUDA。

这是 AIAA 3201 Project 2 的代码与实验记录：在 VisA 上比较 RGB 模板差分、Sketch 边缘比较和官方 AnomalyDINO，研究参考数量如何影响异常识别、缺陷定位与 OK/NG 判定。我们的研究对象包括腰果、蜡烛和电路板，暂不包括运行环境本身的异常。

[报告材料](project/material/00_README.md) · [实验报告](project/project2_experiments/ORAL_EXPERIMENT_RESULTS.md) · [基线分析](project/project2_experiments/BENCHMARK_DIAGNOSIS.md) · [文献阅读矩阵](project/papers/LITERATURE_READING_MATRIX.md)

## 三种方法上质检岗

| 方法 | 实际做什么 | 一句不影响答辩的解释 |
|---|---|---|
| RGB 模板差分 | 选全图 RGB L1 最近的正常模板，计算局部差异并聚合异常分数 | 拿样品对照，哪里不一样就多看两眼。 |
| Sketch 边缘比较 | 固定 Canny 边缘提取后，比较查询图与最近正常参考的边缘差异 | 把照片画成简笔画，再问缺陷还在不在。 |
| 官方 AnomalyDINO | 使用冻结 DINOv2 特征与参考 patch 检索进行异常检测 | 骨干冻结了，显存需求仍然很有活力。 |

共同输入是少量正常参考图和待测产品图，输出包括图像异常分数与像素热图。OK/NG 使用各方法正常校准分数确定阈值；AUROC 衡量排序，阈值决定实际判定，两者需要分别看。

## 实验结果先看数字

课程六类为 candle、capsules、cashew、chewinggum、fryum、pipe_fryum，使用 1/2/4/8-shot 与 seed 0/1/2。RGB 与 AnomalyDINO 共完成 144 个方法设置，另有 72 个 Sketch 设置的汇总表与案例图。

扩展六类为 macaroni1、macaroni2、pcb1、pcb2、pcb3、pcb4，使用相同四档 shot、seed 0–9，三方法共完成 720 个设置与 18 项无缓存成本测量。下表仅报告扩展六类，AUROC 单位为百分数，数值为六类等权、10 份参考名单的均值；箭头表示 1-shot 到 8-shot。

| 方法 | Image AUROC，1 → 8-shot | Pixel AUROC，1 → 8-shot | 无缓存推理，毫秒/图 |
|---|---:|---:|---:|
| RGB 模板差分 | 57.30 → 60.74 | 84.86 → 86.95 | 56.07 |
| Sketch 边缘比较 | 40.42 → 39.27 | 77.41 → 77.80 | 50.76 |
| 官方 AnomalyDINO | 81.79 → 89.82 | 97.13 → 98.03 | 161.30 |

原始均值与标准差见 [macro.csv](project/project2_experiments/results/extension_20261207/macro.csv)，成本见 [costs.json](project/project2_experiments/results/extension_20261207/costs.json)。时延是六类 1-shot seed 0 的类别等权平均，关闭应用特征/PCA 缓存，包含图片读取、处理、评分与原尺寸热图重建，排除写盘与 AUROC；RGB/Sketch 在 CPU，AnomalyDINO 特征与检索使用 GPU。矩阵运行中的缓存耗时不能替代这组成本。

Sketch 在这组扩展数据上的平均检测表现低于 RGB，增加参考图也没有恢复其检测能力。简笔画确实省了一些时间，缺陷没有承诺配合出镜。AnomalyDINO 的排序指标更好，较高的 Pixel AUROC 仍不足以保证整图 OK/NG 判断可靠，阈值错误分析见[报告材料](project/material/08_Experimental_Results.md)。

> [!NOTE]
> 测试图片和标签已用于此前错误分析，Sketch 与扩展实验按探索性比较解释。课程实验使用 20 张正常校准图，扩展实验使用 100 张，参考抽样和重复次数也不同，两组分别报告。Sketch 是已实现的方法探索；新的 AnomalyDINO 改进、最终课程报告与 demo 仍待完成。

## 仓库里有什么

科学代码、冻结协议、参考名单、表格和案例图位于 [project/project2_experiments](project/project2_experiments/)，最新中文报告草稿位于 [project/material](project/material/00_README.md)。课程 RGB/DINO 的全部 144 组 `metrics.json`、`scores.json`、`selection.json` 已从原紧凑归档恢复；扩展三方法的全部 720 组记录位于 [extension_20261207](project/project2_experiments/results/extension_20261207/)。

旧课程 Sketch 的逐设置原始 JSON 未在现有本地归档中找到，公开版提供已有汇总与案例。完整预测图、原始数据、模型权重和缓存不随仓库发布；`scores.json` 中的历史热图路径不保证能在此打开。Git clone 可以带回代码，不能顺便带回服务器硬盘。

[研究计划](project/PROJECT2_PLAN.md) 与 [历史交接记录](project/PROJECT2_STATUS.md) 保留各阶段状态；早期记录中的待办以最新进展和本首页为准。

## 先让环境通过体检

科学运行器使用 Linux、Python 3.10 和 CUDA；Windows 可运行下面不依赖 GPU 的检查。原 GPU 环境为 PyTorch 2.5.1+cu124、torchvision 0.20.1、GPU FAISS 1.9.0.post1、CUDA 12.4。环境版本见 [pip_freeze.txt](project/project2_experiments/provenance/pip_freeze.txt)，其中本地 wheel 路径已替换为包版本，这份记录不等同于可移植环境锁。

在仓库根目录创建并激活虚拟环境：

```sh
git clone https://github.com/Andrew-ustgz/few-shot-industrial-anomaly-detection.git
cd few-shot-industrial-anomaly-detection
python -m venv .venv
```

Linux 使用 `source .venv/bin/activate`，Windows PowerShell 使用 `.venv/Scripts/Activate.ps1`，然后安装 CPU 依赖并检查协议：

```sh
python -m pip install -r requirements-cpu.txt
cd project/project2_experiments
python -m unittest test_protocol test_extension_protocol test_execution_identity test_resource_monitor
```

完整 GPU 实验还需安装匹配的 PyTorch cu124、torchvision 和 `faiss-gpu-cu12==1.9.0.post1`，确认 torch 与 FAISS 都能使用 GPU。原服务器复用了系统 CUDA 动态库，需要同时核对系统库；仅凭 `pip list` 很难劝服动态链接器。

## 准备上游代码、数据和权重

在仓库根目录运行：

```sh
python scripts/restore_upstreams.py
```

脚本恢复 AnomalyDINO 与 DINOv2 的固定 commit，仅克隆缺失目录；已有目录必须版本一致且无修改。版本与第三方来源见[归属说明](THIRD_PARTY_NOTICES.md)。

从 [VisA 官方入口](https://github.com/amazon-science/spot-diff) 下载数据，按原始结构放入 `project/project2_experiments/data/VisA/`，使 `data/VisA/cashew/Data/Images/Normal/` 等路径存在。将仓库内 `project/project2_resources/data_protocol/1cls.csv` 复制到实验目录的 `data/1cls.csv`。课程六类与扩展六类合计覆盖 VisA 的十二类。

在 Linux 实验目录设置 Torch 缓存并下载权重：

```sh
export TORCH_HOME="$PWD/cache/torch"
python download_weights.py
```

权重预期 SHA256 为 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`，下载后与 `provenance/model_weight.json` 核对。协议测试不需要这份权重。

## 在独立副本中重新运行

先建立独立的运行副本，将该副本中已有的 `results/`、`manifests/` 和 `provenance/before_test_freeze.json` 移到单独的备份位置，保留公开仓库的历史结果。新环境生成自己的冻结记录，不绕过身份检查续跑旧结果。给实验一个新目录，比给旧结果一个新解释更省事。

在 Linux 实验目录设置线程和缓存：

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
export TORCH_HOME="$PWD/cache/torch"
```

准备课程六类数据，先做 RGB smoke；GPU 与上游环境就绪后再完成三方法实验：

```sh
python run_experiments.py prepare
python run_experiments.py run --stage smoke --methods template
# CUDA 与上游环境准备好后
python run_experiments.py run --stage smoke
python run_experiments.py run --stage full
python run_sketch.py --stage full
```

随后运行扩展实验与无缓存成本测量：

```sh
python run_extension.py prepare
python run_extension.py run --stage smoke
python run_extension.py run --stage full
python run_extension.py summarize
python run_extension.py benchmark
```

扩展运行器会复用原六类的预热图，需先准备课程六类数据。运行前核对 GPU、系统内存和磁盘空间，完整原尺寸热图可能占用大量存储。公开副本已通过不依赖数据或 GPU 的协议检查，上游固定版本恢复脚本也已验证；未在该公开副本重跑完整 GPU 矩阵。

文件筛选与历史证据边界见[发布记录](PUBLICATION.md)，源文件与公开文件 SHA256 见[初次发布清单](PUBLICATION_MANIFEST.json)。Git 关闭自动换行转换以保持证据文件字节一致。团队通过分支与 Pull Request 协作，见[协作约定](CONTRIBUTING.md)；第三方数据、图形与代码来源见[归属与许可说明](THIRD_PARTY_NOTICES.md)。
