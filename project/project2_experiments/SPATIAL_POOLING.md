# AnomalyDINO 局部池化复现

本实验对应最终报告第 3.4 节及 Tables 1–2。Sketch 是主要表示探索；本实验是单独修改 AnomalyDINO 图像评分的 Part 3 对照，没有把 Sketch 输入 DINOv2。

## 方法与已有结果

对官方前景掩膜处理后、插值和平滑前的二维 patch 距离图比较三种评分：`top1` 为最高 `max(1, floor(0.01*N))` 项的均值，`max` 为单个最大值，`local3` 为所有有效 3×3 窗口中最高的九项均值。窗口步长为 1、不填充；原掩膜零值保留并计入分母，局部均值用 float64 累加。固定窗口，不搜索大小或按类别调参。

沿用课程六类的 1/2/4/8-shot、三个参考设置与各设置的 20 张正常校准图。三个设置来自排除校准图后的排序文件连续切片，具体文件以 `selection.json` 为准，不能理解为三次独立随机抽样。每种评分单独取校准分数的线性 95% 分位数，仅当分数严格大于阈值时判 NG。像素图不变，Pixel AUROC 继承原版。

| Shot | 官方 Top1% Image AUROC | 单点 Max | Local 3×3 |
|---|---:|---:|---:|
| 1 | 94.61 ± 1.03 | 93.03 ± 1.11 | 94.77 ± 1.23 |
| 2 | 95.33 ± 0.57 | 94.15 ± 0.67 | 95.71 ± 0.39 |
| 4 | 96.15 ± 0.49 | 95.32 ± 0.86 | 96.44 ± 0.42 |
| 8 | 96.62 ± 0.70 | 95.76 ± 0.96 | 96.86 ± 0.53 |

数值为百分数，先算每设置六类等权均值，再报告三个设置的均值与样本标准差。8-shot 漏检率从 9.39% 降到 7.61%，误报率从 15.96% 升到 19.41%。收益有类别差异；窗口同时改变数量和邻接约束，不能单独归因于空间连续性。测试集此前已查看，结果按探索性证据解释。

## 不需要 GPU 的测试与结果核查

完成[仓库首页](../../README.md)的 CPU 依赖安装后，从仓库根目录执行：

```sh
cd project/project2_experiments
python -m unittest test_spatial_scoring
```

7 项测试包含连续区域与孤立峰值、窗口边界、输入不变、官方 top-1% 数量、AUROC ties、阈值边界及合成 72 设置端到端回放。局部池化逐图结果归档未随本次公开发布。获得自己重算的输出或本地原归档后，分析脚本读取其中的逐图分数，独立以正常/异常逐对比较重算全部 216 项 Image AUROC、校准阈值、误报漏检计数及宏平均，并核对三份核心源码哈希及历史官方汇总。它更新派生 CSV、概览和核查 JSON，不运行骨干，也不重新验证 patch 数组或 Pixel AUROC。

获得完整回放结果后可执行：

```sh
python analyze_spatial_scoring.py --results results/spatial_pooling_replay_new
```

## 从 patch 缓存重算三种评分

```sh
python run_spatial_scoring.py --root . --output results/spatial_pooling_replay_new
```

这一步只需 NumPy，但需要本地存在 `results/anomalydino/<category>/shotK_seedS/` 下的官方 `metrics.json`、`scores.json`、`selection.json`，`scores.json` 指向的 `.npy` patch 距离图，以及 `manifests/<category>_data.json`。公开仓库包含紧凑记录，不包含数据、权重或 patch 数组，因此刚克隆后不能直接执行这一步。

缓存缺失时，在独立 Linux/CUDA 工作副本中按首页准备数据、权重与固定版本上游，备份历史 `results/`、`manifests/` 及 `provenance/before_test_freeze.json` 后执行：

```sh
python run_experiments.py prepare
python run_experiments.py run --stage full --methods anomalydino
python run_spatial_scoring.py --root . --output results/spatial_pooling_replay_new
```

官方运行器启用 `save_patch_dists=True`。回放脚本逐图核对原版分数，校验参考名单、校准/测试成员、源文件哈希，保存三种评分和判定变化；不会修改原缓存。输出路径不得有 `complete.json`，请使用新目录，不覆盖归档。本次发布未重跑这些模型命令。

## 完整路径计时

`benchmark_spatial_scoring.py` 保留原成本测量代码，依赖首页所述 GPU 环境及已恢复上游。它测量同一次无缓存特征、检索和热图公共路径，并分别加上三个聚合耗时；并非三次独立端到端运行。六类 1-shot 设置 0 的等权均值约为 180.31/179.78/180.06 ms，聚合部分约为 0.54/0.01/0.29 ms（Top1%/Max/Local）。共享服务器负载及测量批次不同，不与首页历史 145.24 ms 直接比较。

从实验目录执行的原命令为：

```sh
export SPATIAL_EXPERIMENT_ROOT="$PWD"
export TORCH_HOME="$PWD/cache/torch"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python benchmark_spatial_scoring.py
```

成本脚本固定读取和写入 `results/spatial_pooling_20261210`。仅在独立测量副本执行并先备份该目录的 `cost/` 和 `cost_summary.json`；不要直接覆盖公开归档。运行前还需让本机 CUDA 动态库与 GPU FAISS 正确匹配。本次发布只验证 CPU 测试和归档指标，没有重测 GPU 成本。

## 输出文件

回放输出包含 `summary.json`（宏平均与标准差）、`all_metrics.json`（216 项指标）、`changed_decisions.json`（判定变化）、`freeze.json`（冻结配置），及每类别与参考设置子目录内的逐图三种分数、指标和参考/校准名单。分析脚本生成 `metrics.csv`、`RESULTS_OVERVIEW.md` 和 `independent_validation.json`。JSON 中 AUROC 与错误率使用 0–1 单位。正式逐图归档和成本结果保留在本地，本次只发布代码、测试及复现说明；本文表格与最终报告一致。
