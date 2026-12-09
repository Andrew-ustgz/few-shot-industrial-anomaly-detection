# Experimental Results

## 结果的报告口径

本节分别呈现课程六类与扩展六类结果。表中的 AUROC 为百分数，± 表示参考名单变化产生的样本标准差，分母为 seed 数减一；它不是置信区间。课程表为三份 seed 级六类等权均值的汇总，扩展表为十份相应均值的汇总。比较相同实验组内的方法与预算，不跨组拼接统一十二类平均。

## 课程六类的主要结果

| 参考图 | 方法 | Image AUROC (%) | Pixel AUROC (%) |
|---:|---|---:|---:|
| 1 | RGB | 53.17 ± 0.65 | 75.98 ± 0.77 |
| 1 | Sketch | 65.00 ± 1.75 | 59.32 ± 0.07 |
| 1 | AnomalyDINO | 94.61 ± 1.03 | 97.76 ± 0.07 |
| 2 | RGB | 56.28 ± 4.45 | 76.55 ± 0.58 |
| 2 | Sketch | 62.05 ± 2.98 | 59.26 ± 0.11 |
| 2 | AnomalyDINO | 95.33 ± 0.57 | 97.92 ± 0.08 |
| 4 | RGB | 57.94 ± 3.49 | 76.55 ± 0.39 |
| 4 | Sketch | 60.13 ± 1.47 | 59.18 ± 0.36 |
| 4 | AnomalyDINO | 96.15 ± 0.49 | 98.09 ± 0.03 |
| 8 | RGB | 60.80 ± 0.39 | 76.91 ± 0.40 |
| 8 | Sketch | 59.20 ± 0.50 | 59.21 ± 0.21 |
| 8 | AnomalyDINO | 96.62 ± 0.70 | 98.21 ± 0.02 |

课程条件下，AnomalyDINO 的图像和像素宏平均在四种参考预算下均高于 RGB。RGB 从 1-shot 到 8-shot 的图像指标提高 7.63 个百分点，AnomalyDINO 提高 2.01 个百分点；高质量冻结表征在低参考预算时已经提供较强参照，增加参考图的平均增益与起点有关。

Sketch 在 1-shot 的图像 AUROC 比 RGB 高 11.83 个百分点，像素 AUROC 低 16.67 个百分点。到 8-shot，Sketch 的图像指标为 59.20%，RGB 为 60.80%；其像素指标仍约为 59%。这组结果支持分别观察检测和定位，而不能用低 shot 的单一图像收益概括整个方法。

![课程六类的参考数量曲线](figures/fig02_course_reference_curves.svg)

图 2 的误差条为三份参考名单的 seed 级宏平均标准差。原协议仅 seed0 跨 shot 嵌套，其他 seed 的参考内容会随 shot 改变；曲线反映该完整参考选择协议下的表现。

数据来源：[课程 RGB/DINO 汇总](../project2_experiments/tables/shot_summary.json)、[课程 Sketch 汇总](../project2_experiments/tables/sketch_shot_summary.csv)。

## 扩展六类的主要结果

| 参考图 | 方法 | Image AUROC (%) | Pixel AUROC (%) |
|---:|---|---:|---:|
| 1 | RGB | 57.30 ± 4.01 | 84.86 ± 0.51 |
| 1 | Sketch | 40.42 ± 2.91 | 77.41 ± 0.33 |
| 1 | AnomalyDINO | 81.79 ± 1.95 | 97.13 ± 0.18 |
| 2 | RGB | 58.45 ± 3.36 | 85.50 ± 0.49 |
| 2 | Sketch | 38.97 ± 3.19 | 77.54 ± 0.20 |
| 2 | AnomalyDINO | 85.86 ± 1.21 | 97.57 ± 0.08 |
| 4 | RGB | 59.60 ± 3.00 | 86.15 ± 0.52 |
| 4 | Sketch | 38.37 ± 2.68 | 77.41 ± 0.30 |
| 4 | AnomalyDINO | 88.00 ± 1.25 | 97.83 ± 0.05 |
| 8 | RGB | 60.74 ± 3.41 | 86.95 ± 0.37 |
| 8 | Sketch | 39.27 ± 2.02 | 77.80 ± 0.26 |
| 8 | AnomalyDINO | 89.82 ± 0.70 | 98.03 ± 0.04 |

扩展类别中，AnomalyDINO 在四种 shot 下的逐类平均图像与像素 AUROC 均高于 RGB。1-shot 到 8-shot 的图像宏平均从 81.79% 提高到 89.82%，增幅 8.02 个百分点；对应的 seed 级宏平均标准差由 1.95 降到 0.70 个百分点。Pixel AUROC 从 97.13% 提高到 98.03%。这些结果同时反映更多正常参考带来的排序收益与抽样稳定性变化。

Sketch 的逐类平均图像 AUROC 在四种 shot 下均低于 RGB。8-shot 的图像宏平均差为 −21.47 个百分点，像素宏平均差为 −9.15 个百分点。像素定位在 1/2-shot 各有两类均值高于 RGB，在 4/8-shot 各有一类；8-shot 的例外是 pcb1，均值差约 +0.17 个百分点。局部例外保留在逐类别表中，不用它替代六类整体比较。

![扩展六类的参考数量曲线](figures/fig03_extension_reference_curves.svg)

图 3 的误差条为十份 seed 级六类等权均值的标准差，四个 shot 在每个 seed 内使用嵌套参考。曲线与课程图分别绘制，纵轴量纲一致，数据不合并平均。

![Sketch 与 RGB 的逐类配对差](figures/fig04_extension_paired_deltas.svg)

图 4 展示 8-shot 的配对差值，零线表示无均值差异。误差条先在同类同 seed 中计算差值，再汇总十份名单，保留了配对关系。

![参考敏感性的变化](figures/fig08_reference_sensitivity.svg)

图 8 分别展示 1-shot 与 8-shot 的逐类别 Image AUROC 标准差。它反映各类对参考选择的敏感性，与表中宏平均标准差是不同的汇总量。

来源：[扩展汇总 JSON](../project2_experiments/results/extension_20261207/summary.json)、[逐类表](../project2_experiments/results/extension_20261207/per_category.csv)、[配对表](../project2_experiments/results/extension_20261207/paired_category.csv)。

## 正常校准阈值下的误报与漏检

下表固定扩展实验 8-shot，分别用每个方法及参考设置的 100 张正常校准图确定阈值，再汇总十份 seed 的六类等权错误率。

| 方法 | 误报率 FPR (%) | 漏检率 FNR (%) |
|---|---:|---:|
| RGB | 7.97 ± 2.08 | 84.27 ± 6.80 |
| Sketch | 5.90 ± 1.22 | 97.27 ± 1.05 |
| AnomalyDINO | 4.79 ± 0.73 | 43.15 ± 3.56 |

AnomalyDINO 的平均误报率为 4.79%，漏检率为 43.15%。较高的 AUROC 不保证在正常侧校准出的具体阈值下具有较高召回。Sketch 的漏检率为 97.27%，较低误报也不能单独作为实用优势。

| 类别 | Image AUROC (%) | Pixel AUROC (%) | FPR (%) | FNR (%) |
|---|---:|---:|---:|---:|
| macaroni1 | 89.65 | 99.51 | 6.90 | 35.40 |
| macaroni2 | 78.27 | 98.90 | 4.20 | 83.40 |
| pcb1 | 91.18 | 99.24 | 7.00 | 33.50 |
| pcb2 | 89.30 | 96.01 | 4.80 | 41.60 |
| pcb3 | 92.42 | 97.18 | 3.27 | 37.70 |
| pcb4 | 98.07 | 97.32 | 2.57 | 27.30 |

macaroni2 的 Pixel AUROC 达到 98.90%，Image AUROC 为 78.27%，固定阈值漏检率为 83.40%。其正常测试误报率为 4.20%，说明异常侧漏检需要单独处理，不能用正常侧判定位置替代异常召回评估。这些结果还不足以把原因唯一归到阈值或聚合，后续需结合原始分数分布与实际缺陷响应诊断。

![扩展实验的阈值错误率](figures/fig05_extension_operating_errors.svg)

图 5 左侧为三方法宏平均错误率及 seed 标准差，右侧为 AnomalyDINO 的逐类别均值，均为 8-shot。FPR 与 FNR 的分母分别是正常图和异常图。

![像素排序与图像漏检](figures/fig06_pixel_auc_vs_miss_rate.svg)

图 6 将同一 AnomalyDINO 设置的两种指标并列，突出定位排序与整图判定的差异。当前不是对分数分布的因果解释。

## 无缓存成本

| 实验组 | 方法 | 全流程平均 ms/图 | 计时设备配置 |
|---|---|---:|---|
| Course | RGB | 52.56 | CPU |
| Course | Sketch | 42.66 | CPU |
| Course | AnomalyDINO | 145.24 | GPU 骨干/检索及 CPU 预处理 |
| Extension | RGB | 56.07 | CPU |
| Extension | Sketch | 50.76 | CPU |
| Extension | AnomalyDINO | 161.30 | GPU 骨干/检索及 CPU 预处理 |

上述均为各类 1-shot seed0 的逐类平均耗时再等权汇总，完整范围见 Experimental Setup。Extension 的平均建库时间分别为 RGB 0.049 秒、Sketch 0.052 秒、AnomalyDINO 1.229 秒。所有扩展无缓存复测的图像分数与矩阵最大差为 0。

在本次扩展实测配置下，Sketch 的平均时延较 RGB 减少约 9.5%，对应的检测与定位损失需要一起判断。AnomalyDINO 提供更高排序指标，也承担了特征提取、前景估计及检索等成本。两组类别和输入外观不同，跨组耗时变化不解释为算法版本的速度变化。

![扩展实验的成本比较](figures/fig07_extension_runtime.svg)

图 7 分开显示单图完整推理和参考库构建时间，不把二者相加后当作单图延迟。来源：[课程成本](../project2_experiments/tables/runtime_costs.csv)、[课程 Sketch 成本](../project2_experiments/tables/sketch_runtime_comparison.csv)、[扩展成本](../project2_experiments/results/extension_20261207/costs.json)。

## 真实案例与解释范围

下列课程案例固定 1-shot seed0。原图、真实掩膜与方法热图均来自已保存结果，色阶在同一方法的案例之间固定，超过校准上界的值仅为显示而裁限。

| 原图路径 | 真实类别 | RGB 判定 | AnomalyDINO 判定 |
|---|---|---|---|
| `candle/test/good/0011.JPG` | 正常 | OK | OK |
| `candle/test/good/0046.JPG` | 正常 | NG | OK |
| `candle/test/bad/004.JPG` | 异常 | OK | NG |
| `candle/test/bad/000.JPG` | 异常 | OK | OK |
| `candle/test/bad/001.JPG` | 异常 | NG | NG |

![五组 RGB 与 AnomalyDINO 真实案例](figures/fig09_course_qualitative_cases.svg)

图 9 为已有五组 candle 案例，包含正常参照、误报与漏检等情形。案例图采用 SVG 容器嵌入原照片和热图；其像素内容没有被矢量描摹或重新生成。由于这些案例来自同一类别，它们用于解释具体响应，不代表全部产品的错误分布。

在 `candle/test/bad/004.JPG` 中，RGB 在多个正常轮廓上产生响应并判为 OK，DINO 的较强响应靠近真实缺陷并判为 NG。该现象为背景与结构干扰提供了可观察线索，不能单凭这张图认定所有漏检都由同一机制产生。

![Sketch 与 RGB 的五组真实案例](figures/fig10_course_sketch_cases.svg)

图 10 保留已保存的 Sketch/RGB 多面板图及其原始标签。可核对 `cashew/test/good/484.JPG` 的 Sketch 误报和 `cashew/test/bad/047.JPG` 的共同漏检。该图说明边缘响应与最终分数需要结合实际缺陷位置阅读，不以热图亮度代替完整统计。

案例来源：[RGB/DINO 案例清单](../project2_experiments/tables/visualization_selection.json)、[Sketch 案例清单](../project2_experiments/figures/sketch_cases/selection.json)。扩展实验的固定错误排序见 [failure_cases.json](../project2_experiments/results/extension_20261207/failure_cases.json)，对应新类别的原图与完整热图仍在服务器，本节没有混用旧类别图像。

## 本节形成的判断

冻结特征匹配在本实验中提供了更强的图像与像素排序参照，增加正常参考图改善了其图像指标与稳定性。Sketch 的低 shot 图像收益没有在扩展条件中稳定重现。下一阶段需要优先诊断高像素指标与较高整图漏检并存的问题，而不能仅凭一个高 AUROC 就认为 OK/NG 流程已经可靠。
