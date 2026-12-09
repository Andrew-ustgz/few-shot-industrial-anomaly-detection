# Experimental Setup

## 两组分别报告的实验

本项目使用 VisA 官方 `1cls` 划分。课程规定的六类为 candle、capsules、cashew、chewinggum、fryum、pipe_fryum；扩展六类为 macaroni1、macaroni2、pcb1、pcb2、pcb3、pcb4。两组的正常校准样本量、参考抽样规则与 seed 数不同，分别计算各自六类宏平均，不将其拼接为统一协议的十二类平均成绩。

| 实验组 | 类别 | 正常训练图 | 正常测试图 | 异常测试图 | 正常校准图 |
|---|---|---:|---:|---:|---:|
| Course | candle | 900 | 100 | 100 | 20 |
| Course | capsules | 542 | 60 | 100 | 20 |
| Course | cashew | 450 | 50 | 100 | 20 |
| Course | chewinggum | 453 | 50 | 100 | 20 |
| Course | fryum | 450 | 50 | 100 | 20 |
| Course | pipe_fryum | 450 | 50 | 100 | 20 |
| Extension | macaroni1 | 900 | 100 | 100 | 100 |
| Extension | macaroni2 | 900 | 100 | 100 | 100 |
| Extension | pcb1 | 904 | 100 | 100 | 100 |
| Extension | pcb2 | 901 | 100 | 100 | 100 |
| Extension | pcb3 | 905 | 101 | 100 | 100 |
| Extension | pcb4 | 904 | 101 | 100 | 100 |

图像数量由 [官方划分副本](../project2_resources/data_protocol/1cls.csv)与实际数据清单核对。校准图属于正常训练划分，取出后不进入参考库。这里的 $k$-shot 表示参考库使用 $k$ 张正常原图；整个判定流程还使用表中额外保留的正常校准图，不宣称全部流程仅接触了 $k$ 张正常图。

## 参考名单与重复设置

Course 先按正常训练文件名排序，保留前 20 张校准图，再按官方连续切片规则 `candidates[seed*shot:(seed+1)*shot]` 取参考图，seed 为 0、1、2。seed 0 跨 shot 嵌套，seed 1、2 通常不嵌套；这些 seed 表示固定文件段，不能描述成随机打乱后的独立抽样。

Extension 保留正常训练文件名排序前 100 张作为校准。对剩余候选图使用 `np.random.default_rng(seed).permutation`，seed 为 0–9；同一 seed 下先得到一份排列，1、2、4、8-shot 分别取其前缀。三方法直接读取同一选择清单，保持参考图片、原图哈希和校准图一致。抽样变化代表参考选择变化，不代表十个独立数据集或十次模型训练。

两组均评估 1、2、4、8-shot。Course 的 RGB 与 AnomalyDINO 各 72 个设置，另有 72 个 Sketch 设置，共 216 个方法设置；Extension 为 $6\times4\times10\times3=720$ 个设置。Sketch 配对表中的 RGB 行复用已有 RGB 结果，不再次算作新增独立运行。

## 评分与校准

三方法使用 [Baseline Models](05_Baseline_Models.md)中的固定处理与评分规则，输入短边 448、保持长宽比并裁到 14 倍数。模板和 Sketch 的高斯平滑为输入坐标 sigma=1；DINO 按官方流程在原图尺寸上 sigma=4 平滑。图像分数不逐图归一化，展示热图的颜色变换不进入指标。

Course 每个方法与参考设置分别对同一组 20 张正常校准图打分，使用 `np.quantile(scores, 0.95, method='linear')`。Extension 使用同一组 100 张正常校准图的第 96 个升序分数。两组均严格以 `score > threshold` 判 NG，等于阈值判 OK。不使用异常测试标签搜索 Canny 阈值、分数阈值或模型参数。

## 图像与像素指标

Image AUROC 使用该类别全部正常与异常测试图的原始图像分数。Pixel AUROC 使用全部测试图的全部原始分辨率像素，正常图构造全零掩膜，异常掩膜按官方标签二值化；输入图与掩膜尺寸及配对关系在准备阶段核对。不抽样像素，不将每张图分别归一化后再合并评测。

对每个 shot，先在类别内计算指标，再在每个 seed 内对六类等权平均。记某方法在类别 $c$、seed $s$ 下的指标为 $u_{cs}$，则

$$
u_s=\frac16\sum_{c=1}^{6}u_{cs},\qquad
\bar u=\frac1S\sum_{s=1}^{S}u_s,\qquad
\operatorname{SD}(u)=\sqrt{\frac1{S-1}\sum_s(u_s-\bar u)^2}.
$$

Course 的 $S=3$，Extension 的 $S=10$。逐类别表另外保留每类的 seed 均值与标准差。宏平均的标准差来自 seed 级六类均值，不等于六个类别标准差的平均值，也不作为置信区间。

Sketch 与 RGB 在同类、同 shot、同 seed 下先计算配对差值，再对差值求均值与标准差。阈值下的 FPR/FNR 同样先按各类自身正常或异常图数量计算，再做六类等权汇总。大量像素和同一图的增强不作为独立统计重复。

## 成本与运行条件

实验使用 NVIDIA RTX A6000 48 GB 服务器，独立 Python 3.10.12 环境；主要版本为 PyTorch 2.5.1+cu124、CUDA 12.4、OpenCV 4.11.0、GPU FAISS 1.9.0、NumPy 1.26.4。骨干为冻结 `dinov2_vits14`，batch size 为 1；官方 AnomalyDINO commit 固定为 `b9d1c2648e3a5247437d4d953d907a8f3d994457`。依赖、权重和代码身份保存在冻结元数据中。

矩阵允许按内容复用确定性的冻结特征和 PCA 结果。完整成本另在各类 1-shot seed0、全部测试图上关闭应用缓存测量，包含读取、尺寸处理、必要的特征/PCA/检索、图像评分与原尺寸热图重建，排除文件写盘和 AUROC 排序。建库成本单独记录，模型初始加载与预热不计入建库或单图推理。RGB 与 Sketch 在 CPU 上运行，DINO 骨干与检索使用 GPU；表中的时间表示本机各方法的完整执行配置。

本材料将逐类平均时延作等权汇总。Course 的 RGB/Sketch 个别旧说明曾给出按测试图数量加权的约数，本报告采用同一等权口径以便解释。Extension 成本程序在同一进程顺序测量，后续 CPU 方法的资源字段可能包含已驻留的 DINO 模型；不将整个进程显存解释为 CPU 算法的独占需求。

## 可复现性与数据使用范围

Extension 的代码、模型身份、数据清单和 240 份共享参考设置在正式运行前冻结，签名为 `51e9d24777d37507aef006613935d53f19f0e127d83e301e07e1b3bae70047d2`。运行中一次共享 GPU 显存占用高峰使第 650 项像素排序失败；资源恢复后使用同一冻结实现续跑，原 649 份成功指标的 SHA256 均保持不变。最终核实 720 个设置无缺失和重复，18 项无缓存计时的图像分数与矩阵最大差为 0。该恢复没有改指标、抽样像素或重新选择参数。

原课程测试结果与错误图已参与后续方法讨论，用户也确认扩展六类测试内容此前看过。两组结果可以作为本项目协议下的实测与探索分析，后续基于它们选择的新方法不能把这些数据称为未见独立确认集。没有使用测试图更新目标模型权重，不会自动消除方法开发阶段的数据暴露。

定性分析使用已经保存的真实课程案例，保留固定方法色阶与真实掩膜。它们用于解释具体响应，不代替全量统计。扩展实验也保存了固定分数排序产生的错误案例名单，相关原图与预测图仍在服务器，材料不以课程旧热图冒充扩展类别的可视化。

关键证据：[课程冻结协议](../project2_experiments/frozen_protocol.json)、[课程选择名单](../project2_experiments/manifests/references.json)、[扩展冻结协议](../project2_experiments/results/extension_20261207/metadata/protocol.json)、[扩展参考名单](../project2_experiments/results/extension_20261207/metadata/references.json)、[最终验证](../project2_experiments/provenance/extension_final_validation.json)、[扩展成本记录](../project2_experiments/results/extension_20261207/costs.json)。
