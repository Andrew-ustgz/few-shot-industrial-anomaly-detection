# Project 2 论文资料

收集日期：2026-11-13，Asia/Shanghai。选题为 Few-Shot Industrial Visual Anomaly Detection。按当前项目方案筛选，覆盖官方基线、课程要求的相关工作、VisA 数据来源，以及与 Part 3 参考匹配和评分改进相关的方法。

按研究问题、核心贡献、有效性机制、适用条件、支持证据和具体借鉴顺序整理的18篇阅读表见 [文献六问阅读表](LITERATURE_READING_MATRIX.md)，其中证据附本地PDF页码。

本目录按 18 篇独立论文整理，AnomalyDINO 另保留会议版，共 19 份 PDF。原有 5 份 PDF 从 `../project2_resources/papers/` 复制并对照原来源表校验 SHA256，其余从 arXiv 或 CVF 开放入口下载。原目录保留。下载、结构校验和摘要筛选不等于完成全文精读；表中用途是阅读建议，未据此确定 Part 3 方案。

建议先读 AnomalyDINO 完整版第 3 节和附录 B.2、PatchCore 的记忆库与重加权部分，再看 SubspaceAD、MuSc、UniVAD。Flownomaly 和 VerdictAD 用于了解近期方法及检查已有工作；它们按本次来源页作为预印本收录。DINOv2 与 VisA 论文用于核对骨干和数据协议，课程相关工作可随后补读。

| 论文与本地全文 | 主要用途和设定差别 | 官方入口 |
| --- | --- | --- |
| [AnomalyDINO 完整版](https://arxiv.org/pdf/2405.14529)；[WACV 2025 会议版](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) | 当前官方基线；包含旋转增强、前景掩膜、聚合、参考覆盖与抽样分析，先确认原方法已有组件。 | [arXiv](https://arxiv.org/abs/2405.14529) |
| [PatchCore](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf) | 记忆库、coreset 与邻域重加权；对照评分修正和压缩方案。 | [arXiv](https://arxiv.org/abs/2106.08265) |
| [DINOv2](https://arxiv.org/pdf/2304.07193) | 当前冻结骨干与 patch 表征的来源。 | [arXiv](https://arxiv.org/abs/2304.07193) |
| [SPot-the-Difference](https://arxiv.org/pdf/2207.14315) | VisA 数据论文；核对数据集组成和划分。 | [arXiv](https://arxiv.org/abs/2207.14315) |
| [MVTec AD](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf) | 课程要求的数据集相关工作；当前实验仍使用 VisA 六类。 | [CVF](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html) |
| [PaDiM](https://arxiv.org/pdf/2011.08785) | 预训练 patch 特征的高斯分布建模。保存 2020 年 arXiv 版本，会议论文集为 2021 年。 | [arXiv](https://arxiv.org/abs/2011.08785) |
| [DRAEM](https://arxiv.org/pdf/2108.07610) | 合成异常、重建与判别联合训练；课程相关工作。 | [arXiv](https://arxiv.org/abs/2108.07610) |
| [CutPaste](https://arxiv.org/pdf/2104.04015) | 合成异常与自监督表征学习；课程相关工作。 | [arXiv](https://arxiv.org/abs/2104.04015) |
| [AnomalyCLIP](https://arxiv.org/pdf/2310.18961) | 目标对象无关的提示学习；使用辅助数据，与当前免训练少样本协议有差别。 | [arXiv](https://arxiv.org/abs/2310.18961) |
| [EfficientAD](https://arxiv.org/pdf/2303.14535) | 高效师生模型及全局异常；关注精度与计算成本，包含训练过程。 | [arXiv](https://arxiv.org/abs/2303.14535) |
| [MVTec AD 2](https://arxiv.org/pdf/2503.21622) | 高正常变化、极小缺陷和光照变化等困难场景；保存 arXiv 2025 版本。 | [arXiv](https://arxiv.org/abs/2503.21622) |
| [WinCLIP](https://arxiv.org/pdf/2303.14814) | 零样本和少样本视觉语言对照；区分 WinCLIP 与 WinCLIP+。 | [arXiv](https://arxiv.org/abs/2303.14814) |
| [PromptAD](https://arxiv.org/pdf/2404.05231) | 正常样本驱动的少样本提示学习，需要提示优化。 | [arXiv](https://arxiv.org/abs/2404.05231) |
| [MuSc](https://arxiv.org/pdf/2401.16753) | 跨图像互相评分、局部邻域聚合、重评分。利用未标注测试图像，与当前禁止使用测试分布拟合的协议不同。 | [arXiv](https://arxiv.org/abs/2401.16753) |
| [UniVAD](https://arxiv.org/pdf/2412.03342) | 免训练少样本组件感知 patch 匹配、组件图建模；额外基础模型及成本需单独核对。 | [arXiv](https://arxiv.org/abs/2412.03342) |
| [SubspaceAD](https://arxiv.org/pdf/2602.23013) | 冻结 DINOv2 加 PCA 子空间建模，以重建残差评分；与记忆库距离评分直接相关。 | [arXiv](https://arxiv.org/abs/2602.23013) |
| [Flownomaly](https://arxiv.org/pdf/2610.32964) | 2026-10 预印本。冻结 DINOv2 上的正常特征恢复，学习条件流速度场；涉及训练。 | [arXiv](https://arxiv.org/abs/2610.32964) |
| [VerdictAD](https://arxiv.org/pdf/2611.02654) | 2026-11 预印本。借助视觉决策细化图像分数和异常图；需要检查额外模型与推理成本。 | [arXiv](https://arxiv.org/abs/2611.02654) |

`sources.csv` 记录逐文件的原始下载地址、收集日期、大小、SHA256、页数和校验状态；`catalog.json` 另外保存来源页元数据、作者及 PDF 首页提取文本；`references.bib` 为引用起点，其中 arXiv 条目年份依照其提交版本，正式报告引用时应按采用的会议或期刊版本统一。文件名中的会议年份与 arXiv 提交年份可能不同。

检索使用 agent-reach 的 Exa 后端及网络搜索，围绕 `few shot industrial anomaly detection DINOv2 AnomalyDINO`、`normal reference patch matching reweighting`、`MuSc UniVAD WinCLIP PaDiM MVTec AD 2` 等主题词，并对课程列表和近期方法作标题检索。纳入与选题直接相关且有公开全文的原始研究或数据论文；近期预印本单独标记。此清单是项目定向阅读集合，不是系统综述或穷尽性搜索，没有将不同预算、骨干和数据协议下的论文成绩直接排名。
