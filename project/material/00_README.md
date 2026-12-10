> 历史草稿说明：本目录早于 2026-12-10 局部池化实验及最终 PDF，部分 Part 3 待办已过时。已完成的最新方法、结果与复现见[局部池化说明](../project2_experiments/SPATIAL_POOLING.md)。

# Project 2 报告材料

整理日期：2026-12-08。本文档集用于准备 AIAA 3201 Project 2 的课程报告，正文以中文组织，保留英文术语和公式。各文件提供可以继续压缩、翻译和整合的实质内容，最终 6–8 页报告可将问题解析、基本模型和方法探索合并到 Method 中。

## 报告主线

本研究关注少量正常参考图条件下的工业异常检测：图像表示、参考预算和图像分数如何共同影响异常识别、缺陷定位与实际 OK/NG 判定。RGB 模板差分提供直观基线，Sketch 检验直接比较结构边缘的作用，官方 AnomalyDINO 提供冻结视觉特征匹配的参照。报告的核心证据是受控比较、参考敏感性，以及像素排序指标与阈值判定之间的差距。

课程六类实验和新增六类扩展实验分别报告。两组使用不同的参考抽样、校准样本量和重复次数，不能直接合并为一张统一协议的十二类平均表。测试内容已被查看，扩展实验按探索性对照呈现。当前已经实现 Sketch 方法探索；新的 AnomalyDINO 评分改进与机制消融尚未实施。

## 材料阅读顺序

| 文件 | 用途 |
|---|---|
| [01_Abstract.md](01_Abstract.md) | 摘要草稿，正文定稿后再调整措辞与篇幅 |
| [02_Introduction.md](02_Introduction.md) | 背景、研究问题和报告的主要工作 |
| [03_Related_Work.md](03_Related_Work.md) | 按方法关系组织相关文献，附本地论文入口 |
| [04_Problem_Analysis.md](04_Problem_Analysis.md) | 输入输出、指标、阈值和核心问题的定义 |
| [05_Baseline_Models.md](05_Baseline_Models.md) | 三方法的机制、公式与统一比较 |
| [06_Innovation.md](06_Innovation.md) | Sketch 探索的动机、实现、证据及后续候选 |
| [07_Experimental_Setup.md](07_Experimental_Setup.md) | 两组实验的完整协议和复现条件 |
| [08_Experimental_Results.md](08_Experimental_Results.md) | 定量结果、逐类差异、错误率和成本 |
| [09_Discussion_and_Conclusion.md](09_Discussion_and_Conclusion.md) | 研究解释、实际意义、结论和下一步 |

图形统一存放在 [figures](figures/) 中，仅包含 `.svg` 文件，不另设图表说明 Markdown。每幅图的解释、适用实验组和来源写在使用它的正文中，SVG 内也保留来源元数据。流程图与统计图使用矢量元素；真实案例图在 SVG 中嵌入已有的照片和热图像素内容，未把照片描摹成虚构的矢量细节。图的英文标签便于后续直接用于英文报告。

## 已有证据与写作入口

课程实验的三方法汇总来自 [RGB 与 AnomalyDINO 汇总](../project2_experiments/tables/shot_summary.json) 和 [Sketch 配对汇总](../project2_experiments/tables/sketch_shot_summary.csv)，实际方法设置共 216 个。扩展实验来自 [六类扩展汇总](../project2_experiments/results/extension_20261207/summary.json)，共 720 个设置、18 项无缓存成本记录。所有表格的 AUROC 使用百分数展示；均值与标准差按各自协议计算，标准差反映参考名单变化，不作为独立测试集重复或置信区间。

扩展实验的完整性验证见 [最终核对记录](../project2_experiments/provenance/extension_final_validation.json)。逐图分数、选择清单和指标位于 [扩展结果目录](../project2_experiments/results/extension_20261207/)。完整预测图和特征缓存保留在服务器；本地已有课程案例图，新扩展类别的真实热图不能用旧类别图片代替。

文献依据为 [阅读矩阵](../papers/LITERATURE_READING_MATRIX.md)、[论文目录](../papers/README.md) 和 [BibTeX](../papers/references.bib)。相关工作中的论文结论与本项目实测结果分别标注，没有把文献中的速度或不同设定的分数填入本实验结果表。

## 当前最重要的结论

扩展实验中，AnomalyDINO 在各参考预算下的逐类平均图像与像素 AUROC 均高于 RGB。参考图从 1 张增加到 8 张，图像宏平均从 81.79% 提高到 89.82%。Sketch 在同一组类别中没有重现课程低 shot 下的图像排序优势。

当前最值得继续分析的是阈值漏检：8-shot AnomalyDINO 的像素 AUROC 为 98.03%，正常校准阈值下的宏平均漏检率为 43.15%，macaroni2 为 83.40%。这些数字提示后续应先检查图像分数、校准分布和实际漏检案例，再决定修改哪一环节。

## 图形再生成

在工作区运行 `python project/material/build_figures.py` 可从现有 JSON/CSV 与课程案例重建 SVG。该脚本不训练模型、不改原始分数、不重新运行实验。统计图分别标明 Course 与 Extension，不跨协议混合取平均。论文最终需要的公开仓库链接、作者分工和提交信息尚待用户确定，材料中不编造这些信息。
