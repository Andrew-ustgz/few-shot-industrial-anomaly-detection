# Project 2 当前状态与跨对话交接

最后更新 2026-12-08，Asia/Shanghai。实验规则与研究路线见 [PROJECT2_PLAN.md](PROJECT2_PLAN.md)。本次 oral presentation 的授权范围与完成状态见下方。

## 当前目标与下一步

2026-12-10 发布同步：Sketch 为主要表示探索；最终课程 PDF 已定稿。固定 3×3 AnomalyDINO 局部池化已完成课程六类 72 设置、三评分共 216 项对照，代码、测试和复现说明纳入公开仓库；逐图局部池化结果、冻结配置和成本归档保留本地，未随本次发布。最新复现入口为 [SPATIAL_POOLING.md](project2_experiments/SPATIAL_POOLING.md)。本次只发布既有结果并验证 CPU 测试与独立指标复算，未重跑 GPU 实验；下方旧记录的“Part 3 尚未实施”保留为历史。演示按本次提交要求列为可选，当前未提供独立演示。



2026-12-08 已按用户确认的结构生成中文报告材料到 [material/00_README.md](material/00_README.md)。共 10 份 Markdown，编号 00–09，覆盖导航、Abstract、Introduction、Related Work、问题解析、三方法机制、Innovation、实验协议、结果及讨论结论。按用户批注没有生成 `10_Figures_and_Tables.md`，图形统一放入 `material/figures/`，该文件夹仅有 10 张 SVG。八张流程/统计图为矢量元素，两张真实案例图使用 SVG 容器嵌入原有照片、掩膜及热图像素，保留原标签与方法色阶，未重新生成或描摹照片。

材料中的课程与扩展实验分开呈现，均值、标准差、阈值错误与时延引用各自真实协议；Innovation 区分已实现 Sketch 探索与尚未实现的 AnomalyDINO 改进。`material/build_figures.py` 只读取已保存结果与案例，生成有来源路径和 SHA256 元数据的 SVG，不运行模型或改写科学结果。验证证据为 10/10 SVG 可解析并成功渲染，全部渲染图已查看，92 个本地 Markdown 链接有效，扩展结果表 12 行均值/标准差逐一匹配源汇总，原科学代码与冻结记录 SHA256 相符。临时预览已清理。没有新增实验、发布或提交；下一步从该材料集核对论述，再按课程篇幅压缩和整合正文，新的 Part 3 方法仍待确定与验证。

2026-12-07 22:18（Asia/Shanghai）本轮扩展对照实验已全部完成：720/720 方法设置、18/18 无缓存成本测量、类别等权与配对汇总、固定规则错误案例列表均已生成，`all_complete.json` 与 `launcher_exit.json` 确认成功退出 0。后续直接分析现有结果，不重复启动矩阵。本轮为已暴露数据上的 exploratory 对照；没有实现新的 AnomalyDINO 改进，也没有发布或提交。

最终服务器产物为个人实验目录 `results/extension_20261207/`；紧凑结果已同步到本地 `project2_experiments/results/extension_20261207/`，包含 720 份 metrics、scores、selection，汇总 JSON/CSV、18 项成本、冻结元数据与科学代码快照、恢复记录及日志。完整预测图与特征缓存仍在服务器，不包含在本地紧凑包中。本地压缩归档为 `project2_experiments/provenance/extension_20261207_results.tar.gz`，20,721,224 字节、2,231 个条目，SHA256 为 `e44186ede5c3fa66e3122e5d933e6e2d2db2acc38e46febf115b4298413b48b8`。

最终验证见 `project2_experiments/provenance/extension_final_validation.json`：720 设置没有缺失或重复，三方法共用 240 份选择清单，100 张校准图与参考图互斥，逐设置测试名单及原尺寸像素数符合数据清单，图像 AUROC、阈值、FP/FN 与宏平均/配对汇总由逐图分数独立重算一致；源代码和冻结签名一致。服务器汇总过程已核对全部预测图 SHA256；本地没有重算全原尺寸像素排序。OOM 恢复前 649 份成功 metrics.json 的 SHA256 全部保持不变。全部 18 项无缓存成本的图像分数与矩阵最大差为 0。

下面为六类等权、10 份参考名单均值，AUROC 以百分数表示，箭头为 1-shot 到 8-shot；成本另在各类 1-shot seed0 关闭应用特征/PCA 缓存测量，包含图像读取、处理、评分与原尺寸热图重建，排除结果写盘与 AUROC。

| 方法 | Image AUROC 1→8-shot | Pixel AUROC 1→8-shot | 无缓存平均毫秒/图 |
|---|---:|---:|---:|
| RGB 模板差分 | 57.30→60.74 | 84.86→86.95 | 56.07 |
| Sketch 边缘比较 | 40.42→39.27 | 77.41→77.80 | 50.76 |
| 官方 AnomalyDINO | 81.79→89.82 | 97.13→98.03 | 161.30 |

四种 shot 下，Sketch 的六类平均图像 AUROC 均逐类低于 RGB；8-shot 宏平均图像/像素 AUROC 分别比 RGB 低 21.47/9.15 个百分点，定位仅 pcb1 均值小幅高于 RGB，不能把旧六类的图像收益推广到本轮类别。AnomalyDINO 在四种 shot 下均逐类同时优于 RGB 的图像与像素 AUROC；1→8-shot 图像宏平均提升 8.02 个百分点，参考抽样标准差从 1.95 降到 0.70 个百分点。增加参考图对 AnomalyDINO 有用，当前 Sketch 定义没有随预算增加恢复检测能力。

固定第 96 个正常校准分数阈值下，8-shot AnomalyDINO 的宏平均误报率为 4.79%、漏检率为 43.15%；macaroni2 的漏检率为 83.40%（Image/Pixel AUROC 78.27/98.90%）。高像素排序指标不足以保证可靠的整图 OK/NG 判定。当前最值得推进的是检查 macaroni2 的图像分数、正常校准分布和漏检案例，区分图像聚合与校准带来的问题；这只是下一步诊断建议，尚未开展新实验或改阈值。

成本测量中 RGB/Sketch 在 CPU，AnomalyDINO 特征与检索使用 GPU；Sketch 宏平均仅比 RGB 快约 9.5%。成本期间 20 份 GPU 环境快照保存在本地 `provenance/extension_cost_gpu_context.jsonl`，采样总显存占用 478–2,513 MiB、最高采样 GPU 利用率 20%，未见此前 37 GiB 的占用高峰。资源字段仍按原定义注明共享顺序进程中可能驻留 DINO 模型，不能把后续 CPU 行的整个进程显存当作 CPU 算法独占需求。

以下保留准备、启动和跟踪过程记录；其中早先的进度快照和待核查说明已被上述完成记录更新。

用户已选择 Project 2，第一目标为课程高分，有可靠成果后再考虑论文。2026-11-09 用户明确授权实际完成 Part 1 模板差分、Part 2 官方复现及六类完整评估，Part 3 暂不实现，不发布或提交。2026-11-10 已在服务器个人目录完成两方法 144 个设置、评估、无缓存成本测量和报告生成。正式表格与展示图已同步到本地实验目录。Part 3 仍待研究。

2026-12-06 用户指出曾用 test data 参与训练/设计。核对后确认模型权重没有用测试图训练，但原六类 test 指标与错误案例曾被查看；后续讨论及 Sketch 方法选择受这些结果影响，构成方法开发阶段的测试信息泄露。原结果保留为开发暴露后的探索性结果，不重新计算或宣称独立确认。隔离方案见 [TEST_DATA_ISOLATION_PLAN.md](TEST_DATA_ISOLATION_PLAN.md)。2026-12-07 用户确认剩余六类测试内容也看过，明确要求继续；这六类改为已暴露的扩展对照数据，停止独立确认主张。无需继续等待暴露核查或自动寻找新数据集。

2026-12-06 已形成 [下一轮实验计划](NEXT_EXPERIMENT_PLAN.md)，2026-12-07 按用户新授权调整为 exploratory 扩展对照：每类 100 张独立正常校准图、1/2/4/8-shot、10 份嵌套参考名单，RGB、Sketch、官方 AnomalyDINO 共 720 个方法设置；完整像素评测并按类别等权报告。旧算法参数保持不变，不把扩展类称为未见确认类。实际启动与阶段证据见下方最新记录。

2026-12-06 用户要求开始确认实验。检查发现本地 SSH `ready.json` 是 2026-11-21 的旧标记，当前没有对应连接进程；本次未向服务器成功执行命令，也未访问候选类别测试内容。没有保存密码。可从用户自己的 PowerShell 运行 `project/project2_experiments/launch_ssh_bridge.ps1` 建立交互连接；确认集评估仍须先完成团队暴露核查。

2026-12-07 用户要求依据三个计划/状态文件在原服务器继续实验，并在问答中明确回复候选六类的团队暴露情况“尚未核实”。已打开可见 PowerShell，由用户交互输入密码后成功建立 SSH 桥接连接，未保存密码。原个人 `data/VisA` 仅有旧六类；从共享 `/path/to/course-data/project2_anomaly/VisA` 按官方 1cls.csv 文件名单复制 macaroni1、macaroni2、pcb1–pcb4 到个人原实验目录 `data/VisA`。共 7,216 个图片/掩膜文件、1,209,458,819 字节，逐文件源/副本 SHA256 全部相符，没有解码测试图片或掩膜，没有生成预测或指标。各类 train/test-normal/test-anomaly 数为 macaroni1 900/100/100、macaroni2 900/100/100、pcb1 904/100/100、pcb2 901/100/100、pcb3 905/101/100、pcb4 904/101/100；此处数量来自划分表和文件存在性检查，尚未检查图像尺寸或掩膜内容。

本轮准备证据位于本地 `project2_experiments/provenance/confirmation_*_20261207.json`；完整逐文件清单为 `confirmation_data_integrity_20261207.json`，服务器同名文件位于个人实验目录 `provenance/`。服务器 RTX A6000 49,140 MiB，初查已用显存 4,222 MiB、可用系统内存约 9.4 GiB；复制后磁盘约余 175 GiB，未修改其他用户进程。复用 `.venv`，Python 3.10.12、torch 2.5.1+cu124、CUDA 12.4、OpenCV 4.11.0、FAISS 1.9.0、NumPy 1.26.4，官方 commit 与旧冻结记录相符。首次直接导入 FAISS 因缺少 CUDA runtime 包元数据失败；按既有 `start_runs.sh` 设置 `LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64` 和 `_FAISS_WHEEL_DISABLE_CUDA_PRELOAD=1` 后，人工数组的 CUDA 矩阵运算及 GPU FAISS 最近邻断言通过，未安装或修改依赖。环境验证和旧科学代码 SHA256 见 `confirmation_environment_verified_20261207.json`。

上述为用户回复“看过了你进行实验吧”之前的准备记录。用户新授权后已新增 `extension_protocol.py`、`run_extension.py`、`test_extension_protocol.py`、`test_extension_pipeline.py`、`launch_extension.sh`，复用原科学算法，不修改旧结果。新输出目录为服务器个人实验目录 `results/extension_20261207/`，正常训练文件名排序前 100 张作校准，余下按 `np.random.default_rng(seed).permutation` 抽取嵌套共享参考图；阈值为第 96 个升序分数，严格大于才判 NG。新增与旧协议合计 11 项测试在服务器通过，覆盖参考嵌套与校准排除、阈值并列处理、宏平均配对差、剩余磁盘预算、RGB/Sketch 旧定义一致性及全像素评测中的正常图。CUDA AUROC 人工数组核对 sklearn 最大误差 1.11e-16。证据为 `provenance/extension_checks_20261207.json` 和服务器 `logs/extension_checks.log`。

独立代码审查发现启动器续跑时误用完整矩阵占用估计剩余空间，已修为只估计未完成设置，并通过新增回归检查；无未解决的重要审查问题。成本测量补计官方图像评分时间，中间预测图读取不计入推理计时；资源字段注明共享进程中可能保留 DINO 模型，不能把后续 CPU 行的整个进程显存解读为 CPU 算法独占需求。当前工作区没有 Git 仓库，使用独立文件与内容哈希归档，没有创建分支或提交。

后台启动器 PID 初始为 2517673（仅作历史定位，控制进程前须核实），通过脱离 SSH 会话的独立进程执行 `bash launch_extension.sh`；启动回执见本地 `provenance/extension_launch_20261207.json`。流程为检查、prepare、macaroni1 1-shot seed0 三方法首设置、资源门槛、720 设置完整矩阵、汇总及 18 组无缓存成本。日志分别为 `logs/extension_main.log`、`extension_prepare.log`、`extension_smoke.log`、`extension_full.log`、`extension_summary.log`、`extension_benchmark.log`；元数据与科学代码快照在新输出目录 `metadata/`。已确认 prepare、11 项检查、CUDA AUROC 核对和三方法首设置全部完成；完整矩阵已经开始 `macaroni1 shot1 seed1 template`，尚未完成全部 720 设置。SSH 断开不会终止后台任务。后续以 `progress.json`、`full_complete.json`、`summary_complete.json`、`costs.json`、`all_complete.json` 和 `launcher_exit.json` 为证据核对，先检查现有任务再续跑，避免重复启动。

冻结签名为 `51e9d24777d37507aef006613935d53f19f0e127d83e301e07e1b3bae70047d2`。九份 metadata（协议、冻结记录、240 份共享名单、六类数据清单）、首设置的 metrics/scores/selection、smoke 完成标记和资源门槛已同步本地 `project2_experiments/results/extension_20261207/`；本地科学代码 SHA256 与服务器冻结记录一致。最终启动检查日志为本地 `provenance/extension_checks_final_20261207.log`。首设置三方法参考哈希完全相同，每方法均使用全部 200 张测试图及 300,000,000 个原尺寸像素，100 张校准图不进入参考库。RGB Image/Pixel AUROC 为 0.7204/0.8724485，Sketch 为 0.3869/0.7096490，AnomalyDINO 为 0.8580/0.9902913；这只是单类别单设置结果，不提前作六类结论或调参。三方法完整首设置含校准、保存和评测分别耗时约 49.5/33.5/59.2 秒，不能当作无缓存单图推理耗时。最大采样进程 RSS 约 3.71 GiB，含全像素评测的 torch 显存峰值约 13.85 GiB；前景模型首设置共 308 次特征缓存未命中。资源门槛估计剩余预测文件约 83.57 GB、当时磁盘可用约 186.15 GB，另预留 10 GiB；缓存及后续类别的实际占用仍以运行时检查为准。

本轮最后一次即时检查：完整矩阵 runner PID 为 2519828，`progress.json` 报告 4/720 完成，正在执行第 5 个设置 `sketch macaroni1 shot1 seed1`；启动器与 runner 均存活。证据保存在本地 `provenance/extension_running_verified_20261207.json`。该计数只是检查时快照，后续以远程实际进度为准。

2026-12-07 用户随后要求持续跟踪，并在完成后解释结果说明了什么。复核时已完成 21/720，三方法各 7 个设置，runner 与 launcher 均存活，没有失败或退出标记，完整汇总尚未生成。已在当前任务建立只读跟踪，每 30 秒核对进度、失败记录、进程与完成标记；最新状态存本地 `provenance/extension_monitor_latest.json`，初次复核完整回执为 `provenance/extension_tracking_latest.json`。未创建定时自动化，未重复启动矩阵。完成后需核实 720 个设置、汇总与 18 组成本、同步紧凑结果，并按六类等权及参考抽样变化解释图像识别、像素定位和错误率，不能只根据首类别或局部结果下结论。

跟踪期间 macaroni1 全部 120 设置已完成，继续进入 macaroni2。最后成功核对为 218/720，正在 macaroni2 8-shot seed2 之后推进，runner 和 launcher 均存活、没有失败文件、磁盘余 145,426,694,144 字节。之后桥接返回 `SSHException: SSH session not active`，只读跟踪因连接失效退出；这不能证明远端后台任务已停止，也不能声称实验已完成。已通过桥接 close 动作关闭失效客户端，并打开新的可见 PowerShell 登录窗口（本地 PID 初始 32824），等待用户输入密码。密码未保存；恢复后先核实任务与标记，不重复启动。最后有效快照仍为 `provenance/extension_monitor_latest.json`，时间戳 `checked_unix=1796624536.9973521`。

用户重新输入密码后，SSH 连接恢复（本地桥接 PID 初始 34736）。只读复核确认原启动器 2517673 与原 runner 2519828 一直运行，没有重启矩阵；最新已完成 260/720，macaroni1、macaroni2 各 120 设置全部完成，正在 pcb1。逐方法计数为 RGB 87、Sketch 87、AnomalyDINO 86，失败文件为空，磁盘余 130,899,038,208 字节。复核回执为 `provenance/extension_reconnected_latest.json`，`checked_unix=1796626952.0666125`。继续在当前任务跟踪，完成后还须核实汇总与无缓存成本记录，不能把连接恢复或部分设置当成实验全部完成。

恢复后的跟踪已核实 360/720、480/720 里程碑。第二次连接失效前，最后成功记录为 577/720，正在 pcb3 8-shot seed2 之后推进，失败文件为空、启动器存活、磁盘余 87,685,664,768 字节；最新快照时间为 `checked_unix=1796643033.5437477`。之后桥接再次返回 SSH session not active。原生 SSH 批处理首次在握手前超时，随后重试恢复握手但现有密钥未获服务器接受，确实仍需密码认证；必要诊断日志为 `provenance/extension_ssh_reconnect_diagnostic.log`。已关闭失效桥接并打开新 PowerShell 窗口（本地初始 PID 32148）等待用户输入密码，没有保存密码、修改 authorized_keys 或重复启动矩阵。恢复后须先查原任务及完成标记；577 是断连前快照，不能当作最新远程进度或完成结论。

用户再次在窗口输入密码后连接恢复。复核时已完成 629/720，正在最后一个类别 pcb4；原启动器 2517673 与原 runner 2519828 连续运行约 8 小时 52 分，没有失败文件，没有新启动任务。最新重连回执为 `provenance/extension_reconnected_latest.json`，`checked_unix=1796645729.7261786`。继续跟踪剩余设置、完整汇总和 18 项成本测量。

本轮推进到 649/720 后，第 650 项 `sketch/pcb4/shot2_seed6` 在 exact_auc.py 的 CUDA 全像素排序阶段显存不足退出，启动器 exit_code=1。错误记录明确另一用户进程当时占约 36.96 GiB 显存；本任务算法、输入和评分没有变动。诊断回执为本地 `provenance/extension_failure_650_diagnostic.json`，未操作其他用户进程。随后该占用高峰回落，核实已完成设置最大 torch 评测显存约 13.91 GiB、采样进程显存约 15,490 MiB；恢复时空闲约 25,427 MiB。按原冻结实现恢复，无需修改 AUROC 或抽样像素。

恢复前将失败设置的完整产物、原日志、退出标记归档到服务器个人目录 `provenance/extension_recovery_oom650/`；保存了 649 个成功 metrics.json 的 SHA256 清单供最终复核，没有重跑或改写这些成功结果。失效 failure/exit 标记移入该归档后，重新启动原 `bash launch_extension.sh`（启动器初始 PID 2885722），只复用已完成设置并补未完成的 71 项。新启动的 11 项测试和人工数组 CUDA AUROC 核对已通过；本地恢复回执为 `provenance/extension_oom650_recovery.json`。恢复本身不等于矩阵完成，继续检查后续运行与资源。

2026-11-21 用户新增授权：只实现 sketch 边缘提取与比较，并和原 RGB 模板差分对照，不扩展其他新方法。新增实验已完成 72 个设置（六类 × 1/2/4/8-shot × 三个 seed），沿用固定参考名单、20 张正常校准图和相同评测协议；没有重跑 AnomalyDINO。该实验属于探索性方法对照，不代表 Part 3 研究改进已经验证。

Sketch 使用灰度图、5×5 Gaussian blur（sigma=1）、OpenCV Canny（阈值 50/150，aperture=3，L2gradient=true），将二值边缘图与全图平均差最小的正常参考图作逐像素比较，异常图固定 sigma=1 平滑，图像分数取最高 1% 像素平均。完整首测前配置见 `project2_experiments/provenance/sketch_protocol.json`，程序为 `project2_experiments/run_sketch.py`。正式完成标记为服务器 `results/sketch/full_complete.json`，逐设置指标 72/72，日志为 `logs/sketch_full.log`。初次启动时样本数检查误把 candle 的 200 张测试图写成 150 张；程序在第一组 candle 结果前停止，修复为读取官方各类数量后，从头完成矩阵。旧 smoke 输出保留在服务器 `provenance/sketch_smoke_before_count_fix/` 作为记录，没有被当成最终结果复用。

汇总脚本 `summarize_sketch.py` 生成逐设置配对表、固定 1-shot seed 0 类别表、shot 汇总、成本表和参考图曲线；`make_sketch_visuals.py` 生成五组同色阶真实案例。全部汇总和展示文件已同步到本地 `project2_experiments/tables/`、`figures/`。1-shot 六类宏平均中，Sketch Image AUROC 为 65.00% ± 1.75，RGB 模板差分为 53.17% ± 0.65；Sketch Pixel AUROC 为 59.32% ± 0.07，RGB 为 75.98% ± 0.77。加到 8-shot 后 Sketch Pixel AUROC 仍约 59%，RGB 约 77%。这些测试图片和标签在此前错误分析已被查看，不能称为独立确认结果。

图像推理成本在同一服务器固定 1-shot seed 0、关闭缓存测量：Sketch 六类按测试图片数加权约 43.0 ms/图，RGB 约 51.7 ms/图；建库时间平均约 0.040 秒/类。Sketch 的 Canny 和评分图像推理在 CPU 运行；Pixel AUROC 使用精确、tie-aware CUDA 排序。矩阵正式运行后服务器个人盘约余 7.3 GB，未清理其他文件或触碰其他用户进程。

## Oral presentation 实验状态

本地目录为 project/project2_experiments；服务器为 SERVER_HOST:SSH_PORT，账号 USER，实验目录 /path/to/project2_experiments。共享课程数据仅作为读取来源，所需六类已复制到个人实验目录 data/VisA，约 687 MB。不要启动重复任务或覆盖此目录中的运行。

本次重新核对服务器硬件为 RTX A6000 48 GB，驱动 570.211.01，可用系统内存初查约 28 GiB，个人目录所在盘初查剩余约 74 GB；另一个用户的已有 GPU 进程保持不动。服务器系统 Python 为 3.10.12，无现成 torch；只读 conda base 为 Python 3.14，亦无 torch。本次在个人目录建立 .venv CUDA 环境与小型 .cpu_venv，均不修改系统或其他项目依赖。本机同时重新核对 RTX 4060 Laptop、约 8.33 GiB 可用内存和 D 盘约 155 GB 空闲。

本地已实现 protocol.py、run_experiments.py、test_protocol.py、exact_auc.py、benchmark.py、make_report.py 及配置和启动脚本，均放在 project2_experiments。CPU 与 GPU smoke、协议检查及 cashew 两方法首测均已通过。固定配置为 frozen_protocol.json；参考表由官方排序连续切片排除校准图后生成，明确 seed 0 跨 shot 嵌套而 seed 1、2 通常不嵌套。上游 AnomalyDINO 固定 commit b9d1c2648e3a5247437d4d953d907a8f3d994457，未修改官方算法源码。

环境安装已结束。服务器独立 `.venv` 安装 torch 2.5.1+cu124、torchvision 0.20.1 和 GPU FAISS，复用系统 CUDA 12.4；另有独立 CPU 环境。准备、协议、CUDA AUROC 与 smoke 日志已保存在服务器和同步的 provenance 中。下载过程的旧 PID 仅作历史记录，不用于控制当前运行。

初步实验阶段：CPU 环境五项检查通过；六类数据、掩膜尺寸及官方划分已核对，共享参考名单和首测前冻结配置已生成。cashew 的模板差分与 AnomalyDINO 同设置首测已完成，原始 150 张测试图和 224,733,600 个原图像素均参与；模板 Image/Pixel AUROC 为 0.6534/0.7780，DINO 为 0.9290/0.9869。两方法全量 144 个设置与计时记录见下方完成记录和实验目录。

2026-11-10 完成记录：AnomalyDINO cashew 1-shot seed 0 Image/Pixel AUROC 为 0.929/0.9869357。完整矩阵核实 template 72 + anomalydino 72；`tables/completion.json` 为 144/144、missing=[]；`provenance/matrix_complete` 与 `provenance/report_complete` 均存在。无缓存基准共 12 行并逐行对照矩阵图像分数，最大差为 0。最终表格、六类曲线、五组可视化、逐设置 CSV、计时、报告、提纲与逐图分数包已同步到本地；预测图缓存约 11 GB 保留在服务器个人目录。报告生成曾因 CSV 字段不一致失败，修复表头后成功重跑；没有改变算法、预测或指标。2026-11-10 按用户反馈重写了根目录摘要、完整实验报告和口头展示提纲，用更简单的语言解释实验问题、参数选择、术语和结果限制，数值和实验设置保持不变。2026-11-17 从已保存的结果表新增六类逐类 AUROC 图、校准阈值下误报/漏检比例图和逐类推理耗时图；生成脚本为 `project2_experiments/make_presentation_visuals.py`，曲线与图像证据沿用原结果，没有新增实验。Part 3 未实现。

SSH 通过用户在可见 PowerShell 窗口输入密码连接。服务器要求修改过期密码，用户已在原生 SSH 窗口完成改密并重新输入新密码。密码未保存。当前交互桥接连接依赖该 PowerShell 窗口；本地 remote.py 通过 connection/requests 和 responses 交换非凭据命令，ready.json 指示连接是否存在。远程 nohup 任务在连接断开后仍继续，重连时先读 logs 和 provenance 标记检查运行，再决定是否恢复。

运行日志包括 logs/bootstrap_mirror.log、start_cpu.log、template_smoke.log、gpu_faiss.log、smoke.log、initial.log 和 full.log。CPU/GPU 环境、数据清单、冻结记录、模型和代码版本写入 provenance 和 manifests。实时续跑前先核对 full 进程、指标数与完成标记，不凭旧 PID 终止，不重复启动完整矩阵。

## 已完成并有文件依据的工作

| 工作 | 证据或产物 | 状态边界 |
|---|---|---|
| 读取课程四个题目与提醒，确定 Project 2 | 上述研究计划与项目 PDF | 课程文件版本和日期存在不一致，Canvas 尚未核实 |
| 下载四篇核心论文 | project2_resources/papers 内五份 PDF | AnomalyDINO 包含会议版和完整附录版；下载不代表用户已阅读 |
| 验证 PDF 可打开与标题 | AnomalyDINO 会议版 11 页，完整版 22 页；PatchCore 11 页；DINOv2 32 页；SPot-the-Difference 25 页 | 尚未由本项目完成全部论文精读 |
| 保存 VisA 官方划分 | project2_resources/data_protocol/1cls.csv | 仅划分文件，未下载图像 |
| 统计六类官方样本数 | PROJECT2_PLAN.md 数据表 | cashew 为 450 张正常训练图、50 张正常测试图、100 张异常测试图 |
| 核对 VisA 数据入口 | 官方 S3 URL，HTTP 200，1,929,840,640 字节 | HEAD 检查成功，数据包未下载 |
| 保存资源来源与校验值 | project2_resources/sources.csv | 包含各已下载文件的 URL、大小、SHA256 与访问日期 |
| 建立跨对话入口 | 工作区根目录 AGENTS.md、本计划与状态文件 | 后续对话仍应核实实际文件后继续 |

## 当前尚未完成

Part 1/2 的授权范围已完成。错误案例已经查看测试标签，后续新方法验证须使用独立数据。Part 3、课程最终报告、录屏、发布和提交均未开展，也不属于本次授权范围。

## 未确认的条件

本机硬件已初查，见下方算力记录。本次实验实际使用课程服务器 RTX A6000；团队分工和每周投入仍未确认，计划中的两人、每人每周 8–12 小时属于假设。

课程 PDF 页眉 Spring 2027 与当前学期不一致，提醒文件提供 11 月 18、25 日展示和 12 月 11 日 23:59 截止。Canvas 最新通知、时区和团队展示场次尚未核实。

## 最近一次验证记录

2026-11-10，确认正式结果表有 144 行、8 个三 seed 汇总行、六类逐类行和 12 个关闭缓存计时行；逐设置中无重复或缺失，方法之间参考名单哈希一致。逐图分数包压缩档有 432 个文件，包含每设置的 metrics、scores 和 selection。报告重跑日志记录 144/144、五组可视化和 12 行成本。较早的论文 PDF 检查记录见交接日志和来源表。

## 单类别实验的算力初查

2026-11-02，应用户要求评估模板基线与官方 AnomalyDINO 的资源。通过 `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader` 确认 NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB 显存，驱动 560.94。另一次查询空闲显存为 7957 MiB，属于瞬时值。通过默认 `python` 的 torch、psutil 查询，总内存约 23.7 GiB，当时可用约 4.6 GiB，逻辑 CPU 数为 20；C/D 盘空闲约 23/159 GB。CIM 硬件查询受限，未确认 CPU 型号。

默认 Python 为 3.12.5，torch 为 `2.5.1+cpu`，`torch.version.cuda` 为 None，`torch.cuda.is_available()` 为 False；默认环境未找到 torchvision、faiss、sklearn、tifffile。这里只检查了默认解释器，未枚举其他环境，也未安装或修改依赖。

联网读取官方仓库 README、run_anomalydino.py、requirements.txt 与 src 下 backbones.py、detection.py、utils.py、post_eval.py。GitHub CLI 网络失败后使用 GitHub 连接器读取成功。当前代码逐图提取冻结特征，agnostic 对参考图使用 8 个旋转角；448 参数表示短边，保留长宽比，不能一律按 448×448 估算。官方脚本默认使用 CUDA；`--faiss_on_cpu` 仅将检索移到 CPU。官方像素评测保存原尺寸 float64 TIFF，并加载整类预测，且计算 AUPRO、Pixel AUROC、像素 F1，CPU 内存与临时磁盘可能成为瓶颈。来源：https://github.com/dammsi/AnomalyDINO/tree/main/src 。此次读取未固定仓库 commit，实施时需固定版本。

资源判断属于代码分析后的工程预算，尚无本机运行实测：单类别、逐图 FP32 推理建议使用现有 8 GB GPU；CPU 模板差分不需要 GPU。现有约 24 GB 系统内存可以作为起点，但运行前应释放其他程序占用，优先争取 10–12 GiB 以上可用内存；课程必需的 Pixel AUROC 仍须计算，可选 AUPRO 可暂不计算，评测实现应保留协议与精确性。第一阶段在 D 盘预留约 20–30 GB，按配置顺序评测，保留紧凑 patch 分数，避免累计所有原尺寸浮点热力图；若保留所有运行的原尺寸热力图，应按实际图片尺寸另算空间。8 GB 是建议配置，不是官方声明的最低显存或已验证峰值。

AnomalyDINO 完整论文第 19 页 Table 9 的 A40/MVTec 参考值为 448、ViT-S、1-shot 推理约 0.060 秒/图，8-shot 建库约 3.05 秒。它不能直接当作本机 4060 Laptop、VisA 或 CPU FAISS 的速度。cashew 单设置含 150 张测试图；4 shot 设置乘 3 seeds 为 12 组，即每方法 1800 次测试图处理，另计校准图与建库。实际耗时和峰值显存需在数据与 CUDA 环境就绪后测量，尚未启动实验；当前无需据此采购显卡或租用大型 GPU。

## 后续对话应记录的内容

完成有实质进展的任务后，在这里更新当前阶段、真实产物路径、运行命令、环境版本、验证方式与下一步。模型实验还需记录方法配置、骨干、参考名单、shot、种子、数据使用范围、指标以及是否查看过测试结果。运行失败时记录错误和影响范围，不把未结束或失败运行当成完成。

不要凭既定时间安排更新完成状态；不要把用户没有确认的阅读情况、算力、分工或研究决定记为事实。多人或多对话协作时先重读最新文件，再局部更新。

## 交接日志

2026-11-02：建立 PROJECT2_PLAN.md、PROJECT2_STATUS.md 和根目录 AGENTS.md。研究方案及评测要求已落盘；材料准备完成，数据和模型实验待启动。

2026-11-02：完成单类别算力需求分析与本机初查，记录 GPU、内存、磁盘和默认 CPU 版 PyTorch 状态；核对官方实现中的预处理、8 倍参考增强与原尺寸像素评测开销。未下载数据、安装依赖或运行模型。

2026-11-13：按用户要求检索并整理相关论文到 `project/papers/`，收录 18 篇独立论文、19 份 PDF，共 311,164,125 字节。原资源目录的 5 份 PDF 对照原来源表 SHA256 后复制，新增下载 14 份。覆盖课程推荐的 10 项相关工作、VisA 数据论文、WinCLIP、PromptAD、MuSc、UniVAD、SubspaceAD，以及 Flownomaly 和 VerdictAD 两篇近期预印本。索引和建议阅读顺序见 `papers/README.md`；逐文件来源、页数、大小和 SHA256 见 `papers/sources.csv`；来源页元数据及首页提取文本见 `papers/catalog.json`；18 项引用见 `papers/references.bib`。获取脚本为 `python project/papers/collect_papers.py`，使用现有 requests 和 PyMuPDF，未安装依赖。验证结果为 19/19 PDF 可解析、逐页文本读取无异常、首页标题核对通过、19 个 SHA256 复核一致、引用去重后为 18 项。仅完成定向检索、摘要筛选和文件校验，未完成全文精读，未开展 Part 3 实验。MuSc 使用未标注测试图像，Flownomaly 涉及速度场学习，与当前免训练评分修正的条件不同；后续先精读机制和数据协议，再评估候选方案。

2026-11-13：继续按用户指定的六个问题完成18篇文献阅读矩阵，保存为 `papers/LITERATURE_READING_MATRIX.md`，并在论文README加入入口。本次定向读取本地PDF的方法、实验、消融及相关附录，证据栏按PDF页序号给出定位；区分作者机制解释、实验支持、适用性判断和本项目待验证的借鉴建议。检查通过：18篇去重行、六问列顺序、七列表格结构、全部18个PDF链接有效。未逐字通读所有全文，未复现新增论文，也未改动Part 3方法或启动实验。

2026-11-16：按用户要求分析现有benchmark短板与论文改进方向，保存 `project2_experiments/BENCHMARK_DIAGNOSIS.md`。重新核对144个设置、六类1/8-shot三seed均值、阈值FP/FN及完整推理计时，查看candle漏检图并复核相关论文方法。8-shot的cashew平均漏检率29.67%、pipe_fryum正常误报率35.33%，属于20张正常校准图95%分位阈值下的测试结果；排序AUROC与阈值判定需分别解释。记录参考敏感性、类别间定位差异及微小缺陷案例，同时将覆盖不足、错误匹配和尺度因素保留为待检验机制。建议优先作评分诊断、普通重加权与跨原图有界修正对照，SubspaceAD作为可选简洁对照；未选定新算法、未改协议、未启动Part 3。已有测试暴露与demo校准图用途限制继续有效。

2026-11-16：按组员分享需求，整理 `TEAM_SHARE_README.md` 并生成本地 `Project2_team_share_20261116.zip`，19.03 MB、485个条目。包含科学代码、固定配置、参考名单、表格、展示图、报告、版本环境记录、上游源码档案、官方划分及文献表；从原结果压缩包展开全部144设置的432份JSON。ZIP CRC检查通过，各144份metrics/scores/selection核对通过。未包含连接请求、SSH桥接虚拟环境、原始图片、模型权重、完整热图或论文PDF，未上传或发送。原图及掩膜此前在服务器实验目录data/VisA约687 MB、完整热图约11 GB，本次未重新检查远端。分享包SHA256为dad909d65513ea2af9c4291bf3ebaf3a07f00fcbc80e06e4c52bb9fb5832c11d。
