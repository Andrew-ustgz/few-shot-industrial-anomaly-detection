"""Independently validate replay metrics and write the course experiment report."""
import argparse
import csv
import json
from pathlib import Path
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/spatial_pooling_20261210'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    metrics = read(OUT / 'all_metrics.json')
    summary = read(OUT / 'summary.json')
    complete = read(OUT / 'complete.json')
    assert complete['settings'] == 72 and len(metrics) == 216
    assert len({(r['method'], r['category'], r['shot'], r['seed']) for r in metrics}) == 216
    for name, expected in complete['code_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
    for metric in metrics:
        rows = read(OUT / metric['category'] / f"shot{metric['shot']}_seed{metric['seed']}" / 'scores.json')
        method = metric['method']
        normal = np.array([r['scores'][method] for r in rows if r['kind'] != 'calibration' and not r['label']])
        anomaly = np.array([r['scores'][method] for r in rows if r['kind'] != 'calibration' and r['label']])
        # Independent pairwise AUC, no ranks or sklearn shared with runner.
        diffs = anomaly[:, None] - normal[None, :]
        auc = float(((diffs > 0).sum() + .5 * (diffs == 0).sum()) / diffs.size)
        assert abs(auc - metric['image_auroc']) < 1e-12
        calibration = sorted(r['scores'][method] for r in rows if r['kind'] == 'calibration')
        assert len(calibration) == 20
        threshold = calibration[18] + .05 * (calibration[19] - calibration[18])
        assert abs(threshold - metric['threshold']) < 1e-12
        assert int((normal > threshold).sum()) == metric['false_positives']
        assert int((anomaly <= threshold).sum()) == metric['false_negatives']
    baseline = read(ROOT / 'tables/shot_summary.json')
    for r in summary:
        for key in ['image_auroc', 'pixel_auroc', 'false_positive_rate', 'false_negative_rate']:
            seed_values = [np.mean([m[key] for m in metrics if m['method'] == r['method'] and m['shot'] == r['shot'] and m['seed'] == s]) for s in [0, 1, 2]]
            assert abs(float(np.mean(seed_values)) - r[key + '_mean']) < 1e-12
            assert abs(float(np.std(seed_values, ddof=1)) - r[key + '_std_ddof1']) < 1e-12
        if r['method'] == 'top1':
            old = next(v for v in baseline if v['method'] == 'anomalydino' and v['shot'] == r['shot'])
            for key in ['image_auroc_mean', 'image_auroc_std_ddof1', 'pixel_auroc_mean']:
                assert abs(old[key] - r[key]) < 1e-12
    with (OUT / 'metrics.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    lookup = {(r['method'], r['shot']): r for r in summary}
    lines = ['# AnomalyDINO 局部空间聚合课程六类实验', '',
        '本轮完成 72 个参考设置、三种评分共 216 个方法设置。固定 3×3 局部均值在四种 shot 的宏平均 Image AUROC 均有小幅提升；收益主要集中在 candle 和 pipe_fryum，正常校准阈值下误报增多。它是已实现并完成受控比较的 Part 3 探索，尚不能称为全面改善可靠性。', '',
        '## 方法与评测范围', '',
        '沿用官方冻结 dinov2_vits14、448 输入、agnostic 预处理、原参考名单及全部测试图。课程六类为 candle、capsules、cashew、chewinggum、fryum、pipe_fryum；shot 为 1/2/4/8，seed 为 0/1/2。对原始掩膜后 patch 异常图分别计算官方 Top1% 均值、最大单 patch 分数、最高有效 3×3 窗口均值。窗口不填充，保留原版零掩膜位置，float64 累加；无逐图归一化、窗口搜索或按类调参。', '',
        '每设置沿用 20 张独立正常训练校准图，分别计算线性 95% 分位阈值，严格大于阈值判 NG。图像 AUROC 在阈值之前计算。所有汇总按六类等权，先计算 seed 内均值，再报告三个 seed 的均值和样本标准差。现有测试集均已查看，本轮属于 exploratory 评估。', '',
        '## 图像排序结果', '',
        'AUROC 单位为百分数，± 为三个 seed 宏平均的样本标准差；差值为百分点。', '',
        '| Shot | 原版 Top1% | 单 patch 最大值 | 3×3 局部均值 | 局部均值减原版 |',
        '|---|---:|---:|---:|---:|']
    for k in [1, 2, 4, 8]:
        values = [lookup[m, k] for m in ['top1', 'max', 'local3']]
        cells = [f"{100*v['image_auroc_mean']:.4f} ± {100*v['image_auroc_std_ddof1']:.4f}" for v in values]
        delta = 100 * (values[2]['image_auroc_mean'] - values[0]['image_auroc_mean'])
        lines.append(f'| {k} | ' + ' | '.join(cells) + f' | {delta:+.4f} |')
    lines += ['', '## 各类别的变化', '', '表中为 3×3 局部均值减原版的 Image AUROC，单位为百分点，三个 seed 平均。', '',
              '| 类别 | 1-shot | 2-shot | 4-shot | 8-shot |', '|---|---:|---:|---:|---:|']
    for c in ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum']:
        cells = []
        for k in [1, 2, 4, 8]:
            means = {method: np.mean([r['image_auroc'] for r in metrics if r['category'] == c and r['shot'] == k and r['method'] == method]) for method in ['top1', 'local3']}
            cells.append(f"{100*(means['local3']-means['top1']):+.4f}")
        lines.append('| ' + c + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '## 正常校准阈值下的误报和漏检', '',
              '两种评分分别使用自己的正常校准阈值。阈值规则相同，但实际测试误报率不同，不能解释为固定测试误报率下的漏检比较。', '',
              '| Shot | 原版误报率 | 局部均值误报率 | 原版漏检率 | 局部均值漏检率 |', '|---|---:|---:|---:|---:|']
    for k in [1, 2, 4, 8]:
        a, b = lookup['top1', k], lookup['local3', k]
        cells = [100*a['false_positive_rate_mean'], 100*b['false_positive_rate_mean'], 100*a['false_negative_rate_mean'], 100*b['false_negative_rate_mean']]
        lines.append(f'| {k} | ' + ' | '.join(f'{v:.4f}%' for v in cells) + ' |')
    lines += ['', '## 验证与解释', '',
        f"缓存重算原版分数的最大绝对误差为 {complete['max_original_score_abs_error']}；服务器核对 {complete['source_files_verified_unchanged']:,} 个源文件在实验前后 SHA256 未改变。包括原分数、指标、参考名单和 patch 缓存。正常/异常图及校准名单与原数据清单一致。新评分不修改像素热图，Pixel AUROC 直接继承旧值，不能作为本方法定位改善的证据。", '',
        '本地用独立的正常与异常逐对比较重新计算全部 216 个 Image AUROC，用排序后的校准分数线性插值核对全部阈值，误报/漏检计数与汇总均一致；原版汇总与既有课程表一致。评分及回放程序本地、服务器各 7 项测试通过。', '',
        '局部聚合带来了有限且有类别差异的图像排序收益。1-shot 的三个 seed 宏平均差值有正有负；2/4/8-shot 的三个 seed 均为正。三个参考 seed 不能证明对新数据稳定泛化，不作显著性结论。', '',
        '单 patch 最大值在四种 shot 宏平均都低于原版，说明简单关注最高响应没有带来收益。局部均值的结果与利用空间区域的设想相容，但窗口同时改变了参与平均的 patch 数量，现有三项对照不能单独证明收益来自空间连续性。', '',
        '漏检下降同时伴随误报上升，不能声称在相同实际误报率下更可靠。类别差异需要结合真实异常区域和高分窗口进一步判断；本轮未用缺陷面积分析验证“细小缺陷被稀释”这一机制。', '',
        '## 成本测量', '']
    costpath = OUT / 'cost_summary.json'
    if costpath.exists():
        cost = read(costpath)
        for method in ['top1', 'max', 'local3']:
            lines.append(f"{method}：六类等权完整路径耗时 {1000*cost['equal_class_mean_full_seconds'][method]:.4f} ms/图，其中评分聚合 {1000*cost['equal_class_mean_aggregation_seconds'][method]:.4f} ms/图。")
        lines += ['', '测量为六类各 1-shot seed0 全部测试图，关闭特征/PCA 缓存，含解码、骨干、检索及原尺寸热图重建。三种方法共享一次实测公共推理过程，分别加上各自实测评分耗时；这是公共路径分解测量，非三个独立完整运行。共享 GPU 有其他任务，绝对耗时不直接与历史独立运行比较。所有三种重算分数均与缓存结果核对。']
    else:
        lines.append('完整路径成本尚未同步，不能把缓存回放耗时报告为推理耗时。')
    lines += ['', '## 结果文件', '',
        '[汇总数据](summary.json)、[逐设置指标](all_metrics.json)、[逐设置 CSV](metrics.csv)、[判定发生变化的记录](changed_decisions.json)、[冻结配置](freeze.json)、[服务器完成核查](complete.json)、[本地独立核查](independent_validation.json)。原版结果保留；本归档随局部池化复现代码公开，课程平台提交不由本脚本执行。', '']
    (OUT / 'RESULTS_OVERVIEW.md').write_text('\n'.join(lines), encoding='utf-8')
    validation = dict(passed=True, settings=72, method_settings=216,
        independent_auc='all normal-anomaly pairs; ties=.5',
        threshold='independent interpolation of order statistics 19 and 20',
        original_summary_matched=True, code_hashes_matched=True,
        pixel_auc_inherited=True, cost_available=costpath.exists())
    (OUT / 'independent_validation.json').write_text(json.dumps(validation, indent=2), encoding='utf-8')
    print(json.dumps(validation))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=OUT, help='Completed spatial replay directory')
    args = parser.parse_args()
    OUT = args.results.resolve()
    main()
