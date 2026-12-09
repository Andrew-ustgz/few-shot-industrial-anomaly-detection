"""Build presentation tables and figures exclusively from completed local runs."""
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image

from protocol import CATEGORIES, SHOTS, SEEDS
from run_experiments import ROOT, DATA, read_json, save_json, native_map, setting_dir

METHODS = ['template', 'anomalydino']
DISPLAY = {'template': 'Template RGB difference', 'anomalydino': 'Official AnomalyDINO'}


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows, columns):
    return '\n'.join(['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |'] +
                     ['| ' + ' | '.join(str(r[c]) for c in columns) + ' |' for r in rows])


def main():
    figures, tables = ROOT/'figures', ROOT/'tables'
    figures.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    metrics = [read_json(p) for p in (ROOT/'results').glob('*/*/shot*_seed*/metrics.json')]
    lookup = {(r['method'], r['category'], r['shot'], r['seed']):r for r in metrics}
    summary, printable = [], []
    for method in METHODS:
        for shot in SHOTS:
            per_seed = []
            for seed in SEEDS:
                group = [lookup.get((method,c,shot,seed)) for c in CATEGORIES]
                if all(group):
                    per_seed.append({'seed':seed,'image':float(np.mean([r['image_auroc'] for r in group])),
                                     'pixel':float(np.mean([r['pixel_auroc'] for r in group]))})
            if not per_seed:
                continue
            row = {'method':method, 'shot':shot, 'complete_seeds':len(per_seed),
                'image_auroc_mean':float(np.mean([r['image'] for r in per_seed])),
                'image_auroc_std_ddof1':float(np.std([r['image'] for r in per_seed],ddof=1)) if len(per_seed)>1 else None,
                'pixel_auroc_mean':float(np.mean([r['pixel'] for r in per_seed])),
                'pixel_auroc_std_ddof1':float(np.std([r['pixel'] for r in per_seed],ddof=1)) if len(per_seed)>1 else None}
            summary.append(row)
            def fmt(mean, std):
                return f'{mean*100:.2f} ± {std*100:.2f}' if std is not None else f'{mean*100:.2f} (SD pending)'
            printable.append({'Method':method,'Shots':shot,'Seeds':len(per_seed),
                'Image AUROC %':fmt(row['image_auroc_mean'],row['image_auroc_std_ddof1']),
                'Pixel AUROC %':fmt(row['pixel_auroc_mean'],row['pixel_auroc_std_ddof1'])})
    write_csv(tables/'per_setting_metrics.csv', [{k:v for k,v in m.items() if not isinstance(v,(dict,list))} for m in metrics])
    write_csv(tables/'shot_summary.csv',summary)
    save_json(tables/'shot_summary.json',summary)
    category_rows=[]
    for category in CATEGORIES:
        if all((method,category,1,0) in lookup for method in METHODS):
            t,d=[lookup[(m,category,1,0)] for m in METHODS]
            category_rows.append({'Category':category,'Template Image %':f'{100*t["image_auroc"]:.2f}',
                'DINO Image %':f'{100*d["image_auroc"]:.2f}','Template Pixel %':f'{100*t["pixel_auroc"]:.2f}',
                'DINO Pixel %':f'{100*d["pixel_auroc"]:.2f}',
                'Template FP/FN':f'{t["false_positives"]}/{t["false_negatives"]}',
                'DINO FP/FN':f'{d["false_positives"]}/{d["false_negatives"]}'})
    write_csv(tables/'category_1shot_seed0.csv',category_rows)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for axis,metric,title in [(axes[0],'image','Image detection'),(axes[1],'pixel','Pixel localization')]:
        for method in METHODS:
            rows=[r for r in summary if r['method']==method]
            if rows:
                axis.errorbar([r['shot'] for r in rows],[100*r[f'{metric}_auroc_mean'] for r in rows],
                    yerr=[100*(r[f'{metric}_auroc_std_ddof1'] or 0) for r in rows],marker='o',capsize=4,label=DISPLAY[method])
        axis.set(xlabel='Normal reference images',ylabel='AUROC (%)',title=title,xticks=SHOTS)
        axis.grid(alpha=.2)
        axis.legend(fontsize=9)
    fig.suptitle('VisA six categories; category macro mean, then seed mean ± sample SD')
    fig.tight_layout()
    fig.savefig(figures/'reference_count_vs_auroc.png',dpi=180,bbox_inches='tight')
    fig.savefig(figures/'reference_count_vs_auroc.svg',bbox_inches='tight')
    plt.close(fig)

    cases=[]
    if len(category_rows)==6:
        all_rows=[]
        calibration_max={m:0.0 for m in METHODS}
        for category in CATEGORIES:
            data={r['image']:r for r in read_json(ROOT/'manifests'/f'{category}_data.json')['test']}
            predictions={m:read_json(setting_dir(m,category,1,0)/'scores.json') for m in METHODS}
            for method in METHODS:
                for r in predictions[method]:
                    if r['kind']=='calibration':
                        # Both reconstruction functions cannot increase the raw-map maximum.
                        path=setting_dir(method,category,1,0)/r['map']
                        if method=='template':
                            with np.load(path) as payload:value=float(payload['anomaly'].max())
                        else:value=float(np.load(path).max())
                        calibration_max[method]=max(calibration_max[method],value)
            by_method={m:{r['image']:r for r in predictions[m] if r['kind']!='calibration'} for m in METHODS}
            for image,item in data.items():
                all_rows.append({'category':category,'image':image,'truth':item['label'],'shape':item['shape'],'mask':item['mask'],
                                 'template':by_method['template'][image],'anomalydino':by_method['anomalydino'][image]})
        used=set()
        selectors=[('Normal product',lambda r:r['truth']==0),
                   ('Template false alarm corrected',lambda r:r['truth']==0 and r['template']['prediction']=='NG' and r['anomalydino']['prediction']=='OK'),
                   ('Defect detected by AnomalyDINO',lambda r:r['truth']==1 and r['template']['prediction']=='OK' and r['anomalydino']['prediction']=='NG'),
                   ('AnomalyDINO missed defect',lambda r:r['truth']==1 and r['anomalydino']['prediction']=='OK'),
                   ('Defect detected by both',lambda r:r['truth']==1 and all(r[m]['prediction']=='NG' for m in METHODS))]
        for label,selector in selectors:
            candidate=next((r for r in all_rows if r['image'] not in used and selector(r)),None)
            if candidate:
                candidate=dict(candidate,case=label)
                cases.append(candidate)
                used.add(candidate['image'])
        for row in all_rows:
            if len(cases)>=5:break
            if row['image'] not in used:
                cases.append(dict(row,case='Additional observed example'))
                used.add(row['image'])
        for index,row in enumerate(cases,1):
            fig,axes=plt.subplots(1,4,figsize=(16,4.6))
            rgb=np.asarray(Image.open(DATA/row['image']).convert('RGB'))
            truth=np.asarray(Image.open(DATA/row['mask']))>0 if row['mask'] else np.zeros(row['shape'],bool)
            axes[0].imshow(rgb);axes[0].set_title('RGB input')
            axes[1].imshow(truth,cmap='gray',vmin=0,vmax=1);axes[1].set_title('GT: '+('defective' if row['truth'] else 'normal'))
            for axis,method in zip(axes[2:],METHODS):
                prediction=row[method]
                anomaly=native_map(method,setting_dir(method,row['category'],1,0)/prediction['map'],row['shape'])
                im=axis.imshow(anomaly,cmap='magma',norm=Normalize(0,calibration_max[method],clip=True))
                axis.set_title(f'{DISPLAY[method]}\nscore {prediction["score"]:.4f}; {prediction["prediction"]}',fontsize=11)
                fig.colorbar(im,ax=axis,fraction=.035,pad=.02)
            for axis in axes:axis.axis('off')
            fig.suptitle(f'{row["case"]} | {row["image"]} | 1-shot, seed 0',fontsize=12)
            fig.text(.5,.01,'One fixed scale per method across all examples; bounds from calibration maps; values above bounds are clipped for display only.',ha='center',fontsize=9)
            fig.tight_layout(rect=[0,.04,1,.94])
            filename=f'case_{index:02d}_{row["category"]}_{Path(row["image"]).stem}.png'
            fig.savefig(figures/filename,dpi=150,bbox_inches='tight')
            plt.close(fig)
            row['figure']='figures/'+filename
            Image.fromarray(rgb).save(figures/f'case_{index:02d}_input.jpg',quality=95)
            Image.fromarray(truth.astype(np.uint8)*255).save(figures/f'case_{index:02d}_mask.png')
        save_json(tables/'visualization_selection.json',{'fixed_setting':'1-shot seed 0','calibration_vmax':calibration_max,'cases':cases,
                    'test_exposure':'Labels and predictions inspected for descriptive error selection after fixed-method evaluation; future improvements require independent confirmation.'})

    cost_path=ROOT/'provenance'/'cost_benchmarks.json'
    cost=read_json(cost_path) if cost_path.exists() else [read_json(p) for p in (ROOT/'provenance'/'benchmarks').glob('*.json')]
    cost_rows=[{'Method':r['method'],'Category':r['category'],'Full ms/image':f'{1000*r["full_inference_mean_seconds"]:.2f}',
        'Bank seconds':f'{r["uncached_bank_seconds"]:.3f}','Torch GPU GiB':f'{r["gpu_peak_allocated_gib"]:.3f}',
        'Process GPU MiB':r.get('gpu_process_peak_mib_sampled_200ms',0),
        'Process RSS GiB':f'{r["peak_rss_gib_sampled"]:.3f}'} for r in cost]
    write_csv(tables/'runtime_costs.csv',cost_rows)
    complete=len(metrics)==144
    missing=[f'{m}/{c}/shot{k}_seed{s}' for m in METHODS for c in CATEGORIES for k in SHOTS for s in SEEDS if (m,c,k,s) not in lookup]
    save_json(tables/'completion.json',{'completed':len(metrics),'expected':144,'complete':complete,'missing':missing})
    env=read_json(ROOT/'provenance'/'environment.json')
    title='# Project 2 Oral Presentation 实验结果\n\n'
    body=title+f'当前完成 {len(metrics)}/144 个正式设置。'+('完整矩阵已完成。' if complete else '当前为阶段结果，未完成项见 tables/completion.json。')+'\n\n'
    body+='## 问题与固定实验设置\n\n研究正常参考图很少时的缺陷检测、模板误报、特征方法的变化与参考数量的影响。本次仅实现 Part 1 和 Part 2，Part 3 待研究。数据为官方 VisA 1cls 六类，所有正常与异常测试图参与评测；先排除每类前 20 张正常训练图作为阈值校准，再按官方连续切片选择参考图。两种方法共享同一名单及哈希，seed 0 跨 shot 嵌套，seed 1、2 通常不嵌套。\n\n'
    body+='模板基线采用短边 448 的保比例 bicubic 几何处理、右下裁至 14 的倍数、RGB 平均绝对差异，按全图平均差异选择一个最近模板，Gaussian sigma=1，图像分数为最高 1% 像素均值。AnomalyDINO 调用固定官方 commit b9d1c2648e3a5247437d4d953d907a8f3d994457 的检测函数，使用 dinov2_vits14、448、agnostic、八角度参考增强、官方 PCA 查询掩膜及 GPU FAISS 精确最近邻；参考掩膜关闭，保持官方默认。方法特有的 ImageNet 标准化、PCA、patch 评分和原图 sigma=4 平滑不应用于模板方法。\n\n'
    body+='Pixel AUROC 在每张原始图片的原始尺寸上计算，所有像素参与，正常图为全零掩膜，不抽样、不做逐图分数归一化。模板图由输入网格双线性还原，DINO 使用官方 dists2map。先按类别计算，再在 seed 内对六类等权平均，最后报告三个 seed 的均值及样本标准差 ddof=1。阈值来自各设置 20 张校准图分数的 95 百分位，与 AUROC 排序计算分开。\n\n'
    body+='## 实际结果\n\n'+markdown_table(printable,['Method','Shots','Seeds','Image AUROC %','Pixel AUROC %'])+'\n\n'
    body+='![参考图数量与 AUROC](figures/reference_count_vs_auroc.png)\n\n'
    body+='## 固定 1-shot seed 0 的逐类别比较\n\n'+markdown_table(category_rows,['Category','Template Image %','DINO Image %','Template Pixel %','DINO Pixel %','Template FP/FN','DINO FP/FN'])+'\n\nFP/FN 使用各方法的正常校准阈值，阈值没有使用测试标签选择。\n\n'
    body+='## 实际可视化与错误分析\n\n所有图固定 1-shot seed 0；每种方法跨样例使用同一色阶，上界由校准图确定，超界值仅在着色时截断。样例按预先声明的正常、误报修正、检测差异、DINO 漏检和共同检出规则选择；不存在的类型不生成。错误选择已查看测试标签，这些数据此后属于已暴露的分析数据。\n\n'
    for row in cases:body+=f'![{row["case"]} {row["image"]}]({row["figure"]})\n\n'
    body+='## 完整推理成本\n\n服务器 '+env['gpu']+'，PyTorch '+env['torch']+'，CUDA '+str(env['torch_cuda'])+'，batch size 1，骨干与 FAISS float32。下面成本来自固定 1-shot seed 0 的全部测试图，关闭特征缓存，包含解码、几何处理、特征/PCA/检索、图像分数及原尺寸异常图重建；不包含写结果文件和 AUROC 排序。建库单独计时。Torch GPU 指标是 PyTorch allocator 峰值，不包含 FAISS 独立 CUDA 分配，完整设备显存由补充 NVML 记录提供。正式矩阵的缓存命中和阶段耗时另存逐设置 metrics.json，不能当成完整推理速度。\n\n'
    body+=markdown_table(cost_rows,['Method','Category','Full ms/image','Bank seconds','Torch GPU GiB','Process GPU MiB','Process RSS GiB'])+'\n\n' if cost_rows else '完整成本测量尚未完成。\n\n'
    body+='## 后续研究问题\n\n比较参考数量增加时各类别与不同参考选择的实际变化，检查收益是否一致；结合固定样例检验正常变化是否与高响应区域重合。可继续研究跨参考来源的局部匹配证据是否有帮助，以及正常校准阈值是否稳定。这些是待检验假设，当前结果不构成因果证明或新方法贡献。\n\n'
    body+='## 复现和剩余事项\n\n官方仓库、依赖、模型版本、固定协议和参考名单见 provenance、frozen_protocol.json、manifests。精确运行步骤见 README.md。未完成设置详见 tables/completion.json；未实现 Part 3、完整课程最终报告、录屏和发布提交。论文原分数未被用作本实验结果。\n'
    (ROOT/'ORAL_EXPERIMENT_RESULTS.md').write_text(body,encoding='utf-8')
    outline='# 四分钟口头展示五页提纲\n\n'
    for heading,text in [
        ('第 1 页 问题与任务 25 秒','正常参考只有 1–8 张时，既要判断是否异常，也要定位缺陷。介绍六类 VisA 与正常图训练设置，提出模板差分能做什么、基础特征带来什么变化。'),
        ('第 2 页 两种方法 55 秒','展示模板差分和官方 AnomalyDINO 两条流程。解释共享参考名单、20 张正常校准图隔离、官方八角度增强、PCA 掩膜和最近邻评分。'),
        ('第 3 页 定量实验 70 秒','展示 tables/shot_summary.csv 和 figures/reference_count_vs_auroc.png。说明六类等权平均、三个 seed 的样本标准差和原尺寸完整像素评测。只讲表中实际成立的变化，不宣称参考越多必定越好。'),
        ('第 4 页 样例与问题分析 55 秒','从固定 1-shot seed 0 的五组图选择两组展示，解释检测差异与实际错误。结合逐类 FP/FN 讨论校准阈值，区分可观察现象和错误原因推测。'),
        ('第 5 页 当前完成与下一步 35 秒',f'报告实际完成 {len(metrics)}/144 个设置及成本测量范围。Part 3 尚未实现；计划研究参考覆盖和局部匹配证据，后续使用独立确认数据。')]:
        outline+='## '+heading+'\n\n'+text+'\n\n'
    (ROOT/'PRESENTATION_OUTLINE.md').write_text(outline,encoding='utf-8')
    print(f'REPORT completed settings={len(metrics)}/144; visualizations={len(cases)}; cost rows={len(cost)}',flush=True)


if __name__=='__main__':
    main()
