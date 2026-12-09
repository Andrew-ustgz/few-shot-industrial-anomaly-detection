"""Build report SVGs from saved results; never runs models or changes metrics."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent / 'project2_experiments'
EXT = EXP / 'results/extension_20261207'
OUT = ROOT / 'figures'
METHODS = ['template', 'sketch', 'anomalydino']
NAMES = {'template': 'RGB', 'sketch': 'Sketch', 'anomalydino': 'AnomalyDINO'}
COLORS = {'template': '#6C7A89', 'sketch': '#CC79A7', 'anomalydino': '#0072B2'}
CATS = ['macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4']
SHOTS = [1, 2, 4, 8]
SVG = 'http://www.w3.org/2000/svg'
XLINK = 'http://www.w3.org/1999/xlink'
ET.register_namespace('', SVG)
ET.register_namespace('xlink', XLINK)
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans', 'sans-serif'], 'font.size': 10,
                     'svg.fonttype': 'none', 'svg.hashsalt': 'project2-material-20261208',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'legend.frameon': False,
                     'savefig.facecolor': 'white', 'axes.labelcolor': '#263445',
                     'text.color': '#263445', 'xtick.color': '#455468', 'ytick.color': '#455468'})


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def provenance(title, sources, note):
    return {'title': title, 'note': note, 'source_root': 'project/ (workspace-relative)', 'sources': [
        {'path': str(p.relative_to(ROOT.parent)).replace('\\', '/'),
         'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]}


def save(fig, name, title, sources, note):
    fig.savefig(OUT/name, format='svg', bbox_inches='tight', metadata={
        'Title': title, 'Date': None, 'Creator': 'Project 2 material builder',
        'Description': json.dumps(provenance(title, sources, note), ensure_ascii=False)})
    plt.close(fig)


def element(parent, tag, **attrs):
    return ET.SubElement(parent, '{'+SVG+'}'+tag, {k.replace('_', '-'): str(v) for k,v in attrs.items()})


def document(width, height, title, sources, note):
    root = ET.Element('{'+SVG+'}svg', {'width': str(width), 'height': str(height),
                                      'viewBox': f'0 0 {width} {height}'})
    element(root, 'title').text = title
    element(root, 'metadata').text = json.dumps(provenance(title, sources, note), ensure_ascii=False)
    element(root, 'rect', x=0, y=0, width=width, height=height, fill='white')
    return root


def text(parent, x, y, value, size=20, fill='#263445', anchor='start', weight='normal'):
    element(parent, 'text', x=x, y=y, fill=fill, font_size=size, text_anchor=anchor,
            font_family='DejaVu Sans, Arial, sans-serif', font_weight=weight).text = value


def box(root, x, y, width, height, lines, color='#6C7A89', fill='#F7F9FC'):
    element(root, 'rect', x=x, y=y, width=width, height=height, rx=9, fill=fill, stroke=color, stroke_width=1.8)
    for i,line in enumerate(lines):
        text(root, x+width/2, y+35+i*32, line, size=20 if i==0 else 17,
             anchor='middle', weight='bold' if i==0 else 'normal')


def pipeline():
    title = 'Few-shot anomaly detection: three representations, shared evaluation'
    root = document(1400, 860, title, [EXP/'frozen_protocol.json', EXP/'provenance/sketch_protocol.json',
                                     EXT/'metadata/protocol.json'], 'Schematic only. Calibration never enters the reference bank.')
    defs = element(root, 'defs')
    marker = element(defs, 'marker', id='arrow', markerWidth=10, markerHeight=10, refX=8, refY=4,
                     orient='auto', markerUnits='strokeWidth')
    element(marker, 'path', d='M0,0 L8,4 L0,8 Z', fill='#778698')
    def arrow(x1,y1,x2,y2):
        element(root, 'line', x1=x1,y1=y1,x2=x2,y2=y2,stroke='#778698',stroke_width=2,marker_end='url(#arrow)')
    text(root, 700, 45, title, 26, anchor='middle', weight='bold')
    box(root,80,90,1240,92,['Input: k normal reference images + query image',
        'Shared category, reference selection and short-edge-448 image geometry'])
    branches = [
        (80,'template',['RGB template difference','RGB values in [0, 1]','One nearest whole-image template',
                        'Absolute RGB difference + blur','Top 1% input-pixel mean']),
        (500,'sketch',['Sketch edge comparison','Gray + Gaussian blur + Canny','One nearest whole-image edge map',
                      'Absolute edge difference + blur','Top 1% input-pixel mean']),
        (920,'anomalydino',['Official AnomalyDINO','Frozen DINOv2 ViT-S/14 features','8 reference rotations; local kNN',
                          'Query PCA mask; normalized L2 / 2','Top 1% patch-distance mean'])]
    for x,method,lines in branches:
        arrow(x+200,182,x+200,235)
        box(root,x,235,400,205,lines,COLORS[method])
        arrow(x+200,440,x+200,490)
    box(root,80,490,1240,94,['Per method: anomaly map A(x) and raw image score s(x)',
        'Native map: RGB / Sketch bilinear resize; DINO official resize + Gaussian smoothing'])
    arrow(260,584,260,640);arrow(700,584,700,640);arrow(1140,584,1140,640)
    box(root,80,640,360,130,['Ranking evaluation','Image AUROC: raw image scores','Pixel AUROC: every native pixel'])
    box(root,520,640,360,130,['Normal calibration scores','20 images (Course) / 100 (Extension)','Per-method threshold'])
    box(root,960,640,360,130,['Operational decision','NG iff score > threshold','Report FPR and FNR'])
    arrow(880,705,960,705)
    text(root,700,815,'Calibration images are held out from references and are scored by the same method.',18,anchor='middle')
    ET.ElementTree(root).write(OUT/'fig01_method_pipeline.svg',encoding='utf-8',xml_declaration=True)


def course_data():
    data = {}
    for r in read(EXP/'tables/shot_summary.json'):
        data[r['method'],r['shot']] = dict(image_auroc_mean=r['image_auroc_mean'],
            image_auroc_std=r['image_auroc_std_ddof1'],pixel_auroc_mean=r['pixel_auroc_mean'],pixel_auroc_std=r['pixel_auroc_std_ddof1'])
    with (EXP/'tables/sketch_shot_summary.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['method']=='sketch':
                data['sketch',int(r['shot'])] = dict(image_auroc_mean=float(r['image_auroc_mean_across_seeds']),
                    image_auroc_std=float(r['image_auroc_seed_sd_ddof1']),pixel_auroc_mean=float(r['pixel_auroc_mean_across_seeds']),
                    pixel_auroc_std=float(r['pixel_auroc_seed_sd_ddof1']))
    assert len(data)==12
    return data


def curves(data, cohort, count, filename, sources):
    fig, axes = plt.subplots(1,2,figsize=(10.8,4.5),sharey=True)
    for ax,metric,title in zip(axes,['image','pixel'],['Image ranking','Pixel ranking']):
        for method,marker in zip(METHODS,['s','^','o']):
            values=[data[method,k] for k in SHOTS]
            ax.errorbar(SHOTS,[r[metric+'_auroc_mean']*100 for r in values],
                yerr=[r[metric+'_auroc_std']*100 for r in values],label=NAMES[method],color=COLORS[method],
                marker=marker,linewidth=2,markersize=5,capsize=3)
        ax.set_xscale('log',base=2);ax.set_xticks(SHOTS,labels=[str(k) for k in SHOTS]);ax.set_xlim(.88,9)
        ax.set_ylim(0,104);ax.set_xlabel('Normal reference images (k)');ax.set_title(title)
        ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('AUROC (%)')
    fig.suptitle(f'{cohort} cohort | {count} reference settings',fontsize=14,fontweight='bold')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.01))
    fig.tight_layout(rect=(0,.09,1,.93))
    save(fig,filename,f'{cohort}: reference budget and AUROC',sources,
         f'{cohort} only; category-equal mean; error bars are sample SD of {count} seed-level six-category means, not CI.')


def paired(summary):
    selected={r['category']:r for r in summary['paired_category'] if r['shot']==8}
    assert set(selected)==set(CATS)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),sharey=True)
    y=np.arange(6)
    for ax,key,title in zip(axes,['image','pixel'],['Image AUROC difference','Pixel AUROC difference']):
        values=[selected[c][key+'_auroc_mean']*100 for c in CATS]
        sd=[selected[c][key+'_auroc_std']*100 for c in CATS]
        ax.barh(y,values,xerr=sd,color=COLORS['sketch'],height=.57,capsize=3,error_kw={'elinewidth':1})
        ax.axvline(0,color='#48576A',lw=1);ax.set_title(title);ax.set_xlabel('Sketch minus RGB (percentage points)')
        ax.set_yticks(y,labels=CATS);ax.grid(axis='x',alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle('Extension cohort | 8-shot paired comparisons',fontsize=14,fontweight='bold')
    fig.tight_layout(rect=(0,0,1,.92))
    save(fig,'fig04_extension_paired_deltas.svg','Extension: paired Sketch minus RGB',
         [EXT/'summary.json',EXT/'paired_category.csv'],'8-shot; per-category paired means and sample SD over 10 reference draws; no significance claim.')


def operating_errors(summary):
    macro={r['method']:r for r in summary['macro'] if r['shot']==8}
    data={r['category']:r for r in summary['per_category'] if r['method']=='anomalydino' and r['shot']==8}
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8),gridspec_kw={'width_ratios':[1,1.35]})
    green,orange='#009E73','#D55E00';x=np.arange(3);y=np.arange(6)
    for offset,key,label,color in [(-.18,'false_positive_rate','FPR',green),(.18,'false_negative_rate','FNR',orange)]:
        axes[0].bar(x+offset,[macro[m][key+'_mean']*100 for m in METHODS],width=.34,
                    yerr=[macro[m][key+'_std']*100 for m in METHODS],label=label,color=color,capsize=3)
        axes[1].barh(y+offset,[data[c][key+'_mean']*100 for c in CATS],height=.34,label=label,color=color)
    axes[0].set_xticks(x,labels=['RGB','Sketch','AnomalyDINO']);axes[0].set_ylim(0,105)
    axes[0].set_ylabel('Error rate (%)');axes[0].set_title('Category-equal means and seed SD');axes[0].legend()
    axes[1].set_yticks(y,labels=CATS);axes[1].invert_yaxis();axes[1].set_xlim(0,105)
    axes[1].set_xlabel('Error rate (%)');axes[1].set_title('AnomalyDINO category means')
    axes[0].grid(axis='y',alpha=.15);axes[1].grid(axis='x',alpha=.15)
    fig.suptitle('Extension | 8-shot | threshold: 96th of 100 normal calibration scores',fontsize=13,fontweight='bold')
    fig.tight_layout(rect=(0,0,1,.91))
    save(fig,'fig05_extension_operating_errors.svg','Extension: FPR and FNR',
         [EXT/'summary.json',EXT/'macro.csv',EXT/'per_category.csv'],'Strict score > threshold; FPR denominator normal test images, FNR denominator anomalous test images; 10 reference draws.')


def score_gap(summary):
    rows={r['category']:r for r in summary['per_category'] if r['method']=='anomalydino' and r['shot']==8}
    fig,ax=plt.subplots(figsize=(8.3,5.2))
    offsets={'macaroni1':(3,16),'macaroni2':(-80,12),'pcb1':(-75,-20),'pcb2':(-20,12),'pcb3':(12,8),'pcb4':(12,-18)}
    for c in CATS:
        r=rows[c];x=r['pixel_auroc_mean']*100;y=r['false_negative_rate_mean']*100
        ax.scatter(x,y,s=90 if c=='macaroni2' else 60,color='#D55E00' if c=='macaroni2' else COLORS['anomalydino'],zorder=3)
        ax.annotate(c,(x,y),xytext=offsets[c],textcoords='offset points',fontsize=10,
                    arrowprops={'arrowstyle':'-','color':'#A2ACB8','lw':.8})
    ax.set_xlim(95,100.3);ax.set_ylim(0,100);ax.set_xlabel('Pixel AUROC (%)');ax.set_ylabel('Image false negative rate (%)')
    ax.set_title('High pixel AUROC can coexist with many image misses',pad=17)
    ax.grid(alpha=.18)
    fig.text(.5,.015,'Extension | AnomalyDINO | 8-shot | each point: one category mean over 10 reference draws',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1))
    save(fig,'fig06_pixel_auc_vs_miss_rate.svg','Extension: pixel ranking versus image misses',
         [EXT/'per_category.csv'],'No causal inference; Pixel AUROC is a ranking metric, FNR uses the fixed normal calibration threshold.')


def runtime():
    costs=read(EXT/'costs.json');assert len(costs)==18 and all(r['caches_disabled'] for r in costs)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.7));x=np.arange(3)
    for ax,key,scale,title,ylabel,fmt in [
        (axes[0],'full_inference_mean_seconds',1000,'Full image inference','Milliseconds / image','{:.1f}'),
        (axes[1],'uncached_bank_seconds',1,'Reference bank construction','Seconds / category','{:.3f}')]:
        means=[]
        highest=max(r[key]*scale for r in costs)
        for i,m in enumerate(METHODS):
            values=np.array([r[key]*scale for r in costs if r['method']==m]);assert len(values)==6
            means.append(float(values.mean()))
            ax.bar(i,means[-1],width=.58,color=COLORS[m],alpha=.85)
            ax.scatter(np.linspace(i-.14,i+.14,6),values,s=16,color='#263445',alpha=.6,zorder=3)
            inside=key=='full_inference_mean_seconds' or means[-1]>.2
            label_y=means[-1]*.52 if inside else means[-1]+highest*.08
            ax.text(i,label_y,fmt.format(means[-1]),ha='center',va='center',fontsize=10,
                    color='white' if inside else '#263445',fontweight='bold')
        ax.set_ylim(0,highest*1.26)
        ax.set_xticks(x,labels=['RGB\nCPU','Sketch\nCPU','AnomalyDINO\nGPU + CPU'])
        ax.set_ylabel(ylabel);ax.set_title(title);ax.grid(axis='y',alpha=.15)
    fig.suptitle('Extension | 1-shot, seed 0 | application caches disabled',fontsize=13,fontweight='bold')
    fig.text(.5,.015,'Bars: category-equal means; dots: six category measurements. Inference excludes map writing and AUROC.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.92))
    save(fig,'fig07_extension_runtime.svg','Extension: uncached inference and bank cost',
         [EXT/'costs.json'],'Batch 1, same RTX A6000 host; CPU RGB/Sketch and GPU feature/retrieval DINO; bank and inference kept separate; dots are class variation, not repeated benchmarks.')


def sensitivity(summary):
    rows={(r['method'],r['category'],r['shot']):r for r in summary['per_category']}
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharey=True);x=np.arange(6)
    for ax,k in zip(axes,[1,8]):
        for i,m in enumerate(METHODS):
            ax.bar(x+(i-1)*.24,[rows[m,c,k]['image_auroc_std']*100 for c in CATS],width=.22,color=COLORS[m],label=NAMES[m])
        ax.set_xticks(x,labels=CATS,rotation=25);ax.set_title(f'{k}-shot');ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Image AUROC SD (percentage points)')
    fig.suptitle('Extension | sensitivity to normal reference selection',fontsize=13,fontweight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.005))
    fig.tight_layout(rect=(0,.1,1,.92))
    save(fig,'fig08_reference_sensitivity.svg','Extension: class-specific reference sensitivity',
         [EXT/'per_category.csv'],'Class-specific sample SD across 10 reference draws; not confidence intervals or macro SD.')


def embed_cases(filename, paths, title, sources):
    width=1900;pad=35;top=95;cursor=top;items=[]
    for path in paths:
        with Image.open(path) as im:w,h=im.size
        height=(width-2*pad)*h/w
        items.append((path,cursor,height));cursor+=height+28
    root=document(width,round(cursor+45),title,sources,'SVG container with embedded original raster case panels, not raster-to-vector tracing. Course cohort only; original labels and color scales preserved.')
    text(root,width/2,40,title,25,anchor='middle',weight='bold')
    text(root,width/2,72,'Course cohort | 1-shot, seed 0 | original images, masks and saved predictions',18,anchor='middle')
    for path,y,height in items:
        im=element(root,'image',x=pad,y=y,width=width-2*pad,height=height,preserveAspectRatio='xMidYMid meet')
        im.set('{'+XLINK+'}href','data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode())
    text(root,width/2,cursor+12,'Photographs and heatmaps remain raster content; statistical and pipeline figures are vector graphics.',17,anchor='middle')
    ET.ElementTree(root).write(OUT/filename,encoding='utf-8',xml_declaration=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary=read(EXT/'summary.json')
    assert len(summary['macro'])==12 and len(summary['per_category'])==72 and len(summary['paired_category'])==24
    assert read(EXT/'all_complete.json')['settings']==720
    pipeline()
    curves(course_data(),'Course',3,'fig02_course_reference_curves.svg',
           [EXP/'tables/shot_summary.json',EXP/'tables/sketch_shot_summary.csv'])
    curves({(r['method'],r['shot']):r for r in summary['macro']},'Extension',10,'fig03_extension_reference_curves.svg',[EXT/'macro.csv'])
    paired(summary);operating_errors(summary);score_gap(summary);runtime();sensitivity(summary)
    cases=read(EXP/'tables/visualization_selection.json')['cases'];assert len(cases)==5
    panels=[EXP/r['figure'] for r in cases]
    embed_cases('fig09_course_qualitative_cases.svg',panels,'RGB and AnomalyDINO: five real course cases',
                [EXP/'tables/visualization_selection.json']+panels)
    panel=EXP/'figures/sketch_cases/sketch_vs_rgb_cases.png'
    embed_cases('fig10_course_sketch_cases.svg',[panel],'Sketch and RGB: five real course cases',
                [EXP/'figures/sketch_cases/selection.json',panel])
    paths=sorted(OUT.glob('*.svg'));assert len(paths)==10
    assert all(p.suffix=='.svg' for p in OUT.iterdir())
    for path in paths:assert ET.parse(path).getroot().tag=='{'+SVG+'}svg'
    print('Built and parsed 10 SVG figures; source experiment files were read only.')


if __name__=='__main__':
    main()
