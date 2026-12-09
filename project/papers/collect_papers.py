"""Download the curated Project 2 reading set and record PDF provenance."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from html import unescape
import csv
import hashlib
import json
import re
import shutil
import requests
import pymupdf as fitz

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'project2_resources'
DATE = '2026-11-13'
# Filename, arXiv ID, group, relevance. The two AnomalyDINO files are one paper.
ROWS = [
('01_AnomalyDINO_full_with_appendices.pdf','2405.14529','核心','当前官方基线；优先读第3节及附录B.2，核对评分、参考覆盖和随机种子分析。'),
('01_AnomalyDINO_WACV2025.pdf','2405.14529','核心','会议版，便于课程引用；附录阅读使用完整版。'),
('02_PatchCore_CVPR2022.pdf','2106.08265','核心','记忆库、coreset压缩和邻域重加权；评分改进需要先排查与此方法的重合。'),
('03_DINOv2_2024.pdf','2304.07193','核心','冻结视觉骨干与patch特征的来源。'),
('04_SPot_the_Difference_ECCV2022.pdf','2207.14315','数据','VisA数据论文，核对数据组成与实验划分。'),
('05_MVTec_AD_CVPR2019.pdf','','课程相关工作','课程要求覆盖的数据集论文；当前实验仍只使用VisA六类。'),
('06_PaDiM_arXiv2020.pdf','2011.08785','课程相关工作','预训练patch特征的高斯分布建模；原论文arXiv版本为2020，会议论文集为2021。'),
('07_DRAEM_ICCV2021.pdf','2108.07610','课程相关工作','合成异常、重建与判别联合建模；涉及训练，设定区别于冻结特征少样本方法。'),
('08_CutPaste_CVPR2021.pdf','2104.04015','课程相关工作','合成异常与自监督表征；用于相关工作和增强思路。'),
('09_AnomalyCLIP_ICLR2024.pdf','2310.18961','课程相关工作','视觉语言零样本方法，使用辅助数据学习提示；不能当作同预算免训练方法直接比较。'),
('10_EfficientAD_WACV2024.pdf','2303.14535','课程相关工作','高效师生模型和全局异常；关注成本报告，训练设定与当前项目有差别。'),
('11_MVTec_AD_2_arXiv2025.pdf','2503.21622','课程相关工作','更复杂工业异常数据与分布变化；仅补充阅读，不自动扩展实验。'),
('12_WinCLIP_CVPR2023.pdf','2303.14814','少样本对照','零样本与少样本视觉语言基线，注意区分WinCLIP与WinCLIP+。'),
('13_PromptAD_CVPR2024.pdf','2404.05231','少样本对照','只用正常样本学习提示的少样本方法；需要提示优化。'),
('14_MuSc_ICLR2024.pdf','2401.16753','评分机制','跨图像互相评分、邻域聚合和重评分；利用未标注测试图像，与当前禁止测试分布拟合的协议不同。'),
('15_UniVAD_CVPR2025.pdf','2412.03342','匹配机制','免训练少样本方法，涉及组件感知patch匹配与组件图建模；模型组成与成本需要单独核对。'),
('16_SubspaceAD_CVPR2026.pdf','2602.23013','近期直接相关','冻结DINOv2特征加PCA子空间重建残差；适合与记忆库距离评分作机制比较。'),
('17_Flownomaly_arXiv2026.pdf','2610.32964','近期预印本','冻结DINOv2特征空间中的正常特征恢复；需要学习速度场，不能归入免训练评分修正。'),
('18_VerdictAD_arXiv2026.pdf','2611.02654','近期预印本','用视觉决策细化已有检测器的图像分数和异常图；检查正常变化误报问题及额外模型依赖。'),
]
MVTEC = 'https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf'

def metadata(arxiv):
    url = f'https://arxiv.org/abs/{arxiv}'
    r = requests.get(url, timeout=40)
    r.raise_for_status()
    def tags(key):
        return [unescape(x) for x in re.findall(r'<meta\s+name="'+key+r'"\s+content="([^"]*)"', r.text)]
    result = {'landing_url':url}
    for key in ['citation_title','citation_author','citation_date','citation_arxiv_id']:
        result[key] = tags(key)
    return result

def collect(row):
    filename, arxiv, group, relevance = row
    dest = ROOT / filename
    record = dict(file=filename, arxiv_id=arxiv, group=group, relevance=relevance,
                  collected_date=DATE, reading_status='downloaded_and_structurally_verified_not_full_read')
    try:
        if arxiv:
            try:
                record.update(metadata(arxiv))
            except requests.RequestException as exc:
                record['metadata_error'] = str(exc)
                record['landing_url'] = f'https://arxiv.org/abs/{arxiv}'
        else:
            record.update(landing_url=MVTEC.replace('/papers/','/html/').replace('.pdf','.html'),
                          citation_title=['MVTec AD -- A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection'],
                          citation_author=['Paul Bergmann','Michael Fauser','David Sattlegger','Carsten Steger'],citation_date=['2019'])
        source_rows = list(csv.DictReader((OLD/'sources.csv').open(encoding='utf-8-sig')))
        old = next((x for x in source_rows if x['file'] == 'papers/'+filename),None)
        if old:
            src = OLD / old['file']
            assert hashlib.sha256(src.read_bytes()).hexdigest() == old['sha256'], filename
            if not dest.exists():
                shutil.copy2(src,dest)
            record.update(source_url=old['url'], acquisition='copied_verified_existing', original_access_date=old['accessed'])
        else:
            url = f'https://arxiv.org/pdf/{arxiv}' if arxiv else MVTEC
            record.update(source_url=url,acquisition='downloaded')
            if not dest.exists():
                r = requests.get(url, timeout=100)
                r.raise_for_status()
                assert r.content.startswith(b'%PDF-'), f'Not a PDF: {url}'
                with fitz.open(stream=r.content,filetype='pdf') as doc:
                    assert doc.page_count > 0 and doc[0].get_text().strip()
                temporary = dest.with_suffix('.pdf.part')
                temporary.write_bytes(r.content)
                temporary.replace(dest)
        data = dest.read_bytes()
        assert data.startswith(b'%PDF-')
        with fitz.open(dest) as doc:
            assert not doc.is_encrypted
            texts = [page.get_text() for page in doc]
            assert texts[0].strip()
            record.update(pages=len(doc), first_page_text=texts[0], pdf_metadata=doc.metadata)
        record.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),status='ok')
    except Exception as exc:
        record.update(status='failed',error=str(exc))
    return record

if __name__ == '__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(collect,ROWS))
    (ROOT/'catalog.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    fields=['file','arxiv_id','group','status','pages','bytes','sha256','source_url','landing_url','acquisition','original_access_date','collected_date','relevance','reading_status','error']
    with (ROOT/'sources.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(records)
    print(json.dumps({'ok':sum(x['status']=='ok' for x in records),'failed':[{k:x.get(k) for k in ['file','error']} for x in records if x['status']!='ok'],'total_bytes':sum(x.get('bytes',0) for x in records)},ensure_ascii=False))
