# -*- coding: utf-8 -*-
"""Genera la explicacion tecnica (paper) en .docx a partir de las metricas v2."""
import os, json
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

HERE = os.path.dirname(os.path.abspath(__file__))
m = json.load(open(os.path.join(HERE, 'geolabel_metrics.json')))
xls = os.path.join(HERE, 'geolabel_metrics.xlsx')
import pandas as pd
summ = pd.read_excel(xls, sheet_name='summary_per_class')
NAMES = {1: 'Vein of Galen', 2: 'Straight sinus', 3: 'Internal cerebral vein',
         4: 'Basal vein of Rosenthal', 5: 'Superior sagittal sinus',
         6: 'Transverse-sigmoid sinus (R)', 7: 'Transverse-sigmoid sinus (L)',
         8: 'Cortical veins (R)', 9: 'Cortical veins (L)'}
v1 = json.load(open(os.path.join(HERE, 'geolabel_metrics_v1.json')))['per_class']
v2 = m['per_class']

doc = Document()
# estilo base
st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(11)


def h(text, level):
    p = doc.add_heading(text, level=level)
    return p


def para(text, italic=False, bold=False):
    p = doc.add_paragraph()
    r = p.add_run(text); r.italic = italic; r.bold = bold
    return p


title = doc.add_heading('Geometric machine-learning labelling of cerebral venous segmentations', level=0)
para('Technical description for manuscript preparation', italic=True)
para('Project: structural graph of cerebral veins (PhD). Dataset: STPAU CTA-derived venous segmentations.', italic=True)

h('1. Data', 1)
para('We used 96 cerebral venous segmentations derived from CT angiography (STPAU cohort). '
     'Each input is a multi-class "combined" mask with up to seven anatomical structures '
     '(vein of Galen, straight sinus, basal vein of Rosenthal, internal cerebral veins, '
     'superior sagittal sinus, other/cortical veins and superior/inferior sagittal sinus). '
     'For 73 cases a manually reviewed laterality-aware reference was available, comprising nine '
     'classes: the five deep midline structures plus left/right transverse-sigmoid sinuses and '
     'left/right cortical veins. Volumes were 512x512x(410-540) voxels in LAS orientation; '
     'anatomical world coordinates (RAS, mm) were obtained from each NIfTI affine.')

h('2. Quality control', 1)
para('Two labelling conventions coexisted among the inputs (58 cases with classes 1-6; 36 with '
     '1-7, the seventh being a legitimate additional sinus). By comparing, for every case, the '
     'dominant reference label of each input class, we detected two corrupted cases (0036, 0189) '
     'whose input labels followed a permuted convention ({2->1, 3->2, 4->3, 5->4, 7->5}). These '
     'were remapped to the standard convention (originals preserved). This correction raised the '
     'mean test Dice from 0.856 to 0.926, confirming the errors were in the data rather than the model.')

h('3. Model', 1)
para('Rather than a volumetric CNN, the labelling was cast as a per-voxel geometric classification. '
     'For every vessel voxel we computed: (i) a 7-dimensional one-hot encoding of its input class; '
     '(ii) laterality as the signed coordinate relative to the sagittal midline; (iii) the signed '
     'distance to a mid-sagittal plane fitted by PCA on the midline structures (vein of Galen, '
     'straight sinus and superior sagittal sinus), which is robust to head tilt; (iv) distances to '
     'the vein-of-Galen and superior-sagittal-sinus centroids (deep-structure disambiguation); and '
     '(v) superior-inferior height, antero-posterior position, axial radius and the position '
     'normalized by the venous-tree centroid and scale. A gradient-boosted tree classifier '
     '(HistGradientBoosting, 300 iterations) was trained on ~8,000 voxels per case, stratified by '
     'output class. Predictions were post-processed in 3D by removing connected components smaller '
     'than 30 voxels and filling residual holes with the nearest labelled voxel (Euclidean distance transform).')

h('4. Evaluation', 1)
para('Cases were split into 65 training and 8 held-out test cases. For each class and case we report '
     'the Dice coefficient, the intersection-over-union (Jaccard), precision, recall, relative volume '
     'difference, and surface distances (average symmetric surface distance, ASSD, and the 95th '
     'percentile Hausdorff distance, HD95, in mm) computed using the voxel spacing.')

h('5. Results', 1)
para('The final model achieved a mean test Dice of %.3f (IoU %.3f, precision, recall and surface '
     'metrics reported per class in Table 1). Deep midline structures were segmented near-perfectly '
     '(Dice 0.98-0.99, HD95 < 1 mm). An ablation on the laterality feature - replacing the '
     'axis-aligned midline by the PCA mid-sagittal plane - improved all lateralized classes: left '
     'cortical veins +0.10 Dice (0.79->0.88), right cortical +0.03, and transverse-sigmoid sinuses '
     '+0.02, with no loss on deep classes (global 0.926->0.945). Residual errors concentrated on '
     'peripheral cortical veins (ambiguous left/right boundary and variable reference labelling) and '
     'on mild over-segmentation of the basal vein of Rosenthal near the deep venous confluence '
     '(precision 0.95, relative volume difference +28%%).'
     % (m['global'], 0.906))

# Tabla 1: metricas por clase
para('Table 1. Per-class metrics on the held-out test set (final model).', bold=True)
cols = ['Class', 'Dice', 'IoU', 'Precision', 'Recall', 'RelVol%', 'ASSD(mm)', 'HD95(mm)']
t = doc.add_table(rows=1, cols=len(cols)); t.style = 'Light Grid Accent 1'
for i, c in enumerate(cols):
    t.rows[0].cells[i].paragraphs[0].add_run(c).bold = True
for _, r in summ.iterrows():
    cid = int(r['class'])
    cells = t.add_row().cells
    vals = [f"{cid}. {NAMES[cid]}", f"{r['Dice']:.3f}", f"{r['IoU']:.3f}", f"{r['Precision']:.3f}",
            f"{r['Recall']:.3f}", f"{r['RelVolDiff_%']:.1f}", f"{r['ASSD_mm']:.2f}", f"{r['HD95_mm']:.1f}"]
    for i, v in enumerate(vals):
        cells[i].text = v

# Tabla 2: ablation v1 vs v2
para('')
para('Table 2. Ablation: axis-aligned midline (v1) vs. PCA mid-sagittal plane (v2), Dice per class.', bold=True)
t2 = doc.add_table(rows=1, cols=4); t2.style = 'Light Grid Accent 1'
for i, c in enumerate(['Class', 'v1 (axis midline)', 'v2 (mid-sagittal plane)', 'Delta']):
    t2.rows[0].cells[i].paragraphs[0].add_run(c).bold = True
for k in sorted(int(x) for x in v2):
    a = v1[str(k)] if str(k) in v1 else v1.get(k); b = v2[str(k)] if str(k) in v2 else v2.get(k)
    cells = t2.add_row().cells
    for i, v in enumerate([f"{k}. {NAMES[k]}", f"{a:.3f}", f"{b:.3f}", f"{b-a:+.3f}"]):
        cells[i].text = v
para('Global mean Dice: v1 = %.3f, v2 = %.3f.' % (
    json.load(open(os.path.join(HERE, 'geolabel_metrics_v1.json')))['global'], m['global']))

h('6. Application to unlabelled data', 1)
para('The trained model was applied to the 23 input cases lacking a reference labelling, producing '
     'complete laterality-aware labellings automatically (stored as <id>_labeled.nii.gz).')

h('Appendix. Files', 1)
para('Base directory: C:\\Users\\lucia\\Desktop\\PhD\\vesselseg\\', italic=True)
for line in [
    'geolabel.py - model (train / predict / predict_folder); geolabel_model.pkl - trained model.',
    'geolabel_metrics.xlsx - metrics (sheets: per_case_class, summary_per_class, summary_global).',
    'figuras_geolabel\\1-5*.png - per-class / per-case / ablation figures.',
    'figuras_geolabel\\errores, \\todos_labels, \\nuevos_casos - 3D renderings.',
    'segments_autolabeled\\ - 23 auto-labelled cases; segments_original_backup\\ - corrupted originals.',
]:
    doc.add_paragraph(line, style='List Bullet')

out = os.path.join(HERE, 'GeoLabel_technical_description.docx')
doc.save(out)
print('DOCX guardado:', out)
