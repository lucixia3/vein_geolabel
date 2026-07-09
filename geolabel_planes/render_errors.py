# -*- coding: utf-8 -*-
"""Renderiza capturas 3D de los peores casos/clases: GT vs Prediccion vs mapa de error."""
import os, importlib.util
import numpy as np
import nibabel as nib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # raiz del repo (datos en segments/)
FIGDIR = os.path.join(HERE, 'figuras_geolabel', 'errores')
os.makedirs(FIGDIR, exist_ok=True)
spec = importlib.util.spec_from_file_location("gl", os.path.join(HERE, "geolabel.py"))
gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
import joblib
clf = joblib.load(gl.MODEL_PATH)['clf']

NAMES = {1: 'Vein of Galen', 2: 'Straight sinus', 3: 'Internal cerebral vein',
         4: 'Basal vein of Rosenthal', 5: 'Superior sagittal sinus',
         6: 'Transverse-sigmoid sinus (R)', 7: 'Transverse-sigmoid sinus (L)',
         8: 'Cortical veins (R)', 9: 'Cortical veins (L)'}

# elegir el peor caso (min Dice) para cada clase debil
df = pd.read_excel(os.path.join(HERE, 'geolabel_metrics.xlsx'), sheet_name='per_case_class')
targets = []
for c in [4, 8, 9]:
    sub = df[df['class'] == c].sort_values('Dice')
    if len(sub):
        r = sub.iloc[0]
        targets.append((str(r['case']).zfill(4), int(c), float(r['Dice']), float(r['HD95_mm'])))
print("Targets (peor caso por clase):", targets, flush=True)

pred_cache = {}
def get_pred(cid):
    if cid not in pred_cache:
        img = nib.load(f"{ROOT}/segments/{cid}.nii.gz")
        pred_cache[cid] = (gl.predict_volume(clf, np.asanyarray(img.dataobj), img.affine), img.affine)
        print(f"{cid}: prediccion lista", flush=True)
    return pred_cache[cid]


def _sub(pts, n=6000):
    if len(pts) > n:
        return pts[np.random.choice(len(pts), n, replace=False)]
    return pts


def scatter(ax, w, color, s=3, a=0.7, label=None):
    if len(w):
        ax.scatter(w[:, 0], w[:, 1], w[:, 2], c=color, s=s, alpha=a, edgecolors='none', label=label)


for cid, c, dice, hd95 in targets:
    pred, aff = get_pred(cid)
    gt = np.asanyarray(nib.load(f"{ROOT}/segments_labellized_cleaned/{cid}_labeled.nii.gz").dataobj)
    def W(mask):
        return nib.affines.apply_affine(aff, np.argwhere(mask))
    ctx = W((gt > 0) | (pred > 0))          # contexto: todo el arbol venoso
    a_gt = gt == c; b_pr = pred == c
    tp = W(a_gt & b_pr); fn = W(a_gt & ~b_pr); fp = W(~a_gt & b_pr)
    ctxs = _sub(ctx, 9000)

    fig = plt.figure(figsize=(16, 5.6))
    fig.suptitle(f'Case {cid} - class {c}: {NAMES[c]}  (Dice={dice:.2f}, HD95={hd95:.1f} mm)',
                 fontsize=14, fontweight='bold')
    views = [('Ground truth', [('#d0d0d0', ctxs, 2, 0.25), ('#1f77b4', _sub(W(a_gt)), 4, 0.9)]),
             ('Prediction', [('#d0d0d0', ctxs, 2, 0.25), ('#ff7f0e', _sub(W(b_pr)), 4, 0.9)]),
             ('Error map', [('#d0d0d0', ctxs, 2, 0.15),
                            ('#2ca02c', _sub(tp), 4, 0.8), ('#1f77b4', _sub(fn), 5, 0.95),
                            ('#d62728', _sub(fp), 5, 0.95)])]
    for i, (title, layers) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection='3d')
        for col, pts, s, al in layers:
            scatter(ax, pts, col, s=s, a=al)
        ax.set_title(title, fontsize=12)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=18, azim=-70)
        if len(ctx):
            ax.set_box_aspect((np.ptp(ctx[:, 0]), np.ptp(ctx[:, 1]), np.ptp(ctx[:, 2])))
    # leyenda del mapa de error
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c_, markersize=9, label=l_)
           for c_, l_ in [('#2ca02c', 'Correct (TP)'), ('#1f77b4', 'Missed (FN)'), ('#d62728', 'Extra (FP)')]]
    fig.legend(handles=leg, loc='lower center', ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out = os.path.join(FIGDIR, f'error_{cid}_class{c}.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print("guardado", out, flush=True)

print("DONE", flush=True)
