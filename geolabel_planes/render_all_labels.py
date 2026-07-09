# -*- coding: utf-8 -*-
"""Renderiza GT vs Prediccion (TODAS las clases juntas) + mapa de acierto, por caso de test."""
import os, json, importlib.util
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # raiz del repo (datos en segments/)
FIGDIR = os.path.join(HERE, 'figuras_geolabel', 'todos_labels')
os.makedirs(FIGDIR, exist_ok=True)
spec = importlib.util.spec_from_file_location("gl", os.path.join(HERE, "geolabel.py"))
gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
import joblib
clf = joblib.load(gl.MODEL_PATH)['clf']

NAMES = {1: 'Vein of Galen', 2: 'Straight sinus', 3: 'Internal cerebral vein',
         4: 'Basal vein of Rosenthal', 5: 'Superior sagittal sinus',
         6: 'Transverse-sigmoid (R)', 7: 'Transverse-sigmoid (L)',
         8: 'Cortical veins (R)', 9: 'Cortical veins (L)'}
COL = {1: '#e6194B', 2: '#3cb44b', 3: '#ffe119', 4: '#4363d8', 5: '#f58231',
       6: '#911eb4', 7: '#42d4f4', 8: '#f032e6', 9: '#9A6324'}

test_ids = json.load(open(os.path.join(HERE, 'geolabel_metrics.json')))['test_ids']


def _sub(idx, n=2500):
    return idx[np.random.choice(len(idx), n, replace=False)] if len(idx) > n else idx


def draw_labels(ax, vol, aff, title):
    for c in range(1, 10):
        idx = np.argwhere(vol == c)
        if len(idx) == 0:
            continue
        w = nib.affines.apply_affine(aff, _sub(idx))
        ax.scatter(w[:, 0], w[:, 1], w[:, 2], c=COL[c], s=3, alpha=0.75, edgecolors='none')
    ax.set_title(title, fontsize=12)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=18, azim=-70)


for cid in test_ids:
    img = nib.load(f"{ROOT}/segments/{cid}.nii.gz"); aff = img.affine
    vin = np.asanyarray(img.dataobj)
    pred = gl.predict_volume(clf, vin, aff)
    gt = np.asanyarray(nib.load(f"{ROOT}/segments_labellized_cleaned/{cid}_labeled.nii.gz").dataobj)
    print(f"{cid}: prediccion lista", flush=True)

    ves = (gt > 0) | (pred > 0)
    allw = nib.affines.apply_affine(aff, np.argwhere(ves))
    correct = (gt == pred) & (gt > 0)
    wrong = (gt != pred) & ves
    dice = float(np.mean([(2*((gt == c) & (pred == c)).sum()) /
                          max(1, (gt == c).sum() + (pred == c).sum())
                          for c in range(1, 10) if ((gt == c).sum() + (pred == c).sum()) > 0]))

    fig = plt.figure(figsize=(17, 6))
    fig.suptitle(f'Case {cid}  -  all vein labels  (mean Dice = {dice:.2f})',
                 fontsize=14, fontweight='bold')
    ax1 = fig.add_subplot(1, 3, 1, projection='3d'); draw_labels(ax1, gt, aff, 'Ground truth')
    ax2 = fig.add_subplot(1, 3, 2, projection='3d'); draw_labels(ax2, pred, aff, 'Prediction')
    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    wc = nib.affines.apply_affine(aff, _sub(np.argwhere(correct), 6000))
    ww = nib.affines.apply_affine(aff, _sub(np.argwhere(wrong), 6000))
    ax3.scatter(wc[:, 0], wc[:, 1], wc[:, 2], c='#2ca02c', s=3, alpha=0.5, edgecolors='none')
    ax3.scatter(ww[:, 0], ww[:, 1], ww[:, 2], c='#d62728', s=4, alpha=0.9, edgecolors='none')
    ax3.set_title('Agreement (green=correct, red=wrong)', fontsize=12)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([]); ax3.view_init(elev=18, azim=-70)
    for ax in (ax1, ax2, ax3):
        ax.set_box_aspect((np.ptp(allw[:, 0]), np.ptp(allw[:, 1]), np.ptp(allw[:, 2])))

    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=COL[c], markersize=8,
                      label=f'{c}. {NAMES[c]}') for c in range(1, 10)]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    out = os.path.join(FIGDIR, f'all_{cid}.png')
    fig.savefig(out, dpi=190); plt.close(fig)
    print("guardado", out, flush=True)

print("DONE", flush=True)
