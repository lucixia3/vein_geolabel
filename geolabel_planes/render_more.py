# -*- coding: utf-8 -*-
"""Mas ejemplos: predice y renderiza (todas las clases) casos NUEVOS sin ground-truth (modelo v2)."""
import os, importlib.util
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # raiz del repo (datos en segments/)
FIGDIR = os.path.join(HERE, 'figuras_geolabel', 'nuevos_casos')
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

# casos nuevos (sin GT) del listado auto-labelizado
todo = [x.strip() for x in open(os.path.join(HERE, '_todo_ids.txt')) if x.strip()]
todo = [c for c in todo if c not in ('0010', '0080')]   # descartar inputs incompletos
todo = todo[:12]                                        # 12 ejemplos nuevos
print("casos a renderizar:", todo, flush=True)


def _sub(idx, n=2800):
    return idx[np.random.choice(len(idx), n, replace=False)] if len(idx) > n else idx


def draw(ax, vol, aff, title):
    for c in range(1, 10):
        i = np.argwhere(vol == c)
        if len(i) == 0:
            continue
        w = nib.affines.apply_affine(aff, _sub(i))
        ax.scatter(w[:, 0], w[:, 1], w[:, 2], c=COL[c], s=3, alpha=0.75, edgecolors='none')
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=18, azim=-70)


for cid in todo:
    img = nib.load(f"{ROOT}/segments/{cid}.nii.gz"); aff = img.affine
    vin = np.asanyarray(img.dataobj)
    pred = gl.predict_volume(clf, vin, aff)
    allw = nib.affines.apply_affine(aff, np.argwhere(pred > 0))
    print(f"{cid}: prediccion lista", flush=True)

    fig = plt.figure(figsize=(13, 6))
    fig.suptitle(f'New case {cid} - predicted labels (model v2)', fontsize=14, fontweight='bold')
    # dos vistas del mismo resultado
    ax1 = fig.add_subplot(1, 2, 1, projection='3d'); draw(ax1, pred, aff, 'View A (postero-lateral)')
    ax2 = fig.add_subplot(1, 2, 2, projection='3d'); draw(ax2, pred, aff, 'View B (top)')
    ax2.view_init(elev=70, azim=-90)
    for ax in (ax1, ax2):
        if len(allw):
            ax.set_box_aspect((np.ptp(allw[:, 0]), np.ptp(allw[:, 1]), np.ptp(allw[:, 2])))
    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=COL[c], markersize=8,
                      label=f'{c}. {NAMES[c]}') for c in range(1, 10)]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    out = os.path.join(FIGDIR, f'new_{cid}.png')
    fig.savefig(out, dpi=190); plt.close(fig)
    print("guardado", out, flush=True)

print("DONE", flush=True)
