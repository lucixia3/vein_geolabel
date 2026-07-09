# -*- coding: utf-8 -*-
"""Calcula un conjunto amplio de metricas por caso/clase y las exporta a Excel."""
import os, json, importlib.util
import numpy as np
import nibabel as nib
import pandas as pd
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # raiz del repo (datos en segments/)
spec = importlib.util.spec_from_file_location("gl", os.path.join(HERE, "geolabel.py"))
gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
import joblib
clf = joblib.load(gl.MODEL_PATH)['clf']

NAMES = {1: 'Vein of Galen', 2: 'Straight sinus', 3: 'Internal cerebral vein',
         4: 'Basal vein of Rosenthal', 5: 'Superior sagittal sinus',
         6: 'Transverse-sigmoid sinus (R)', 7: 'Transverse-sigmoid sinus (L)',
         8: 'Cortical veins (R)', 9: 'Cortical veins (L)'}

test_ids = json.load(open(os.path.join(HERE, 'geolabel_metrics.json')))['test_ids']


def surface_metrics(a, b, spacing):
    """ASSD y HD95 (mm) entre dos mascaras booleanas, recortando a la bbox por velocidad."""
    if a.sum() == 0 or b.sum() == 0:
        return np.nan, np.nan
    u = a | b
    sl = ndi.find_objects(u.astype(np.uint8))[0]
    sl = tuple(slice(max(0, s.start-2), s.stop+2) for s in sl)
    a, b = a[sl], b[sl]
    st = ndi.generate_binary_structure(3, 1)
    a_b = a ^ ndi.binary_erosion(a, st)
    b_b = b ^ ndi.binary_erosion(b, st)
    if a_b.sum() == 0 or b_b.sum() == 0:
        return np.nan, np.nan
    dtb = ndi.distance_transform_edt(~b_b, sampling=spacing)
    dta = ndi.distance_transform_edt(~a_b, sampling=spacing)
    d = np.concatenate([dtb[a_b], dta[b_b]])
    return float(d.mean()), float(np.percentile(d, 95))


rows = []
for cid in test_ids:
    img = nib.load(f"{ROOT}/segments/{cid}.nii.gz")
    vin = np.asanyarray(img.dataobj); aff = img.affine
    sp = np.array(img.header.get_zooms()[:3], float)
    voxvol = float(np.prod(sp))
    gt = np.asanyarray(nib.load(f"{ROOT}/segments_labellized_cleaned/{cid}_labeled.nii.gz").dataobj)
    pred = gl.predict_volume(clf, vin, aff)
    print(f"{cid}: prediccion lista", flush=True)
    for c in range(1, 10):
        a = gt == c; b = pred == c
        tp = int((a & b).sum()); fp = int((~a & b).sum()); fn = int((a & ~b).sum())
        if a.sum() == 0 and b.sum() == 0:
            continue
        dice = 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else np.nan
        iou = tp/(tp+fp+fn) if (tp+fp+fn) else np.nan
        prec = tp/(tp+fp) if (tp+fp) else np.nan
        rec = tp/(tp+fn) if (tp+fn) else np.nan
        vgt = a.sum()*voxvol; vpr = b.sum()*voxvol
        rvd = (vpr-vgt)/vgt*100 if vgt else np.nan
        assd, hd95 = surface_metrics(a, b, sp)
        rows.append({'case': cid, 'class': c, 'name': NAMES[c],
                     'Dice': dice, 'IoU': iou, 'Precision': prec, 'Recall': rec,
                     'Vol_GT_mm3': vgt, 'Vol_Pred_mm3': vpr, 'RelVolDiff_%': rvd,
                     'ASSD_mm': assd, 'HD95_mm': hd95})
    print(f"{cid}: metricas listas", flush=True)

df = pd.DataFrame(rows)
metric_cols = ['Dice', 'IoU', 'Precision', 'Recall', 'RelVolDiff_%', 'ASSD_mm', 'HD95_mm']

# resumen por clase (media)
summ = df.groupby(['class', 'name'])[metric_cols].mean().reset_index()
# resumen global (media sobre todas las clases)
glob = df[metric_cols].mean().to_frame('mean').T
glob.insert(0, 'scope', 'ALL test cases & classes')

out_xlsx = os.path.join(HERE, 'geolabel_metrics.xlsx')
with pd.ExcelWriter(out_xlsx, engine='openpyxl') as xw:
    df.round(4).to_excel(xw, sheet_name='per_case_class', index=False)
    summ.round(4).to_excel(xw, sheet_name='summary_per_class', index=False)
    glob.round(4).to_excel(xw, sheet_name='summary_global', index=False)

print("EXCEL guardado:", out_xlsx, flush=True)
print(summ.round(3).to_string(index=False), flush=True)
print("DONE", flush=True)
