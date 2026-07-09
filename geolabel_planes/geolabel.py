# -*- coding: utf-8 -*-
"""
geolabel.py — Modelo GEOMETRICO sencillo de labelizacion venosa (AI sobre geometria).

Aprende el mapeo:  segmentacion combinada (0-6)  ->  segmentacion lateralizada (0-9)
usando, POR VOXEL:
  - one-hot de la clase de entrada (que vaso es)
  - features geometricas: distancia con signo al plano medio-sagital (= lateralidad),
    altura, antero-posterior, distancia radial y posicion normalizada al arbol venoso.
Un clasificador ligero (HistGradientBoosting) aprende la regla. Post-proceso por
componentes conexos (limpia trozos pequenos). Entrena en minutos, sin CNN pesada.

Datos (relativos a la raiz del repo):
  INPUT  : segments/<id>.nii.gz                          (labels 0-6)
  OUTPUT : segments_labellized_cleaned/<id>_labeled.nii.gz (0-9)

Uso (desde la raiz del repo):
  py -3.10 labelling/geolabel_planes/geolabel.py train
  py -3.10 labelling/geolabel_planes/geolabel.py predict --input segments\\0001.nii.gz --output 0001_pred.nii.gz
  py -3.10 labelling/geolabel_planes/geolabel.py predict_folder --in_folder segments --out_folder segments_pred
"""
import os
import re
import glob
import argparse
import numpy as np
import nibabel as nib
from scipy import ndimage
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # raiz del repo (labelling/geolabel_planes -> ..)
IN_DIR = os.path.join(ROOT, 'segments')
OUT_DIR = os.path.join(ROOT, 'segments_labellized_cleaned')
MODEL_PATH = os.path.join(HERE, 'geolabel_model.pkl')

INPUT_CLASSES = [1, 2, 3, 4, 5, 6, 7]   # one-hot de la clase de entrada
SSS_INPUT = 5                           # clase de entrada que marca la linea media (SSS)
MIDLINE_INPUT = [1, 2, 5]               # estructuras de linea media (VoG, seno recto, SSS) para el plano medio-sagital
N_TEST = 8                              # casos reservados para test
SAMPLES_PER_CASE = 8000                # voxeles muestreados por caso (entrenamiento)
MIN_CC = 30                            # tamano minimo de componente en post-proceso
SEED = 0


def _id_of(path):
    b = os.path.basename(path)
    b = re.sub(r'(_labeled)?\.nii(\.gz)?$', '', b)
    return b


def list_pairs():
    ins = {_id_of(f): f for f in glob.glob(os.path.join(IN_DIR, '*.nii*'))}
    outs = {_id_of(f): f for f in glob.glob(os.path.join(OUT_DIR, '*.nii*'))}
    ids = sorted(set(ins) & set(outs))
    return [(i, ins[i], outs[i]) for i in ids]


def compute_features(vol, affine):
    """Devuelve (idx, cls, F) para los voxeles de vaso (vol>0)."""
    idx = np.argwhere(vol > 0)
    cls = vol[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.int16)
    world = nib.affines.apply_affine(affine, idx).astype(np.float32)  # RAS mm
    cen = world.mean(0)
    scale = float(world.std(0).mean()) + 1e-6
    # linea media a partir del SSS de entrada; si no, centroide global
    mid_x = float(world[cls == SSS_INPUT, 0].mean()) if (cls == SSS_INPUT).sum() > 50 else cen[0]
    lat = world[:, 0] - mid_x                       # lateralidad (signo = izq/dcha)
    z = world[:, 2] - cen[2]                          # altura (para torcula/senos)
    ap = world[:, 1] - cen[1]                         # antero-posterior
    radax = np.sqrt((world[:, 0] - cen[0]) ** 2 + (world[:, 1] - cen[1]) ** 2)
    npos = (world - cen) / scale                      # posicion normalizada
    # --- plano medio-sagital robusto (PCA sobre estructuras de linea media) ---
    mid_mask = np.isin(cls, MIDLINE_INPUT)
    mp = world[mid_mask] if mid_mask.sum() > 200 else world
    mp_c = mp.mean(0)
    _, _, vt = np.linalg.svd(mp - mp_c, full_matrices=False)
    normal = vt[2]                                    # direccion de minima varianza = normal L/R
    if normal[0] < 0:
        normal = -normal                             # que apunte a +X (derecha)
    slat = (world - mp_c) @ normal                    # distancia con signo al plano medio-sagital
    # --- distancias a puntos de referencia profundos (separan Rosenthal de SSS) ---
    galen_c = world[cls == 1].mean(0) if (cls == 1).sum() > 20 else cen   # Galeno (input 1)
    sss_c = world[cls == SSS_INPUT].mean(0) if (cls == SSS_INPUT).sum() > 50 else cen  # SSS (input 5)
    d_galen = np.linalg.norm(world - galen_c, axis=1) / scale
    d_sss = np.linalg.norm(world - sss_c, axis=1) / scale
    oh = np.zeros((len(cls), len(INPUT_CLASSES)), np.float32)
    for j, c in enumerate(INPUT_CLASSES):
        oh[:, j] = (cls == c)
    F = np.concatenate([oh,
                        lat[:, None], (lat / scale)[:, None],
                        slat[:, None], (slat / scale)[:, None],
                        d_galen[:, None], d_sss[:, None],
                        z[:, None], ap[:, None], radax[:, None],
                        npos], axis=1).astype(np.float32)
    return idx, cls, F


def build_dataset(pairs, rng):
    Xs, Ys = [], []
    for i, (cid, fin, fout) in enumerate(pairs):
        vin = np.asanyarray(nib.load(fin).dataobj)
        affine = nib.load(fin).affine
        vout = np.asanyarray(nib.load(fout).dataobj)
        idx, cls, F = compute_features(vin, affine)
        y = vout[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.int16)
        # muestreo estratificado por clase de salida
        n = len(y)
        if n > SAMPLES_PER_CASE:
            sel = []
            classes = np.unique(y)
            per = max(1, SAMPLES_PER_CASE // len(classes))
            for c in classes:
                ci = np.where(y == c)[0]
                sel.append(rng.choice(ci, min(per, len(ci)), replace=False))
            sel = np.concatenate(sel)
        else:
            sel = np.arange(n)
        Xs.append(F[sel]); Ys.append(y[sel])
        print(f'  [{i+1}/{len(pairs)}] {cid}: {len(sel)} voxeles', flush=True)
    return np.concatenate(Xs), np.concatenate(Ys)


def postprocess(pred_vol, vessel):
    """Limpia componentes pequenos y rellena huecos con el voxel etiquetado mas cercano."""
    out = pred_vol.copy()
    st = np.ones((3, 3, 3), int)
    for lb in np.unique(out):
        if lb == 0:
            continue
        lab, n = ndimage.label(out == lb, structure=st)
        if n == 0:
            continue
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        small = np.where(sizes < MIN_CC)[0] + 1
        if small.size:
            out[np.isin(lab, small)] = 0
    holes = vessel & (out == 0)
    if holes.any() and (out > 0).any():
        ind = ndimage.distance_transform_edt(out == 0, return_distances=False, return_indices=True)
        out[holes] = out[tuple(ind[:, holes])]
    out[~vessel] = 0
    return out


def dice_per_class(gt, pred, classes):
    res = {}
    for c in classes:
        if c == 0:
            continue
        a = gt == c; b = pred == c
        s = a.sum() + b.sum()
        res[c] = (2.0 * (a & b).sum() / s) if s else float('nan')
    return res


def cmd_train(args):
    rng = np.random.default_rng(SEED)
    pairs = list_pairs()
    print(f'Pares totales: {len(pairs)}')
    test = pairs[-N_TEST:]
    train = pairs[:-N_TEST]
    print(f'Train: {len(train)} | Test: {len(test)} ({[c for c,_,_ in test]})')

    from sklearn.ensemble import HistGradientBoostingClassifier
    print('Construyendo dataset de entrenamiento...')
    X, y = build_dataset(train, rng)
    print(f'Dataset: X={X.shape}  clases={sorted(np.unique(y).tolist())}')
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                         max_depth=None, l2_regularization=1.0,
                                         random_state=SEED)
    print('Entrenando...')
    clf.fit(X, y)
    joblib.dump({'clf': clf, 'input_classes': INPUT_CLASSES}, MODEL_PATH)
    print('Modelo guardado en', MODEL_PATH)

    # evaluacion en test (volumen completo)
    print('\nEvaluacion en test (Dice por clase):')
    all_d = {}
    per_case = {}
    for cid, fin, fout in test:
        vin = np.asanyarray(nib.load(fin).dataobj); aff = nib.load(fin).affine
        vout = np.asanyarray(nib.load(fout).dataobj)
        pred = predict_volume(clf, vin, aff)
        d = dice_per_class(vout, pred, np.unique(vout))
        for k, v in d.items():
            all_d.setdefault(k, []).append(v)
        md = float(np.nanmean(list(d.values())))
        per_case[cid] = {'mean': md, 'per_class': {int(k): float(v) for k, v in d.items()}}
        print(f'  {cid}: Dice medio={md:.3f}  ' + ' '.join(f'{k}:{v:.2f}' for k, v in d.items()))
    print('\nDice medio por clase (test):')
    for k in sorted(all_d):
        print(f'  clase {k}: {np.nanmean(all_d[k]):.3f}')
    global_dice = float(np.nanmean([np.nanmean(v) for v in all_d.values()]))
    print(f'DICE MEDIO GLOBAL (test): {global_dice:.3f}')
    # volcar metricas para graficas
    import json
    metrics = {'test_ids': [c for c, _, _ in test],
               'per_class': {int(k): float(np.nanmean(v)) for k, v in all_d.items()},
               'per_case': per_case, 'global': global_dice}
    json.dump(metrics, open(os.path.join(HERE, 'geolabel_metrics.json'), 'w'), indent=1)
    print('Metricas guardadas en geolabel_metrics.json')


def predict_volume(clf, vin, affine):
    idx, cls, F = compute_features(vin, affine)
    pred = clf.predict(F).astype(np.int16)
    out = np.zeros(vin.shape, np.int16)
    out[idx[:, 0], idx[:, 1], idx[:, 2]] = pred
    out = postprocess(out, vin > 0)
    return out


def _load_model():
    d = joblib.load(MODEL_PATH)
    return d['clf']


def cmd_predict(args):
    clf = _load_model()
    img = nib.load(args.input)
    vin = np.asanyarray(img.dataobj)
    out = predict_volume(clf, vin, img.affine)
    hdr = img.header.copy(); hdr.set_data_dtype(np.int16)
    nib.save(nib.Nifti1Image(out, img.affine, hdr), args.output)
    print('Guardado:', args.output)


def cmd_predict_folder(args):
    clf = _load_model()
    os.makedirs(args.out_folder, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.in_folder, '*.nii*')))
    for i, f in enumerate(files):
        img = nib.load(f); vin = np.asanyarray(img.dataobj)
        out = predict_volume(clf, vin, img.affine)
        hdr = img.header.copy(); hdr.set_data_dtype(np.int16)
        dst = os.path.join(args.out_folder, _id_of(f) + '_labeled.nii.gz')
        nib.save(nib.Nifti1Image(out, img.affine, hdr), dst)
        print(f'  [{i+1}/{len(files)}] {dst}', flush=True)


def main():
    p = argparse.ArgumentParser(description='Modelo geometrico de labelizacion venosa')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('train')
    pp = sub.add_parser('predict'); pp.add_argument('--input', required=True); pp.add_argument('--output', required=True)
    pf = sub.add_parser('predict_folder'); pf.add_argument('--in_folder', required=True); pf.add_argument('--out_folder', required=True)
    args = p.parse_args()
    {'train': cmd_train, 'predict': cmd_predict, 'predict_folder': cmd_predict_folder}[args.cmd](args)


if __name__ == '__main__':
    main()
