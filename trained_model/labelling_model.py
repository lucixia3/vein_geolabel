"""
Component-based vessel anatomical labeller.

Instead of voxel-wise patch classification (which lacks global context to
distinguish e.g. left vs right transverse sinus), this approach:

  1. Finds connected components in the nnUNet segmentation.
  2. Extracts spatial + morphological features per component.
  3. Trains a HistGradientBoosting classifier on component-level features.

Why this works better than a patch U-Net:
  - Vessel identity is determined by GLOBAL position, not local texture.
  - Centroid relative to the SSS is the strongest left/right discriminator,
    mirroring the geometric logic in fusion.py.
  - Component-level classification is the correct granularity: one component
    = one vessel segment = one anatomical label.
  - Tree ensembles handle tabular features well with ~73 training volumes.

Input labels (nnUNet topbrain, 0-6):
  0=bg  1=VOG  2=STS  3=ICV  4=RBVR  5=LBVR  6=SSS

GT labels (0-9, ground truth):
  0=bg  1..9 = anatomical vessel classes
"""

import os
import random
import pickle
import numpy as np
import nibabel as nib
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# ── CONFIG ───────────────────────────────────────────────────────────────────
HERE       = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.dirname(os.path.dirname(HERE))   # raiz del repo (labelling/trained_model -> ..)
SEG_DIR    = os.path.join(ROOT, "segments")
LABEL_DIR  = os.path.join(ROOT, "segments_labellized_cleaned")
SAVE_PATH  = os.path.join(HERE, "best_labelling_model.pkl")
CACHE_PATH = os.path.join(HERE, "features_cache.pkl")

NUM_IN     = 7   # nnUNet input labels 0-6
VAL_SPLIT  = 0.2
MIN_VOXELS = 10  # discard sub-voxel noise components
N_WORKERS  = min(4, cpu_count())


# ── GEOMETRY ─────────────────────────────────────────────────────────────────
def vox_to_phys(vox_coords: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """[N, 3] voxel coords → [N, 3] physical mm using NIfTI affine."""
    ones = np.ones((len(vox_coords), 1))
    return (affine @ np.hstack([vox_coords, ones]).T).T[:, :3]


# ── FEATURE EXTRACTION ───────────────────────────────────────────────────────
def extract_component_features(seg_vol: np.ndarray, affine: np.ndarray):
    """
    Extracts one feature vector per connected component in seg_vol.

    Feature vector (26-dim):
      [0:3]   centroid_phys  — absolute position in mm
      [3:6]   centroid_rel   — centroid minus SSS centroid (left/right key)
      [6:9]   centroid_norm  — centroid / image_shape, range [0, 1]
      [9]     log10_volume
      [10:17] nnUNet label histogram (fractions for labels 0-6)
      [17:20] PCA eigenvalues (normalized by vol^1/3)
      [20:23] principal eigenvector |cosines| with x/y/z axes
      [23:26] bounding box size / image shape

    Returns:
      features  np.ndarray [N, 26]
      cc_vol    labeled connected-component array (same shape as seg_vol)
      cc_ids    list of CC ids corresponding to each row in features
    """
    shape = np.array(seg_vol.shape, dtype=float)

    # SSS centroid — mean voxel first, then single affine transform (affine is linear)
    sss_vox = np.argwhere(seg_vol == 6)
    if len(sss_vox) > 0:
        sss_centroid = vox_to_phys(sss_vox.mean(axis=0)[None], affine)[0]
    else:
        sss_centroid = vox_to_phys((shape / 2)[None], affine)[0]

    cc_vol, n_cc = ndimage.label(seg_vol > 0)
    # find_objects returns one bounding-box slice per CC — avoids full-volume scan per CC
    slices = ndimage.find_objects(cc_vol)

    all_feats, cc_ids = [], []

    for cc_id, sl in enumerate(slices, 1):
        if sl is None:
            continue

        sub_cc     = cc_vol[sl]
        sub_seg    = seg_vol[sl]
        local_mask = sub_cc == cc_id          # small sub-array, not full volume
        n_vox      = int(local_mask.sum())
        if n_vox < MIN_VOXELS:
            continue

        offset       = np.array([s.start for s in sl], dtype=float)
        coords_local = np.argwhere(local_mask).astype(float)
        centroid_local = coords_local.mean(axis=0)
        centroid_vox   = centroid_local + offset
        centroid_phys  = vox_to_phys(centroid_vox[None], affine)[0]

        # np.bincount is much faster than a per-value loop
        seg_vals = sub_seg[local_mask].astype(int)
        hist = np.bincount(seg_vals, minlength=NUM_IN)[:NUM_IN].astype(float)
        hist /= hist.sum() + 1e-8

        # PCA of voxel coordinates for shape descriptors
        coords_c = coords_local - centroid_local
        if n_vox >= 3:
            eigvals, eigvecs = np.linalg.eigh(np.cov(coords_c.T))
            order     = np.argsort(eigvals)[::-1]
            eigvals   = eigvals[order]
            principal = eigvecs[:, order[0]]
        else:
            eigvals   = np.zeros(3)
            principal = np.array([1.0, 0.0, 0.0])

        eigvals_n  = eigvals / (float(n_vox) ** (1.0 / 3.0) + 1e-8)
        bbox_fracs = (coords_local.max(axis=0) - coords_local.min(axis=0) + 1) / shape

        feat = np.concatenate([
            centroid_phys,                        # 3
            centroid_phys - sss_centroid,          # 3  ← left/right key
            centroid_vox / (shape - 1),            # 3
            [np.log10(float(n_vox))],              # 1
            hist,                                  # 7
            eigvals_n,                             # 3
            np.abs(principal),                     # 3
            bbox_fracs,                            # 3
        ])                                         # total 26

        all_feats.append(feat)
        cc_ids.append(cc_id)

    return np.array(all_feats) if all_feats else np.zeros((0, 26)), cc_vol, cc_ids, slices


def get_gt_labels(cc_vol: np.ndarray, cc_ids: list, label_vol: np.ndarray,
                  slices: list) -> np.ndarray:
    """Majority-vote GT label for each connected component."""
    labels = []
    for cc_id in cc_ids:
        sl = slices[cc_id - 1]
        local_mask = cc_vol[sl] == cc_id
        gt_vals = label_vol[sl][local_mask].astype(int)
        fg = gt_vals[gt_vals > 0]
        labels.append(int(np.bincount(fg).argmax()) if len(fg) > 0 else 0)
    return np.array(labels)


# ── DATA LOADING ─────────────────────────────────────────────────────────────
def find_pairs(seg_dir, label_dir):
    label_files = set(os.listdir(label_dir))
    pairs = []
    for name in sorted(os.listdir(seg_dir)):
        try:
            base = int(name.split(".")[0])
            lbl_name = f"{base:04d}_labeled.nii.gz"
            if lbl_name in label_files:
                pairs.append((name, lbl_name))
        except ValueError:
            continue
    return pairs


def _process_one_volume(args):
    """Top-level function so it can be pickled for multiprocessing."""
    seg_path, lbl_path = args
    seg_img = nib.load(seg_path)
    lbl_img = nib.load(lbl_path)
    seg_vol = np.round(seg_img.get_fdata(dtype=np.float32)).astype(np.int16)
    lbl_vol = np.round(lbl_img.get_fdata(dtype=np.float32)).astype(np.int16)
    affine  = seg_img.affine

    feats, cc_vol, cc_ids, slices = extract_component_features(seg_vol, affine)
    if len(feats) == 0:
        return None

    labels = get_gt_labels(cc_vol, cc_ids, lbl_vol, slices)
    valid  = labels > 0
    if valid.sum() == 0:
        return None

    return feats[valid], labels[valid]


def load_dataset(pairs, seg_dir, label_dir):
    """
    Extract features for each volume, using a disk cache to skip already-processed files.
    Parallelizes across N_WORKERS processes.
    """
    # Load existing cache
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
        print(f"  Cache: {len(cache)} volumes already processed.")
    else:
        cache = {}

    # Only process volumes not yet in cache
    missing = [(s, l) for s, l in pairs if s not in cache]
    if missing:
        args = [(os.path.join(seg_dir, s), os.path.join(label_dir, l))
                for s, l in missing]

        with Pool(N_WORKERS) as pool:
            results = list(tqdm(
                pool.imap(_process_one_volume, args),
                total=len(args),
                desc=f"Extracting features ({N_WORKERS} workers)",
            ))

        for (seg_name, _), result in zip(missing, results):
            cache[seg_name] = result  # None means no valid samples

        with open(CACHE_PATH, "wb") as f:
            pickle.dump(cache, f)
        print(f"  Cache saved ({len(cache)} volumes total).")
    else:
        print("  All volumes already cached — skipping extraction.")

    all_feats, all_labels = [], []
    for seg_name, _ in pairs:
        result = cache.get(seg_name)
        if result is not None:
            feats, labels = result
            all_feats.append(feats)
            all_labels.append(labels)

    return np.vstack(all_feats), np.concatenate(all_labels)


# ── INFERENCE ────────────────────────────────────────────────────────────────
def predict_volume(model, seg_vol: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """
    Returns a labeled volume (same shape as seg_vol) where each connected
    component is assigned the model's predicted anatomical label.
    Background (0) components keep label 0.
    """
    feats, cc_vol, cc_ids, slices = extract_component_features(seg_vol, affine)
    out = np.zeros_like(seg_vol)
    if len(feats) == 0:
        return out
    preds = model.predict(feats)
    for cc_id, pred_lbl in zip(cc_ids, preds):
        sl = slices[cc_id - 1]
        out[sl][cc_vol[sl] == cc_id] = pred_lbl
    return out


# ── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pairs = find_pairs(SEG_DIR, LABEL_DIR)
    print(f"Valid pairs: {len(pairs)}")

    random.seed(42)
    random.shuffle(pairs)
    n_val   = max(1, int(len(pairs) * VAL_SPLIT))
    val_p   = pairs[:n_val]
    train_p = pairs[n_val:]
    print(f"Train: {len(train_p)}  |  Val: {len(val_p)}")
    print(f"Workers: {N_WORKERS}")

    print("\nExtracting training features...")
    X_train, y_train = load_dataset(train_p, SEG_DIR, LABEL_DIR)
    print("\nExtracting validation features...")
    X_val, y_val     = load_dataset(val_p,   SEG_DIR, LABEL_DIR)

    print(f"\nTrain samples: {len(X_train)}  |  Val samples: {len(X_val)}")
    print(f"Class distribution (train): {np.bincount(y_train)}")

    model = HistGradientBoostingClassifier(
        max_iter=500,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=10,
        l2_regularization=0.1,
        random_state=42,
        verbose=1,
    )

    print("\nTraining classifier...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    print("\n── Validation results ──────────────────────────────────────")
    print(classification_report(y_val, y_pred, digits=3))
    print(f"Macro F1 (≈ mean Dice per class): {f1_score(y_val, y_pred, average='macro'):.4f}")

    with open(SAVE_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {SAVE_PATH}")
