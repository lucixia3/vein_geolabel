"""Training-free laterality rule: six-class venous mask -> nine laterality-aware labels.

Input : 1 VoG, 2 StS, 3 ICV, 4 BVR, 5 SSS, 6 Other (transverse-sigmoid sinuses and cortical veins).
        7 (inferior sagittal sinus, extra output of the nnU-Net) is accepted but not kept as a class.
Output: 1-5 unchanged, 6 TrSig-R, 7 TrSig-L, 8 Cort-R, 9 Cort-L
Side = sign of the distance to a plane fitted (PCA) to the VoG, StS and SSS.
Sinus vs cortical = height relative to the VoG (default threshold, 4 mm).

Usage: python geolabel_rule.py --input mask6.nii.gz --output labels9.nii.gz
Place next to geolabel.py (uses its feature and post-processing functions).
"""
import argparse
import nibabel as nib
import numpy as np
from geolabel import compute_features, postprocess

SLAT = 9  # column of compute_features: signed distance (mm) to the fitted mid-sagittal plane, + = right


def apply_rule(mask, affine, height_mm=4.0):
    idx, cls, feats = compute_features(mask, affine)
    z = nib.affines.apply_affine(affine, idx)[:, 2]
    z0 = z[cls == 1].mean() if (cls == 1).sum() > 20 else z.mean()
    right, sinus = feats[:, SLAT] > 0, (z - z0) < height_mm
    lab = cls.astype(np.int16).copy()
    o = cls == 6
    lab[o] = np.where(sinus[o], np.where(right[o], 6, 7), np.where(right[o], 8, 9))
    lab[cls == 7] = 0  # inferior sagittal sinus: not one of the nine labels (7 = TrSig-L in the output)
    out = np.zeros(mask.shape, np.int16)
    out[tuple(idx.T)] = lab
    return postprocess(out, mask > 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--height_mm", type=float, default=4.0)
    a = p.parse_args()
    img = nib.load(a.input)
    res = apply_rule(np.asanyarray(img.dataobj).astype(np.int16), img.affine, a.height_mm)
    nib.save(nib.Nifti1Image(res, img.affine), a.output)
