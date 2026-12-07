"""Where are the spurious components of the BraTS-only (pretrained) models on SBT?
Brain = non-zero voxels of the four input sequences (BraTS-MET is skull-stripped; this
checks whether SBT is). Reports per configuration the share of spurious TC components
and of their volume lying outside that mask, their size, and the share of image voxels
that are zero (skull-stripping indicator).
Usage: python fp_location.py   Output: ../results/fp_location.csv"""
import os, numpy as np, nibabel as nib, pandas as pd
from scipy import ndimage
T = os.environ["BRAINMETASEG_DATA"]; RAW = f"{T}/nnUNet_raw/Dataset222_SBT"; NEW = f"{T}/analyses_2026-11/preds"
S26 = np.ones((3, 3, 3), bool); rows = []
cases = sorted(f[:-7] for f in os.listdir(f"{RAW}/labelsTs") if f.endswith(".nii.gz"))
for c in cases:
    lab = nib.load(f"{RAW}/labelsTs/{c}.nii.gz"); gt = np.rint(lab.get_fdata()).astype(int); vox = float(np.prod(lab.header.get_zooms()[:3]))
    imgs = [np.asarray(nib.load(f"{RAW}/imagesTs/{c}_{k:04d}.nii.gz").dataobj) for k in range(4)]
    nonzero = np.any([i != 0 for i in imgs], axis=0)
    zero_frac = 1 - nonzero.mean()
    for cfg in ("tverskybce", "segresnet"):
        p = np.rint(nib.load(f"{NEW}/{cfg}_pretrained/{c}.nii.gz").get_fdata()).astype(int)
        tc_p, tc_g = np.isin(p, (1, 3)), np.isin(gt, (1, 3))
        l, n = ndimage.label(tc_p, structure=S26)
        for j in range(1, n + 1):
            m = l == j; size = m.sum() * vox
            if size < 20 or (m & tc_g).any(): continue
            rows.append({"case": c, "config": cfg, "size_mm3": size, "outside_nonzero_frac": float((m & ~nonzero).sum() / m.sum()),
                         "image_zero_frac": zero_frac})
    print(c, round(zero_frac, 3), flush=True)
d = pd.DataFrame(rows); d.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "fp_location.csv"), index=False)
print(d.groupby("config").agg(n=("size_mm3", "size"), median_mm3=("size_mm3", "median"), total_mm3=("size_mm3", "sum"),
      share_mostly_outside=("outside_nonzero_frac", lambda x: (x > 0.5).mean())).round(3))
print(d.groupby(["config", "case"]).size().unstack(0))
