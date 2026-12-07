"""QC figure: FLAIR slices of one SBT case with reference TC (green) and spurious TC components
of the BraTS-only TverskyBCE model (orange). Usage: python fp_figure.py <case>  Output: ../results/fp_qc_<case>.png"""
import sys, os, numpy as np, nibabel as nib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
T = os.environ["BRAINMETASEG_DATA"]; RAW = f"{T}/nnUNet_raw/Dataset222_SBT"; c = sys.argv[1]
fl = np.asarray(nib.load(f"{RAW}/imagesTs/{c}_0002.nii.gz").dataobj).astype(float)
gt = np.isin(np.rint(nib.load(f"{RAW}/labelsTs/{c}.nii.gz").get_fdata()), (1, 3))
p = np.isin(np.rint(nib.load(f"{T}/analyses_2026-11/preds/tverskybce_pretrained/{c}.nii.gz").get_fdata()), (1, 3))
l, n = ndimage.label(p, structure=np.ones((3, 3, 3)))
fp = np.zeros_like(p)
for j in range(1, n + 1):
    m = l == j
    if not (m & gt).any(): fp |= m
ax_ = int(np.argmin(fl.shape)); zs = np.argsort([-(np.take(fp, z, axis=ax_)).sum() for z in range(fl.shape[ax_])])[:4]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.4))
for a, z in zip(axs, sorted(zs)):
    a.imshow(np.rot90(np.take(fl, z, axis=ax_)), cmap="gray"); 
    a.contour(np.rot90(np.take(gt, z, axis=ax_)), [0.5], colors="#1baf7a", linewidths=1)
    a.contour(np.rot90(np.take(fp, z, axis=ax_)), [0.5], colors="#eb6834", linewidths=1)
    a.set_title(f"slice {z}", fontsize=8); a.axis("off")
fig.suptitle(f"{c}: reference TC (green), spurious TC of BraTS-only model (orange)", fontsize=9)
fig.savefig(os.path.join(os.path.dirname(__file__), "..", "results", f"fp_qc_{c}.png"), dpi=110, bbox_inches="tight")
