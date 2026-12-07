"""Re-run a stored 5-fold ensemble on MPS and compare with the stored prediction.
Usage: python check_reproduction.py <config> <setting> [case ...]"""
import sys, time, os
import numpy as np, nibabel as nib
from nnunet_utils import MODELS, PREDS, make_predictor, predict_case, case_ids
cfg, setting = sys.argv[1], sys.argv[2]
cases = sys.argv[3:] or case_ids()[:1]
d, folds = MODELS[cfg][setting]
pred = make_predictor(d, folds, MODELS[cfg]["arch"])
for c in cases:
    t = time.time()
    seg, prob, props = predict_case(pred, c)
    ref = np.asarray(nib.load(f"{PREDS}/{cfg}_{setting}_preds/{c}.nii.gz").dataobj).round().astype(np.uint8)
    seg_x = seg.transpose(2, 1, 0) if seg.shape != ref.shape else seg
    out = []
    for name, labs in {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}.items():
        a, b = np.isin(seg_x, labs), np.isin(ref, labs)
        out.append(f"{name} dice={2*(a&b).sum()/max(a.sum()+b.sum(),1):.4f} vox={a.sum()}/{b.sum()}")
    print(c, cfg, setting, f"{time.time()-t:.0f}s", seg.shape, ref.shape, " | ".join(out), flush=True)
