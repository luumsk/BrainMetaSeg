"""Lesion-level comparison of three ways to obtain a model for the local
clinic (inference only):

  pretrained  BraTS-MET model applied to SBT unchanged (no local data)
  scratch     trained on the 26 SBT cases only (stored predictions)
  finetune    BraTS-MET model fine-tuned on the 26 SBT cases

For every SBT test reference lesion (tumor core = labels 1+3; whole tumor =
labels 1-3; 26-connected components >= 20 mm^3, exactly as in
utils/lesion_detection_bootstrap.py) the script records whether it is detected
(overlaps any predicted voxel of the region), its size, and -- where a
probability map exists -- the model response, i.e. the maximum region
probability inside the lesion. "No response" = maximum probability < 0.1. Spurious components (>= 20 mm^3, no overlap
with the reference) are counted too.

Prediction sources (TverskyBCE; SegResNet has masks only for scratch/finetune):
  stored:  $BRAINMETASEG_DATA/nnUNet_predictions/Dataset222_SBT/<cfg>_<setting>_preds
           (5-fold ensemble with test-time mirroring, CUDA, PyTorch 2.0.1)
  new:     $BRAINMETASEG_DATA/analyses_2026-11/preds/<cfg>_<setting>
           (written by run_inference.py; MPS, PyTorch 2.8, no mirroring)
The stored fine-tuned masks are used for detection counts so that the numbers
match the README and utils/lesion_detection_bootstrap.py; the new fine-tuned run (no mirroring) is used for the
response of the fine-tuned model and is compared with the stored masks.

Usage: python lesion_response.py
Outputs: ../results/lesion_response_lesions.csv, ../results/lesion_response_summary.csv
"""
import os

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

DATA = os.environ["BRAINMETASEG_DATA"]  # holds nnUNet_raw, nnUNet_results, nnUNet_predictions
LABELS = f"{DATA}/nnUNet_raw/Dataset222_SBT/labelsTs"
STORED = f"{DATA}/nnUNet_predictions/Dataset222_SBT"
NEW = f"{DATA}/analyses_2026-11/preds"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
REGIONS = {"TC": ((1, 3), 1), "WT": ((1, 2, 3), 0)}  # labels, probability channel (WT, TC, ET order)
MIN_MM3 = 20
STRUCT26 = np.ones((3, 3, 3), dtype=bool)

# (config, setting) -> (mask folder, probability folder or None)
SOURCES = {
    ("tverskybce", "pretrained"): (f"{NEW}/tverskybce_pretrained", f"{NEW}/tverskybce_pretrained"),
    ("tverskybce", "scratch"): (f"{STORED}/tverskybce_scratch_preds", f"{STORED}/tverskybce_scratch_preds"),
    ("tverskybce", "finetune"): (f"{STORED}/tverskybce_finetune_preds", f"{NEW}/tverskybce_finetune"),
    ("tverskybce", "finetune_nomirror_mps"): (f"{NEW}/tverskybce_finetune", None),
    ("segresnet", "pretrained"): (f"{NEW}/segresnet_pretrained", f"{NEW}/segresnet_pretrained"),
    ("segresnet", "scratch"): (f"{STORED}/segresnet_scratch_preds", None),
    ("segresnet", "finetune"): (f"{STORED}/segresnet_finetune_preds", None),
    ("default", "scratch"): (f"{STORED}/default_scratch_preds", None),
    ("default", "finetune"): (f"{STORED}/default_finetune_preds", f"{STORED}/default_finetune_preds"),
}


def components(mask, voxel_mm3):
    lab, n = ndimage.label(mask, structure=STRUCT26)
    if n == 0:
        return lab, np.array([], dtype=int)
    sizes = ndimage.sum_labels(mask, lab, np.arange(1, n + 1)) * voxel_mm3
    return lab, np.flatnonzero(sizes >= MIN_MM3) + 1


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = sorted(f[:-7] for f in os.listdir(LABELS) if f.endswith(".nii.gz"))
    rows, spur_rows = [], []
    for case in cases:
        img = nib.load(f"{LABELS}/{case}.nii.gz")
        gt = np.rint(img.get_fdata()).astype(int)
        vox = float(np.prod(img.header.get_zooms()[:3]))
        for (cfg, setting), (mdir, pdir) in SOURCES.items():
            mpath = f"{mdir}/{case}.nii.gz"
            if not os.path.exists(mpath):
                continue
            pred = np.rint(nib.load(mpath).get_fdata()).astype(int)
            prob = None
            if pdir and os.path.exists(f"{pdir}/{case}.npz"):
                # nnU-Net stores probabilities in SimpleITK (z, y, x) order
                prob = np.load(f"{pdir}/{case}.npz")["probabilities"].astype(np.float32).transpose(0, 3, 2, 1)
                assert prob.shape[1:] == gt.shape, (prob.shape, gt.shape)
            for region, (labels, ch) in REGIONS.items():
                g, p = np.isin(gt, labels), np.isin(pred, labels)
                g_lab, g_ids = components(g, vox)
                p_lab, p_ids = components(p, vox)
                g_kept = np.isin(g_lab, g_ids)
                for i in g_ids:
                    m = g_lab == i
                    rows.append({"case": case, "config": cfg, "setting": setting, "region": region, "lesion": int(i),
                                 "size_mm3": float(m.sum() * vox), "detected": bool(p[m].any()),
                                 "max_prob": float(prob[ch][m].max()) if prob is not None else np.nan})
                spur_rows.append({"case": case, "config": cfg, "setting": setting, "region": region,
                                  "spurious": int(sum(not g_kept[p_lab == j].any() for j in p_ids)),
                                  "dice": float(2 * (g & p).sum() / max(g.sum() + p.sum(), 1))})
        print(case, flush=True)
    les = pd.DataFrame(rows)
    les.to_csv(os.path.join(OUT, "lesion_response_lesions.csv"), index=False)
    sp = pd.DataFrame(spur_rows)
    sp.to_csv(os.path.join(OUT, "lesion_response_case_metrics.csv"), index=False)

    les["no_response"] = les.max_prob < 0.1
    les["size_bin"] = pd.cut(les.size_mm3, [0, 100, 1000, np.inf], labels=["20-100 mm3", "100-1000 mm3", ">1000 mm3"])
    summ = les.groupby(["region", "config", "setting"]).agg(
        n_lesions=("detected", "size"), detected=("detected", "sum"),
        median_max_prob=("max_prob", "median"), no_response=("no_response", "sum")).reset_index()
    summ = summ.merge(sp.groupby(["region", "config", "setting"]).agg(spurious=("spurious", "sum"),
                                                                       mean_case_dice=("dice", "mean")).reset_index())
    summ.to_csv(os.path.join(OUT, "lesion_response_summary.csv"), index=False)
    print(summ.to_string(index=False))
    bins = les[les.region == "TC"].groupby(["config", "setting", "size_bin"], observed=True).agg(
        n=("detected", "size"), detected=("detected", "sum"), median_max_prob=("max_prob", "median"),
        no_response=("no_response", "sum")).reset_index()
    bins.to_csv(os.path.join(OUT, "lesion_response_tc_by_size.csv"), index=False)
    print(bins.to_string(index=False))


if __name__ == "__main__":
    main()
