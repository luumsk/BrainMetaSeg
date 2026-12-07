"""Lesion-level detection of fine-tuned vs scratch-trained models, with a
patient-level bootstrap.

Lesion definition: the reference and predicted masks of
a region (TC = labels 1 and 3, WT = labels 1-3) are split into 26-connected
components and components smaller than 20 mm^3 are discarded. A reference
lesion is detected if it overlaps any predicted voxel of the region (the size
filter is not applied to the prediction for this test), and a predicted
component of at least 20 mm^3 that overlaps no reference lesion is spurious.
This gives the lesion counts in the README (88 of 99 vs 78).

For each configuration (default nnU-Net, TverskyBCE, SegResNet) and region,
the script counts detected and spurious lesions for the fine-tuned and the
scratch-trained model, lists lesions found by only one of them, and gives a 95%
percentile interval for the difference in detected lesions (fine-tuned minus
scratch, summed over the three configurations) by resampling the ten test
patients with replacement.

Usage: python lesion_detection_bootstrap.py [n_resamples]
"""
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

ROOT = os.environ["BRAINMETASEG_DATA"]  # holds nnUNet_raw, nnUNet_predictions
LABELS = f"{ROOT}/nnUNet_raw/Dataset222_SBT/labelsTs"
PREDS = f"{ROOT}/nnUNet_predictions/Dataset222_SBT"
CONFIGS = ["default", "tverskybce", "segresnet"]
REGIONS = {"TC": (1, 3), "WT": (1, 2, 3)}
MIN_MM3 = 20
STRUCT26 = np.ones((3, 3, 3), dtype=bool)


def components(mask, voxel_mm3):
    lab, n = ndimage.label(mask, structure=STRUCT26)
    if n == 0:
        return lab, np.array([], dtype=int)
    sizes = ndimage.sum_labels(mask, lab, np.arange(1, n + 1)) * voxel_mm3
    keep = np.flatnonzero(sizes >= MIN_MM3) + 1
    return lab, keep


def case_counts(gt_mask, pred_mask, voxel_mm3):
    """Per reference lesion: detected (bool array); and number of spurious components."""
    gt_lab, gt_ids = components(gt_mask, voxel_mm3)
    pr_lab, pr_ids = components(pred_mask, voxel_mm3)
    gt_kept = np.isin(gt_lab, gt_ids)
    detected = np.array([pred_mask[gt_lab == i].any() for i in gt_ids], dtype=bool)
    spurious = sum(not gt_kept[pr_lab == j].any() for j in pr_ids)
    return detected, spurious


def main(n_resamples=2000):
    cases = sorted(f for f in os.listdir(LABELS) if f.endswith(".nii.gz"))
    # det[region][config][setting] -> list over cases of bool arrays
    det = {r: {c: {"finetune": [], "scratch": []} for c in CONFIGS} for r in REGIONS}
    spur = {r: {c: {"finetune": 0, "scratch": 0} for c in CONFIGS} for r in REGIONS}
    for case in cases:
        img = nib.load(os.path.join(LABELS, case))
        # labels are stored scaled (int16 with slope/intercept): round, do not truncate
        gt = np.rint(img.get_fdata()).astype(int)
        voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
        for c in CONFIGS:
            for setting in ("finetune", "scratch"):
                pred = np.rint(nib.load(os.path.join(PREDS, f"{c}_{setting}_preds", case)).get_fdata()).astype(int)
                for r, labels in REGIONS.items():
                    d, s = case_counts(np.isin(gt, labels), np.isin(pred, labels), voxel_mm3)
                    det[r][c][setting].append(d)
                    spur[r][c][setting] += s

    rng = np.random.default_rng(0)
    lo, hi = int(0.025 * n_resamples), int(0.975 * n_resamples) - 1
    for r in REGIONS:
        n_lesions = sum(len(d) for d in det[r][CONFIGS[0]]["finetune"])
        print(f"{r}: {n_lesions} reference lesions in {len(cases)} cases")
        per_case_diff = np.zeros(len(cases))
        for c in CONFIGS:
            ft, sc = det[r][c]["finetune"], det[r][c]["scratch"]
            ft_n = sum(d.sum() for d in ft)
            sc_n = sum(d.sum() for d in sc)
            ft_only = sum((a & ~b).sum() for a, b in zip(ft, sc))
            sc_only = sum((~a & b).sum() for a, b in zip(ft, sc))
            per_case_diff += np.array([a.sum() - b.sum() for a, b in zip(ft, sc)])
            print(f"  {c:10s} detected FT {ft_n} / SC {sc_n}; only FT {ft_only}, only SC {sc_only}; "
                  f"spurious FT {spur[r][c]['finetune']} / SC {spur[r][c]['scratch']}")
        boot = sorted(per_case_diff[rng.integers(0, len(cases), len(cases))].sum() for _ in range(n_resamples))
        print(f"  summed over configurations: FT - SC = {per_case_diff.sum():+.0f} detected lesions, "
              f"95% CI [{boot[lo]:+.0f}, {boot[hi]:+.0f}]; cases with FT > SC: {(per_case_diff > 0).sum()}, "
              f"FT < SC: {(per_case_diff < 0).sum()}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
