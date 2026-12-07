"""Extension of lesion_response.py to the 26 SBT training cases (36 cases in total).

For the training cases two models are compared:
  pretrained  BraTS-MET fold_all model applied unchanged (run_inference.py --train;
              MPS, PyTorch 2.8, no mirroring)
  finetune    out-of-fold prediction of the fine-tuned fold model that did NOT train on
              the case (nnUNet_results/Dataset222_SBT/<trainer>/fold_k/validation)
From-scratch out-of-fold predictions do not exist (checkpoints and validation folders
were overwritten), so the scratch comparison stays on the 10 test cases.

Lesion definitions are identical to lesion_response.py (tumor core = labels 1+3,
whole tumor = labels 1-3, 26-connected components >= 20 mm^3, detected = any overlap,
no response = max probability < 0.1, spurious = predicted component >= 20 mm^3
without overlap with the reference).

The 36-case summary pools these 26 cases with the 10 test cases from
lesion_response_lesions.csv / lesion_response_case_metrics.csv (pretrained = new run,
finetune = stored 5-fold ensemble masks, exactly as reported for the test set).

Usage: python lesion_response_train.py
Outputs: ../results/lesion_response_train_{lesions,case_metrics}.csv,
         ../results/lesion_response_36_{summary,tc_by_size}.csv
"""
import os

import nibabel as nib
import numpy as np
import pandas as pd

from lesion_response import DATA, NEW, OUT, REGIONS, components

LABELS = f"{DATA}/nnUNet_raw/Dataset222_SBT/labelsTr"
RESULTS = f"{DATA}/nnUNet_results/Dataset222_SBT"
TRAINER = {"tverskybce": "nnUNetTrainer_TverskyBCE__nnUNetPlans__3d_fullres",
           "segresnet": "nnUNetTrainerSegResNet__nnUNetPlans__3d_fullres"}


def oof_path(cfg, case):
    hits = [f"{RESULTS}/{TRAINER[cfg]}/fold_{k}/validation/{case}.nii.gz" for k in range(5)]
    hits = [h for h in hits if os.path.exists(h)]
    assert len(hits) == 1, (cfg, case, hits)
    return hits[0]


def main():
    cases = sorted(f[:-7] for f in os.listdir(LABELS) if f.endswith(".nii.gz"))
    assert len(cases) == 26, len(cases)
    rows, spur_rows = [], []
    for case in cases:
        img = nib.load(f"{LABELS}/{case}.nii.gz")
        gt = np.rint(img.get_fdata()).astype(int)
        vox = float(np.prod(img.header.get_zooms()[:3]))
        for cfg in TRAINER:
            for setting, mpath, ppath in [
                ("pretrained", f"{NEW}/{cfg}_pretrained_train/{case}.nii.gz", f"{NEW}/{cfg}_pretrained_train/{case}.npz"),
                ("finetune", oof_path(cfg, case), None)]:
                pred = np.rint(nib.load(mpath).get_fdata()).astype(int)
                assert pred.shape == gt.shape, (case, cfg, setting, pred.shape, gt.shape)
                prob = None
                if ppath and os.path.exists(ppath):
                    prob = np.load(ppath)["probabilities"].astype(np.float32).transpose(0, 3, 2, 1)
                    assert prob.shape[1:] == gt.shape, (prob.shape, gt.shape)
                for region, (labels, ch) in REGIONS.items():
                    g, p = np.isin(gt, labels), np.isin(pred, labels)
                    g_lab, g_ids = components(g, vox)
                    p_lab, p_ids = components(p, vox)
                    g_kept = np.isin(g_lab, g_ids)
                    for i in g_ids:
                        m = g_lab == i
                        rows.append({"case": case, "split": "train_oof", "config": cfg, "setting": setting,
                                     "region": region, "lesion": int(i), "size_mm3": float(m.sum() * vox),
                                     "detected": bool(p[m].any()),
                                     "max_prob": float(prob[ch][m].max()) if prob is not None else np.nan})
                    spur_rows.append({"case": case, "split": "train_oof", "config": cfg, "setting": setting,
                                      "region": region,
                                      "spurious": int(sum(not g_kept[p_lab == j].any() for j in p_ids)),
                                      "dice": float(2 * (g & p).sum() / max(g.sum() + p.sum(), 1))})
        print(case, flush=True)
    les = pd.DataFrame(rows)
    sp = pd.DataFrame(spur_rows)
    les.to_csv(os.path.join(OUT, "lesion_response_train_lesions.csv"), index=False)
    sp.to_csv(os.path.join(OUT, "lesion_response_train_case_metrics.csv"), index=False)

    # pool with the 10 test cases (same settings as reported for the test set)
    keep = lambda d: d[d.config.isin(TRAINER) & d.setting.isin(["pretrained", "finetune"])].assign(split="test")
    les_t = keep(pd.read_csv(os.path.join(OUT, "lesion_response_lesions.csv")))
    sp_t = keep(pd.read_csv(os.path.join(OUT, "lesion_response_case_metrics.csv")))
    allles = pd.concat([les_t, les], ignore_index=True)
    allsp = pd.concat([sp_t, sp], ignore_index=True)
    allles["no_response"] = allles.max_prob < 0.1
    allles.loc[allles.max_prob.isna(), "no_response"] = np.nan
    allles["size_bin"] = pd.cut(allles.size_mm3, [0, 100, 1000, np.inf],
                                labels=["20-100 mm3", "100-1000 mm3", ">1000 mm3"])
    out = []
    for split_name, sel in [("test (10)", ["test"]), ("train_oof (26)", ["train_oof"]), ("all (36)", ["test", "train_oof"])]:
        L, S = allles[allles.split.isin(sel)], allsp[allsp.split.isin(sel)]
        s = L.groupby(["region", "config", "setting"]).agg(
            n_lesions=("detected", "size"), detected=("detected", "sum"),
            n_with_prob=("max_prob", "count"),  # no_response is defined only for these lesions
            no_response=("no_response", "sum"), median_max_prob=("max_prob", "median")).reset_index()
        s = s.merge(S.groupby(["region", "config", "setting"]).agg(
            n_cases=("case", "nunique"), spurious=("spurious", "sum"),
            cases_with_spurious=("spurious", lambda x: int((x > 0).sum())),
            mean_case_dice=("dice", "mean")).reset_index())
        s.insert(0, "cases", split_name)
        out.append(s)
    summ = pd.concat(out, ignore_index=True)
    summ.to_csv(os.path.join(OUT, "lesion_response_36_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    bins = allles[allles.region == "TC"].groupby(["split", "config", "setting", "size_bin"], observed=True).agg(
        n=("detected", "size"), detected=("detected", "sum"), n_with_prob=("max_prob", "count"),
        no_response=("no_response", "sum")).reset_index()
    bins.to_csv(os.path.join(OUT, "lesion_response_36_tc_by_size.csv"), index=False)
    print(bins.to_string(index=False))


if __name__ == "__main__":
    main()
