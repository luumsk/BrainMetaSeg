"""What does fine-tuning change in the learned representation? (no training)

For one configuration (TverskyBCE = PlainConvUNet, or SegResNet), compares the
BraTS-MET model used as initialisation ("pretrained", fold_all) with the five
SBT fine-tuned fold models, directly on their internal features:

  A. Stage-wise similarity (linear CKA) between pretrained and fine-tuned
     encoder features, on random patches of the 10 SBT test cases and of 10
     unseen BraTS-MET validation cases (Dataset111 imagesTs, never used for
     training). Reference: CKA between two fine-tuned fold models, i.e. how
     much two runs that differ only in their SBT training split disagree.
  B. Dataset probe:
     can a linear classifier tell a BraTS-MET patch from an SBT patch from each
     stage's features? Case-grouped 5-fold CV, balanced accuracy.
  C. Lesion level, SBT test tumor-core lesions (labels 1+3, 26-connected,
     >= 20 mm^3, as in utils/lesion_detection_bootstrap.py): a patch centred on each lesion is
     passed through each model; from the last decoder stage the lesion
     embedding (mean feature inside the lesion) and the background centroid
     (brain voxels of the patch outside the whole tumor) are compared
     (distance / background spread), and the model response
     is the maximum TC probability inside the lesion.

Features of a stage are global-average-pooled over the patch for A and B.
Patches are sampled once with a fixed seed and shared by all models.

Usage: python representation_probe.py <config> [n_random_patches_per_case]
Outputs: ../results/representation_<config>_*.csv, ../results/representation_<config>_features.npz
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nnunet_utils import MODELS, RAW_BRATS, RAW_SBT, case_ids, device, load_network, make_predictor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
cfg = sys.argv[1]
N_RAND = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ARCH = MODELS[cfg]["arch"]
RNG = np.random.default_rng(42)
DEV = device()
STRUCT26 = np.ones((3, 3, 3), dtype=bool)


def stage_modules(net):
    if ARCH == "plain":
        return list(net.encoder.stages), net.decoder.stages[-1]
    return list(net.down_layers), net.up_layers[-1]


def load_all():
    d, f = MODELS[cfg]["pretrained"]
    nets = {"pretrained": load_network(d, f[0], ARCH)[0]}
    d, folds = MODELS[cfg]["finetune"]
    for k in folds:
        nets[f"finetune_f{k}"] = load_network(d, k, ARCH)[0]
    for n in nets.values():
        n.eval().to(DEV)
    return nets


def preprocess_case(pred, raw, split, case, with_seg):
    rw = pred.plans_manager.image_reader_writer_class()
    files = [os.path.join(raw, split, f"{case}_{c:04d}.nii.gz") for c in range(4)]
    img, props = rw.read_images(files)
    seg = None
    if with_seg:
        seg, _ = rw.read_seg(os.path.join(raw, split.replace("images", "labels"), f"{case}.nii.gz"))
        seg = np.round(seg)  # SBT labels are int16 with scale slope (see lesion_detection_bootstrap.py)
    pp = pred.configuration_manager.preprocessor_class(verbose=False)
    data, seg_pp = pp.run_case_npy(img, seg, props, pred.plans_manager, pred.configuration_manager,
                                   pred.dataset_json)
    spacing = pred.configuration_manager.spacing
    return data.astype(np.float32), (None if seg_pp is None else seg_pp[0]), float(np.prod(spacing))


def crop(data, center, ps):
    """Crop a patch of size ps centred at center, zero-padded at the border."""
    out = np.zeros((data.shape[0], *ps), dtype=np.float32)
    src, dst = [], []
    for c, p, s in zip(center, ps, data.shape[1:]):
        lo = int(c) - p // 2
        a, b = max(lo, 0), min(lo + p, s)
        src.append(slice(a, b))
        dst.append(slice(a - lo, b - lo))
    out[(slice(None), *dst)] = data[(slice(None), *src)]
    return out, src, dst


def forward(net, patch):
    feats = []
    encs, last_dec = stage_modules(net)
    hooks = [m.register_forward_hook(lambda _m, _i, o: feats.append(o)) for m in encs]
    dec = []
    hooks.append(last_dec.register_forward_hook(lambda _m, _i, o: dec.append(o)))
    with torch.no_grad():
        logits = net(torch.from_numpy(patch)[None].to(DEV))
    for h in hooks:
        h.remove()
    if isinstance(logits, (list, tuple)):
        logits = logits[0]
    pooled = [f.mean(dim=(2, 3, 4))[0].float().cpu().numpy() for f in feats]
    return pooled, dec[0][0].float().cpu().numpy(), torch.sigmoid(logits[0]).float().cpu().numpy()


def linear_cka(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return float(np.linalg.norm(a.T @ b) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    d, f = MODELS[cfg]["pretrained"]
    pred = make_predictor(d, f, ARCH, use_mirroring=False)
    ps = list(pred.configuration_manager.patch_size)
    nets = load_all()
    names = list(nets)
    sbt_cases = case_ids(RAW_SBT, "imagesTs")
    brats_cases = case_ids(RAW_BRATS, "imagesTs")[:10]

    rand_rows, rand_feats = [], {n: [] for n in names}
    lesion_rows = []
    for source, raw, cases in (("SBT", RAW_SBT, sbt_cases), ("BraTS-MET", RAW_BRATS, brats_cases)):
        for case in cases:
            data, seg, vox_mm3 = preprocess_case(pred, raw, "imagesTs", case, with_seg=(source == "SBT"))
            brain = np.any(data != 0, axis=0)
            coords = np.argwhere(brain)
            centers = coords[RNG.choice(len(coords), N_RAND, replace=False)]
            for j, c in enumerate(centers):
                patch, _, _ = crop(data, c, ps)
                for n in names:
                    pooled, _, _ = forward(nets[n], patch)
                    rand_feats[n].append(pooled)
                rand_rows.append({"source": source, "case": case, "patch": j})
            if source != "SBT":
                print(source, case, f"{time.time() - t0:.0f}s", flush=True)
                continue
            # lesion-centred patches, tumor core = labels 1 and 3
            tc = np.isin(seg, (1, 3))
            wt = seg > 0
            lab, n_les = ndimage.label(tc, structure=STRUCT26)
            for les in range(1, n_les + 1):
                m = lab == les
                size_mm3 = float(m.sum() * vox_mm3)
                if size_mm3 < 20:
                    continue
                c = np.round(ndimage.center_of_mass(m)).astype(int)
                patch, src, dst = crop(data, c, ps)
                m_p = np.zeros(ps, dtype=bool)
                m_p[tuple(dst)] = m[tuple(src)]
                bg_p = np.zeros(ps, dtype=bool)
                bg_p[tuple(dst)] = (brain & ~wt)[tuple(src)]
                for n in names:
                    _, dec, prob = forward(nets[n], patch)
                    emb = dec[:, m_p]                      # C x n_lesion_voxels
                    bg = dec[:, bg_p]
                    if bg.shape[1] > 20000:
                        bg = bg[:, RNG.choice(bg.shape[1], 20000, replace=False)]
                    mu_l, mu_b = emb.mean(1), bg.mean(1)
                    spread = np.sqrt(bg.var(1).sum())
                    # TC channel: regions are ordered WT, TC, ET in the network output
                    lesion_rows.append({"case": case, "lesion": les, "size_mm3": size_mm3, "model": n,
                                        "dist_to_bg": float(np.linalg.norm(mu_l - mu_b) / (spread + 1e-8)),
                                        "cos_to_bg": float(mu_l @ mu_b / (np.linalg.norm(mu_l) * np.linalg.norm(mu_b) + 1e-8)),
                                        "max_prob_tc": float(prob[1][m_p].max()),
                                        "mean_prob_tc": float(prob[1][m_p].mean())})
            print(source, case, f"{n_les} TC components", f"{time.time() - t0:.0f}s", flush=True)

    meta = pd.DataFrame(rand_rows)
    n_stage = len(rand_feats[names[0]][0])
    F = {n: [np.stack([p[s] for p in rand_feats[n]]) for s in range(n_stage)] for n in names}
    np.savez_compressed(os.path.join(OUT, f"representation_{cfg}_features.npz"),
                        **{f"{n}_stage{s}": F[n][s] for n in names for s in range(n_stage)},
                        source=meta.source.to_numpy(), case=meta.case.to_numpy())

    ft = [n for n in names if n.startswith("finetune")]
    cka_rows = []
    for src in ("SBT", "BraTS-MET"):
        idx = (meta.source == src).to_numpy()
        for s in range(n_stage):
            pre_ft = [linear_cka(F["pretrained"][s][idx], F[n][s][idx]) for n in ft]
            ft_ft = [linear_cka(F[a][s][idx], F[b][s][idx]) for i, a in enumerate(ft) for b in ft[i + 1:]]
            cka_rows.append({"patches_from": src, "stage": s, "cka_pretrained_vs_finetuned_mean": np.mean(pre_ft),
                             "cka_pretrained_vs_finetuned_min": np.min(pre_ft),
                             "cka_finetuned_vs_finetuned_mean": np.mean(ft_ft), "n_patches": int(idx.sum())})
    cka = pd.DataFrame(cka_rows)
    cka.to_csv(os.path.join(OUT, f"representation_{cfg}_cka.csv"), index=False)
    print(cka.round(3).to_string(index=False))

    y = (meta.source == "SBT").to_numpy().astype(int)
    groups = meta.case.to_numpy()
    probe_rows = []
    for n in names:
        for s in range(n_stage):
            X = F[n][s]
            pred_y = np.zeros_like(y)
            for tr, te in GroupKFold(5).split(X, y, groups):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
                clf.fit(X[tr], y[tr])
                pred_y[te] = clf.predict(X[te])
            probe_rows.append({"model": n, "stage": s, "dataset_probe_bacc": balanced_accuracy_score(y, pred_y)})
    probe = pd.DataFrame(probe_rows)
    probe.to_csv(os.path.join(OUT, f"representation_{cfg}_dataset_probe.csv"), index=False)
    probe["kind"] = np.where(probe.model == "pretrained", "pretrained", "finetuned")
    print(probe.groupby(["kind", "stage"]).dataset_probe_bacc.agg(["mean", "min", "max"]).round(3).to_string())

    les = pd.DataFrame(lesion_rows)
    les.to_csv(os.path.join(OUT, f"representation_{cfg}_lesions.csv"), index=False)
    les["kind"] = np.where(les.model == "pretrained", "pretrained", "finetuned")
    les["size_bin"] = pd.cut(les.size_mm3, [0, 100, 1000, np.inf], labels=["20-100", "100-1000", ">1000"])
    print(les.groupby(["size_bin", "kind"], observed=True)[["dist_to_bg", "max_prob_tc"]].median().round(3).to_string())
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
