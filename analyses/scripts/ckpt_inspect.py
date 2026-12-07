"""Inspect the SBT checkpoints: architecture keys, shapes, and which BraTS
checkpoint each SBT fine-tuning run started from (cosine similarity of
weights to every candidate pretrained checkpoint)."""
import os, sys, torch, itertools
R = os.path.join(os.environ["BRAINMETASEG_DATA"], "nnUNet_results")
pre = {
 "tv_aligned_all": f"{R}/Dataset111_Meta/nnUNetTrainer_TverskyBCE__nnUNetPlans_aligned__3d_fullres/fold_all/checkpoint_final.pth",
 "sg_pretrain_all": f"{R}/Dataset111_Meta/nnUNetTrainerSegResNet__nnUnetPlansPretraining__3d_fullres/fold_all/checkpoint_final.pth",
 **{f"tv_f{f}": f"{R}/Dataset111_Meta/nnUNetTrainer_TverskyBCE__nnUNetPlans__3d_fullres/fold_{f}/checkpoint_final.pth" for f in range(5)},
 **{f"sg_f{f}": f"{R}/Dataset111_Meta/nnUNetTrainerSegResNet__nnUNetPlans__3d_fullres/fold_{f}/checkpoint_final.pth" for f in range(5)},
}
ft = {
 "default": f"{R}/Dataset222_SBT/nnUNetTrainer_DefaultLoss__nnUNetPlans__3d_fullres",
 "tverskybce": f"{R}/Dataset222_SBT/nnUNetTrainer_TverskyBCE__nnUNetPlans__3d_fullres",
 "segresnet": f"{R}/Dataset222_SBT/nnUNetTrainerSegResNet__nnUNetPlans__3d_fullres",
}
def load(p):
    c = torch.load(p, map_location="cpu")
    return c["network_weights"], c.get("init_args", {}), c.get("trainer_name")
P = {k: load(v) for k, v in pre.items()}
for k,(w,a,t) in P.items():
    print(k, t, len(w), "epochs?", "plans" , a.get("plans",{}).get("plans_name"))
def cos(a, b):
    ks = [k for k in a if k in b and a[k].shape == b[k].shape and a[k].dtype.is_floating_point and "num_batches" not in k]
    if not ks: return None, 0
    va = torch.cat([a[k].flatten().float() for k in ks]); vb = torch.cat([b[k].flatten().float() for k in ks])
    return float(torch.nn.functional.cosine_similarity(va, vb, dim=0)), len(ks)
for cfg, d in ft.items():
    for f in range(5):
        w, a, t = load(f"{d}/fold_{f}/checkpoint_final.pth")
        res = {k: cos(w, P[k][0]) for k in P}
        res = {k: v for k, v in res.items() if v[0] is not None}
        best = sorted(res.items(), key=lambda x: -x[1][0])[:3]
        print(cfg, f, t, a.get("plans",{}).get("plans_name"), [(k, round(v[0],3), v[1]) for k, v in best])
