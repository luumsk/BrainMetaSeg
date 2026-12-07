"""Inference only: predict the 10 SBT test cases with a stored model and save
the segmentation (.nii.gz, same geometry as the input) and the region
probabilities (WT, TC, ET; float16, .npz).

Usage: python run_inference.py <config> <setting> [--mirror] [--train]
  --train: predict the 26 SBT training cases (imagesTr) instead of the 10 test cases;
           output folder gets the suffix _train
  config:  tverskybce | segresnet
  setting: pretrained (BraTS-MET fold_all model applied to SBT without any
           SBT training, i.e. no local adaptation) | finetune (5-fold ensemble)
Outputs: $BRAINMETASEG_DATA/analyses_2026-11/preds/<config>_<setting>[_mirror]/
"""
import os
import sys
import time

import numpy as np

from nnunet_utils import DATA, MODELS, case_ids, make_predictor, predict_case

cfg, setting = sys.argv[1], sys.argv[2]
mirror = "--mirror" in sys.argv
split = "imagesTr" if "--train" in sys.argv else "imagesTs"
out = f"{DATA}/analyses_2026-11/preds/{cfg}_{setting}{'_mirror' if mirror else ''}{'_train' if split == 'imagesTr' else ''}"
os.makedirs(out, exist_ok=True)
d, folds = MODELS[cfg][setting]
pred = make_predictor(d, folds, MODELS[cfg]["arch"], use_mirroring=mirror)
rw = pred.plans_manager.image_reader_writer_class()
print(f"model {d} folds {folds} mirroring {mirror}", flush=True)
for c in case_ids(split=split):
    if os.path.exists(f"{out}/{c}.npz"):
        print(c, "exists, skipped", flush=True)
        continue
    t = time.time()
    seg, prob, props = predict_case(pred, c, split=split)
    rw.write_seg(seg, f"{out}/{c}.nii.gz", props)
    np.savez_compressed(f"{out}/{c}.npz", probabilities=prob)
    print(c, f"{time.time() - t:.0f}s", flush=True)
print("done", flush=True)
