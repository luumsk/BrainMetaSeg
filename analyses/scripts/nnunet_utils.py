"""Shared helpers for the analyses (inference only, no training).

Models are loaded from $BRAINMETASEG_DATA/nnUNet_results with nnU-Net v2
(tested with v2.1.1), installed with the custom trainers as in the main README. The network is
built here instead of by nnU-Net's trainer lookup, because the TverskyBCE
trainer lives in BrainMetaSeg/trainers and is not inside the nnunetv2 package.
Both PlainConvUNet configurations (DefaultLoss, TverskyBCE) use the standard
nnUNetTrainer network; SegResNet uses the MONAI SegResNet of
nnUNetTrainerSegResNet.

Inference runs on Apple MPS (PyTorch 2.5.1). The original predictions were made
with PyTorch 2.0.1 on CUDA; check_reproduction.py measures the agreement.
"""
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor  # noqa: E402
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager  # noqa: E402
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer  # noqa: E402
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerSegResNet import nnUNetTrainerSegResNet  # noqa: E402

DATA = os.environ["BRAINMETASEG_DATA"]  # holds nnUNet_raw, nnUNet_results, nnUNet_predictions
RESULTS = f"{DATA}/nnUNet_results"
RAW_SBT = f"{DATA}/nnUNet_raw/Dataset222_SBT"
RAW_BRATS = f"{DATA}/nnUNet_raw/Dataset111_Meta"
PREDS = f"{DATA}/nnUNet_predictions/Dataset222_SBT"

# Model folders. "finetune" = SBT checkpoints (verified by weight cosine
# similarity to be initialised from the BraTS fold_all checkpoint, see
# ckpt_inspect.py); "pretrained" = BraTS-MET fold_all checkpoint used as init.
MODELS = {
    "tverskybce": {
        "finetune": (f"{RESULTS}/Dataset222_SBT/nnUNetTrainer_TverskyBCE__nnUNetPlans__3d_fullres", (0, 1, 2, 3, 4)),
        "pretrained": (f"{RESULTS}/Dataset111_Meta/nnUNetTrainer_TverskyBCE__nnUNetPlans_aligned__3d_fullres", ("all",)),
        "arch": "plain",
    },
    "segresnet": {
        "finetune": (f"{RESULTS}/Dataset222_SBT/nnUNetTrainerSegResNet__nnUNetPlans__3d_fullres", (0, 1, 2, 3, 4)),
        "pretrained": (f"{RESULTS}/Dataset111_Meta/nnUNetTrainerSegResNet__nnUnetPlansPretraining__3d_fullres", ("all",)),
        "arch": "segresnet",
    },
}


def device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _plans_and_json(model_dir):
    plans = json.load(open(os.path.join(model_dir, "plans.json"))) if os.path.exists(
        os.path.join(model_dir, "plans.json")) else None
    djson = json.load(open(os.path.join(model_dir, "dataset.json"))) if os.path.exists(
        os.path.join(model_dir, "dataset.json")) else None
    return plans, djson


def load_network(model_dir, fold, arch, checkpoint="checkpoint_final.pth"):
    """Return (network, plans_manager, configuration_manager, dataset_json, params, mirror_axes)."""
    ck = torch.load(os.path.join(model_dir, f"fold_{fold}", checkpoint), map_location="cpu", weights_only=False)
    plans, djson = _plans_and_json(model_dir)
    if plans is None:  # fold_all-only folders keep plans inside the checkpoint
        plans = ck["init_args"]["plans"]
    if djson is None:
        djson = ck["init_args"]["dataset_json"]
    pm = PlansManager(plans)
    cfg = ck["init_args"]["configuration"]
    cm = pm.get_configuration(cfg)
    n_in = len(djson["channel_names"])
    builder = nnUNetTrainerSegResNet if arch == "segresnet" else nnUNetTrainer
    net = builder.build_network_architecture(pm, djson, cm, n_in, enable_deep_supervision=False)
    net.load_state_dict(ck["network_weights"])
    mirror = ck.get("inference_allowed_mirroring_axes")
    return net, pm, cm, djson, ck["network_weights"], mirror


def make_predictor(model_dir, folds, arch, use_mirroring=True, tile_step_size=0.5):
    params = []
    net = pm = cm = djson = mirror = None
    for f in folds:
        net, pm, cm, djson, w, mirror = load_network(model_dir, f, arch)
        params.append(w)
    pred = nnUNetPredictor(tile_step_size=tile_step_size, use_gaussian=True, use_mirroring=use_mirroring,
                           perform_everything_on_device=False, device=device(), verbose=False,
                           allow_tqdm=False)
    pred.manual_initialization(net, pm, cm, params, djson, "manual", mirror)
    pred.network = pred.network.to(device())
    return pred


def case_ids(raw=RAW_SBT, split="imagesTs"):
    files = sorted(os.listdir(os.path.join(raw, split)))
    return sorted({f.rsplit("_", 1)[0] for f in files if f.endswith(".nii.gz")})


def read_case(pred, case, raw=RAW_SBT, split="imagesTs"):
    files = [os.path.join(raw, split, f"{case}_{c:04d}.nii.gz") for c in range(4)]
    rw = pred.plans_manager.image_reader_writer_class()
    img, props = rw.read_images(files)
    return img, props


def preprocess(pred, img, props):
    """In-process nnU-Net preprocessing (the DataLoader-based adapter hangs under macOS spawn)."""
    pp = pred.configuration_manager.preprocessor_class(verbose=False)
    data, _ = pp.run_case_npy(img, None, props, pred.plans_manager, pred.configuration_manager,
                                     pred.dataset_json)
    return torch.from_numpy(data).float().contiguous(), props


def predict_case(pred, case, raw=RAW_SBT, split="imagesTs"):
    """Return (segmentation in label space, region probabilities [WT, TC, ET] float16, props)
    in the original image space, using nnU-Net's own resampling/export logic."""
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    img, props = read_case(pred, case, raw, split)
    data, props = preprocess(pred, img, props)
    logits = pred.predict_logits_from_preprocessed_data(data).cpu()
    seg, prob = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits, pred.plans_manager, pred.configuration_manager, pred.label_manager, props,
        return_probabilities=True)
    return seg.astype(np.uint8), prob.astype(np.float16), props
