"""Package the trained nnU-Net models of the paper for Zenodo.

One zip per model, in the nnU-Net v2 results layout
(DatasetXXX_Name/<trainer>__<plans>__3d_fullres/fold_k/...), so each zip can be installed
with `nnUNetv2_install_pretrained_model_from_zip`. checkpoint_final.pth is copied without
optimizer_state and grad_scaler_state (inference does not use them); network_weights are
checked to be bit-identical to the original. checkpoint_best.pth and the validation
predictions are not included. In SBT zips the case identifiers in the training logs are
replaced by <case>, and dataset_fingerprint.json is left out.

Usage: BRAINMETASEG_DATA=/path/to/data python scripts/export_zenodo_weights.py [OUT_DIR]
"""
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import torch

RESULTS = Path(os.environ["BRAINMETASEG_DATA"]) / "nnUNet_results"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "zenodo_upload")
FOLDS = [f"fold_{k}" for k in range(5)]
DROP = ("optimizer_state", "grad_scaler_state")
PRIVATE_ID = b"SBT-MET"  # prefix of SBT case identifiers; must not appear in any released file
CASE_RE = re.compile(rb"SBT-MET-[A-Za-z0-9-]+")

# zip name -> (dataset folder, model folder, folds, include dataset_fingerprint.json)
MODELS = {
    # BraTS-METS 2024, all 652 training cases, 200 epochs: the starting points for fine-tuning
    "BraTSMETS_pretrained_TverskyBCE": ("Dataset111_Meta", "nnUNetTrainer_TverskyBCE__nnUNetPlans_aligned__3d_fullres", ["fold_all"], True),
    "BraTSMETS_pretrained_SegResNet": ("Dataset111_Meta", "nnUNetTrainerSegResNet__nnUnetPlansPretraining__3d_fullres", ["fold_all"], True),
    # BraTS-METS 2024, 5-fold cross-validation, 500 epochs
    "BraTSMETS_5fold_TverskyBCE": ("Dataset111_Meta", "nnUNetTrainer_TverskyBCE__nnUNetPlans__3d_fullres", FOLDS, True),
    "BraTSMETS_5fold_SegResNet": ("Dataset111_Meta", "nnUNetTrainerSegResNet__nnUNetPlans__3d_fullres", FOLDS, True),
    # SBT, fine-tuned from BraTS-METS, 5-fold cross-validation, 100 epochs
    "SBT_finetuned_DefaultLoss": ("Dataset222_SBT", "nnUNetTrainer_DefaultLoss__nnUNetPlans__3d_fullres", FOLDS, False),
    "SBT_finetuned_TverskyBCE": ("Dataset222_SBT", "nnUNetTrainer_TverskyBCE__nnUNetPlans__3d_fullres", FOLDS, False),
    "SBT_finetuned_SegResNet": ("Dataset222_SBT", "nnUNetTrainerSegResNet__nnUNetPlans__3d_fullres", FOLDS, False),
}


def strip(ckpt_path: Path) -> tuple[bytes, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ref = {k: v.clone() for k, v in ck["network_weights"].items()}
    for k in DROP:
        ck.pop(k, None)
    buf = io.BytesIO()
    torch.save(ck, buf)
    back = torch.load(io.BytesIO(buf.getvalue()), map_location="cpu", weights_only=False)
    assert back["network_weights"].keys() == ref.keys()
    assert all(torch.equal(back["network_weights"][k], ref[k]) for k in ref), ckpt_path
    return buf.getvalue(), ck["init_args"]


def add(z: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    assert PRIVATE_ID not in data, f"case identifier found in {arcname}"
    z.writestr(arcname, data)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, (ds, model, folds, fingerprint) in MODELS.items():
        src = RESULTS / ds / model
        root = f"{ds}/{model}"
        zpath = OUT / f"{name}.zip"
        init_args = None
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for fold in folds:
                fd = src / fold
                ck, init_args = strip(fd / "checkpoint_final.pth")
                add(z, f"{root}/{fold}/checkpoint_final.pth", ck)
                for f in sorted(fd.glob("debug.json")) + sorted(fd.glob("progress.png")) + sorted(fd.glob("training_log*.txt")):
                    data = f.read_bytes()
                    if ds == "Dataset222_SBT" and f.suffix == ".txt":
                        data = CASE_RE.sub(b"<case>", data)
                    add(z, f"{root}/{fold}/{f.name}", data)
            # fold_all-only folders keep plans and dataset.json inside the checkpoint
            for fname, key in (("plans.json", "plans"), ("dataset.json", "dataset_json")):
                p = src / fname
                data = p.read_bytes() if p.exists() else json.dumps(init_args[key], indent=4).encode()
                add(z, f"{root}/{fname}", data)
            if fingerprint and (src / "dataset_fingerprint.json").exists():
                add(z, f"{root}/dataset_fingerprint.json", (src / "dataset_fingerprint.json").read_bytes())
        h = hashlib.sha256(zpath.read_bytes()).hexdigest()
        sums.append(f"{h}  {zpath.name}")
        print(f"{zpath.name}: {zpath.stat().st_size / 2**20:.0f} MiB", flush=True)
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
