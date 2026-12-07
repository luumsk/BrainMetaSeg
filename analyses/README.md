# Lesion-level and representation analyses

Follow-up analyses on the 10 SBT test patients, plus the 26 training patients where noted. They compare three ways to get a model for the local clinic: the BraTS-METS model used as it is, the same model fine-tuned on 26 SBT scans, and a model trained from scratch on those scans.
They run inference only; no model is trained.

## Findings

| Model on the 10 test patients | Tumor-core lesions found (of 33) | False lesions |
| --- | --- | --- |
| BraTS-METS model as it is | 33 (TverskyBCE), 32 (SegResNet) | 272, 71 |
| Fine-tuned on 26 SBT scans | 31, 29 | 0, 0 |
| Trained from scratch | 27, 25 | 1, 1 |

- **The public model already finds the lesions; fine-tuning removes false alarms.** The lesions it loses after fine-tuning are all small (20–100 mm³). The 26 training patients, each predicted by a fold model that did not train on it, show the same pattern.
- **The false lesions lie inside the brain.** None of them falls outside the non-zero image region, so skull stripping is not the cause.
- **Fine-tuning changes the later layers more than the early ones.** On SBT patches, the first encoder stage stays close to the pretrained model (linear CKA 0.94–0.96); later stages change more.

Lesions are tumor-core (labels 1 + 3) 26-connected components of at least 20 mm³; a lesion is found if any predicted voxel overlaps it.

## Scripts

All scripts read `BRAINMETASEG_DATA`, the folder that holds `nnUNet_raw`, `nnUNet_results` and `nnUNet_predictions`.
Run them from `analyses/scripts/`. Model inference needs nnU-Net v2 with the custom trainers (see the [main README](../README.md#installation)); it uses Apple MPS if available, otherwise CPU.

```bash
export BRAINMETASEG_DATA=/path/to/data
cd analyses/scripts

# 1. Predict SBT with the BraTS-METS model as it is and with the fine-tuned ensemble
python run_inference.py tverskybce pretrained            # add --train for the 26 training cases
python run_inference.py tverskybce finetune
python run_inference.py segresnet pretrained

# 2. Lesion-level comparison on the test set, then on all 36 cases
python lesion_response.py
python lesion_response_train.py

# 3. Where the false lesions are, and a QC figure for one case
python fp_location.py
python fp_figure.py CASE_ID

# 4. What fine-tuning changes inside the network
python representation_probe.py tverskybce
python representation_probe.py segresnet
```

| Script | Purpose | Output in `results/` |
| --- | --- | --- |
| `run_inference.py` | Predict SBT with a stored model | `$BRAINMETASEG_DATA/analyses_2026-11/preds/` |
| `lesion_response.py` | Lesions found, missed, false; per size | `lesion_response_{lesions,summary,tc_by_size,case_metrics}.csv` |
| `lesion_response_train.py` | Same on the 26 training cases | `lesion_response_train_*.csv`, `lesion_response_36_*.csv` |
| `fp_location.py` | Location and size of false lesions | `fp_location.csv` |
| `fp_figure.py` | QC slices with false lesions | `fp_qc_<case>.png` (not in git: patient images) |
| `representation_probe.py` | CKA, dataset probe, lesion features | `representation_<config>_{cka,dataset_probe,lesions}.csv` |
| `check_reproduction.py` | Re-run a stored ensemble, compare masks | printed to the console |
| `ckpt_inspect.py` | Which BraTS checkpoint each fine-tune started from | printed to the console |
| `nnunet_utils.py` | Shared model loading and inference | — |

The new predictions were made on Apple MPS (PyTorch 2.5–2.8, no test-time mirroring). The detection counts for fine-tuned and scratch models use the original CUDA ensemble masks, so they match the main README.
