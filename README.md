# Transfer Learning Approaches for Brain Metastases Screenings

[![Biomedicines-2024](https://img.shields.io/badge/Biomedicines-2024-blue)](https://doi.org/10.3390/biomedicines12112561)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fbiomedicines12112561-blue)](https://doi.org/10.3390/biomedicines12112561)
[![Weights](https://img.shields.io/badge/Weights-10.5281%2Fzenodo.24947439-1682D4)](https://doi.org/10.5281/zenodo.24947439)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)

Code for training nnU-Net models on brain metastasis MRI: pretrained on public BraTS Metastasis 2024 scans, then fine-tuned on a small clinical dataset, and compared with the same models trained from scratch.

<p align="center">
  <img src="img/teaser/fig_teaser.png" width="100%" alt="Two setup panels and two result panels: 652 public scans against 26 local scans; each model is pretrained on the public scans and fine-tuned on the local ones, trained from scratch on the local ones, or used as is; the fine-tuned models detect more tumor-core lesions than scratch-trained ones, mostly small ones, and have none of the 343 false lesions of the public model used as is.">
</p>

**Fine-tuning a public model on only 26 local scans finds more lesions than training from scratch, and removes the false alarms of the public model used as is.**
*More lesions found*: share of tumor-core lesions detected in 10 held-out local patients, pooled over three model configurations (blue: fine-tuned, grey: from scratch). *Fewer false alarms*: tumor-core lesions found and false lesions, summed over the two configurations also run as is.

## Main findings

- **Pretraining on public data helps when local data is scarce.** Fine-tuned models beat the same models trained from scratch in most test patients and on most metrics. The gains are small, but they mostly point the same way across the three configurations.
- **Compared with training from scratch, the gain comes from detection, not from better outlines.** Large lesions are found either way. Pretrained models find more of the small tumor-core lesions that scratch-trained models miss. Missing a lesion also inflates the boundary distance (HD95), which is where fine-tuning helps most.
- **Compared with using the public model as it is, fine-tuning mainly removes false alarms.** The pretrained model alone already finds nearly every lesion on the local scans, but it also marks many false lesions inside the brain. Fine-tuning on 26 local scans removes them and loses a few small true lesions.
- **Edema does not benefit.** The whole-tumor region, which is dominated by edema, is segmented about equally well with or without pretraining.
- **Small, scattered metastases are still missed.** In an expert review, fine-tuned models missed some small lesions even in cases with high overlap scores, so a high Dice does not mean a complete screening.

Detailed scores and p-values are in [`scores/statistical_tests_2026-09-29.csv`](scores/statistical_tests_2026-09-29.csv). They come from a later re-evaluation; the paper reports the original evaluation, where the gain was not statistically significant.

## Comparison with related work

Earlier models on Russian clinical data were trained from scratch on large in-house sets. Transfer studies for brain tumors used European, US or public data.
This work is the first test of transfer from public metastasis data to a small Russian clinical dataset (26 training scans).

What this work adds is the setting and a fuller check, not higher scores:

- **New setting:** public metastasis data transferred to a small Russian clinical dataset.
- **Matched pretraining:** pretrained on metastases, not on glioma.
- **Fuller check:** the only work in the table that compares with training from scratch, counts detected lesions and has experts review the outputs.

The scores cannot be compared across rows, because each work tests on different data. The gain over training from scratch is small and comes from 10 test patients.

| Work | Tumor | Pretrained on | Target data | vs scratch | Lesion detection | Expert review |
| --- | --- | --- | --- | --- | --- | --- |
| [Shirokikh et al. (2021)](https://arxiv.org/abs/2108.09535) | Metastases, meningioma, schwannoma | — | Private · Moscow, Russia | — | ✅ | ✅ |
| [Huang et al. (2024)](https://github.com/YixingHuang/DeepMedicPytorch) | Metastases | Private · Erlangen, Germany | Private · Zurich; public · Stanford | ✅ | ✅ | ❌ |
| [Tabassum et al. (2025)](https://doi.org/10.1038/s41598-025-20957-z) | Metastases, meningioma | Public · BraTS 2020 glioma | Public · BraTS 2023 | ❌ | ❌ | ❌ |
| [Boyd et al. (2023)](https://doi.org/10.1101/2023.06.29.23292048) | Pediatric low-grade glioma | Public · BraTS 2021 adult glioma | Consortium · CBTN | ✅ | ❌ | ✅ |
| **This work** | **Metastases** | **Public · BraTS-METS 2024** | **Private · Novosibirsk, Russia** | ✅ | ✅ | ✅ |

✅ studied, ❌ not studied, — not applicable (no pretraining). Target data is what the model is trained or fine-tuned on for the final test.

## Repository layout

| Folder | Contents |
| --- | --- |
| [`trainers/`](trainers/) | Custom nnU-Net trainers (three configurations) |
| [`compute_metrics.py`](compute_metrics.py) | DSC, HD95, sensitivity for ET/TC/WT |
| [`scores/`](scores/) | Per-patient test scores and test results |
| [`utils/`](utils/README.md) | Statistical tests, longitudinal tracking tools |
| [`analyses/`](analyses/README.md) | Lesion-level and representation analyses |
| [`notebooks/`](notebooks/) | Result analysis from the paper |
| [`scripts/`](scripts/) | nnU-Net path setup, wrapper scripts |
| [`img/`](img/) | Teaser source (TikZ) and figures |

## Data

The datasets are not redistributed.
**BraTS Metastasis 2024** (nnU-Net dataset ID `111`) is available from the [BraTS 2024 challenge](https://www.synapse.org/brats2024).
**SBT** (Siberian Brain Tumor, ID `222`) is a private clinical dataset from the Federal Neurosurgical Center, Novosibirsk, and cannot be shared.

Both need T1W, T1C, T2W and FLAIR in the [nnU-Net raw format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md), with labels 1 = necrotic/non-enhancing core, 2 = edema, 3 = enhancing tumor, and the ET, TC and WT regions defined in `dataset.json` ([region-based training](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/region_based_training.md)).
[`scripts/setvars.sh`](scripts/setvars.sh) sets `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results`.
The lesion-level scripts read `BRAINMETASEG_DATA`, the folder that holds `nnUNet_raw`, `nnUNet_results` and `nnUNet_predictions`.

## Installation

Tested with Python 3.10, PyTorch 2.0.1 and MONAI 1.3.0.

```bash
git clone https://github.com/luumsk/BrainMetaSeg.git && cd BrainMetaSeg
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8 build
pip install -r requirements.txt

# nnU-Net v2 from source, next to this repository, with the custom trainers
git clone https://github.com/MIC-DKFZ/nnUNet.git ../nnUNet
pip install -e ../nnUNet
cp trainers/*.py ../nnUNet/nnunetv2/training/nnUNetTrainer/

source scripts/setvars.sh  # edit the data paths first
```

## Reproducing the results

| Configuration | Trainer | Network | Loss |
| --- | --- | --- | --- |
| Default | `nnUNetTrainer_DefaultLoss` | nnU-Net U-Net | Dice + BCE |
| TverskyBCE | `nnUNetTrainer_TverskyBCE` | nnU-Net U-Net | Tversky (α 0.3, β 0.7) + weighted BCE |
| SegResNet | `nnUNetTrainerSegResNet` | MONAI SegResNet | Dice + BCE |

All use `3d_fullres` and 5-fold cross-validation. The `nnUNetTrainerSegResNet_2xFeat*` trainers are not used in the paper.

```bash
# 1. Plan and preprocess both datasets (BraTS = 111, SBT = 222)
nnUNetv2_plan_and_preprocess -d 111 222 --verify_dataset_integrity
#    Fine-tuning needs both datasets to share one plan, see
#    https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/pretraining_and_finetuning.md

# 2. Pretrain on BraTS, folds 0-4 (set self.num_epochs = 200 in the trainer; default is 100)
nnUNetv2_train 111 3d_fullres FOLD -tr TRAINER

# 3. Fine-tune on SBT from the pretrained weights (100 epochs)
nnUNetv2_train 222 3d_fullres FOLD -tr TRAINER -pretrained_weights /path/to/checkpoint_final.pth

# 4. Train the same configuration from scratch on SBT (100 epochs)
nnUNetv2_train 222 3d_fullres FOLD -tr TRAINER

# 5. Predict the 10 SBT test cases with the 5-fold ensemble
nnUNetv2_predict -i /path/to/imagesTs -o /path/to/predictions -d 222 -c 3d_fullres -f 0 1 2 3 4 -tr TRAINER

# 6. Score the predictions (prediction and reference must share a filename)
python compute_metrics.py --pr /path/to/predictions --gt /path/to/labelsTs --out scores.csv

# 7. Paired tests on the per-patient scores
python utils/statistical_tests_2026-09-29.py --scores-dir scores --suffix _2026-09-29

# 8. Lesion detection counts and bootstrap
export BRAINMETASEG_DATA=/path/to/data
python utils/lesion_detection_bootstrap.py
```

| Result | Script | Output |
| --- | --- | --- |
| Per-patient DSC, HD95, sensitivity | `compute_metrics.py` | [`scores/scores_*_2026-09-29.csv`](scores/) |
| Scores table and p-values | `utils/statistical_tests_2026-09-29.py` | [`scores/statistical_tests_2026-09-29.csv`](scores/statistical_tests_2026-09-29.csv) |
| Lesions detected, bootstrap CI | `utils/lesion_detection_bootstrap.py` | printed to the console |
| Public model alone vs fine-tuned, by lesion | [`analyses/scripts/lesion_response.py`](analyses/scripts/lesion_response.py) | [`analyses/results/lesion_response_summary.csv`](analyses/results/lesion_response_summary.csv) |
| Results of the original paper | [`notebooks/`](notebooks/) | [`scores/scores_*.csv`](scores/) |
| Teaser figure | [`img/teaser/build_teaser.sh`](img/teaser/build_teaser.sh) | `img/teaser/fig_teaser.{pdf,svg,png}` |

Tools for tracking tumor volume across follow-up scans are described in [`utils/README.md`](utils/README.md#longitudinal-tumor-tracking).

## Pretrained weights

The trained models are on Zenodo: [doi:10.5281/zenodo.24947439](https://doi.org/10.5281/zenodo.24947439). There is one zip per model in the nnU-Net v2 results layout. Checkpoints have no optimizer state, so they work for inference and as pretrained weights but cannot resume training.

| File | Trained on | Trainer | Plans | Folds | Epochs |
| --- | --- | --- | --- | --- | --- |
| `BraTSMETS_pretrained_TverskyBCE.zip` | BraTS-METS, all 652 cases | `nnUNetTrainer_TverskyBCE` | `nnUNetPlans_aligned` | all | 200 |
| `BraTSMETS_pretrained_SegResNet.zip` | BraTS-METS, all 652 cases | `nnUNetTrainerSegResNet` | `nnUnetPlansPretraining` | all | 200 |
| `BraTSMETS_5fold_TverskyBCE.zip` | BraTS-METS, 5-fold CV | `nnUNetTrainer_TverskyBCE` | `nnUNetPlans` | 0–4 | 500 |
| `BraTSMETS_5fold_SegResNet.zip` | BraTS-METS, 5-fold CV | `nnUNetTrainerSegResNet` | `nnUNetPlans` | 0–4 | 500 |
| `SBT_finetuned_DefaultLoss.zip` | SBT, fine-tuned, 5-fold CV | `nnUNetTrainer_DefaultLoss` | `nnUNetPlans` | 0–4 | 100 |
| `SBT_finetuned_TverskyBCE.zip` | SBT, fine-tuned, 5-fold CV | `nnUNetTrainer_TverskyBCE` | `nnUNetPlans` | 0–4 | 100 |
| `SBT_finetuned_SegResNet.zip` | SBT, fine-tuned, 5-fold CV | `nnUNetTrainerSegResNet` | `nnUNetPlans` | 0–4 | 100 |

The `BraTSMETS_pretrained_*` models are the starting points for fine-tuning. The models trained from scratch on SBT are not included. After installing the trainers (see [Installation](#installation)):

```bash
nnUNetv2_install_pretrained_model_from_zip SBT_finetuned_TverskyBCE.zip
nnUNetv2_predict -i /path/to/images -o /path/to/predictions -d 222 -c 3d_fullres -f 0 1 2 3 4 \
  -tr nnUNetTrainer_TverskyBCE -p nnUNetPlans -chk checkpoint_final.pth
```

`scripts/export_zenodo_weights.py` builds the zips from a local `nnUNet_results` folder. The models are for research only and are not medical devices.

## Citation

M. S. K. Luu, B. N. Tuchinov, V. Suvorov, R. M. Kenzhin, E. V. Amelina, A. Yu. Letyagin. Transfer Learning Approaches for Brain Metastases Screenings. *Biomedicines* 12(11):2561, 2024. [doi:10.3390/biomedicines12112561](https://doi.org/10.3390/biomedicines12112561)

```bibtex
@article{luu_transfer_2024,
  title   = {Transfer Learning Approaches for Brain Metastases Screenings},
  author  = {Luu, Minh Sao Khue and Tuchinov, Bair N. and Suvorov, Victor and Kenzhin, Roman M. and Amelina, Evgeniya V. and Letyagin, Andrey Yu.},
  journal = {Biomedicines},
  volume  = {12},
  number  = {11},
  pages   = {2561},
  year    = {2024},
  doi     = {10.3390/biomedicines12112561},
  url     = {https://www.mdpi.com/2227-9059/12/11/2561}
}
```

If you use the trained weights, please also cite the Zenodo record [doi:10.5281/zenodo.24947439](https://doi.org/10.5281/zenodo.24947439). GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff). Please also cite [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (Isensee et al., *Nature Methods*, 2021) and [MONAI](https://monai.io/).

## License

The code is released under the [MIT License](LICENSE). The trained weights on Zenodo are released under CC BY 4.0. nnU-Net (Apache 2.0) and the BraTS data keep their own licenses and terms of use.
