# Utilities

Statistical tests for the paper and segmentation metrics for binary tumor masks.
Tools for tracking tumors across follow-up scans are in [brain-tumor-tracking](https://github.com/luumsk/brain-tumor-tracking).

| Script | Wrapper | Purpose |
| --- | --- | --- |
| [`statistical_tests_2026-09-29.py`](statistical_tests_2026-09-29.py) | — | Paired Wilcoxon tests, fine-tuned vs scratch |
| [`per_case_analysis_2026-09-29.py`](per_case_analysis_2026-09-29.py) | — | Per-case gain from fine-tuning (figure), hardest test cases |
| [`case_error_maps.py`](case_error_maps.py) | — | Error maps of FT and SC models on four test cases |
| [`lesion_detection_bootstrap.py`](lesion_detection_bootstrap.py) | — | Lesion detection counts, patient-level bootstrap |
| [`compute_seg_metrics.py`](compute_seg_metrics.py) | [`run_compute_seg_metrics.sh`](../scripts/run_compute_seg_metrics.sh) | Binary Dice, HD95, volume, instance counts |
