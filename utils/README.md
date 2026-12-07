# Utilities

Statistical tests for the paper, plus standalone tools for longitudinal analysis of binary tumor masks.
The longitudinal tools are not part of the paper. They need only `nibabel`, `numpy`, `pandas`, `scipy` and `matplotlib`, not nnU-Net.

| Script | Wrapper | Purpose |
| --- | --- | --- |
| [`statistical_tests_2026-09-29.py`](statistical_tests_2026-09-29.py) | — | Paired Wilcoxon tests, fine-tuned vs scratch |
| [`lesion_detection_bootstrap.py`](lesion_detection_bootstrap.py) | — | Lesion detection counts, patient-level bootstrap |
| [`check_tumor_data.py`](check_tumor_data.py) | [`run_check_tumor_data.sh`](../scripts/run_check_tumor_data.sh) | Data-quality report for dated masks |
| [`tumor_tracking.py`](tumor_tracking.py) | [`run_tumor_tracking.sh`](../scripts/run_tumor_tracking.sh) | Tracks tumor instances across timepoints |
| [`plot_tumor_volume.py`](plot_tumor_volume.py) | — | Volume-over-time plots with nadir |
| [`compute_seg_metrics.py`](compute_seg_metrics.py) | [`run_compute_seg_metrics.sh`](../scripts/run_compute_seg_metrics.sh) | Binary Dice, HD95, volume, instance counts |

## Longitudinal tumor tracking

[`tumor_tracking.py`](tumor_tracking.py) follows each tumor of one patient across follow-up scans and
measures its volume at every visit. [`plot_tumor_volume.py`](plot_tumor_volume.py) plots the result.

**Input.** One folder per patient with one binary mask per scan date (for example the segmentations from this model).
The date is read from the filename (`YYYY-MM` or `YYYY_MM` before `.nii.gz`, for example `tumor_2021-04.nii.gz`).
Change `--filename-pattern` if your files are named differently.

**Method**

1. **Instances.** Each mask is split into connected components (26-connectivity by default).
   Components smaller than `--min-volume-mm3` (default 20 mm³) are removed as noise.
   Volume is computed from each file's own voxel spacing, so the timepoints do not need to share a grid.
2. **Matching.** Instances at consecutive timepoints are matched with the Hungarian algorithm on a cost
   that favors, in order of weight, voxel overlap, Dice, and short centroid and surface distances.
   A pair is a candidate only if the instances overlap or their centroids are within
   `--match-centroid-threshold-mm` (default 10 mm).
   If two timepoints are not on the same grid (different shape or affine), the matching falls back to the
   volume rank, which is less reliable. Co-register the scans first when possible.
3. **Tracks.** Matched instances share a `tumor_id`. An unmatched instance starts a new track, and a track
   ends at the first visit where it is not matched (gaps are not bridged).
   Tracks seen at only one timepoint are flagged in `is_single_timepoint_track`. Remove them with `--drop-single-timepoint-tracks`.
4. **Response plot.** For each track, the plot shows the volume over time, the running nadir (the lowest volume so far)
   and a progression threshold at nadir × (1 + `--progression-threshold`), 40 % by default, following RANO-BM.
   Visits above the threshold are flagged.

**Usage** (from the repository root)

```bash
# Track tumors (or edit and run scripts/run_tumor_tracking.sh)
python utils/tumor_tracking.py \
    --seg-dir /path/to/patient01 \
    --output-csv results/patient01_tumor_volumes.csv \
    --save-cc-maps

# Plot volume over time for each tracked tumor
python utils/plot_tumor_volume.py --input-csv results/patient01_tumor_volumes.csv
```

**Output.** A long-format CSV with one row per tumor per timepoint: `patient_id`, `tumor_id`, `date`, `volume_mm3`,
`volume_cm3`, voxel count, centroid and bounding box. With `--save-cc-maps`, a labeled NIfTI map of the components
is also written for each timepoint. Run either script with `--help` to see all options.
