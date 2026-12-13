"""Error maps of the fine-tuned (FT) and scratch-trained (SC) models on four SBT test cases.

One row per case, on T1C: the image with the ground-truth outline, then FT and SC for the
default nnU-Net, SegResNet and TverskyBCE. Green marks correct voxels, red missed voxels and
yellow false positives. Each panel's number is the whole-volume 3D DSC of the sub-region.

Rows 1-2 show slices through small lesions, picked by their tumor-core volume
(case 727: the 144 mm3 lesion apart from the main tumor; case 728: two neighboring lesions
of 549 and 429 mm3). Rows 3-4 show the axial slice with the largest ground-truth area of the
difficult sub-region (case 733: TC; case 731: ET). All rows are cropped around the lesions.

Reads $BRAINMETASEG_DATA/nnUNet_raw/Dataset222_SBT (imagesTs, labelsTs) and
$BRAINMETASEG_DATA/nnUNet_predictions/Dataset222_SBT/<config>_<finetune|scratch>_preds.
The output shows patient images, so it is not committed.

Usage: BRAINMETASEG_DATA=/path/to/data python utils/case_error_maps.py [--output img/case_error_maps.pdf]
"""
import os
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {'default': 'Default', 'segresnet': 'SegResNet', 'tverskybce': 'TverskyBCE'}
SETTINGS = {'finetune': 'FT', 'scratch': 'SC'}
REGION_LABELS = {'ET': (3,), 'TC': (1, 3), 'WT': (1, 2, 3)}
T1C_CHANNEL = '0000'

# lesions_mm3: TC lesions to show, matched to the nearest ground-truth component volume.
# None: use the axial slice with the largest ground-truth area of the region.
# z: fixed axial slice (index in RAS orientation) instead of the largest-area slice.
ROWS = [
    # z = 80 is the slice in the dissertation figure, two slices below the lesion's largest-area
    # slice (82), where the fine-tuned models cover most of the lesion (0.96, 0.18, 1.00).
    {'case': 'SBT-MET-A000727-20180724', 'region': 'TC', 'lesions_mm3': [144], 'z': 80},
    {'case': 'SBT-MET-A000728-20180326', 'region': 'TC', 'lesions_mm3': [549, 429]},
    {'case': 'SBT-MET-B000733-20181114', 'region': 'TC', 'lesions_mm3': None},
    {'case': 'SBT-MET-B000731-20180316', 'region': 'ET', 'lesions_mm3': None},
]
MARGIN_MM = 8.0
PANEL_ASPECT = 1.3  # width / height of each cropped panel
SCALE_BAR_MM = 10
TP, FN, FP, OUTLINE = '#2dbe4f', '#e0262b', '#ffd21f', '#18d4f5'
OVERLAY_ALPHA = 0.6


def load_canonical(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    img = nib.as_closest_canonical(nib.load(str(path)))  # RAS: x to the right, y to anterior, z up
    return img.get_fdata(), tuple(float(s) for s in img.header.get_zooms()[:3])


def load_mask(path: Path, labels: tuple[int, ...]) -> np.ndarray:
    data, _ = load_canonical(path)
    return np.isin(np.rint(data).astype(int), labels)  # labels are stored scaled: round, do not truncate


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    total = gt.sum() + pred.sum()
    return 1.0 if total == 0 else 2.0 * np.logical_and(gt, pred).sum() / total


def pick_lesions(gt_tc: np.ndarray, spacing, volumes_mm3: list[float]) -> np.ndarray:
    """Mask of the ground-truth TC components closest in volume to volumes_mm3."""
    lab, n = ndimage.label(gt_tc, structure=np.ones((3, 3, 3)))
    sizes = ndimage.sum_labels(gt_tc, lab, np.arange(1, n + 1)) * np.prod(spacing)
    ids = [int(np.argmin(np.abs(sizes - v))) + 1 for v in volumes_mm3]
    return np.isin(lab, ids)


def view(gt_region: np.ndarray, target: np.ndarray, spacing, z=None) -> tuple[int, tuple[slice, slice]]:
    """Axial slice z (default: largest target area), and a crop around the target in that slice."""
    if z is None:
        z = int(np.argmax(target.sum(axis=(0, 1))))
    xs, ys = np.nonzero(target[:, :, z])
    sx, sy = spacing[0], spacing[1]
    cx, cy = (xs.min() + xs.max()) / 2 * sx, (ys.min() + ys.max()) / 2 * sy
    half_h = max((ys.max() - ys.min()) * sy / 2, (xs.max() - xs.min()) * sx / 2 / PANEL_ASPECT) + MARGIN_MM
    half_w = half_h * PANEL_ASPECT
    x0, x1 = int(round((cx - half_w) / sx)), int(round((cx + half_w) / sx))
    y0, y1 = int(round((cy - half_h) / sy)), int(round((cy + half_h) / sy))
    shape = gt_region.shape
    return z, (slice(max(x0, 0), min(x1, shape[0])), slice(max(y0, 0), min(y1, shape[1])))


def radiological(slice2d: np.ndarray) -> np.ndarray:
    """RAS axial slice (x, y) -> display array (row = y, col = x) with the patient's right on the left."""
    return slice2d[::-1, :].T


def show(ax, image2d: np.ndarray, spacing, vmin: float, vmax: float):
    """Display array in mm, anterior up."""
    extent = (0, image2d.shape[1] * spacing[0], 0, image2d.shape[0] * spacing[1])
    ax.imshow(image2d, cmap='gray', vmin=vmin, vmax=vmax, origin='lower', extent=extent, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return extent


def overlay(ax, gt2d: np.ndarray, pred2d: np.ndarray, extent) -> None:
    rgba = np.zeros(gt2d.shape + (4,))
    for mask, color in ((gt2d & pred2d, TP), (gt2d & ~pred2d, FN), (~gt2d & pred2d, FP)):
        rgba[mask] = matplotlib.colors.to_rgba(color, OVERLAY_ALPHA)
    ax.imshow(rgba, origin='lower', extent=extent, interpolation='nearest')


def main():
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data', type=Path, default=os.environ.get('BRAINMETASEG_DATA'),
                        help='folder with nnUNet_raw and nnUNet_predictions (default: $BRAINMETASEG_DATA)')
    parser.add_argument('--output', type=Path, default=REPO_ROOT / 'img' / 'case_error_maps.pdf')
    args = parser.parse_args()
    if args.data is None:
        parser.error('set BRAINMETASEG_DATA or pass --data')

    raw = args.data / 'nnUNet_raw' / 'Dataset222_SBT'
    preds = args.data / 'nnUNet_predictions' / 'Dataset222_SBT'
    columns = [(c, s) for c in CONFIGS for s in SETTINGS]

    plt.rcParams.update({'font.family': 'serif', 'font.size': 9})
    fig, axes = plt.subplots(len(ROWS), 1 + len(columns), figsize=(5.55, 4.36),
                             gridspec_kw={'wspace': 0.06, 'hspace': 0.16, 'left': 0.075, 'right': 0.995,
                                          'top': 0.87, 'bottom': 0.09})

    for r, row in enumerate(ROWS):
        case, region = row['case'], row['region']
        labels = REGION_LABELS[region]
        image, spacing = load_canonical(raw / 'imagesTs' / f'{case}_{T1C_CHANNEL}.nii.gz')
        gt = load_mask(raw / 'labelsTs' / f'{case}.nii.gz', labels)
        if row['lesions_mm3']:
            gt_tc = load_mask(raw / 'labelsTs' / f'{case}.nii.gz', REGION_LABELS['TC'])
            target = pick_lesions(gt_tc, spacing, row['lesions_mm3'])
        else:
            target = gt
        z, (sx, sy) = view(gt, target, spacing, row.get('z'))
        image2d, gt2d = radiological(image[sx, sy, z]), radiological(gt[sx, sy, z])
        vmin, vmax = np.percentile(image2d, (0.5, 99.5))

        ax = axes[r, 0]
        extent = show(ax, image2d, spacing, vmin, vmax)
        ys = (np.arange(gt2d.shape[0]) + 0.5) * spacing[1]
        xs = (np.arange(gt2d.shape[1]) + 0.5) * spacing[0]
        ax.contour(xs, ys, gt2d.astype(float), levels=[0.5], colors=OUTLINE, linewidths=0.9)
        ax.plot([2.0, 2.0 + SCALE_BAR_MM], [2.0, 2.0], color='white', lw=2, solid_capstyle='butt')
        ax.text(2.0, 3.0, f'{SCALE_BAR_MM} mm', color='white', fontsize=6.5, va='bottom', ha='left')
        ax.set_ylabel(f'Case {case.split("-")[2][-3:]}\n{region} (T1C)')
        if r == 0:
            ax.set_title('Image + GT', fontsize=9, pad=3)

        for c, (config, setting) in enumerate(columns, start=1):
            pred = load_mask(preds / f'{config}_{setting}_preds' / f'{case}.nii.gz', labels)
            ax = axes[r, c]
            extent = show(ax, image2d, spacing, vmin, vmax)
            overlay(ax, gt2d, radiological(pred[sx, sy, z]), extent)
            ax.text(0.03, 0.97, f'{dice(gt, pred):.2f}', transform=ax.transAxes, va='top', ha='left',
                    color='white', fontsize=7.5, bbox={'facecolor': 'black', 'alpha': 0.6, 'pad': 1.5, 'lw': 0})
            if r == 0:
                ax.set_title(SETTINGS[setting], fontsize=9, pad=3)

    # configuration headers over each FT/SC pair
    for i, label in enumerate(CONFIGS.values()):
        left, right = axes[0, 1 + 2 * i].get_position(), axes[0, 2 + 2 * i].get_position()
        y = left.y1 + 0.06
        fig.add_artist(Line2D([left.x0 + 0.005, right.x1 - 0.005], [y, y], color='black', lw=0.9))
        fig.text((left.x0 + right.x1) / 2, y + 0.012, label, ha='center', va='bottom', fontsize=10)

    handles = [Patch(color=TP, label='True positive'), Patch(color=FN, label='False negative (missed)'),
               Patch(color=FP, label='False positive'), Line2D([], [], color=OUTLINE, label='Ground truth outline')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=7.5, handlelength=2.0,
               columnspacing=1.2, handletextpad=0.5)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
