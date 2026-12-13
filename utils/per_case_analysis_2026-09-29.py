"""Per-case fine-tuning effect and hardest test cases, from the scores recomputed on 2026-09-29.

Reads scores/scores_<model>_<finetune|scratch>_2026-09-29.csv (10 SBT test cases per file) and makes:

1. img/ft_minus_scratch.pdf: the improvement from fine-tuning per test case, for each
   configuration and for the per-case mean of the three configurations. Improvement is
   fine-tuned minus scratch for DSC and sensitivity and scratch minus fine-tuned for HD95,
   so a positive value always favors fine-tuning. Cases with an HD95 change above 5 mm
   are labeled.
2. scores/worst_cases_2026-09-29.csv: for each of the 6 models and the 12 metric and
   region combinations (DSC, HD95, sensitivity, specificity x ET, TC, WT), the case with
   the worst score (lowest, or highest for HD95), and how often each case is the worst.

Usage: python utils/per_case_analysis_2026-09-29.py [--scores-dir scores] [--suffix _2026-09-29]
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = {'default': 'Default', 'segresnet': 'SegResNet', 'tverskybce': 'TverskyBCE'}
REGIONS = ['et', 'tc', 'wt']
FIGURE_METRICS = {'DICE': 'DSC', 'Hausdorff': 'HD95 (mm)', 'Sensitivity': 'SEN'}
WORST_METRICS = ['DICE', 'Hausdorff', 'Sensitivity', 'Specificity']
LABEL_HD95_ABOVE_MM = 5.0
BLUE, RED = '#3182bd', '#e03c31'


def case_id(sample: str) -> str:
    """'SBT-MET-B000733-20181114.nii.gz' -> '733'."""
    return sample.split('-')[2][-3:]


def load_scores(scores_dir: Path, suffix: str) -> dict[str, pd.DataFrame]:
    scores = {}
    for model in MODELS:
        for setting in ['finetune', 'scratch']:
            df = pd.read_csv(scores_dir / f'scores_{model}_{setting}{suffix}.csv')
            scores[f'{model}_{setting}'] = df.set_index('sample').sort_index()
    return scores


def improvement(scores: dict[str, pd.DataFrame], model: str, column: str) -> pd.Series:
    ft = scores[f'{model}_finetune'][column]
    sc = scores[f'{model}_scratch'][column]
    return sc - ft if column.startswith('Hausdorff') else ft - sc


def plot_ft_minus_scratch(scores: dict[str, pd.DataFrame], output: Path) -> None:
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.titlesize': 10})
    fig, axes = plt.subplots(3, 3, figsize=(6.4, 6.53), sharey='row')
    rng = np.random.default_rng(0)
    groups = list(MODELS) + ['mean']
    labels = list(MODELS.values()) + ['Mean']

    for row, (metric, metric_label) in enumerate(FIGURE_METRICS.items()):
        for col, region in enumerate(REGIONS):
            ax = axes[row, col]
            column = f'{metric}_{region}'
            per_model = {m: improvement(scores, m, column) for m in MODELS}
            per_model['mean'] = pd.concat(per_model.values(), axis=1).mean(axis=1)

            for x, group in enumerate(groups):
                values = per_model[group]
                xs = x + rng.uniform(-0.2, 0.2, len(values))
                colors = [BLUE if v >= 0 else RED for v in values]
                marker = 'D' if group == 'mean' else 'o'
                ax.scatter(xs, values, c=colors, s=14, marker=marker, linewidths=0, zorder=3)
                ax.hlines(values.mean(), x - 0.28, x + 0.28, color='black', lw=1.8, zorder=4)
                if metric == 'Hausdorff' and group != 'mean':
                    for xi, (sample, v) in zip(xs, values.items()):
                        if abs(v) > LABEL_HD95_ABOVE_MM:
                            ax.annotate(case_id(sample), (xi, v), xytext=(3, 0), textcoords='offset points',
                                        va='center', fontsize=7)

            ax.axhline(0, color='grey', lw=0.8, ls='--', zorder=1)
            ax.axvline(len(MODELS) - 0.5, color='lightgrey', lw=0.8, zorder=1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(labels if row == 2 else [], rotation=35, ha='right')
            if row == 0:
                ax.set_title(region.upper())
            if col == 0:
                ax.set_ylabel(f'{metric_label}\nimprovement')

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def worst_cases(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in scores.items():
        for metric in WORST_METRICS:
            for region in REGIONS:
                column = f'{metric}_{region}'
                sample = df[column].idxmax() if metric == 'Hausdorff' else df[column].idxmin()
                rows.append({'model': name, 'metric': column, 'case': case_id(sample), 'value': df.loc[sample, column]})
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--scores-dir', type=Path, default=REPO_ROOT / 'scores')
    parser.add_argument('--suffix', default='_2026-09-29')
    parser.add_argument('--figure', type=Path, default=REPO_ROOT / 'img' / 'ft_minus_scratch.pdf')
    args = parser.parse_args()

    scores = load_scores(args.scores_dir, args.suffix)

    plot_ft_minus_scratch(scores, args.figure)
    print(f'Saved figure to {args.figure}')

    worst = worst_cases(scores)
    output = args.scores_dir / f'worst_cases{args.suffix}.csv'
    worst.to_csv(output, index=False)
    counts = worst['case'].value_counts()
    print(f'\nHow often each case is the worst, of {len(worst)} model x metric x region combinations:')
    print(counts.to_string())
    print(f'Saved to {output}')


if __name__ == '__main__':
    main()
