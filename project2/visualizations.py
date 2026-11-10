"""Inspect saved imbalance experiments without invoking training."""
import json
import os
from pathlib import Path

from project2.common import ROOT

_cache = ROOT / 'investigation_outputs/mpl_cache'
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(_cache))

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             precision_recall_curve)

CLASS_NAMES = ['0: No diabetes', '1: Prediabetes', '2: Diabetes']
COLORS = ['#3974aa', '#e09135', '#55976c']
SETUPS = ['baseline', 'mild_weighting', 'full_weighting']
MODELS = ['neuralnetwork', 'xgboost']


def load_saved_results(batch=None):
    """Load an explicit batch, or the latest batch with six completed runs."""
    base = ROOT / 'investigation_outputs'
    if batch is None:
        candidates = sorted(base.glob('*/comparison.csv'), reverse=True)
        for path in candidates:
            table = pd.read_csv(path)
            completed = table.loc[table.status == 'completed']
            if set(zip(completed.model, completed.setup)) == {(m, s) for m in MODELS for s in SETUPS}:
                break
        else:
            raise FileNotFoundError('No complete six-run batch found. Supply batch=<batch folder name> for a partial batch.')
    else:
        path = base / batch / 'comparison.csv'
        table = pd.read_csv(path)
        completed = table.loc[table.status == 'completed']
    if completed.empty:
        raise ValueError('Selected batch has no completed runs.')
    runs = []
    reference = None
    for row in completed.itertuples():
        out = Path(row.output_dir)
        # Local paths may change if the repository is moved.
        if not out.exists():
            out = ROOT / row.model / 'artifacts/class_imbalance' / path.parent.name / row.setup
        manifest = json.loads((out / 'data_manifest.json').read_text())
        pred = pd.read_csv(out / 'holdout_predictions.csv').sort_values('row_index').reset_index(drop=True)
        if reference is None:
            reference = (manifest, pred[['row_index', 'label']])
        elif manifest != reference[0] or not pred[['row_index', 'label']].equals(reference[1]):
            raise ValueError('Dataset/splits/labels differ across runs; cannot compare them as matched experiments.')
        metrics = json.loads((out / 'metrics.json').read_text())
        runs.append({'model': row.model, 'setup': row.setup, 'metrics': metrics, 'predictions': pred})
    return path.parent, runs


def plot_investigation(batch=None, save=True):
    """Display five diagnostic figures; save PNG/SVG copies and a summary table."""
    folder, runs = load_saved_results(batch)
    figures = folder / 'figures'
    if save:
        figures.mkdir(exist_ok=True)

    def finish(fig, name):
        if save:
            for suffix in ('png', 'svg'):
                fig.savefig(figures / f'{name}.{suffix}', dpi=170, bbox_inches='tight')
        if plt.get_backend().lower() != 'agg':
            plt.show()
        plt.close(fig)

    labels = runs[0]['predictions'].label.to_numpy()
    counts = np.bincount(labels, minlength=3)
    majority = np.full_like(labels, counts.argmax())
    dummy = {'accuracy': accuracy_score(labels, majority),
             'balanced_accuracy': balanced_accuracy_score(labels, majority),
             'macro_f1': f1_score(labels, majority, labels=[0, 1, 2], average='macro', zero_division=0)}
    names = [f"{'NN' if r['model'] == 'neuralnetwork' else 'XGB'} / {r['setup'].replace('_', ' ')}" for r in runs]
    summary = []
    for r in runs:
        p = r['predictions']
        metrics = r['metrics']
        summary.append({'model': r['model'], 'setup': r['setup'],
                        'accuracy': metrics['accuracy'], 'balanced_accuracy': metrics['balanced_accuracy'],
                        'macro_f1': metrics['macro_f1'],
                        'predicted_class_0_fraction': float((p.prediction == 0).mean()),
                        'prediabetes_precision': metrics['classification_report']['1']['precision'],
                        'prediabetes_recall': metrics['classification_report']['1']['recall'],
                        'prediabetes_average_precision': average_precision_score(p.label == 1, p.probability_1)})
    summary = pd.DataFrame(summary)

    # The majority-only reference exposes misleadingly high raw accuracy.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), layout='constrained')
    for ax, metric, title in zip(axes, dummy, ['Accuracy', 'Balanced accuracy', 'Macro F1']):
        values = summary[metric].to_numpy()
        bars = ax.barh(names, values, color=[COLORS[SETUPS.index(r['setup'])] for r in runs])
        ax.axvline(dummy[metric], color='#555555', linestyle='--', label=f'Always class 0: {dummy[metric]:.1%}')
        ax.bar_label(bars, labels=[f'{v:.1%}' for v in values], padding=3, fontsize=9)
        ax.set(xlim=(0, 1.04), title=title)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.invert_yaxis()
        ax.legend(loc='lower right', fontsize=8)
    fig.suptitle('Holdout performance compared with always predicting the majority class')
    finish(fig, '01_performance_vs_majority')

    fig, ax = plt.subplots(figsize=(12, 6), layout='constrained')
    distributions = np.array([counts / counts.sum()] + [
        np.bincount(r['predictions'].prediction, minlength=3) / len(labels) for r in runs])
    left = np.zeros(len(distributions))
    for c in range(3):
        bars = ax.barh(['Actual holdout labels'] + names, distributions[:, c], left=left,
                       color=COLORS[c], label=CLASS_NAMES[c])
        for j, value in enumerate(distributions[:, c]):
            if value >= .035:
                ax.text(left[j] + value / 2, j, f'{value:.1%}', ha='center', va='center', color='white', fontsize=9)
        left += distributions[:, c]
    ax.set(xlim=(0, 1), title='What classes do the models actually predict?')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.1), ncol=3)
    finish(fig, '02_prediction_distribution')

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout='constrained', squeeze=False)
    for row, model in enumerate(MODELS):
        for col, setup in enumerate(SETUPS):
            ax = axes[row, col]
            run = next((r for r in runs if r['model'] == model and r['setup'] == setup), None)
            if run is None:
                ax.set_visible(False)
                continue
            cm = np.asarray(run['metrics']['confusion_matrix'])
            normalized = cm / cm.sum(axis=1, keepdims=True)
            im = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f'{normalized[i,j]:.1%}\n({cm[i,j]:,})', ha='center', va='center',
                            color='white' if normalized[i,j] > .55 else '#222222', fontsize=10)
            ax.set(xticks=range(3), yticks=range(3), xlabel='Predicted class', ylabel='True class',
                   title=f"{'NN' if model == 'neuralnetwork' else 'XGB'} / {setup.replace('_', ' ')}")
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Fraction within each true class', shrink=.8)
    fig.suptitle('Row-normalized confusion matrices — percentages and record counts')
    finish(fig, '03_confusion_matrices')

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    x = np.arange(len(runs))
    for ax, metric, title in zip(axes, ['recall', 'precision'], ['Recall: how many true cases are detected?', 'Precision: how many predictions are correct?']):
        for c in range(3):
            values = [r['metrics']['classification_report'][str(c)][metric] for r in runs]
            ax.bar(x + (c - 1) * .25, values, width=.25, color=COLORS[c], label=CLASS_NAMES[c])
        ax.set(xticks=x, xticklabels=names, ylim=(0, 1.05), title=title)
        ax.tick_params(axis='x', rotation=45)
        for label in ax.get_xticklabels(): label.set_ha('right')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=9)
    fig.suptitle('Per-class performance (undefined precision is reported as zero)')
    finish(fig, '04_per_class_precision_recall')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for ax, model in zip(axes, MODELS):
        for r in runs:
            if r['model'] != model: continue
            p = r['predictions']
            precision, recall, _ = precision_recall_curve(p.label == 1, p.probability_1)
            ap = average_precision_score(p.label == 1, p.probability_1)
            # Subsample only for display; AP uses every held-out record.
            idx = np.unique(np.linspace(0, len(recall)-1, min(1500, len(recall))).astype(int))
            ax.plot(recall[idx], precision[idx], color=COLORS[SETUPS.index(r['setup'])],
                    label=f"{r['setup'].replace('_', ' ')} (AP {ap:.3f})")
        prevalence = float((labels == 1).mean())
        ax.axhline(prevalence, color='#555555', linestyle='--', label=f'Class prevalence: {prevalence:.1%}')
        ax.set(xlim=(0,1), ylim=(0,.25), xlabel='Prediabetes recall', ylabel='Prediabetes precision',
               title='Neural network' if model == 'neuralnetwork' else 'XGBoost')
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
    fig.suptitle('Prediabetes ranking across score thresholds (precision axis zoomed to 0–25%)')
    finish(fig, '05_prediabetes_precision_recall')
    if save:
        summary.to_csv(folder / 'diagnostic_summary.csv', index=False)
    print(f'Loaded batch: {folder.name}. No training was run.')
    if save: print(f'Figures saved to {figures}')
    return summary
