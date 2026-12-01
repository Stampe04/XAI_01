"""Small notebook-facing launcher for isolated, reproducible Hydra runs."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pandas as pd

from project2.common import ROOT, WEIGHTING_BY_SETUP

RUN_MODELS = ('neuralnetwork', 'xgboost')


def run_investigation(models=RUN_MODELS, setups=tuple(WEIGHTING_BY_SETUP), run=False, overrides=None):
    """Preview by default; run=True trains selected jobs sequentially, saving logs.

    Optional overrides map each model name to a list of Hydra key=value strings.
    Each invocation uses new output paths; earlier experiments are preserved.
    """
    models, setups = tuple(models), tuple(setups)
    if not models or not setups or set(models) - set(RUN_MODELS) or set(setups) - set(WEIGHTING_BY_SETUP):
        raise ValueError(f'Choose models from {RUN_MODELS} and setups from {tuple(WEIGHTING_BY_SETUP)}.')
    overrides = overrides or {}
    # These define the matched comparison and must not vary by model/setup.
    reserved = ('data.', 'seed=', 'imbalance.', 'output.', 'check=')
    if any(item.lstrip('+~').startswith(reserved) for values in overrides.values() for item in values):
        raise ValueError('Overrides may change model/training settings, not data, splits, seed, weights, or outputs.')
    batch = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8]
    summary_dir = ROOT / 'evaluation/outputs/investigations' / batch
    rows = []
    reference = None
    for model in models:
        for setup in setups:
            out = ROOT / model / 'artifacts/class_imbalance' / batch / setup
            row = {'model': model, 'setup': setup, 'status': 'planned', 'output_dir': str(out)}
            rows.append(row)
            if not run:
                continue
            out.mkdir(parents=True, exist_ok=False)
            mode = WEIGHTING_BY_SETUP[setup] or 'null'
            command = [sys.executable, '-m', f'project2.{model}.train',
                       *overrides.get(model, []), f'imbalance.class_weight={mode}',
                       f'output.dir={out.relative_to(ROOT).as_posix()}']
            print(f'Training {model} / {setup} ...', flush=True)
            with (out / 'training.log').open('w', encoding='utf-8') as log:
                completed = subprocess.run(command, cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                row['status'] = 'failed'
                summary_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(summary_dir / 'comparison.csv', index=False)
                raise RuntimeError(f'{model}/{setup} failed. See {out / "training.log"}')
            manifest = json.loads((out / 'data_manifest.json').read_text())
            if reference is None:
                reference = manifest
            elif manifest != reference:
                raise ValueError('Run manifests differ; these results are not a matched comparison.')
            metrics = json.loads((out / 'metrics.json').read_text())
            row.update(status='completed', **{k: metrics[k] for k in (
                'accuracy', 'balanced_accuracy', 'macro_f1', 'log_loss', 'roc_auc_ovr_macro')})
            for c in ('0', '1', '2'):
                for metric in ('precision', 'recall', 'f1-score'):
                    row[f'class_{c}_{metric}'] = metrics['classification_report'][c][metric]
            (out / 'completed.json').write_text(json.dumps({'model': model, 'setup': setup}), encoding='utf-8')
            summary_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(summary_dir / 'comparison.csv', index=False)
            print(f'Saved {out}', flush=True)
    result = pd.DataFrame(rows)
    if run:
        print(f'Comparison saved to {summary_dir / "comparison.csv"}')
    else:
        print('Preview only. Set RUN_TRAINING = True in the first cell to train.')
    return result


CLASS_NAMES = ['No diabetes', 'Prediabetes', 'Diabetes']
CLASS_COLORS = ['#2878B5', '#8E5AA9', '#D64B4B']
SETUPS = ['baseline', 'mild_weighting', 'full_weighting']
SETUP_NAMES = {'baseline': 'Baseline', 'mild_weighting': 'Mild weighting',
               'full_weighting': 'Full weighting'}
MODELS = ['neuralnetwork', 'xgboost']
MODEL_NAMES = {'neuralnetwork': 'Neural network', 'xgboost': 'XGBoost'}


def load_saved_results(batch=None):
    """Load an explicit batch, or the latest batch with six completed runs."""
    base = ROOT / 'evaluation/outputs/investigations'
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
        runs.append({
            'model': row.model,
            'setup': row.setup,
            'metrics': metrics,
            'predictions': pred,
            'manifest': manifest,
        })
    return path.parent, runs
