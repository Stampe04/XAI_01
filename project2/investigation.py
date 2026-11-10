"""Small notebook-facing launcher for isolated, reproducible Hydra runs."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pandas as pd

from project2.common import ROOT

SETUPS = {'baseline': None, 'mild_weighting': 'mild', 'full_weighting': 'balanced'}
MODELS = ('neuralnetwork', 'xgboost')


def run_investigation(models=MODELS, setups=tuple(SETUPS), run=False, overrides=None):
    """Preview by default; run=True trains selected jobs sequentially, saving logs.

    Optional overrides map each model name to a list of Hydra key=value strings.
    Each invocation uses new output paths; earlier experiments are preserved.
    """
    models, setups = tuple(models), tuple(setups)
    if not models or not setups or set(models) - set(MODELS) or set(setups) - set(SETUPS):
        raise ValueError(f'Choose models from {MODELS} and setups from {tuple(SETUPS)}.')
    overrides = overrides or {}
    # These define the matched comparison and must not vary by model/setup.
    reserved = ('data.', 'seed=', 'imbalance.', 'output.', 'check=')
    if any(item.lstrip('+~').startswith(reserved) for values in overrides.values() for item in values):
        raise ValueError('Overrides may change model/training settings, not data, splits, seed, weights, or outputs.')
    batch = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8]
    summary_dir = ROOT / 'investigation_outputs' / batch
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
            mode = SETUPS[setup] or 'null'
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
