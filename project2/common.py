"""Shared configuration, validated data, splits, and evaluation for both models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from hydra.utils import instantiate
import yaml
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             log_loss, roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
WEIGHTING_BY_SETUP = {'baseline': None, 'mild_weighting': 'mild', 'full_weighting': 'balanced'}


def resolve_path(path):
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def validate_configuration(cfg):
    """Check deferred experiment options after Hydra composes the configuration."""
    if cfg.imbalance.class_weight not in (None, 'mild', 'balanced'):
        raise ValueError('class_weight must be null, mild, or balanced.')
    if cfg.imbalance.sampling != 'none':
        raise ValueError('Resampling is not implemented; use sampling=none.')
    if cfg.tuning.enabled:
        raise ValueError('Hyperparameter tuning is deferred; use tuning.enabled=false.')
    if list(cfg.data.classes) != [0, 1, 2]:
        raise ValueError('This reference setup expects classes [0, 1, 2].')


def prepare_data(cfg):
    path = resolve_path(cfg.data.path)
    frame = pd.read_csv(path)
    if cfg.data.target not in frame:
        raise ValueError(f'Missing target: {cfg.data.target}')
    y = frame[cfg.data.target]
    X = frame.drop(columns=[cfg.data.target])
    if any(c.startswith('Diabetes_') for c in X):
        raise ValueError('Another diabetes label is present among the input features.')
    if not all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes):
        raise ValueError('Expected numeric survey columns.')
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError('Missing or nonfinite survey values require an explicit preprocessing decision.')
    if set(y.unique()) != set(cfg.data.classes):
        raise ValueError('Expected all three target values, exactly 0, 1, and 2.')
    y = y.astype(int)
    train, test = train_test_split(np.arange(len(frame)), test_size=cfg.data.test_size,
                                  random_state=cfg.seed, stratify=y)
    fit, validation = train_test_split(train, test_size=cfg.data.validation_size,
                                     random_state=cfg.seed, stratify=y.iloc[train])
    splits = {'train': fit, 'validation': validation, 'test': test}
    manifest = {
        'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'target': cfg.data.target, 'feature_names': list(X.columns),
        'classes': list(cfg.data.classes), 'seed': int(cfg.seed),
        'class_counts': {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        'splits': {name: {'rows': len(idx),
                         'class_counts': {str(k): int(v) for k, v in y.iloc[idx].value_counts().sort_index().items()},
                         'indices_sha256': hashlib.sha256(np.asarray(idx, dtype='<i8').tobytes()).hexdigest()}
                   for name, idx in splits.items()},
    }
    return X, y, splits, manifest


def evaluate(y, probabilities, classes):
    predictions = np.asarray(classes)[probabilities.argmax(axis=1)]
    return {
        'accuracy': float(accuracy_score(y, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y, predictions)),
        'macro_f1': float(f1_score(y, predictions, labels=classes, average='macro', zero_division=0)),
        'log_loss': float(log_loss(y, probabilities, labels=classes)),
        'roc_auc_ovr_macro': float(roc_auc_score(y, probabilities, labels=classes, multi_class='ovr', average='macro')),
        'confusion_matrix': confusion_matrix(y, predictions, labels=classes).tolist(),
        'classification_report': classification_report(y, predictions, labels=classes, output_dict=True, zero_division=0),
    }


def training_weights(y_train, classes, mode):
    """Training-only weights, normalized to mean sample weight one."""
    counts = np.asarray([(np.asarray(y_train) == c).sum() for c in classes], dtype=float)
    if (counts == 0).any():
        raise ValueError('Every class must occur in the training partition.')
    power = {None: 0.0, 'mild': 0.5, 'balanced': 1.0}[mode]
    weights = counts ** -power
    weights /= np.dot(counts, weights) / counts.sum()
    return weights


def save_results(cfg, manifest, splits, y, probabilities, extra=None):
    out = resolve_path(cfg.output.dir)
    out.mkdir(parents=True, exist_ok=True)
    # Hydra's conversion resolves the composed config into ordinary containers.
    resolved_config = instantiate(cfg, _convert_='all')
    (out / 'run_config.yaml').write_text(
        yaml.safe_dump(resolved_config, sort_keys=False), encoding='utf-8')
    (out / 'data_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    metrics = evaluate(y.iloc[splits['test']], probabilities, list(cfg.data.classes))
    metrics.update(extra or {})
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    rows = np.concatenate(list(splits.values()))
    pd.DataFrame({'row_index': rows,
                  'split': np.concatenate([np.repeat(name, len(idx)) for name, idx in splits.items()])}).to_csv(out / 'split_indices.csv', index=False)
    pred = pd.DataFrame(probabilities, columns=[f'probability_{c}' for c in cfg.data.classes])
    pred.insert(0, 'label', y.iloc[splits['test']].to_numpy())
    pred.insert(0, 'row_index', splits['test'])
    pred['prediction'] = probabilities.argmax(axis=1)
    pred.to_csv(out / 'holdout_predictions.csv', index=False)
    print(json.dumps(metrics, indent=2))
    return out
