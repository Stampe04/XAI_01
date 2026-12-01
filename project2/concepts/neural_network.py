"""Concept probes, architecture-aware TCAV, and NMF for a frozen diabetes NN.

No prediction model is fitted here. Probe choices use original validation rows;
all reported test analyses remain exploratory because this holdout was inspected.
"""
from datetime import datetime
import hashlib
import json
import os
from uuid import uuid4

import hydra
from hydra.utils import instantiate
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF, PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
import torch
import yaml

from project2.common import ROOT, WEIGHTING_BY_SETUP, resolve_path
from project2.neuralnetwork.model import DiabetesNN

METHODS = ['mean_difference', 'logistic', 'linear_svm', 'pca', 'pc_difference_heuristic']
SPACES = ['inputs', 'pre_relu', 'post_relu']


def direction(X, y, method, seed=42):
    """Unit vector in native representation coordinates; positive means y=1."""
    positive, negative = X[y == 1], X[y == 0]
    delta = positive.mean(0) - negative.mean(0)
    if method == 'mean_difference':
        vector = delta
    elif method == 'logistic':
        vector = LogisticRegression(max_iter=2000, random_state=seed).fit(X, y).coef_[0]
    elif method == 'linear_svm':
        vector = LinearSVC(max_iter=10000, dual='auto', random_state=seed).fit(X, y).coef_[0]
    elif method == 'pca':
        vector = PCA(n_components=1).fit(X).components_[0]
    elif method == 'pc_difference_heuristic':
        a = PCA(n_components=1).fit(positive).components_[0]
        b = PCA(n_components=1).fit(negative).components_[0]
        a = a if a @ delta >= 0 else -a
        b = b if b @ delta >= 0 else -b
        vector = a - b
    else:
        raise ValueError(method)
    if vector @ delta < 0:
        vector = -vector
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('Degenerate concept direction')
    return np.asarray(vector, dtype=float) / norm


def balanced_indices(labels, count, rng):
    groups = [np.flatnonzero(labels == c) for c in (0, 1)]
    n = min(count, *(len(g) for g in groups))
    if n < 10:
        raise ValueError('Too few examples of a concept group.')
    return np.concatenate([rng.choice(g, n, replace=False) for g in groups])


def sample_rows(rows, labels, count, seed):
    if count >= len(rows):
        return np.asarray(rows)
    chosen, _ = train_test_split(rows, train_size=int(count), stratify=labels, random_state=seed)
    return np.asarray(chosen)


def gradients(model, z, space):
    """Class-logit gradients, shape (classes, records, hidden units)."""
    a = torch.tensor(z, dtype=torch.float32, requires_grad=True)
    logits = model.network[2](torch.relu(a) if space == 'pre_relu' else a)
    return np.stack([torch.autograd.grad(logits[:, k].sum(), a, retain_graph=True)[0].detach().numpy()
                     for k in range(logits.shape[1])])


def fdr_bh(values):
    p = np.asarray(values)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result


def load_run(cfg, setup='full_weighting'):
    base = ROOT / 'neuralnetwork/artifacts/class_imbalance'
    if cfg.batch is None:
        markers = sorted(base.glob(f'*/{setup}/completed.json'))
        if not markers:
            raise FileNotFoundError(f'No completed {setup} neural-network run.')
        run = markers[-1].parent
    else:
        run = base / cfg.batch / setup
    saved = yaml.safe_load((run / 'run_config.yaml').read_text())
    if saved['imbalance']['class_weight'] != WEIGHTING_BY_SETUP[setup]:
        raise ValueError(f'Unexpected class weighting in {run}.')
    manifest = json.loads((run / 'data_manifest.json').read_text())
    path = resolve_path(saved['data']['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['dataset_sha256']:
        raise ValueError('Dataset fingerprint differs from training.')
    frame = pd.read_csv(path)
    checkpoint = torch.load(run / 'nn_state.pt', map_location='cpu', weights_only=True)
    if checkpoint['feature_names'] != manifest['feature_names']:
        raise ValueError('Checkpoint feature order differs.')
    model = DiabetesNN(checkpoint['input_size'], checkpoint['hidden_size'], checkpoint['num_classes'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    scaler = joblib.load(run / 'scaler.joblib')
    split = pd.read_csv(run / 'split_indices.csv')
    if split.row_index.duplicated().any() or set(split.row_index) != set(range(len(frame))):
        raise ValueError('Split indices must partition all dataset records.')
    rows = {name: split.loc[split.split == name, 'row_index'].to_numpy() for name in ('train', 'validation', 'test')}
    if any(len(rows[k]) != manifest['splits'][k]['rows'] for k in rows):
        raise ValueError('Split sizes differ from manifest.')
    for name, idx in rows.items():
        digest = hashlib.sha256(np.asarray(idx, dtype='<i8').tobytes()).hexdigest()
        if digest != manifest['splits'][name]['indices_sha256']:
            raise ValueError('Split row order differs from manifest.')
    return run, frame, model, scaler, rows, manifest


def investigate(cfg):
    if cfg.null_repeats < 20 or cfg.stability_repeats < 2:
        raise ValueError('Use at least 20 null fits and two stability repetitions.')
    torch.set_num_threads(int(cfg.n_jobs))
    rng = np.random.default_rng(cfg.seed)
    run, frame, model, scaler, rows, manifest = load_run(cfg)
    for concept in cfg.concepts:
        if concept not in frame or set(frame[concept].unique()) != {0, 1}:
            raise ValueError(f'{concept}: expected a binary recorded input attribute.')
        if concept == manifest['target']:
            raise ValueError('The diagnosis label is not an independent concept.')
    target = frame[manifest['target']].astype(int).to_numpy()
    test_rows = sample_rows(rows['test'], target[rows['test']], cfg.evaluation_rows, cfg.seed)
    representations = {}
    for name, idx in {**rows, 'test': test_rows}.items():
        X = scaler.transform(frame.iloc[idx][manifest['feature_names']]).astype(np.float32)
        with torch.no_grad():
            z = model.network[0](torch.from_numpy(X)).numpy()
            h = np.maximum(z, 0)
        representations[name] = {'inputs': X, 'pre_relu': z, 'post_relu': h}
    saved_pred = pd.read_csv(run / 'holdout_predictions.csv').set_index('row_index').loc[test_rows]
    with torch.no_grad():
        actual = torch.softmax(model.network[2](torch.from_numpy(representations['test']['post_relu'])), 1).numpy()
    if not np.array_equal(saved_pred.label.to_numpy(), target[test_rows]) or not np.allclose(
            actual, saved_pred[['probability_0','probability_1','probability_2']].to_numpy(), atol=1e-6):
        raise ValueError('Saved predictions do not reproduce on selected records.')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8]
    out = resolve_path(cfg.output.dir) / run.parent.name / stamp
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run_config.yaml').write_text(yaml.safe_dump(instantiate(cfg, _convert_='all'), sort_keys=False))
    (out / 'model_run_config.yaml').write_text((run / 'run_config.yaml').read_text(), encoding='utf-8')
    tables, cavs, choices, null_rows, stability_rows = [], {}, [], [], []
    # All method choices and projection thresholds are set before test evaluation.
    for concept in cfg.concepts:
        yfit = frame.iloc[rows['train']][concept].to_numpy().astype(int)
        yval = frame.iloc[rows['validation']][concept].to_numpy().astype(int)
        ytest = frame.iloc[test_rows][concept].to_numpy().astype(int)
        fit_idx = balanced_indices(yfit, cfg.probe_samples_per_group, rng)
        for space in SPACES:
            X = representations['train'][space][fit_idx]
            y = yfit[fit_idx]
            records = []
            for method in METHODS:
                v = direction(X, y, method, cfg.seed)
                threshold = float(np.median(X @ v))
                key = f'{concept}__{space}__{method}'
                cavs[key] = v
                record = {'concept': concept, 'space': space, 'method': method,
                          'fit_group_0': int((y == 0).sum()), 'fit_group_1': int((y == 1).sum()),
                          'threshold': threshold,
                          'validation_balanced_accuracy': balanced_accuracy_score(yval, representations['validation'][space] @ v > threshold),
                          'test_balanced_accuracy': balanced_accuracy_score(ytest, representations['test'][space] @ v > threshold),
                          'test_auc': roc_auc_score(ytest, representations['test'][space] @ v)}
                records.append(record)
                tables.append(record)
            best = max(records, key=lambda r: r['validation_balanced_accuracy'])
            choices.append({'concept': concept, 'space': space, 'method': best['method']})
            for repeat in range(cfg.null_repeats):
                # Same records and label counts; only concept membership is shuffled.
                shuffled = rng.permutation(y)
                v = direction(X, shuffled, 'logistic', cfg.seed)
                threshold = np.median(X @ v)
                null_rows.append({'concept': concept, 'space': space, 'repeat': repeat,
                                 'test_balanced_accuracy': balanced_accuracy_score(ytest, representations['test'][space] @ v > threshold)})
            # Refit the validation-selected method on independent concept samples.
            reference = cavs[f"{concept}__{space}__{best['method']}"]
            for repeat in range(cfg.stability_repeats):
                idx = balanced_indices(yfit, cfg.probe_samples_per_group, rng)
                v = direction(representations['train'][space][idx], yfit[idx], best['method'], cfg.seed)
                stability_rows.append({'concept': concept, 'space': space, 'repeat': repeat,
                                       'cosine_to_selected': float(v @ reference)})
        pd.DataFrame({'row_index': rows['train'][fit_idx], 'concept_label': yfit[fit_idx]}).to_csv(out / f'{concept}_probe_fit_rows.csv', index=False)
    probes, selected = pd.DataFrame(tables), pd.DataFrame(choices)
    nulls, stability = pd.DataFrame(null_rows), pd.DataFrame(stability_rows)
    print('Concept probes complete.', flush=True)

    tcav_rows, tcav_null_rows = [], []
    for space in ('pre_relu', 'post_relu'):
        G = gradients(model, representations['test'][space], space)
        if space == 'post_relu' and not np.allclose(G, G[:, :1, :], atol=1e-7):
            raise AssertionError('Expected constant post-ReLU logit gradients for this architecture.')
        for concept in cfg.concepts:
            method = selected.loc[(selected.concept == concept) & (selected.space == space), 'method'].iloc[0]
            v = cavs[f'{concept}__{space}__{method}']
            derivatives = np.einsum('knd,d->kn', G, v)
            # Null CAVs are random disjoint groups from ordinary training records.
            Xtrain = representations['train'][space]
            count = min(cfg.probe_samples_per_group, len(Xtrain)//2)
            random_cavs = []
            for repeat in range(cfg.null_repeats):
                idx = rng.choice(len(Xtrain), 2*count, replace=False)
                labels = np.r_[np.zeros(count, dtype=int), np.ones(count, dtype=int)]
                random_cavs.append(direction(Xtrain[idx], labels, method, cfg.seed))
            for k in range(3):
                mask = target[test_rows] == k
                scores = derivatives[k, mask]
                real = float((scores > 0).mean())
                null = (G[k, mask] @ np.asarray(random_cavs).T > 0).mean(0)
                lower = (1+(null <= real).sum())/(len(null)+1)
                upper = (1+(null >= real).sum())/(len(null)+1)
                tcav_rows.append({'concept': concept, 'space': space, 'method': method,
                                  'class': k, 'n': int(mask.sum()), 'tcav': real,
                                  'mean_derivative': float(scores.mean()),
                                  'zero_fraction': float((scores == 0).mean()),
                                  'null_mean': float(null.mean()),
                                  'p_two_sided': min(1., 2*min(lower, upper)),
                                  'architectural_constant_gradient': space == 'post_relu'})
                tcav_null_rows.extend({'concept': concept, 'space': space, 'class': k,
                                       'repeat': j, 'score': float(s)} for j, s in enumerate(null))
                pd.DataFrame({'row_index': test_rows[mask], 'derivative': scores}).to_csv(out / f'{concept}_{space}_class{k}_derivatives.csv', index=False)
    tcav = pd.DataFrame(tcav_rows)
    primary = tcav.space == 'pre_relu'
    tcav['q_bh_primary_family'] = np.nan
    tcav.loc[primary, 'q_bh_primary_family'] = fdr_bh(tcav.loc[primary, 'p_two_sided'])
    print('TCAV and random-concept comparisons complete.', flush=True)

    fit_rows = sample_rows(rows['train'], target[rows['train']], cfg.nmf_fit_rows, cfg.seed)
    fit_lookup = pd.Index(rows['train']).get_indexer(fit_rows)
    Hfit = representations['train']['post_relu'][fit_lookup]
    Htest = representations['test']['post_relu']
    nmf_rows, profiles, nmf_cosines = [], [], []
    for components in cfg.nmf_components:
        if not 1 <= components <= Hfit.shape[1]:
            raise ValueError('NMF components must be within the hidden dimension.')
        nmf = NMF(n_components=components, init='nndsvda', max_iter=2000, random_state=cfg.seed)
        nmf.fit(Hfit)
        U = nmf.transform(Htest)
        W = nmf.components_
        error = np.linalg.norm(Htest-U@W)/max(np.linalg.norm(Htest), 1e-12)
        unit_W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        similarities = []
        for repeat in range(cfg.stability_repeats):
            # Random initialization makes this a stability check rather than
            # repeating identical deterministic NNDSVD initializations.
            other = NMF(n_components=components, init='random', max_iter=2000, random_state=cfg.seed+repeat+1).fit(Hfit).components_
            other /= np.maximum(np.linalg.norm(other, axis=1, keepdims=True), 1e-12)
            a, b = linear_sum_assignment(-(unit_W @ other.T))
            similarities.append(float((unit_W @ other.T)[a,b].mean()))
        nmf_rows.append({'components': components, 'test_relative_reconstruction_error': float(error),
                         'matched_component_cosine_mean': float(np.mean(similarities)),
                         'matched_component_cosine_std': float(np.std(similarities)),
                         'fit_iterations': int(nmf.n_iter_)})
        joblib.dump(nmf, out / f'nmf_{components}.joblib')
        pd.DataFrame(U, columns=[f'component_{i+1}' for i in range(components)]).assign(row_index=test_rows).to_csv(out / f'nmf_{components}_coefficients.csv', index=False)
        np.save(out / f'nmf_{components}_directions.npy', W)
        for component in range(components):
            top = np.argsort(U[:, component])[-20:][::-1]
            example = frame.iloc[test_rows[top]].copy()
            example.insert(0, 'row_index', test_rows[top])
            example['coefficient'] = U[top, component]
            example.to_csv(out / f'nmf_{components}_component{component+1}_top_records.csv', index=False)
            for j, feature in enumerate(manifest['feature_names']):
                profiles.append({'components': components, 'component': component+1, 'feature': feature,
                                 'standardized_top_minus_test_mean': float(representations['test']['inputs'][top, j].mean()-representations['test']['inputs'][:,j].mean())})
            for concept in cfg.concepts:
                method = selected.loc[(selected.concept == concept) & (selected.space == 'post_relu'), 'method'].iloc[0]
                nmf_cosines.append({'components': components, 'component': component+1, 'concept': concept,
                                    'cosine': float(unit_W[component] @ cavs[f'{concept}__post_relu__{method}'])})
    datasets = {'probes': probes, 'selected_probes': selected, 'probe_nulls': nulls,
                'cav_stability': stability, 'tcav': tcav, 'tcav_nulls': pd.DataFrame(tcav_null_rows),
                'nmf_summary': pd.DataFrame(nmf_rows), 'nmf_feature_profiles': pd.DataFrame(profiles),
                'nmf_cav_cosines': pd.DataFrame(nmf_cosines)}
    for name, table in datasets.items():
        table.to_csv(out / f'{name}.csv', index=False)
    np.savez_compressed(out / 'cavs.npz', **cavs)
    np.savez_compressed(out / 'test_representations.npz', **representations['test'], row_index=test_rows)
    pd.DataFrame({'row_index': test_rows, 'label': target[test_rows],
                  **{c: frame.iloc[test_rows][c].to_numpy() for c in cfg.concepts}}).to_csv(out / 'evaluation_records.csv', index=False)
    pd.DataFrame({'row_index': fit_rows}).to_csv(out / 'nmf_fit_rows.csv', index=False)
    metadata = {'model_run': str(run.relative_to(ROOT)), 'checkpoint_sha256': hashlib.sha256((run/'nn_state.pt').read_bytes()).hexdigest(),
                'data_manifest': manifest, 'evaluation_rows': len(test_rows),
                'evaluation_class_counts': pd.Series(target[test_rows]).value_counts().sort_index().to_dict(),
                'concept_definitions': {c: f'Recorded {c}=1 versus {c}=0; not a medical intervention' for c in cfg.concepts},
                'null_tests': 'Empirical two-sided plus-one tests; BH correction over pre-ReLU concept/class pairs only',
                'test_status': 'Previously inspected holdout; exploratory interpretation only',
                'versions': {'torch': torch.__version__, 'numpy': np.__version__}}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (out / 'completed.json').write_text(json.dumps({'status': 'completed'}))
    print(f'Saved concept investigation: {out}', flush=True)
    return out


@hydra.main(version_base=None, config_path='../config', config_name='concepts')
def main(cfg):
    investigate(cfg)


if __name__ == '__main__':
    main()
