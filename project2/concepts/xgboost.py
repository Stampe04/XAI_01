"""Concept probes, SHAP-group comparisons and NMF for a frozen XGBoost model.

These are explanation-space adaptations. No leaf encoding, TCAV score, surrogate, or
diagnosis-model training is performed. A finite-difference feasibility diagnostic is available separately. SHAP units are class margins, not probabilities.
"""
from datetime import datetime
import hashlib
import json
from uuid import uuid4

import hydra
from hydra.utils import instantiate
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import xgboost as xgb
import yaml

from project2.common import ROOT, WEIGHTING_BY_SETUP, resolve_path
from project2.concepts.neural_network import METHODS, balanced_indices, direction, sample_rows


def split_signs(values):
    """Interleaved positive/negative channels; original values reconstruct exactly."""
    return np.stack([np.maximum(values, 0), np.maximum(-values, 0)], axis=-1).reshape(len(values), -1)


def contribution_arrays(model, X):
    booster = model.get_booster()
    best = booster.attr('best_iteration')
    end = int(best) + 1 if best is not None else booster.num_boosted_rounds()
    data = xgb.DMatrix(X, feature_names=list(X.columns))
    contributions = booster.predict(data, pred_contribs=True, approx_contribs=False,
                                    strict_shape=True, iteration_range=(0, end))
    margins = booster.predict(data, output_margin=True, strict_shape=True, iteration_range=(0, end))
    if contributions.shape != (len(X), 3, X.shape[1]+1):
        raise ValueError(f'Unexpected contribution shape: {contributions.shape}')
    error = float(np.max(np.abs(contributions.sum(2)-margins)))
    if not np.allclose(contributions.sum(2), margins, atol=2e-5, rtol=2e-5):
        raise AssertionError('SHAP contributions plus bias do not reconstruct class margins.')
    centered = margins-margins.max(axis=1, keepdims=True)
    probabilities = np.exp(centered)/np.exp(centered).sum(axis=1, keepdims=True)
    if not np.allclose(probabilities, model.predict_proba(X), atol=2e-6):
        raise AssertionError('Iteration-limited margins do not reproduce sklearn probabilities.')
    return contributions[:, :, :-1], contributions[:, :, -1], margins, probabilities, error, end


def load_tree_run(cfg, setup='full_weighting'):
    base = ROOT/'xgboost/artifacts/class_imbalance'
    if cfg.batch is None:
        markers = sorted(base.glob(f'*/{setup}/completed.json'))
        if not markers:
            raise FileNotFoundError(f'No completed {setup} XGBoost run.')
        run = markers[-1].parent
    else:
        run = base/cfg.batch/setup
    saved = yaml.safe_load((run/'run_config.yaml').read_text())
    if saved['imbalance']['class_weight'] != WEIGHTING_BY_SETUP[setup]:
        raise ValueError(f'Unexpected class weighting in {run}.')
    manifest = json.loads((run/'data_manifest.json').read_text())
    data = resolve_path(saved['data']['path'])
    if hashlib.sha256(data.read_bytes()).hexdigest() != manifest['dataset_sha256']:
        raise ValueError('Dataset fingerprint differs from training.')
    frame = pd.read_csv(data)
    model = joblib.load(run/'xgboost_model.joblib')
    if model.get_booster().feature_names != manifest['feature_names']:
        raise ValueError('Model feature order differs from the saved manifest.')
    splits = pd.read_csv(run/'split_indices.csv')
    if splits.row_index.duplicated().any() or set(splits.row_index) != set(range(len(frame))):
        raise ValueError('Split indices do not partition the dataset.')
    rows = {s: splits.loc[splits.split == s, 'row_index'].to_numpy() for s in ('train','validation','test')}
    for name, idx in rows.items():
        if hashlib.sha256(np.asarray(idx, dtype='<i8').tobytes()).hexdigest() != manifest['splits'][name]['indices_sha256']:
            raise ValueError('Split fingerprint mismatch.')
    return run, model, frame, rows, manifest


def investigate_xgboost(cfg):
    with threadpool_limits(limits=int(cfg.n_jobs)):
        return _investigate(cfg)


def _investigate(cfg):
    if cfg.null_repeats < 20 or cfg.stability_repeats < 2 or cfg.nmf_stability_repeats < 2:
        raise ValueError('Use at least 20 null fits and two stability repetitions.')
    run, model, frame, original_rows, manifest = load_tree_run(cfg)
    features = manifest['feature_names']
    target = frame[manifest['target']].astype(int).to_numpy()
    for concept in cfg.concepts:
        if concept not in features or set(frame[concept].unique()) != {0, 1}:
            raise ValueError(f'{concept}: expected a binary input concept.')
    rows = {name: sample_rows(original_rows[name], target[original_rows[name]], size, cfg.seed)
            for name, size in [('train', cfg.representation_fit_rows), ('validation', cfg.validation_rows), ('test', cfg.evaluation_rows)]}
    scaler = StandardScaler().fit(frame.iloc[original_rows['train']][features])
    representations, contributions, probabilities, margins, errors, biases = {}, {}, {}, {}, {}, {}
    for name, idx in rows.items():
        print(f'Computing XGBoost SHAP: {name}, {len(idx):,} records ...', flush=True)
        X = frame.iloc[idx][features]
        phi, bias, margin, probability, error, used_rounds = contribution_arrays(model, X)
        contributions[name], probabilities[name], margins[name], errors[name] = phi, probability, margin, error
        biases[name] = bias
        representations[name] = {'inputs': scaler.transform(X), 'output_margins': margin,
                                 'shap_all': phi.reshape(len(idx), -1)}
    saved_pred = pd.read_csv(run/'holdout_predictions.csv').set_index('row_index').loc[rows['test']]
    if not np.array_equal(saved_pred.label.to_numpy(), target[rows['test']]) or not np.allclose(
            saved_pred[['probability_0','probability_1','probability_2']], probabilities['test'], atol=2e-6):
        raise ValueError('Selected predictions differ from the saved run.')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]
    out = resolve_path(cfg.output.dir)/run.parent.name/stamp
    out.mkdir(parents=True, exist_ok=False)
    (out/'run_config.yaml').write_text(yaml.safe_dump(instantiate(cfg, _convert_='all'), sort_keys=False))
    (out/'model_run_config.yaml').write_text((run/'run_config.yaml').read_text())
    joblib.dump(scaler, out/'input_reference_scaler.joblib')
    rng = np.random.default_rng(cfg.seed)
    records, choices, nulls, stability, cavs = [], [], [], [], {}
    for concept in cfg.concepts:
        labels = {name: frame.iloc[idx][concept].to_numpy().astype(int) for name, idx in rows.items()}
        fit_idx = balanced_indices(labels['train'], cfg.probe_samples_per_group, rng)
        # Remove the concept's own feature contribution for ALL three classes.
        keep_features = [i for i, feature in enumerate(features) if feature != concept]
        spaces = {name: {**rep, 'shap_without_own': contributions[name][:, :, keep_features].reshape(len(rows[name]), -1)}
                  for name, rep in representations.items()}
        for space in ['inputs','output_margins','shap_all','shap_without_own']:
            X, y = spaces['train'][space][fit_idx], labels['train'][fit_idx]
            candidates = []
            for method in METHODS:
                v = direction(X, y, method, cfg.seed)
                threshold = float(np.median(X@v))
                cavs[f'{concept}__{space}__{method}'] = v
                candidate = {'concept': concept, 'space': space, 'method': method,
                             'dimensions': X.shape[1], 'fit_per_group': len(fit_idx)//2, 'threshold': threshold,
                             'validation_balanced_accuracy': balanced_accuracy_score(labels['validation'], spaces['validation'][space]@v > threshold),
                             'test_balanced_accuracy': balanced_accuracy_score(labels['test'], spaces['test'][space]@v > threshold),
                             'test_auc': roc_auc_score(labels['test'], spaces['test'][space]@v)}
                candidates.append(candidate)
                records.append(candidate)
            best = max(candidates, key=lambda r: r['validation_balanced_accuracy'])
            choices.append({'concept': concept, 'space': space, 'method': best['method']})
            for repeat in range(cfg.null_repeats):
                v = direction(X, rng.permutation(y), 'logistic', cfg.seed)
                threshold = np.median(X@v)
                nulls.append({'concept': concept, 'space': space, 'repeat': repeat,
                              'test_balanced_accuracy': balanced_accuracy_score(labels['test'], spaces['test'][space]@v > threshold)})
            reference = cavs[f"{concept}__{space}__{best['method']}"]
            for repeat in range(cfg.stability_repeats):
                idx = balanced_indices(labels['train'], cfg.probe_samples_per_group, rng)
                v = direction(spaces['train'][space][idx], labels['train'][idx], best['method'], cfg.seed)
                stability.append({'concept': concept, 'space': space, 'repeat': repeat, 'cosine_to_selected': float(v@reference)})
        pd.DataFrame({'row_index': rows['train'][fit_idx], 'concept_label': labels['train'][fit_idx]}).to_csv(out/f'{concept}_probe_fit_rows.csv', index=False)
    print('XGBoost concept probes complete.', flush=True)

    group_rows, group_differences = [], []
    for concept in cfg.concepts:
        values = frame.iloc[rows['test']][concept].to_numpy()
        group_means = []
        for value in (0, 1):
            mask = values == value
            group_means.append(contributions['test'][mask].mean(0))
            row = {'concept': concept, 'value': value, 'n': int(mask.sum()),
                   'accuracy': float((probabilities['test'][mask].argmax(1) == target[rows['test']][mask]).mean())}
            for k in range(3):
                row[f'mean_probability_{k}'] = float(probabilities['test'][mask, k].mean())
                row[f'observed_class_{k}_fraction'] = float((target[rows['test']][mask] == k).mean())
            group_rows.append(row)
        delta = group_means[1]-group_means[0]
        for k in range(3):
            for j, feature in enumerate(features):
                group_differences.append({'concept': concept, 'class': k, 'feature': feature,
                                          'own_feature': feature == concept,
                                          'mean_shap_group1_minus_group0': float(delta[k,j])})

    signed_names = [f'class{k}::{f}' for k in range(3) for f in features]
    channel_names = [f'{name}::{sign}' for name in signed_names for sign in ['raises_margin','lowers_margin']]
    Afit, Atest = split_signs(representations['train']['shap_all']), split_signs(representations['test']['shap_all'])
    if not np.allclose(Atest[:,0::2]-Atest[:,1::2], representations['test']['shap_all']):
        raise AssertionError('Sign splitting lost SHAP information.')
    nmf_rows, channel_profiles, feature_profiles, alignment = [], [], [], []
    for components in cfg.nmf_components:
        print(f'Fitting NMF to sign-separated SHAP: {components} factors ...', flush=True)
        nmf = NMF(n_components=int(components), init='nndsvda', random_state=cfg.seed, max_iter=2000)
        nmf.fit(Afit)
        U, W = nmf.transform(Atest), nmf.components_
        unit_W = W/np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        matches = []
        for repeat in range(cfg.nmf_stability_repeats):
            other = NMF(n_components=int(components), init='random', random_state=cfg.seed+repeat+1, max_iter=2000).fit(Afit).components_
            other /= np.maximum(np.linalg.norm(other, axis=1, keepdims=True), 1e-12)
            a, b = linear_sum_assignment(-(unit_W@other.T))
            matches.append(float((unit_W@other.T)[a,b].mean()))
        nmf_rows.append({'components': components,
                         'test_relative_reconstruction_error': float(np.linalg.norm(Atest-U@W)/np.linalg.norm(Atest)),
                         'matched_component_cosine_mean': float(np.mean(matches)),
                         'matched_component_cosine_std': float(np.std(matches)), 'fit_iterations': int(nmf.n_iter_)})
        joblib.dump(nmf, out/f'nmf_{components}.joblib')
        np.save(out/f'nmf_{components}_directions.npy', W)
        pd.DataFrame(U, columns=[f'factor{i+1}' for i in range(components)]).assign(row_index=rows['test']).to_csv(out/f'nmf_{components}_coefficients.csv', index=False)
        for c in range(components):
            for j, channel in enumerate(channel_names):
                channel_profiles.append({'components': components, 'factor': c+1, 'channel': channel, 'loading': float(W[c,j])})
            top = np.argsort(U[:,c])[-20:][::-1]
            examples = frame.iloc[rows['test'][top]].copy()
            examples.insert(0, 'row_index', rows['test'][top])
            examples['factor_coefficient'] = U[top,c]
            examples.to_csv(out/f'nmf_{components}_factor{c+1}_top_records.csv', index=False)
            for j, feature in enumerate(features):
                feature_profiles.append({'components': components, 'factor': c+1, 'feature': feature,
                                         'standardized_top_minus_test_mean': float(representations['test']['inputs'][top,j].mean()-representations['test']['inputs'][:,j].mean())})
            # Evaluate association of factor activation with each prespecified concept,
            # without declaring the unsupervised factor to be that concept.
            for concept in cfg.concepts:
                labels = frame.iloc[rows['test']][concept].to_numpy().astype(int)
                alignment.append({'components': components, 'factor': c+1, 'concept': concept,
                                  'concept_auc_from_factor': float(roc_auc_score(labels,U[:,c]))})
    tables = {'probes': pd.DataFrame(records), 'selected_probes': pd.DataFrame(choices),
              'probe_nulls': pd.DataFrame(nulls), 'cav_stability': pd.DataFrame(stability),
              'group_summary': pd.DataFrame(group_rows), 'group_shap_differences': pd.DataFrame(group_differences),
              'nmf_summary': pd.DataFrame(nmf_rows), 'nmf_channel_loadings': pd.DataFrame(channel_profiles),
              'nmf_feature_profiles': pd.DataFrame(feature_profiles), 'nmf_concept_association': pd.DataFrame(alignment)}
    for name, table in tables.items(): table.to_csv(out/f'{name}.csv', index=False)
    np.savez_compressed(out/'cavs.npz', **cavs)
    np.savez_compressed(out/'test_representations.npz', **representations['test'],
                        contributions=contributions['test'], bias=biases['test'], row_index=rows['test'])
    pd.DataFrame({'row_index': rows['test'], 'label': target[rows['test']],
                  **{c: frame.iloc[rows['test']][c].to_numpy() for c in cfg.concepts}}).to_csv(out/'evaluation_records.csv', index=False)
    for name, idx in rows.items(): pd.DataFrame({'row_index': idx}).to_csv(out/f'{name}_representation_rows.csv', index=False)
    metadata = {'model_run': str(run.relative_to(ROOT)), 'model_sha256': hashlib.sha256((run/'xgboost_model.joblib').read_bytes()).hexdigest(),
                'dataset_sha256': manifest['dataset_sha256'], 'feature_names': features,
                'concept_definitions': {c: f'Recorded {c}=1 versus {c}=0' for c in cfg.concepts},
                'representation_sample_sizes': {name:len(idx) for name,idx in rows.items()},
                'evaluation_class_counts': pd.Series(target[rows['test']]).value_counts().sort_index().to_dict(),
                'shap_units': 'Raw class margins; bias excluded from probe/NMF features',
                'shap_max_reconstruction_error': errors, 'boosting_rounds_used': used_rounds,
                'nmf_channels': channel_names, 'channel_order': 'class, feature, positive then negative magnitude',
                'own_feature_control': 'Remove concept feature SHAP contribution for all classes; correlated proxy contributions remain',
                'tcav': 'Not implemented; intentionally deferred',
                'test_status': 'Previously inspected holdout; exploratory interpretation',
                'versions': {'xgboost': xgb.__version__, 'numpy': np.__version__}}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (out/'completed.json').write_text(json.dumps({'status':'completed'}))
    print(f'Saved XGBoost concept investigation: {out}', flush=True)
    return out


# Tree-specific TCAV feasibility diagnostic; this is not a TCAV score.
def structural_diagnostic(seed=42, count=256):
    markers = sorted((ROOT/'xgboost/artifacts/class_imbalance').glob('*/full_weighting/completed.json'))
    if not markers:
        raise FileNotFoundError('No full-weighting XGBoost run.')
    run = markers[-1].parent
    manifest = json.loads((run/'data_manifest.json').read_text())
    path = ROOT/'../data/project2/diabetes_012_health_indicators_BRFSS2015.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['dataset_sha256']:
        raise ValueError('Dataset fingerprint differs from training.')
    frame = pd.read_csv(path)
    splits = pd.read_csv(run/'split_indices.csv')
    validation = splits.loc[splits.split == 'validation', 'row_index'].to_numpy()
    rows = np.random.default_rng(seed).choice(validation, count, replace=False)
    X = frame.iloc[rows][manifest['feature_names']].astype(float)
    model = joblib.load(run/'xgboost_model.joblib')
    booster = model.get_booster()
    best = booster.attr('best_iteration')
    end = int(best)+1 if best is not None else booster.num_boosted_rounds()
    def margin(values):
        return booster.predict(xgb.DMatrix(values), output_margin=True, strict_shape=True,
                               iteration_range=(0, end))
    records = []
    for offset in (0., .25):
        center = X.copy()
        center['BMI'] += offset
        for step in (.001, .01, .1, 1., 5.):
            plus, minus = center.copy(), center.copy()
            plus['BMI'] += step
            minus['BMI'] -= step
            jump = np.linalg.norm(margin(plus)-margin(minus), axis=1)
            quotient = jump/(2*step)
            records.append({'bmi_center_offset': offset, 'bmi_step': step, 'records': count,
                            'fraction_with_margin_change': float((jump > 1e-7).mean()),
                            'mean_margin_jump_norm': float(jump.mean()),
                            'mean_central_quotient_norm': float(quotient.mean()),
                            'median_central_quotient_norm': float(np.median(quotient))})
    out = ROOT/'concepts/outputs/tcav_review/runs'/run.parent.name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame(records)
    table.to_csv(out/'finite_difference_diagnostic.csv', index=False)
    pd.DataFrame({'row_index': rows}).to_csv(out/'validation_rows.csv', index=False)
    metadata = {'model_run': str(run.relative_to(ROOT)), 'model_sha256': hashlib.sha256((run/'xgboost_model.joblib').read_bytes()).hexdigest(),
                'dataset_sha256': manifest['dataset_sha256'], 'split': 'validation', 'n': count, 'seed': seed,
                'feature': 'BMI', 'offsets': [0., .25], 'steps': [.001,.01,.1,1.,5.],
                'boosting_rounds': end, 'source_bmi_values_are_integers': bool(np.allclose(X.BMI % 1, 0)),
                'purpose': 'Numerical structure only; fractional/shifted inputs are not validated patient interventions',
                'new_tcav_method': False, 'surrogate_trained': False}
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2))
    return out, table


def load_diagnostic():
    paths = sorted((ROOT/'concepts/outputs/tcav_review/runs').glob('*/*/finite_difference_diagnostic.csv'))
    if not paths:
        raise FileNotFoundError('No structural diagnostic. Set RUN_DIAGNOSTIC=True once.')
    return paths[-1].parent, pd.read_csv(paths[-1])


@hydra.main(version_base=None, config_path='../config', config_name='xgboost_concepts')
def main(cfg):
    investigate_xgboost(cfg)


if __name__ == '__main__':
    main()
