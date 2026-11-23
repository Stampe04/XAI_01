"""Numerical structure diagnostic for the TCAV feasibility review.

This is not TCAV, concept attribution, a surrogate, or a medical counterfactual
experiment. It checks how finite differences of a frozen tree function behave.
"""
from datetime import datetime
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from project2.common import ROOT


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
    out = ROOT/'tcav_review_outputs'/run.parent.name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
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
    paths = sorted((ROOT/'tcav_review_outputs').glob('*/*/finite_difference_diagnostic.csv'))
    if not paths:
        raise FileNotFoundError('No structural diagnostic. Set RUN_DIAGNOSTIC=True once.')
    return paths[-1].parent, pd.read_csv(paths[-1])


if __name__ == '__main__':
    output, table = structural_diagnostic()
    print(table.to_string(index=False))
    print('Saved numerical diagnostic:', output)
