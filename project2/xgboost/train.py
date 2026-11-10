"""Run from XAI_01: python -m project2.xgboost.train [check=true]."""
import json

import hydra
import joblib
from hydra.utils import instantiate

from project2.common import ROOT, validate_configuration, prepare_data, save_results, training_weights


@hydra.main(version_base=None, config_path=str(ROOT / 'xgboost/config'), config_name='config')
def main(cfg):
    validate_configuration(cfg)
    if cfg.model.objective != 'multi:softprob' or cfg.model.num_class != 3:
        raise ValueError('Expected multi:softprob with num_class=3.')
    X, y, splits, manifest = prepare_data(cfg)
    if cfg.check:
        print(json.dumps(manifest, indent=2))
        return
    parameters = {}
    if cfg.early_stopping.enabled:
        parameters.update(n_estimators=cfg.early_stopping.max_estimators,
                          early_stopping_rounds=cfg.early_stopping.rounds)
    model = instantiate(cfg.model, _target_='xgboost.XGBClassifier',
                        random_state=cfg.seed, n_jobs=cfg.n_jobs,
                        _convert_='all', **parameters)
    fit, valid, test = (splits[k] for k in ('train', 'validation', 'test'))
    weights = training_weights(y.iloc[fit], list(cfg.data.classes), cfg.imbalance.class_weight)
    model.fit(X.iloc[fit], y.iloc[fit], sample_weight=weights[y.iloc[fit].to_numpy()],
              eval_set=[(X.iloc[valid], y.iloc[valid])], verbose=False)
    selected = model.best_iteration + 1 if cfg.early_stopping.enabled else model.n_estimators
    out = save_results(cfg, manifest, splits, y, model.predict_proba(X.iloc[test]),
                       {'selected_estimators': int(selected),
                        'class_weights': dict(zip(map(str, cfg.data.classes), weights.tolist()))})
    joblib.dump(model, out / 'xgboost_model.joblib')


if __name__ == '__main__':
    main()
