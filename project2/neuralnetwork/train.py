"""Run from XAI_01: python -m project2.neuralnetwork.train [check=true]."""
import json
import random

import hydra
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from project2.common import ROOT, validate_configuration, prepare_data, save_results, training_weights
from project2.neuralnetwork.model import DiabetesNN


@hydra.main(version_base=None, config_path=str(ROOT / 'neuralnetwork/config'), config_name='config')
def main(cfg):
    validate_configuration(cfg)
    if cfg.training.early_stopping:
        raise ValueError('NN early stopping is deferred; use training.early_stopping=false.')
    X, y, splits, manifest = prepare_data(cfg)
    if cfg.check:
        print(json.dumps(manifest, indent=2))
        return
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.n_jobs)
    torch.use_deterministic_algorithms(True)
    fit, valid, test = (splits[k] for k in ('train', 'validation', 'test'))
    scaler = StandardScaler().fit(X.iloc[fit])
    inputs = torch.as_tensor(scaler.transform(X).astype(np.float32))
    labels = torch.as_tensor(y.to_numpy(copy=True), dtype=torch.long)
    model = DiabetesNN(X.shape[1], cfg.model.hidden_size, len(cfg.data.classes))
    loader = DataLoader(TensorDataset(inputs[fit], labels[fit]),
                        batch_size=cfg.training.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(cfg.seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate,
                                 weight_decay=cfg.training.weight_decay)
    weights = training_weights(y.iloc[fit], list(cfg.data.classes), cfg.imbalance.class_weight)
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32))
    validation_loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(cfg.training.epochs):
        model.train()
        total = 0.0
        for batch, target in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), target)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            val_loss = validation_loss_fn(model(inputs[valid]), labels[valid]).item()
        history.append({'epoch': epoch + 1, 'train_loss': total / len(fit), 'validation_loss': val_loss})
        print(f'Epoch {epoch + 1}: train={total / len(fit):.5f}, validation={val_loss:.5f}', flush=True)
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(inputs[test]), dim=1).numpy()
    out = save_results(cfg, manifest, splits, y, probabilities,
                       {'class_weights': dict(zip(map(str, cfg.data.classes), weights.tolist()))})
    torch.save({'state_dict': model.state_dict(), 'input_size': X.shape[1],
                'hidden_size': cfg.model.hidden_size, 'num_classes': len(cfg.data.classes),
                'feature_names': list(X.columns)}, out / 'nn_state.pt')
    joblib.dump(scaler, out / 'scaler.joblib')
    pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)


if __name__ == '__main__':
    main()
