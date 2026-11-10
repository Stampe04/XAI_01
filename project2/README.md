# Project 2: three-class diabetes reference setup

This extends the Project 1 XGBoost and neural-network approaches to the full BRFSS dataset in `../data/project2/diabetes_012_health_indicators_BRFSS2015.csv`. The target is `Diabetes_012` (0: no diabetes, 1: prediabetes, 2: diabetes), with the same 21 survey input features. This is reported survey status, not future disease risk.

## Layout and configuration

- `config/common.yaml`: shared dataset, class order, seed, splits, and deferred imbalance/tuning settings.
- `common.py`: shared configuration loading, data validation, splitting, metrics, and output saving.
- `neuralnetwork/model.py`: reusable PyTorch model definition.
- `neuralnetwork/train.py`, `neuralnetwork/config/config.yaml`: NN entry point and model/training settings.
- `xgboost/train.py`, `xgboost/config/config.yaml`: tree entry point and model/training settings.

Both entry points use Hydra, as in Project 1. Each model's `config/config.yaml` loads `common.yaml` through Hydra's defaults list and shared `pkg://project2.config` search path, then applies model settings and command-line `key=value` overrides. Project 2 has no direct OmegaConf imports or API calls: Hydra handles composition and conversion, and constructs XGBoost through `hydra.utils.instantiate`. The resolved configuration is written as YAML using PyYAML, already included with Hydra. Hydra itself still depends on OmegaConf internally; removing that dependency would mean replacing Hydra too. All dataset/output paths are relative to `project2/`, independently of the current directory. Run the module commands below from the `XAI_01` root, using the existing Python environment and dependencies. No additional dependencies are needed.

Hydra keeps the current working directory unchanged. Automatic per-run metadata directories and job log files are disabled, so validation-only runs write no artifacts. Training still saves the resolved configuration alongside model outputs. Use Hydra's `--config-path`/`--config-name` options for alternative configurations.

## Matched reference protocol

Both models use seed 42 and identical stratified partitions: 20% test, then 15% of the remaining rows for validation, giving approximately 68% training, 12% validation, and 20% test. Neither model trains on validation or test rows. Splitting and feature order are shared code, rather than duplicated notebook logic. The training configuration and dataset hash are recorded alongside the exact row indices when training is run.

The NN retains Project 1's eight-unit ReLU hidden layer, StandardScaler, Adam learning rate 0.001, batch size 256, and 100 epochs. The output becomes three logits and the loss becomes unweighted cross-entropy. Scaling is fitted only on training rows and saved for inference. Validation loss is logged; early stopping is disabled, matching the earlier fixed-epoch NN approach.

XGBoost retains the previous baseline depth 4, learning rate 0.05, histogram trees, and 0.8 row/column sampling. It uses `multi:softprob`, three classes, and multiclass log loss. The previous 800-round early-stopping limit and patience 30 are retained. If early stopping is disabled, the configured 300 trees are used.

**Intentional differences from Project 1:** both models reserve the same explicit validation rows; XGBoost does not refit on those rows after early stopping. Hyperparameter tuning is disabled for the initial reference setup. This establishes a matched data protocol without claiming identical model optimization. The models are freshly initialized on each invocation; no existing Project 1 or Project 2 checkpoint is silently reused.

Class weighting defaults to disabled. Set `imbalance.class_weight=mild` for inverse-square-root frequency weights or `imbalance.class_weight=balanced` for inverse-frequency weights. Weights use training counts only, normalized to mean sample weight one, and are saved in `metrics.json`. XGBoost uses per-record weights; the NN uses weighted cross-entropy. Validation loss and test metrics remain unweighted. Resampling and tuning are still deferred and raise an explanatory error if enabled. The label is not merged into a binary target.

## Class imbalance notebook

Open [Class imbalance investigation.ipynb](Class%20imbalance%20investigation.ipynb) with the existing XAI_01 environment. Its first cell selects either/both models and the baseline, mild-weighting, and full-weighting setups. It previews by default; set `RUN_TRAINING = True` to train. The notebook helper `investigation.py` launches Hydra jobs sequentially, checks matching dataset/split manifests, saves logs and separate timestamped model outputs, and writes a combined comparison table under `investigation_outputs/`. Every launch uses fresh output folders, preserving previous experiments. Select a completed run in the notebook to inspect its class weights, confusion matrix, and class report.

## Validate without training

The notebook also includes a **Visual inspection of saved results** section. Run that section directly to inspect the latest complete six-run batch without rerunning training. `visualizations.py` verifies matching saved labels/splits and generates performance plots against an always-majority reference, prediction distributions, normalized confusion matrices, per-class precision/recall, and prediabetes precision–recall curves. Figures are saved as PNG/SVG under the selected batch's `figures/` folder, alongside `diagnostic_summary.csv`. Set `BATCH` in that cell to inspect an older or partial batch.

```powershell
uv run python -m project2.neuralnetwork.train check=true
uv run python -m project2.xgboost.train check=true
```

These read and validate the data and print matching split manifests without writing artifacts or fitting models.

To inspect the fully composed configuration without loading the dataset, use `--cfg job --resolve`. Hydra also supports `--multirun`; give each training job a distinct `output.dir` to preserve its artifacts, since the default model output directory is shared across runs.

## Train later

Training has not been run as part of setup. When agreed:

```powershell
uv run python -m project2.neuralnetwork.train
uv run python -m project2.xgboost.train
```

Example overrides (apply shared split overrides identically to both models):

```powershell
uv run python -m project2.neuralnetwork.train training.epochs=100 output.dir=neuralnetwork/artifacts/reference
uv run python -m project2.xgboost.train early_stopping.enabled=false model.n_estimators=300 output.dir=xgboost/artifacts/reference
```

Model artifacts are isolated in each model's `artifacts/` directory and ignored by Git. Runs overwrite files in their configured output directory; choose a distinct `output.dir` for experiments to preserve earlier results.

Both save resolved `run_config.yaml`, `data_manifest.json`, `split_indices.csv`, `metrics.json`, and `holdout_predictions.csv`. Predictions contain original zero-based CSV data-row indices, labels, all three probabilities, and the argmax prediction. Metrics include accuracy, balanced accuracy, macro F1, multiclass log loss, macro one-vs-rest ROC-AUC, confusion matrix in [0, 1, 2] order, and per-class precision/recall/F1. The NN also saves its checkpoint, scaler, and training-loss history; XGBoost saves its fitted model and selected boosting rounds.

Original Project 1 source and outputs remain separate. Explanation notebooks are not included in this setup.
