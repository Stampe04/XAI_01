## Project 2: Explainable AI for three-class diabetes status

Project 2 compares an eight-unit neural network and XGBoost on the 2015 BRFSS health indicators dataset. It asks how class weighting changes three-class performance and what model representations and explanations reveal about recorded attributes. The target is reported status (`Diabetes_012`: no diabetes, prediabetes, diabetes), not future risk.


## Project layout

- `common.py`, `config/`: shared data checks, stratified splits, metrics, and Hydra settings.
- `neuralnetwork/`, `xgboost/`: model definitions and training entry points.
- `evaluation/`: class weighting, subgroup errors, and the paired SHAP/LIME analysis.
- `latent_space/`: input and hidden-layer visualizations with t-SNE, PCA, and UMAP.
- `concepts/`: a combined notebook covering neural-network and XGBoost concept analyses, SHAP comparisons, and the TCAV feasibility review; reusable analysis code and plotting helpers live beside it.
- `evaluation/outputs/`, `latent_space/outputs/`, `concepts/outputs/`: local generated results; ignored by Git.

## Data and matched model setup

Place `diabetes_012_health_indicators_BRFSS2015.csv` at `../data/project2/` relative to this folder. The dataset contains 253,680 records and 21 input features. Both models use seed 42 and the same stratified split: approximately 68% train, 12% validation, and 20% test. Class weighting is computed from training rows only. Resampling and hyperparameter tuning are disabled in the reference setup.

The neural network uses an eight-unit ReLU layer, training-only standardization, Adam, and 100 epochs. XGBoost uses depth-four histogram trees and validation early stopping. Each run saves its resolved configuration, data fingerprint, row indices, metrics, and holdout predictions alongside its model artifacts.

## Run from the `XAI_01` directory

Use the existing `uv` environment and run validation without fitting:

```powershell
uv run python -m project2.neuralnetwork.train check=true
uv run python -m project2.xgboost.train check=true
```

Train fresh models when the local artifacts are missing:

```powershell
uv run python -m project2.neuralnetwork.train
uv run python -m project2.xgboost.train
```

## Work through the notebooks

Open the notebooks with the `XAI_01` Python environment and run their cells from the top. Each starts with the question, required inputs, and the order of the analysis. Figures are generated in their corresponding sections.

| Notebook | What to follow | Default inputs |
| --- | --- | --- |
| [Class imbalance](evaluation/class_imbalance.ipynb) | Training weights, holdout metrics, six-panel confusion matrices, and the full-weighting model pair | Latest complete experiment. Set `RUN_TRAINING = True` to fit a new batch. |
| [Feature selection](evaluation/feature_selection.ipynb) | Training-only feature ranking, matched neural-network and XGBoost refits, and paired holdout comparisons for validation-selected subsets | Local BRFSS data and mild class weighting |
| [Subgroup error analysis](evaluation/error_analysis.ipynb) | Holdout alignment, subgroup masks, and false-negative and false-positive rates | Saved full-weighting predictions for both models |
| [SHAP and LIME](evaluation/shap_lime.ipynb) | Local fidelity, global and local explanations, feature deletion, and survey-edit sensitivity | Saved mild-weighting attributions. Set `RUN_ATTRIBUTIONS = True` to compute them. |
| [Latent space](latent_space/visualizations.ipynb) | Stratified sampling, hidden activations, PCA coefficients, t-SNE, and UMAP | Saved full-weighting neural network |
| [Concept explanations](concepts/concept_explanations.ipynb) | Probes, neural-network TCAV, group SHAP differences, NMF, and a tree sensitivity diagnostic | Saved full-weighting concept results and saved diagnostic |

The concept analyses can also run from the command line.

```powershell
uv run python -m project2.concepts.neural_network
uv run python -m project2.concepts.xgboost
```

These use the shared `config/concepts.yaml` and `config/xgboost_concepts.yaml` settings. The XGBoost TCAV feasibility diagnostic is a separate function in `project2.concepts.xgboost`; it checks tree-output sensitivity and does not compute XGBoost TCAV scores.

## Interpretation limits

The classes are strongly imbalanced: prediabetes is rare. Class weighting can increase its recall while producing many false positives, so accuracy, macro F1, balanced accuracy, precision, and recall should be read together. The saved concept and projection analyses are exploratory: recoverability, SHAP patterns, TCAV sensitivity, and low-dimensional clusters do not establish medical concepts, causality, fairness, or clinical validity. Current conclusions use one principal split and previously inspected test data; stronger claims need repeated fits and a fresh evaluation set.
