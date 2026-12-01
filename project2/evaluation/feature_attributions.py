"""Compare SHAP and LIME on matched Project 2 holdout records."""
from datetime import datetime
import json
from types import SimpleNamespace
from uuid import uuid4

from lime.discretize import QuartileDiscretizer
from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from threadpoolctl import threadpool_limits
import torch

from project2.common import ROOT, WEIGHTING_BY_SETUP
from project2.concepts.neural_network import load_run
from project2.concepts.xgboost import load_tree_run


CLASSES = ("No diabetes", "Prediabetes", "Diabetes")
MODELS = ("Neural network", "XGBoost")


class SurveyQuartiles(QuartileDiscretizer):
    """Draw observed survey codes from each LIME bin, including integer day counts."""

    def __init__(self, data, categorical, features, random_state):
        super().__init__(data, categorical, features, random_state=random_state)
        binned = self.discretize(data)
        self.members = {
            j: {code: data[binned[:, j] == code, j] for code in np.unique(binned[:, j])}
            for j in self.to_discretize
        }

    def get_undiscretize_values(self, feature, values):
        raw = np.empty(values.shape)
        for code in np.unique(values):
            mask = values == code
            raw[mask] = self.random_state.choice(self.members[feature][code], size=mask.sum())
        return raw


def matched_batch(setup, batch):
    if setup not in WEIGHTING_BY_SETUP:
        raise ValueError(f"Choose a setup from {list(WEIGHTING_BY_SETUP)}.")
    batches = []
    for family in ("neuralnetwork", "xgboost"):
        root = ROOT / family / "artifacts/class_imbalance"
        batches.append({p.parents[1].name for p in root.glob(f"*/{setup}/completed.json")})
    common = batches[0] & batches[1]
    if not common or (batch is not None and batch not in common):
        raise FileNotFoundError(
            f"No completed model pair for {setup}, batch {batch or '(latest)'}. "
            "Run both models together in the class-imbalance notebook."
        )
    return batch if batch is not None else max(common)


def load_pair(setup, batch):
    cfg = SimpleNamespace(batch=batch)
    nn_run, frame, network, scaler, splits, manifest = load_run(cfg, setup)
    tree_run, tree, tree_frame, tree_splits, tree_manifest = load_tree_run(cfg, setup)
    del tree_frame, tree_splits
    if tree_manifest != manifest or manifest["classes"] != [0, 1, 2]:
        raise ValueError("The data, features, classes and splits must match.")
    features = manifest["feature_names"]
    X = frame[features]
    labels = frame[manifest["target"]].astype(int)

    def nn_proba(raw):
        values = scaler.transform(pd.DataFrame(raw, columns=features)).astype(np.float32)
        with torch.inference_mode():
            return network(torch.from_numpy(values)).softmax(dim=1).numpy()

    def tree_proba(raw):
        return tree.predict_proba(pd.DataFrame(raw, columns=features))

    return (nn_run, tree_run), (nn_proba, tree_proba), X, labels, splits, manifest, tree


def make_lime(lime_training, features, seed):
    lime_rng = np.random.RandomState(seed)
    binary = [j for j in range(len(features)) if set(np.unique(lime_training[:, j])) <= {0, 1}]
    bins = SurveyQuartiles(lime_training, binary, features, lime_rng)
    return LimeTabularExplainer(lime_training, feature_names=features, class_names=list(CLASSES),
                                categorical_features=binary, discretizer=bins, random_state=lime_rng,
                                feature_selection="none")


def investigate(setup="mild_weighting", batch=None, per_class=12, seed=42,
                background_size=32, permutations=8, lime_samples=1500):
    """Write signed explanations, predictions, diagnostics and sampling details."""
    batch = matched_batch(setup, batch)
    runs, predictors, X, labels, splits, manifest, _ = load_pair(setup, batch)
    features = manifest["feature_names"]
    if per_class < 1 or permutations < 1 or lime_samples < 2 or not 1 <= background_size <= len(splits["train"]):
        raise ValueError("Check sample sizes, permutation count and training background size.")
    rng = np.random.default_rng(seed)
    test = splits["test"]
    cases = np.concatenate([rng.choice(test[labels.iloc[test].to_numpy() == c], per_class, replace=False)
                            for c in range(len(CLASSES))])
    train = splits["train"]
    reference = rng.choice(train, min(3000, len(train)), replace=False)
    background = rng.choice(train, background_size, replace=False)
    examples = X.iloc[cases].to_numpy()
    lime_training = X.iloc[reference].to_numpy()

    def both_probabilities(raw):
        return np.column_stack([predict(raw) for predict in predictors])

    probabilities = []
    for run, predict in zip(runs, predictors):
        saved = pd.read_csv(run / "holdout_predictions.csv").set_index("row_index").loc[cases]
        actual = predict(examples)
        if not np.array_equal(saved.label, labels.iloc[cases]) or not np.allclose(
            actual, saved[[f"probability_{c}" for c in range(3)]], atol=2e-6, rtol=0
        ):
            raise ValueError(f"Predictions differ from the saved run in {run}.")
        probabilities.append(actual)

    # One six-output call gives both models identical background rows and permutations.
    masker = shap.maskers.Independent(X.iloc[background].to_numpy(), max_samples=background_size)
    explainer = shap.PermutationExplainer(both_probabilities, masker, feature_names=features, seed=seed)
    print(f"Computing SHAP on {len(cases)} matched records ...", flush=True)
    with threadpool_limits(limits=2):
        explanation = explainer(examples, max_evals=permutations * (2 * len(features) + 1), silent=True)
    background_mean = both_probabilities(X.iloc[background]).mean(axis=0, dtype=np.float64)
    np.testing.assert_allclose(explanation.base_values[0], background_mean, atol=2e-6, rtol=0)
    reconstruction = explanation.base_values + explanation.values.sum(axis=1)
    np.testing.assert_allclose(reconstruction, np.column_stack(probabilities), atol=2e-6, rtol=0)

    lime = make_lime(lime_training, features, seed)
    contributions, diagnostics = [], []
    print("Fitting class-specific LIME surrogates ...", flush=True)
    with threadpool_limits(limits=2):
        for i, row in enumerate(cases):
            for m, (model, predict) in enumerate(zip(MODELS, predictors)):
                for c, target in enumerate(CLASSES):
                    # LIME returns one R² per call. Replay the same neighborhood for all six fits.
                    lime.random_state.seed((seed + int(row)) % 2**32)
                    fit = lime.explain_instance(examples[i], predict, labels=(c,),
                                                num_features=len(features), num_samples=lime_samples)
                    output = m * len(CLASSES) + c
                    key = dict(row_index=int(row), true_class=CLASSES[labels.iloc[row]],
                               model=model, target_class=target)
                    diagnostics.append(dict(
                        **key, prediction=CLASSES[probabilities[m][i].argmax()],
                        probability=probabilities[m][i, c], shap_base=explanation.base_values[i, output],
                        shap_residual=probabilities[m][i, c] - reconstruction[i, output],
                        lime_local_probability=fit.local_pred.item(), lime_r2=fit.score))
                    for (j, weight), (rule, _) in zip(fit.local_exp[c], fit.as_list(label=c), strict=True):
                        contributions.append(dict(**key, feature=features[j], value=examples[i, j],
                                                  shap=explanation.values[i, j, output],
                                                  lime_rule=rule, lime=weight))
    local = pd.DataFrame(contributions)
    scores = pd.DataFrame(diagnostics)
    global_scores = (local.assign(mean_abs_shap=local.shap.abs(), mean_abs_lime=local.lime.abs())
                     .groupby(["model", "target_class", "feature"], as_index=False)
                     [["mean_abs_shap", "mean_abs_lime"]].mean())
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    folder = ROOT / "evaluation/outputs/feature_attributions" / batch / setup / stamp
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in (("local_attributions", local), ("global_importance", global_scores),
                        ("diagnostics", scores)):
        table.to_csv(folder / f"{name}.csv", index=False)
    settings = dict(batch=batch, setup=setup, seed=seed, per_class=per_class, permutations=permutations,
                    background_size=background_size, lime_samples=lime_samples,
                    dataset_sha256=manifest["dataset_sha256"], test_rows=cases.tolist(),
                    shap_background_rows=background.tolist(), lime_training_rows=reference.tolist())
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return folder, local, global_scores, scores


def plot_comparison(table, target, row_index=None, top=8):
    """Four panels for one output class, either global rankings or one local case."""
    data = table.loc[table.target_class == target]
    local = row_index is not None
    if local:
        data = data.loc[data.row_index == row_index]
    if data.empty:
        raise ValueError("Select an available output class and explained record.")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for model, row_axes in zip(MODELS, axes):
        subset = data.loc[data.model == model]
        for method, ax in zip(("shap", "lime"), row_axes):
            field = method if local else f"mean_abs_{method}"
            ranked = subset.loc[subset[field].abs().nlargest(top).index].iloc[::-1]
            label = "lime_rule" if local and method == "lime" else "feature"
            ax.barh(ranked[label], ranked[field], color=np.where(ranked[field] < 0, "#ba544c", "#317890"))
            ax.axvline(0, color="0.3", lw=.7)
            unit = "class probability contribution" if method == "shap" else "local surrogate coefficient"
            ax.set(title=f"{model} · {method.upper()}", xlabel=unit if local else f"Mean absolute {unit}")
    scope = f"Record {row_index}" if local else "Class-balanced holdout sample"
    fig.suptitle(f"{scope}  |  Explained output: {target}")
    return fig
