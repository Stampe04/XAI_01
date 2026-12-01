"""Perturbation and agreement checks behind the Project 2 figure gallery."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import quantus
import shap
import torch
from scipy.stats import spearmanr

from project2.evaluation.feature_attributions import CLASSES, MODELS, make_lime


METHODS = ("SHAP", "LIME")
COLORS = {"SHAP": "#217994", "LIME": "#c87825", "Random": "#767676"}


class ProbabilityModel(torch.nn.Module):
    def __init__(self, predict):
        super().__init__()
        self.predict = predict

    def forward(self, x):
        raw = x.detach().cpu().numpy().reshape(len(x), -1)
        return torch.as_tensor(self.predict(raw), dtype=x.dtype, device=x.device)


def attribution_matrices(local, target, rows, features):
    result = {}
    for model in MODELS:
        data = local[(local.model == model) & (local.target_class == target)]
        for method in METHODS:
            result[model, method] = data.pivot(index="row_index", columns="feature", values=method.lower()).loc[
                rows, features].to_numpy()
    return result


def quantus_scores(x, rows, target_id, matrices, predictors, training):
    results = []
    for m, model in enumerate(MODELS):
        for method in METHODS:
            phi = matrices[model, method][:, None, :]
            for seed in (111, 222):
                rng = np.random.default_rng(seed)
                def replace(arr, indices, **kwargs):
                    changed = arr.copy()
                    donors = training[rng.integers(len(training), size=len(arr))].copy()
                    row = np.arange(len(arr))[:, None]
                    same = (donors[row, indices] == arr[row, indices]).all(axis=1)
                    for i in np.flatnonzero(same):
                        valid = (training[:, indices[i]] != arr[i, indices[i]]).any(axis=1)
                        if valid.any():
                            donors[i] = training[rng.choice(np.flatnonzero(valid))]
                    changed[row, indices] = donors[row, indices]
                    return changed
                # Quantus draws the three feature indices using NumPy's global RNG.
                np.random.seed(2026)
                metric = quantus.FaithfulnessCorrelation(nr_runs=35, subset_size=3, abs=False,
                           normalise=False, perturb_func=replace, disable_warnings=True)
                kwargs = dict(model=ProbabilityModel(predictors[m]).eval(), x_batch=x[:, None, :],
                              y_batch=np.full(len(x), target_id), a_batch=phi.copy(), channel_first=True,
                              softmax=False, device="cpu", batch_size=len(x))
                faith = metric(**kwargs)
                results.extend((r, model, method, "Faithfulness", seed, v) for r, v in zip(rows, faith))
            for name, metric in (("Sparseness", quantus.Sparseness(normalise=False, disable_warnings=True)),
                                 ("Complexity", quantus.Complexity(normalise=True, disable_warnings=True))):
                vals = metric(**{**kwargs, "a_batch": phi.copy()})
                results.extend((r, model, method, name, 0, v) for r, v in zip(rows, vals))
    return pd.DataFrame(results, columns=["row_index", "model", "method", "metric", "replicate", "value"])


def deletion_and_flipping(x, rows, target_id, matrices, predictors, background, training, true_class):
    """Descending signed attribution; each curve keeps its donor fixed across steps."""
    count, d = x.shape
    records = []
    for kind in ("Deletion", "Feature flipping"):
        selected = np.arange(count) if kind == "Deletion" else np.flatnonzero(true_class == CLASSES[target_id])
        for j in selected:
            rng = np.random.default_rng(301 + int(rows[j]))
            donors = background if kind == "Deletion" else training[rng.integers(len(training), size=3)]
            random_order = [rng.permutation(d) for donor in donors]
            for m, model in enumerate(MODELS):
                methods = (*METHODS, "Random")
                for method in methods:
                    paths = np.broadcast_to(x[j], (len(donors), d+1, d)).copy()
                    for k, donor in enumerate(donors):
                        order = (random_order[k] if method == "Random" else
                                 np.argsort(-matrices[model, method][j], kind="stable"))
                        mask = np.argsort(order)[None, :] < np.arange(d+1)[:, None]
                        paths[k] = np.where(mask, donor, x[j])
                    curves = predictors[m](paths.reshape(-1, d))[:, target_id].reshape(len(donors), d+1)
                    if kind == "Deletion":
                        curves = curves.mean(axis=0, keepdims=True)
                    for k, curve in enumerate(curves):
                        records.extend((kind, rows[j], model, method, k, step, value)
                                       for step, value in enumerate(curve))
    return pd.DataFrame(records, columns=["test", "row_index", "model", "method", "donor", "step", "probability"])


def sensitivity_scores(settings, X, predictors, scores):
    """Maximum relative attribution change over five one-unit edits, with matched explainer seeds."""
    seed = settings["seed"]
    training = X.iloc[settings["lime_training_rows"]]
    background = X.iloc[settings["shap_background_rows"]].to_numpy()
    masker = shap.maskers.Independent(background, max_samples=len(background))
    features = list(X.columns)
    lime = make_lime(training.to_numpy(), features, seed)
    rng = np.random.default_rng(seed)
    selected = (scores.drop_duplicates("row_index").groupby("true_class", sort=False)
                .head(2).row_index.to_numpy())
    def both(raw):
        return np.column_stack([predict(raw) for predict in predictors])
    results = []
    for row in selected:
        x = X.iloc[row].to_numpy()
        edits = [x.copy()]
        for _ in range(5):
            col = str(rng.choice(["BMI", "PhysHlth", "MentHlth"]))
            j = features.index(col)
            sign = rng.choice([-1, 1])
            if not training[col].min() <= x[j]+sign <= training[col].max():
                sign = -sign
            v = x.copy()
            v[j] += sign
            edits.append(v)
        probs = both(edits).reshape(len(edits), len(MODELS), len(CLASSES))
        estimates = {"SHAP": [], "LIME": []}
        for v in edits:
            ex = shap.PermutationExplainer(both, masker, seed=seed)
            val = ex(v[None, :], max_evals=settings["permutations"]*(2*len(features)+1), silent=True)
            estimates["SHAP"].append(val.values[0].T.reshape(2, 3, -1))
            weights = np.zeros((2, 3, len(features)))
            for m, predict in enumerate(predictors):
                lime.random_state.seed((seed+int(row)) % 2**32)
                fit = lime.explain_instance(v, predict, labels=(0, 1, 2), num_features=len(features),
                                            num_samples=settings["lime_samples"])
                for c in range(3):
                    for j, weight in fit.local_exp[c]:
                        weights[m, c, j] = weight
            estimates["LIME"].append(weights)
        for method, values in estimates.items():
            a = np.asarray(values)
            norm = np.linalg.norm(a[0], axis=-1)
            delta = np.linalg.norm(a[1:] - a[0], axis=-1) / np.where(norm > 0, norm, np.nan)
            for m, model in enumerate(MODELS):
                keep = probs[1:, m].argmax(axis=1) == probs[0, m].argmax()
                for c, target in enumerate(CLASSES):
                    s = delta[keep, m, c]
                    results.append((row, model, method, target, int(keep.sum()), s.max() if len(s) else np.nan))
    return pd.DataFrame(results, columns=["row_index", "model", "method", "target_class", "valid_edits", "value"])


def explainer_seed_stability(settings, X, predictors, scores, repeats=5):
    """Repeat SHAP and LIME on fixed respondents to isolate explainer randomness."""
    seed = settings["seed"]
    features = list(X.columns)
    training = X.iloc[settings["lime_training_rows"]].to_numpy()
    background = X.iloc[settings["shap_background_rows"]].to_numpy()
    masker = shap.maskers.Independent(background, max_samples=len(background))
    lime = make_lime(training, features, seed)
    cases = (scores.drop_duplicates("row_index").groupby("true_class", sort=False)
             .head(2).row_index.to_numpy())
    results = []

    def both(raw):
        return np.column_stack([predict(raw) for predict in predictors])

    for row in cases:
        sample = X.iloc[[row]].to_numpy()
        for method in METHODS:
            for repeat in range(repeats):
                repeat_seed = seed + repeat * 1009
                if method == "SHAP":
                    explainer = shap.PermutationExplainer(both, masker, seed=repeat_seed)
                    explanation = explainer(
                        sample, max_evals=settings["permutations"] * (2 * len(features) + 1),
                        silent=True)
                    values = explanation.values[0].T.reshape(len(MODELS), len(CLASSES), -1)
                else:
                    values = np.zeros((len(MODELS), len(CLASSES), len(features)))
                    for model_id, predict in enumerate(predictors):
                        lime.random_state.seed(repeat_seed)
                        fit = lime.explain_instance(
                            sample[0], predict, labels=(0, 1, 2), num_features=len(features),
                            num_samples=settings["lime_samples"])
                        for class_id in range(len(CLASSES)):
                            for feature_id, weight in fit.local_exp[class_id]:
                                values[model_id, class_id, feature_id] = weight
                probabilities = both(sample).reshape(len(MODELS), len(CLASSES))
                for model_id, model in enumerate(MODELS):
                    for class_id, target in enumerate(CLASSES):
                        for feature_id, feature in enumerate(features):
                            results.append((row, scores.loc[scores.row_index == row, "true_class"].iloc[0],
                                            model, method, target, repeat, probabilities[model_id, class_id],
                                            feature, values[model_id, class_id, feature_id]))
    return pd.DataFrame(results, columns=[
        "row_index", "true_class", "model", "method", "target_class", "repeat",
        "probability", "feature", "attribution"])


def edit_stability(settings, X, predictors, scores):
    """Test five interpretable one-unit edits and retain every prediction change."""
    seed = settings["seed"]
    training = X.iloc[settings["lime_training_rows"]]
    background = X.iloc[settings["shap_background_rows"]].to_numpy()
    masker = shap.maskers.Independent(background, max_samples=len(background))
    features = list(X.columns)
    lime = make_lime(training.to_numpy(), features, seed)
    cases = (scores.drop_duplicates("row_index").groupby("true_class", sort=False)
             .head(2).row_index.to_numpy())
    edits = ("BMI", "PhysHlth", "MentHlth", "GenHlth", "Age")

    def both(raw):
        return np.column_stack([predict(raw) for predict in predictors])

    results = []
    for row in cases:
        original = X.iloc[row].to_numpy()
        candidates = [original.copy()]
        for name in edits:
            j = features.index(name)
            maximum = training[name].max()
            direction = -1 if original[j] >= maximum else 1
            changed = original.copy()
            changed[j] += direction
            candidates.append(changed)
        probabilities = both(np.asarray(candidates)).reshape(
            len(candidates), len(MODELS), len(CLASSES))
        shap_values = shap.PermutationExplainer(both, masker, seed=seed)(
            np.asarray(candidates), max_evals=settings["permutations"] * (2 * len(features) + 1),
            silent=True).values
        shap_values = shap_values.transpose(0, 2, 1).reshape(
            len(candidates), len(MODELS), len(CLASSES), len(features))
        lime_values = np.zeros_like(shap_values)
        for case_id, sample in enumerate(candidates):
            for model_id, predict in enumerate(predictors):
                lime.random_state.seed(seed + row)
                fit = lime.explain_instance(sample, predict, labels=(0, 1, 2),
                                            num_features=len(features), num_samples=settings["lime_samples"])
                for class_id in range(len(CLASSES)):
                    for feature_id, weight in fit.local_exp[class_id]:
                        lime_values[case_id, model_id, class_id, feature_id] = weight
        for model_id, model in enumerate(MODELS):
            base_prediction = probabilities[0, model_id].argmax()
            for edit_id, name in enumerate(edits, start=1):
                changed_prediction = probabilities[edit_id, model_id].argmax()
                for class_id, target in enumerate(CLASSES):
                    for method, values in (("SHAP", shap_values), ("LIME", lime_values)):
                        base = values[0, model_id, class_id]
                        updated = values[edit_id, model_id, class_id]
                        denominator = np.linalg.norm(base)
                        relative_change = (np.linalg.norm(updated - base) / denominator
                                           if denominator > 1e-12 else np.nan)
                        results.append((row, model, target, method, name, int(base_prediction),
                                        int(changed_prediction), base_prediction != changed_prediction,
                                        probabilities[0, model_id, class_id],
                                        probabilities[edit_id, model_id, class_id], relative_change))
    return pd.DataFrame(results, columns=[
        "row_index", "model", "target_class", "method", "edited_feature", "prediction_before",
        "prediction_after", "prediction_changed", "probability_before", "probability_after",
        "relative_attribution_change"])


def evaluation_figures(gallery, local, scores, settings, X, predictors):
    rows = np.asarray(settings["test_rows"])
    x = X.iloc[rows].to_numpy()
    background = X.iloc[settings["shap_background_rows"]].to_numpy()
    training = X.iloc[settings["lime_training_rows"]].to_numpy()
    truth = scores.drop_duplicates("row_index").set_index("row_index").loc[rows, "true_class"].to_numpy()
    print("Checking stability under one-unit edits ...", flush=True)
    stability = sensitivity_scores(settings, X, predictors, scores)
    stability.to_csv(gallery.folder / "stability.csv", index=False)
    print("Repeating explanations across explainer seeds ...", flush=True)
    repeated = explainer_seed_stability(settings, X, predictors, scores)
    repeated.to_csv(gallery.folder / "explainer_seed_attributions.csv", index=False)
    seed_rows = []
    for key, group in repeated.groupby(["row_index", "true_class", "model", "method", "target_class"]):
        reference = group.loc[group.repeat == group.repeat.min()].set_index("feature").attribution
        for repeat, sample in group.groupby("repeat"):
            current = sample.set_index("feature").attribution.reindex(reference.index)
            overlap = len(set(reference.abs().nlargest(5).index) & set(current.abs().nlargest(5).index)) / 5
            rho = spearmanr(reference, current).statistic
            seed_rows.append((*key, repeat, float(np.linalg.norm(current-reference)),
                              float(overlap), float(rho)))
    seed_stability = pd.DataFrame(seed_rows, columns=[
        "row_index", "true_class", "model", "method", "target_class", "repeat",
        "attribution_l2_change", "top_five_overlap", "spearman"])
    seed_stability.to_csv(gallery.folder / "explainer_seed_stability.csv", index=False)
    print("Testing five one-unit survey-answer edits ...", flush=True)
    edits = edit_stability(settings, X, predictors, scores)
    edits.to_csv(gallery.folder / "edit_stability.csv", index=False)
    for c, target in enumerate(CLASSES):
        print(f"Checking deletion, flipping and faithfulness for {target} ...", flush=True)
        tag = target.lower().replace(" ", "_")
        def save(fig, stem, title):
            gallery.save(fig, f"{tag}_{stem}", title, "Explanation checks", target)
        matrices = attribution_matrices(local, target, rows, X.columns)
        combos = list(matrices)
        labels = [f"{model}\n{method}" for model, method in combos]
        quant = quantus_scores(x, rows, c, matrices, predictors, training)
        quant.to_csv(gallery.folder / f"{tag}_quantus.csv", index=False)
        curves = deletion_and_flipping(x, rows, c, matrices, predictors, background, training, truth)
        curves.to_csv(gallery.folder / f"{tag}_curves.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
        per_person = quant.groupby(["model", "method", "metric", "row_index"]).value.mean()
        for ax, metric in zip(axes, ("Faithfulness", "Sparseness", "Complexity")):
            ax.boxplot([per_person.loc[m, k, metric].dropna() for m, k in combos], tick_labels=labels)
            ax.tick_params(axis="x", labelsize=7)
            ax.set_title(metric)
        fig.suptitle(f"Quantus metrics · {target} · {len(rows)} respondents")
        save(fig, "quantus", "Faithfulness, sparseness and complexity")
        for kind, part in curves.groupby("test"):
            fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), sharey=True, layout="constrained")
            for ax, model in zip(axes, MODELS):
                for method, g in part[part.model == model].groupby("method"):
                    by_row = g.groupby(["row_index", "step"]).probability.mean().unstack()
                    mean, sem = by_row.mean(), by_row.sem()
                    ax.plot(mean.index, mean, label=method, color=COLORS[method])
                    ax.fill_between(mean.index, mean-sem, mean+sem, alpha=.12, color=COLORS[method])
                ax.set(title=model, xlabel="Features replaced")
                ax.legend()
            axes[0].set_ylabel(f"Mean P({target})")
            count = part.row_index.nunique()
            scope = "recorded target class" if kind == "Feature flipping" else "all sampled classes"
            fig.suptitle(f"{kind} · {target} · {count} respondents ({scope}) · shading ±1 SE")
            save(fig, kind.lower().replace(" ", "_"), f"{kind} curves")
        stable = stability[stability.target_class == target].groupby(["model", "method"]).value
        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
        ax.boxplot([stable.get_group(pair).dropna() for pair in combos], tick_labels=labels)
        ax.set(ylabel="Maximum relative attribution change", title=f"One-unit survey edits · {target}")
        save(fig, "stability", "Local explanation stability")

        seed_part = seed_stability[(seed_stability.target_class == target) &
                                   (seed_stability.repeat > 0)]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        for ax, metric, title in zip(
                axes, ("top_five_overlap", "spearman"),
                ("Top-five feature overlap with first seed", "Feature attribution rank correlation")):
            ax.boxplot([seed_part.loc[(seed_part.model == model) &
                                      (seed_part.method == method), metric].dropna()
                        for model, method in combos], tick_labels=labels)
            ax.set(title=title, ylim=(0, 1))
            ax.tick_params(axis="x", labelsize=7)
        fig.suptitle(f"Explainer seed stability · {target} · five seeds")
        save(fig, "seed_stability", "Repeat-seed explanation stability")

        edit_part = edits[edits.target_class == target]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        axes[0].boxplot([
            edit_part.loc[(edit_part.model == model) & (edit_part.method == method),
                          "relative_attribution_change"].dropna()
            for model, method in combos], tick_labels=labels, showfliers=False)
        axes[0].set(title="Relative attribution change", ylabel="L2 change / original L2 norm")
        change_rate = edit_part.drop_duplicates(
            ["row_index", "model", "edited_feature"]).groupby("model").prediction_changed.mean()
        axes[1].bar(change_rate.index, change_rate.values, color=[COLORS["SHAP"], COLORS["LIME"]][:len(change_rate)])
        axes[1].set(title="Predicted class changes", ylabel="Fraction of edits", ylim=(0, 1))
        fig.suptitle(f"Answer-edit stability · {target} · five edits per respondent")
        save(fig, "edit_stability", "Explanation sensitivity and prediction changes")

        edit_part.groupby(["model", "edited_feature"]).agg(
            edits=("prediction_changed", "size"),
            prediction_change_rate=("prediction_changed", "mean"),
            median_relative_attribution_change=("relative_attribution_change", "median"),
        ).to_csv(gallery.folder / f"{tag}_edit_stability_summary.csv")

        top = {k: np.argsort(-np.abs(v), axis=1, kind="stable")[:, :5] for k, v in matrices.items()}
        agreement = np.array([[np.mean([len(set(a) & set(b))/5 for a, b in zip(top[i], top[j])])
                               for j in combos] for i in combos])
        pd.DataFrame(agreement, index=labels, columns=labels).to_csv(gallery.folder / f"{tag}_overlap.csv")
        fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
        im = ax.imshow(agreement, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(4), labels)
        ax.set_yticks(range(4), labels)
        for i, j in np.ndindex(agreement.shape):
            ax.text(j, i, f"{agreement[i,j]:.2f}", ha="center", va="center",
                    color="white" if agreement[i,j] > .55 else "black")
        fig.colorbar(im, ax=ax, label="Mean top-five overlap")
        ax.set_title(f"Agreement on identical records · {target}")
        save(fig, "agreement", "Cross-model and cross-method agreement")
        dimensions = ["Faithfulness", "Flipping\nwin rate", "Stability", "Sparseness", "Cross-model\nagreement"]
        angles = np.linspace(0, 2*np.pi, len(dimensions), endpoint=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), subplot_kw={"projection": "polar"}, layout="constrained")
        profile = []
        for m, (model, ax) in enumerate(zip(MODELS, axes)):
            flip = curves[(curves.test == "Feature flipping") & (curves.model == model) & curves.step.between(1, 5)]
            early = flip.groupby(["row_index", "donor", "method"]).probability.mean().unstack()
            for method in METHODS:
                key = (model, method)
                other = (MODELS[1-m], method)
                raw = [per_person.loc[model, method, "Faithfulness"].median(),
                       (early[method] < early["Random"]).mean(), stable.get_group(key).median(),
                       per_person.loc[model, method, "Sparseness"].median(), agreement[combos.index(key), combos.index(other)]]
                scaled = [(raw[0]+1)/2, raw[1], 1/(1+raw[2]), raw[3], raw[4]]
                profile.extend(zip([model]*5, [method]*5, dimensions, raw, scaled))
                ax.plot(np.r_[angles, angles[0]], np.r_[scaled, scaled[0]], "o-", color=COLORS[method], label=method)
            ax.set_xticks(angles, dimensions)
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", pad=11)
            ax.set_title(model, pad=20)
        axes[1].legend(loc="lower right", bbox_to_anchor=(1.4, -.1))
        fig.suptitle(f"Explanation evaluation profile · {target}")
        pd.DataFrame(profile, columns=["model","method","dimension","raw","displayed"]).to_csv(
            gallery.folder / f"{tag}_profile.csv", index=False)
        save(fig, "radar", "Five-spoke evaluation profile")
