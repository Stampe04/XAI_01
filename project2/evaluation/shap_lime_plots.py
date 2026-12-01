"""Shared plotting routines for comparisons repeated across classes and models."""
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from project2.evaluation.feature_attributions import CLASSES, MODELS


CLASS_COLORS = {
    "No diabetes": "#377eb8",
    "Prediabetes": "#8755a1",
    "Diabetes": "#d62728",
}
RISK_COLORS = {"increase": "#e58a24", "decrease": "#2b9a63"}
METHOD_RISK_COLORS = {
    "shap": {"increase": "#FDB863", "decrease": "#92C5DE"},
    "lime": {"increase": "#E66101", "decrease": "#2166AC"},
}


def _save(fig, folder, name):
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def select_explanation_row(scores, target):
    candidates = scores[scores.true_class == target]
    correct_both = candidates.groupby("row_index").prediction.apply(
        lambda values: len(values) == len(MODELS) and (values == target).all()
    )
    if correct_both.any():
        candidates = candidates[candidates.row_index.isin(correct_both[correct_both].index)]
    return int(candidates.groupby("row_index").probability.mean().idxmax())


def select_high_risk_case(scores):
    """Select the true-diabetes held-out record both models score highest together."""
    diabetes = scores[(scores.true_class == "Diabetes") &
                      (scores.target_class == "Diabetes")]
    probabilities = diabetes.pivot(index="row_index", columns="model",
                                    values="probability")
    predictions = diabetes.pivot(index="row_index", columns="model",
                                 values="prediction")
    valid_models = [model for model in MODELS
                    if model in probabilities.columns and model in predictions.columns]
    eligible = probabilities[valid_models].notna().all(axis=1)
    eligible &= predictions[valid_models].eq("Diabetes").all(axis=1)
    probabilities = probabilities.loc[eligible, valid_models]
    if probabilities.empty:
        raise ValueError("No held-out diabetes case was classified as Diabetes by both models.")

    # Highest worst-case probability chooses a strong, consistent example.
    row = int(probabilities.min(axis=1).idxmax())
    model = str(probabilities.loc[row].idxmax())
    return {
        "row_index": row,
        "model": model,
        "probability": float(probabilities.loc[row, model]),
        "model_probabilities": probabilities.loc[row].to_dict(),
    }


def _is_risk_increase(target, contribution):
    """Map class-probability movement onto diabetes risk direction."""
    if target == "No diabetes":
        return contribution < 0
    return contribution > 0


def risk_color(target, contribution):
    return RISK_COLORS["increase" if _is_risk_increase(target, contribution)
                       else "decrease"]


def method_risk_color(method, target, contribution):
    direction = "increase" if _is_risk_increase(target, contribution) else "decrease"
    return METHOD_RISK_COLORS[method][direction]


def _lighter(color, amount=.62):
    rgb = np.asarray(to_rgb(color))
    return tuple(rgb + (1 - rgb) * amount)


def plot_global_importance(global_scores, target, output):
    data = global_scores[global_scores.target_class == target]
    values = data.set_index(["model", "feature"])
    methods = {"SHAP": "mean_abs_shap", "LIME": "mean_abs_lime"}
    normalized = {}
    for model in MODELS:
        for method, field in methods.items():
            series = values.loc[model, field]
            normalized[model, method] = series / max(float(series.max()), 1e-12)
    common = pd.concat(list(normalized.values()), axis=1).mean(axis=1).nlargest(20).index
    features = common[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(15, 9), sharex=True, sharey=True)
    y = np.arange(len(features))
    height = .38
    for ax, model in zip(axes, MODELS):
        shap_values = normalized[model, "SHAP"].reindex(features).to_numpy()
        lime_values = normalized[model, "LIME"].reindex(features).to_numpy()
        ax.barh(y + height / 2, shap_values, height=height,
                color=_lighter(CLASS_COLORS[target]), label="SHAP")
        ax.barh(y - height / 2, lime_values, height=height,
                color=CLASS_COLORS[target], label="LIME")
        ax.set(title=model, xlim=(0, 1.05), xlabel="Relative mean absolute importance\n(each method scaled to its own maximum)")
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(y, features)
    fig.suptitle(f"Global feature importance for {target}", color=CLASS_COLORS[target], fontsize=15)
    fig.legend(handles=[
        Patch(facecolor=_lighter(CLASS_COLORS[target]), label="SHAP (lighter shade)"),
        Patch(facecolor=CLASS_COLORS[target], label="LIME (darker shade)"),
    ], loc="lower center", bbox_to_anchor=(.5, .025), ncol=2, frameon=False)
    fig.subplots_adjust(left=.23, right=.98, bottom=.18, top=.88, wspace=.12)
    return _save(fig, output, f"{target.lower().replace(' ', '_')}_global_importance")


def plot_agreement(class_local, target, output):
    rows_by_model = {}
    for model in MODELS:
        data = class_local[class_local.model == model]
        shap_values = data.pivot(index="row_index", columns="feature", values="shap")
        lime_values = data.pivot(index="row_index", columns="feature", values="lime").loc[
            shap_values.index, shap_values.columns
        ]
        records = []
        for row in shap_values.index:
            a, b = shap_values.loc[row].to_numpy(), lime_values.loc[row].to_numpy()
            top_a, top_b = set(np.argsort(np.abs(a))[-5:]), set(np.argsort(np.abs(b))[-5:])
            overlap = top_a & top_b
            records.append((len(overlap) / 5,
                            sum(np.sign(a[j]) == np.sign(b[j]) for j in overlap) / 5))
        rows_by_model[model] = np.asarray(records)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, col, title in zip(axes, (0, 1), ("Top-five feature overlap", "Top-five sign agreement")):
        for model, color, x in zip(MODELS, ("#4C78A8", "#F58518"), (0, 1)):
            vals = rows_by_model[model][:, col]
            jitter = np.linspace(-.07, .07, len(vals))
            ax.scatter(np.full(len(vals), x) + jitter, vals, color=color, alpha=.4, s=26)
            ax.scatter(x, vals.mean(), color=color, edgecolor="black", marker="D", s=65, zorder=3)
        ax.set(title=title, xticks=(0, 1), xticklabels=("Neural network", "XGBoost"),
               xlim=(-.45, 1.45), ylim=(-.04, 1.04), ylabel="Share of top-five features")
        ax.tick_params(axis="x", labelrotation=8)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"LIME/SHAP agreement for {target}", color=CLASS_COLORS[target], fontsize=15)
    fig.legend(handles=[Patch(facecolor="#4C78A8", label="Neural network"),
                        Patch(facecolor="#F58518", label="XGBoost"),
                        plt.Line2D([], [], marker="D", color="white", markerfacecolor="white",
                                   markeredgecolor="black", label="Mean")],
               loc="upper center", bbox_to_anchor=(.5, .92), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .87))
    return _save(fig, output, f"{target.lower().replace(' ', '_')}_agreement")


def plot_deletion_curves(target, local, X, labels, predictors, settings, output):
    features = list(X.columns)
    # Use the held-out records whose true label matches this class.
    rows = [int(row) for row in settings["test_rows"]
            if int(labels.iloc[int(row)]) == CLASSES.index(target)]
    background = X.iloc[settings["shap_background_rows"]].to_numpy()
    methods = ("SHAP", "LIME", "Random")
    curves = {(model, method): [] for model in MODELS for method in methods}
    for row in rows:
        record = X.iloc[row].to_numpy()
        donors = background
        random_order = np.random.default_rng(301 + row).permutation(len(features))
        for model, predict in zip(MODELS, predictors):
            subset = local[(local.model == model) & (local.target_class == target) &
                           (local.row_index == row)].set_index("feature").reindex(features)
            for method in methods:
                attribution = (subset[method.lower()].to_numpy() if method != "Random" else None)
                order = random_order if method == "Random" else np.argsort(-attribution, kind="stable")
                paths = np.broadcast_to(record, (len(donors), len(features) + 1, len(features))).copy()
                for step in range(1, len(features) + 1):
                    changed = order[:step]
                    paths[:, step, :][:, changed] = donors[:, changed]
                probabilities = predict(paths.reshape(-1, len(features)))[:, CLASSES.index(target)]
                curves[model, method].append(probabilities.reshape(len(donors), -1).mean(axis=0))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True, layout="constrained")
    colors = {"SHAP": "#FDB863", "LIME": "#E66101", "Random": "#777777"}
    x = np.arange(len(features) + 1)
    for ax, model in zip(axes, MODELS):
        for method in methods:
            values = np.asarray(curves[model, method])
            mean = values.mean(axis=0)
            sem = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.zeros_like(mean)
            ax.plot(x, mean, marker="o", ms=3, label=method, color=colors[method])
            ax.fill_between(x, mean - sem, mean + sem, alpha=.15, color=colors[method])
        ax.set(title=model, xlabel="Number of features replaced")
        ax.grid(alpha=.2)
        ax.legend(title="Replacement order", frameon=False)
    axes[0].set_ylabel(f"Predicted P({target})")
    fig.suptitle(f"Feature deletion curves for {target}", color=CLASS_COLORS[target], fontsize=15)
    return _save(fig, output, f"{target.lower().replace(' ', '_')}_deletion_curves")


def plot_sensitivity(settings, X, predictors, scores, output):
    # Reuse the project's matched one-unit perturbation check (two records per true class).
    from project2.evaluation.attribution_checks import sensitivity_scores

    sensitivity = sensitivity_scores(settings, X, predictors, scores)
    paths = []
    colors = {"SHAP": "#FDB863", "LIME": "#E66101"}
    for target in CLASSES:
        part = sensitivity[sensitivity.target_class == target]
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        positions, labels, values, nonempty_positions, nonempty_values = [], [], [], [], []
        for i, model in enumerate(MODELS):
            for j, method in enumerate(("SHAP", "LIME")):
                position = i * 3 + j
                series = part[(part.model == model) & (part.method == method)].value.dropna()
                positions.append(position)
                labels.append(f"{model}\n{method}")
                values.append(series.to_numpy())
                if len(series):
                    nonempty_positions.append(position)
                    nonempty_values.append(series.to_numpy())
                else:
                    ax.text(position, .5, "No\nstable edits", ha="center", va="center",
                            transform=ax.get_xaxis_transform(), fontsize=8)
        boxes = ax.boxplot(nonempty_values, positions=nonempty_positions, widths=.62,
                           patch_artist=True, showmeans=True, showfliers=False,
                           meanprops={"marker": "D", "markerfacecolor": "white",
                                      "markeredgecolor": "black", "markersize": 6})
        method_by_position = {0: "SHAP", 1: "LIME", 3: "SHAP", 4: "LIME"}
        for position, patch in zip(nonempty_positions, boxes["boxes"]):
            method = method_by_position[position]
            patch.set_facecolor(colors[method])
        for position, series in zip(nonempty_positions, nonempty_values):
            jitter = np.linspace(-.08, .08, len(series)) if len(series) > 1 else np.zeros(1)
            ax.scatter(position + jitter, series, color="0.2", alpha=.65, s=20, zorder=3)
        ax.set_xticks(positions, labels)
        ax.set_ylabel("Maximum relative attribution change")
        ax.set_title(f"One-unit edit sensitivity for {target}", color=CLASS_COLORS[target])
        ax.grid(axis="y", alpha=.2)
        fig.legend(handles=[Patch(facecolor=colors["SHAP"], label="SHAP"),
                            Patch(facecolor=colors["LIME"], label="LIME"),
                            plt.Line2D([], [], marker="D", color="white", markerfacecolor="white",
                                       markeredgecolor="black", label="Mean")],
                   loc="lower center", bbox_to_anchor=(.5, -.02), ncol=3, frameon=False)
        paths.append(_save(fig, output, f"{target.lower().replace(' ', '_')}_sensitivity"))
    return paths


def plot_shap_waterfall(values, base, probability, names, target, title, output, name):
    """Signed probability-space waterfall with explicit, correct bar directions."""
    order = np.argsort(np.abs(values))[::-1]
    shown = order[:10]
    remainder = float(np.sum(values) - np.sum(values[shown]))
    contributions = list(values[shown])
    labels = [names[i] for i in shown]
    if len(order) > len(shown):
        contributions.append(remainder)
        labels.append("All other features")

    fig, ax = plt.subplots(figsize=(10, 6))
    current = float(base)
    y = np.arange(len(contributions))[::-1]
    for yi, label, contribution in zip(y, labels, contributions):
        endpoint = current + contribution
        ax.barh(yi, abs(contribution), left=min(current, endpoint), height=.68,
                color=risk_color(target, contribution), edgecolor="white")
        ax.annotate(f"{contribution:+.3f}", (endpoint, yi),
                    xytext=(4 if contribution >= 0 else -4, 0),
                    textcoords="offset points",
                    ha="left" if contribution >= 0 else "right",
                    va="center", fontsize=8, color="black")
        current = endpoint
    ax.axvline(base, color="0.35", lw=.9, ls="--", label=f"Base = {base:.3f}")
    ax.axvline(probability, color=CLASS_COLORS[target], lw=1.5,
               label=f"Model output = {probability:.3f}")
    ax.set_yticks(y, labels)
    ax.set_xlabel(f"Contribution to predicted P({target})")
    ax.set_title(title)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .005), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=.2)
    fig.subplots_adjust(bottom=.16)
    return _save(fig, output, name)
