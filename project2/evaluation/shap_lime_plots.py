"""Shared plotting routines for comparisons repeated across classes and models."""
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd

from project2.evaluation.feature_attributions import CLASSES, MODELS
from project2.plot_colors import ATTRIBUTION_DIRECTION_COLORS as DIRECTION_COLORS
from project2.plot_colors import CLASS_COLORS as CLASS_PALETTE, MODEL_COLORS as MODEL_PALETTE
from project2.plot_labels import FEATURE_NAMES, feature_label


CLASS_COLORS = dict(zip(CLASSES, CLASS_PALETTE, strict=True))
MODEL_COLORS = {"Neural network": MODEL_PALETTE["neuralnetwork"], "XGBoost": MODEL_PALETTE["xgboost"]}
PAIRED_COLORS = {
    "shap": {"positive": "#B75B11", "negative": "#235B8C"},
    "lime": {"positive": "#F2B774", "negative": "#9BC5E5"},
}
ZERO_COLOR = "#818890"


def lime_rule_label(feature, rule):
    if rule in (f"{feature}=0", f"{feature}=1"):
        level = int(rule[-1])
        category = ("Female", "Male")[level] if feature == "Sex" else ("No", "Yes")[level]
        return f"{feature_label(feature)} · {category}"
    rule = rule.replace(feature, feature_label(feature)).replace("<=", "≤")
    if feature in ("Age", "Education", "GenHlth", "Income"):
        rule += " (survey code)"
    return rule


def direction_color(value, target, colors=DIRECTION_COLORS):
    if value == 0:
        return ZERO_COLOR
    favors_positive = value < 0 if target == "No diabetes" else value > 0
    return colors["positive" if favors_positive else "negative"]


def direction_legend(target, methods=False):
    palettes = PAIRED_COLORS if methods else {"": DIRECTION_COLORS}
    positive = "Lowers output" if target == "No diabetes" else "Raises output"
    negative = "Raises output" if target == "No diabetes" else "Lowers output"
    return [
        Patch(facecolor=palette[direction], label=f"{method.upper() + ' · ' if method else ''}{label}")
        for method, palette in palettes.items()
        for direction, label in (("negative", negative), ("positive", positive))
    ]


def percentage_points(value, _position=None):
    return f"{100 * value:g}"


def paired_attribution_bars(ax, paired, model, xlabel, target):
    positions = np.arange(len(paired))
    for method, offset in (("shap", -.18), ("lime", .18)):
        values = paired[method]
        ax.barh(positions + offset, values, height=.33,
                color=[direction_color(value, target, PAIRED_COLORS[method]) for value in values])
    ax.set(title=model, yticks=positions, yticklabels=[feature_label(feature) for feature in paired.index],
           xlabel=xlabel, xlim=(-1.08, 1.08))
    ax.invert_yaxis()
    ax.axvline(0, color="0.35", lw=.85)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)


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


def lighter(color, amount=.48):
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
    features = pd.concat(list(normalized.values()), axis=1).mean(axis=1).nlargest(10).index
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharex=True, sharey=True, layout="constrained")
    y = np.arange(len(features))
    height = .38
    for ax, model in zip(axes, MODELS):
        shap_values = normalized[model, "SHAP"].reindex(features).to_numpy()
        lime_values = normalized[model, "LIME"].reindex(features).to_numpy()
        color = MODEL_COLORS[model]
        ax.barh(y - height / 2, shap_values, height=height,
                color=color, label="SHAP")
        ax.barh(y + height / 2, lime_values, height=height, color=lighter(color), label="LIME")
        ax.set(title=model, xlim=(0, 1.05))
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_yticks(y, [feature_label(feature) for feature in features])
    axes[0].invert_yaxis()
    fig.supxlabel("Relative mean absolute importance (1 = strongest feature within each model and method)")
    fig.suptitle(f"Global feature importance for {target}", color=CLASS_COLORS[target],
                 fontsize=15, fontweight="bold")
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
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True, layout="constrained")
    for ax, col, title in zip(axes, (0, 1), ("Top-five feature overlap", "Top-five sign agreement")):
        for x, model in enumerate(MODELS):
            color = MODEL_COLORS[model]
            vals = rows_by_model[model][:, col]
            for value in np.unique(vals):
                count = np.count_nonzero(vals == value)
                spread = min(.012 * (count - 1), .25)
                offsets = np.linspace(-spread, spread, count)
                ax.scatter(x + offsets, np.full(count, value), color=color, alpha=.6, s=21)
            ax.scatter(x, vals.mean(), facecolor="white", edgecolor=color, linewidth=1.5,
                       marker="D", s=55, zorder=3)
        ax.set(title=title, xticks=(0, 1), xticklabels=MODELS,
               xlim=(-.45, 1.45), ylim=(-.04, 1.04), yticks=np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Share of top-five features")
    fig.suptitle(f"SHAP and LIME agreement for {target}", color=CLASS_COLORS[target],
                 fontsize=15, fontweight="bold")
    axes[1].legend(handles=[
        plt.Line2D([], [], linestyle="none", marker="o", color="0.45", label="One record"),
        plt.Line2D([], [], linestyle="none", marker="D", markerfacecolor="white",
                   markeredgecolor="0.3", label="Mean")],
        loc="upper right", frameon=False)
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
    styles = {"SHAP": ("-", "o"), "LIME": ("--", "s"), "Random": (":", None)}
    x = np.arange(len(features) + 1)
    for ax, model in zip(axes, MODELS):
        colors = {"SHAP": MODEL_COLORS[model],
                  "LIME": lighter(MODEL_COLORS[model], .30), "Random": "#6B7075"}
        for method in methods:
            values = np.asarray(curves[model, method])
            mean = values.mean(axis=0)
            sem = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.zeros_like(mean)
            linestyle, marker = styles[method]
            ax.plot(x, mean, linestyle=linestyle, marker=marker, ms=3, lw=1.8,
                    label=method, color=colors[method])
            ax.fill_between(x, mean - sem, mean + sem, alpha=.15, color=colors[method])
        ax.set(title=f"{model} (n={len(rows)})", xlabel="Number of features replaced",
               xticks=np.arange(0, len(features) + 1, 3))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
        ax.legend(title="Replacement order", frameon=False)
    axes[0].set_ylabel(f"Predicted P({target})")
    fig.suptitle(f"Feature deletion for {target}", color=CLASS_COLORS[target],
                 fontsize=15, fontweight="bold")
    return _save(fig, output, f"{target.lower().replace(' ', '_')}_deletion_curves")


def plot_sensitivity(settings, X, predictors, scores, output):
    # Reuse the project's matched one-unit perturbation check (two records per true class).
    from project2.evaluation.attribution_checks import sensitivity_scores

    sensitivity = sensitivity_scores(settings, X, predictors, scores)
    paths = []
    upper = sensitivity.value.max()
    for target in CLASSES:
        part = sensitivity[sensitivity.target_class == target]
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        positions, labels, nonempty_positions, nonempty_values, box_colors = [], [], [], [], []
        for i, model in enumerate(MODELS):
            for j, method in enumerate(("SHAP", "LIME")):
                position = i * 3 + j
                series = part[(part.model == model) & (part.method == method)].value.dropna()
                positions.append(position)
                labels.append(f"{model}\n{method} (n={len(series)})")
                if len(series):
                    nonempty_positions.append(position)
                    nonempty_values.append(series.to_numpy())
                    box_colors.append(MODEL_COLORS[model] if method == "SHAP" else lighter(MODEL_COLORS[model]))
                else:
                    ax.text(position, .5, "No\nstable edits", ha="center", va="center",
                            transform=ax.get_xaxis_transform(), fontsize=8)
        boxes = ax.boxplot(nonempty_values, positions=nonempty_positions, widths=.62,
                           patch_artist=True, showmeans=True, showfliers=False,
                           medianprops={"color": "#27313A", "linewidth": 1.4},
                           meanprops={"marker": "D", "markerfacecolor": "white",
                                      "markeredgecolor": "black", "markersize": 6})
        for patch, color in zip(boxes["boxes"], box_colors):
            patch.set_facecolor(color)
        for position, series in zip(nonempty_positions, nonempty_values):
            jitter = np.linspace(-.08, .08, len(series)) if len(series) > 1 else np.zeros(1)
            ax.scatter(position + jitter, series, color="0.2", alpha=.65, s=20, zorder=3)
        ax.set_xticks(positions, labels)
        if pd.notna(upper) and upper > 0:
            ax.set_ylim(bottom=-upper * .025, top=upper * 1.08)
        ax.set_ylabel("Maximum relative attribution change")
        ax.set_title(f"Survey-edit sensitivity for {target}", color=CLASS_COLORS[target],
                     fontsize=15, fontweight="bold")
        ax.grid(axis="y", alpha=.2)
        ax.legend(handles=[
            plt.Line2D([], [], linestyle="none", marker="o", color="0.35", label="One record"),
            plt.Line2D([], [], linestyle="none", marker="D", markerfacecolor="white",
                       markeredgecolor="black", label="Mean")],
            loc="upper right", frameon=False)
        paths.append(_save(fig, output, f"{target.lower().replace(' ', '_')}_sensitivity"))
    return paths


def waterfall_steps(values):
    order = np.argsort(-np.abs(values), kind="stable")
    shown, hidden = order[:10], order[10:]
    contributions = values[shown]
    if len(hidden):
        contributions = np.append(contributions, values[hidden].sum())
    return shown, contributions


def plot_shap_waterfall(values, base, probability, names, target, title, output, name, limits=None):
    """Signed probability-space waterfall with explicit, correct bar directions."""
    shown, contributions = waterfall_steps(values)
    labels = [feature_label(names[i]) for i in shown]
    if len(contributions) > len(shown):
        labels.append("All other features")

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    current = float(base)
    y = np.arange(len(contributions))[::-1]
    for yi, contribution in zip(y, contributions):
        endpoint = current + contribution
        ax.barh(yi, abs(contribution), left=min(current, endpoint), height=.68,
                color=direction_color(contribution, target), edgecolor="white")
        ax.annotate(f"{100 * contribution:+.2f} pp", (endpoint, yi),
                    xytext=(4 if contribution >= 0 else -4, 0),
                    textcoords="offset points",
                    ha="left" if contribution >= 0 else "right",
                    va="center", fontsize=8, color="black", zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .5})
        current = endpoint
    ax.axvline(base, color="0.35", lw=1, ls="--", label=f"Baseline {base:.1%}")
    ax.axvline(probability, color="0.15", lw=1.25, label=f"Prediction {probability:.1%}")
    ax.set_yticks(y, labels)
    ax.set(xlabel=f"Predicted P({target}) along the waterfall", title=title, xlim=limits)
    ax.title.set_color(CLASS_COLORS[target])
    ax.title.set_fontweight("bold")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    lines, _ = ax.get_legend_handles_labels()
    ax.legend(handles=lines + direction_legend(target), loc="upper center", bbox_to_anchor=(.5, -.12),
              ncol=4, frameon=False, fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    return _save(fig, output, name)
