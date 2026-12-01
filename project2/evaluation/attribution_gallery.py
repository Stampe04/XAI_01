"""Project 1 figure gallery for the three Project 2 probability outputs."""
from html import escape
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
import shap
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from project2.evaluation.feature_attributions import CLASSES, MODELS, load_pair, plot_comparison


def slug(name):
    return name.lower().replace(" ", "_")


class Gallery:
    def __init__(self, folder):
        self.folder = Path(folder) / "figures"
        self.folder.mkdir(exist_ok=True)
        self.entries = []

    def save(self, fig, stem, title, section, target="All", model="Both", row=None):
        for extension in ("png", "svg"):
            fig.savefig(self.folder / f"{stem}.{extension}", dpi=180, bbox_inches="tight",
                        facecolor="white")
        plt.close(fig)
        self.entries.append(dict(section=section, target=target, model=model, row_index=row,
                                 title=title, file=stem))

    def finish(self):
        table = pd.DataFrame(self.entries)
        if not table.file.is_unique:
            raise ValueError("Two figures have the same filename.")
        table.to_csv(self.folder / "figure_index.csv", index=False)
        blocks = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Project 2 figures</title>',
                  '<style>body{font:16px system-ui;margin:3vw;color:#192e39}section{display:grid;'
                  'grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1.5em}'
                  'img{width:100%;height:220px;object-fit:contain}article{padding:1em;border:1px solid #ccd5dc}'
                  'a{color:#105576}</style><h1>Project 2 figures</h1>']
        for (section, target), group in table.groupby(["section", "target"], sort=False):
            blocks.append(f"<h2>{escape(section)} · {escape(target)}</h2><section>")
            for item in group.itertuples():
                stem, title = escape(item.file), escape(item.title)
                blocks.append(f'<article><a href="{stem}.png"><img loading="lazy" src="{stem}.png" '
                              f'alt="{title}"></a><h3>{title}</h3><a href="{stem}.png">PNG</a> · '
                              f'<a href="{stem}.svg">SVG</a></article>')
            blocks.append("</section>")
        (self.folder / "index.html").write_text("\n".join(blocks) + "</html>", encoding="utf-8")
        return table


def report_panels(gallery):
    """Arrange the original beeswarm, LIME plot and waterfall as one report figure."""
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    for model in MODELS:
        for target in CLASSES:
            prefix = f"{slug(model)}_{slug(target)}"
            stems = [f"{prefix}_{part}" for part in ("beeswarm", "high_lime", "high_waterfall")]
            stem = f"{prefix}_report"
            # Layout in points; PNG and SVG use the same panel coordinates.
            boxes = [(220, 0, 560, 500), (0, 520, 490, 310), (505, 520, 490, 310)]
            outer = ET.Element(f"{{{ns}}}svg", width="1000pt", height="840pt", viewBox="0 0 1000 840")
            canvas = Image.new("RGB", (2500, 2100), "white")
            for i, (source, (x, y, w, h)) in enumerate(zip(stems, boxes)):
                with Image.open(gallery.folder / f"{source}.png") as original:
                    panel = original.convert("RGB")
                panel.thumbnail((round(2.5*w), round(2.5*h)), Image.Resampling.LANCZOS)
                canvas.paste(panel, (round(2.5*(x+w/2)-panel.width/2), round(2.5*(y+h/2)-panel.height/2)))
                content = (gallery.folder / f"{source}.svg").read_text(encoding="utf-8")
                # Independent Matplotlib figures reuse IDs such as patch_1.
                content = re.sub(r'\bid="([^"]+)"', rf'id="p{i}_\1"', content)
                content = re.sub(r'(href="#|url\(#)([^")]+)', rf'\g<1>p{i}_\2', content)
                child = ET.fromstring(content)
                child.attrib.update(x=str(x), y=str(y), width=str(w), height=str(h))
                outer.append(child)
            canvas.save(gallery.folder / f"{stem}.png", dpi=(180, 180))
            ET.ElementTree(outer).write(gallery.folder / f"{stem}.svg", encoding="utf-8", xml_declaration=True)
            row = next(e["row_index"] for e in gallery.entries if e["file"] == stems[1])
            gallery.entries.append(dict(section="Report panels", model=model, target=target, row_index=row,
                title=f"{model} · beeswarm and paired local explanations · row {row}", file=stem))


SURVEY_NAMES = dict(GenHlth="Self-rated general health", HighBP="High blood pressure", Age="Age group",
                    HighChol="High cholesterol", CholCheck="Cholesterol screening", Income="Income group",
                    Sex="Recorded sex", HeartDiseaseorAttack="Heart disease or heart attack",
                    HvyAlcoholConsump="Heavy alcohol consumption", DiffWalk="Difficulty walking",
                    PhysHlth="Days of poor physical health", MentHlth="Days of poor mental health",
                    Smoker="Smoking history", PhysActivity="Physical activity", AnyHealthcare="Health coverage",
                    NoDocbcCost="Care delayed by cost", Fruits="Daily fruit", Veggies="Daily vegetables",
                    Stroke="History of stroke", Education="Education level", BMI="Body mass index")


def attribution_figures(gallery, local, importance, scores, target, seed):
    scores = scores.loc[scores.target_class == target]
    mean_prob = scores.groupby("row_index").probability.mean()
    cases = {"high": mean_prob.idxmax(), "low": mean_prob.idxmin()}
    suffix = slug(target)
    def combined(fig, stem, title, row=None):
        gallery.save(fig, f"{suffix}_{stem}", title, "Feature explanations", target, row=row)

    combined(plot_comparison(importance, target), "global_comparison", "Global rankings across models")
    combined(plot_comparison(local, target, cases["high"]), "local_comparison",
             "Signed local explanations across models", cases["high"])
    for model in MODELS:
        prefix = f"{slug(model)}_{suffix}"
        detail = local.loc[(local.target_class == target) & (local.model == model)]
        values = detail.pivot(index="row_index", columns="feature", values="shap")
        features = values.columns
        raw = detail.pivot(index="row_index", columns="feature", values="value").loc[values.index, features]
        diag = scores.loc[scores.model == model].set_index("row_index").loc[values.index]
        explanation = shap.Explanation(values=values.to_numpy(), data=raw.to_numpy(),
                                       base_values=diag.shap_base.to_numpy(), feature_names=list(features))
        np.testing.assert_allclose(explanation.base_values + values.sum(axis=1), diag.probability, atol=2e-6)
        def save(fig, name, title, row=None):
            gallery.save(fig, f"{prefix}_{name}", f"{model} · {title}", "Feature explanations", target, model, row)
        fig, ax = plt.subplots(figsize=(8, 9))
        np.random.seed(seed)
        shap.plots.beeswarm(explanation, max_display=len(features), plot_size=None, ax=ax, show=False)
        ax.set(title=f"{model} · {target} ({len(raw)} respondents)", xlabel=f"SHAP contribution to P({target})")
        save(fig, "beeswarm", "SHAP beeswarm")
        global_scores = importance.loc[(importance.target_class == target) & (importance.model == model)].set_index("feature")
        for method, color in (("shap", "#dd711d"), ("lime", "#4281a5")):
            fig, ax = plt.subplots(figsize=(7.5, 6.8), layout="constrained")
            global_scores[f"mean_abs_{method}"].sort_values().plot.barh(ax=ax, color=color)
            ax.set(xlabel=f"Mean absolute {method.upper()} {'contribution' if method == 'shap' else 'coefficient'}",
                   title=f"{model} · {target}", ylabel="")
            save(fig, f"global_{method}", f"Global {method.upper()} importance")
        fig, ax = plt.subplots(figsize=(8.5, 6), layout="constrained")
        gx, gy = global_scores.mean_abs_lime, global_scores.mean_abs_shap
        ax.scatter(gx, gy, color="#7946a6")
        # Number the points and give all feature names a separate key.
        for i, (x, y) in enumerate(zip(gx, gy), 1):
            ax.annotate(str(i), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8)
        ax.text(1.02, 0.5, "\n".join(f"{i}. {f}" for i, f in enumerate(gx.index, 1)),
                transform=ax.transAxes, va="center", fontsize=8)
        ax.set(xlabel="Mean absolute LIME coefficient", ylabel="Mean absolute SHAP contribution",
               title=f"{model} · {target} · Spearman ρ = {spearmanr(gx, gy).statistic:.2f}")
        save(fig, "rank_scatter", "Global SHAP–LIME rank comparison")
        for level, row in cases.items():
            d = diag.loc[row]
            title = f"{model} · row {row} · P({target}) = {d.probability:.1%}"
            attr = detail.loc[detail.row_index == row].set_index("feature")
            pos = values.index.get_loc(row)
            plt.figure()
            ax = shap.plots.waterfall(explanation[pos], max_display=10, show=False)
            ax.figure.suptitle(title, y=1.06)
            save(ax.figure, f"{level}_waterfall", f"SHAP waterfall · {level} score · row {row}", row)
            fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
            bars = attr.loc[attr.lime.abs().nlargest(10).index].iloc[::-1]
            ax.barh(bars.lime_rule, bars.lime, color=np.where(bars.lime >= 0, "forestgreen", "crimson"))
            ax.axvline(0, color="0.3", lw=.8)
            ax.set(title=f"{title}\nPredicted {d.prediction} · recorded {d.true_class} · LIME R² {d.lime_r2:.2f}",
                   xlabel="Local surrogate coefficient")
            save(fig, f"{level}_lime", f"LIME conditions · {level} score · row {row}", row)
        row = cases["high"]
        attr = detail.loc[detail.row_index == row].set_index("feature")
        relative = attr[["lime", "shap"]].div(attr[["lime", "shap"]].abs().max().replace(0, 1))
        fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
        top = global_scores.mean_abs_shap.nlargest(10).index[::-1]
        relative.loc[top].plot.barh(ax=ax)
        ax.set(title=f"{model} · row {row} · {target}", xlabel="Signed attribution / largest magnitude within method", ylabel="")
        ax.axvline(0, color="0.3", lw=.7)
        save(fig, "paired_bars", "LIME and SHAP on common features", row)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        strength = relative.abs().mean(axis=1).nlargest(6).sort_values()
        labels = [f"{SURVEY_NAMES.get(f, f)} ({attr.loc[f, 'value']:g})" for f in strength.index]
        axes[0].barh(labels, strength, color="#438ba4")
        axes[0].set(xlabel="Mean normalized magnitude across methods", title="Relative influence")
        signed = attr.loc[strength.index, "shap"]
        axes[1].barh(labels, signed, color=np.where(signed >= 0, "#d17221", "#327ba1"))
        axes[1].axvline(0, color="0.3", lw=.8)
        axes[1].set(xlabel=f"SHAP contribution to P({target})", title="Direction and size")
        fig.suptitle(f"What influenced this survey-status score?  ·  {model}  ·  row {row}")
        save(fig, "respondent", "Respondent-facing relative and signed influence", row)


def model_figures(gallery, runs, X, y, splits, tree, seed):
    test = splits["test"]
    truth = y.iloc[test].to_numpy()
    records = X.iloc[test]
    holds = [pd.read_csv(run / "holdout_predictions.csv").set_index("row_index").loc[test] for run in runs]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for model, data, ax in zip(MODELS, holds, axes):
        ConfusionMatrixDisplay.from_predictions(truth, data.prediction, labels=[0, 1, 2], display_labels=CLASSES,
                                                cmap="Blues", colorbar=False, ax=ax, values_format="d")
        ax.set_title(model)
    gallery.save(fig, "confusion_matrices", "Three-class confusion matrices", "Model checks")
    history = pd.read_csv(runs[0] / "training_history.csv")
    fig, ax = plt.subplots(layout="constrained")
    history.set_index("epoch")[["train_loss", "validation_loss"]].plot(ax=ax)
    ax.set(title="Neural network training", ylabel="Cross-entropy loss")
    gallery.save(fig, "training_loss", "Neural network training loss", "Model checks", model=MODELS[0])
    # Stratified holdout subset bounds the cost of five feature shuffles per input.
    idx, _ = train_test_split(test, train_size=min(2048, len(test)-3), random_state=seed, stratify=truth)
    result = permutation_importance(tree, X.iloc[idx], y.iloc[idx], scoring="roc_auc_ovr",
                                    n_repeats=5, random_state=seed, n_jobs=1)
    booster = tree.get_booster()
    if booster.attr("best_iteration") is not None:
        booster = booster[:int(booster.attr("best_iteration"))+1]
    gain = pd.Series(booster.get_score(importance_type="gain")).reindex(X.columns, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout="constrained")
    for ax, vals, name in zip(axes, (gain, pd.Series(result.importances_mean, index=X.columns)),
                              ("Mean split gain", "Permutation drop in macro one-vs-rest ROC AUC")):
        vals.sort_values().plot.barh(ax=ax)
        ax.set_title(name, fontsize=10)
    gallery.save(fig, "tree_importance", "XGBoost gain and permutation importance", "Model checks", model=MODELS[1])
    groups = {"Age 1–6": records.Age <= 6, "Age 7–10": records.Age.between(7, 10), "Age 11–13": records.Age >= 11,
              "BMI <25": records.BMI < 25, "BMI 25–<30": records.BMI.between(25, 30, inclusive="left"),
              "BMI ≥30": records.BMI >= 30, "HighBP=0": records.HighBP == 0, "HighBP=1": records.HighBP == 1,
              "Sex=0": records.Sex == 0, "Sex=1": records.Sex == 1}
    for c, target in enumerate(CLASSES):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
        missed = {}
        for m, (model, data) in enumerate(zip(MODELS, holds)):
            score = data[f"probability_{c}"]
            actual, predicted = truth == c, data.prediction.to_numpy() == c
            fpr, tpr, _ = roc_curve(actual, score)
            axes[0].plot(fpr, tpr, label=f"{model} ({roc_auc_score(actual, score):.3f})")
            observed, average = calibration_curve(actual, score, n_bins=10, strategy="quantile")
            axes[1].plot(average, observed, marker=".", label=model)
            axes[2].bar(np.arange(4)+(m-.5)*.38, [sum(~actual & ~predicted), sum(~actual & predicted),
                        sum(actual & ~predicted), sum(actual & predicted)], .38, label=model)
            missed[model] = {name: (~predicted[actual & mask]).mean() for name, mask in groups.items()}
        for ax in axes[:2]:
            ax.plot([0, 1], [0, 1], "--", color="0.6")
        axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC")
        axes[1].set(xlabel="Average predicted probability", ylabel="Observed fraction", title="Holdout calibration")
        axes[2].set_xticks(range(4), ["TN", "FP", "FN", "TP"])
        axes[2].set(ylabel="Respondents", title="Argmax classification")
        for ax in axes: ax.legend(fontsize=8)
        fig.suptitle(f"{target} · full test set (n = {len(test):,})")
        gallery.save(fig, f"{slug(target)}_validation", "ROC, calibration and errors", "Model checks", target)
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        pd.DataFrame(missed).plot.barh(ax=ax)
        ax.set(title=f"Missed {target.lower()} cases by survey subgroup", xlabel="False negative rate", xlim=(0, 1.02))
        gallery.save(fig, f"{slug(target)}_error_slices", "Subgroup error rates", "Model checks", target)


def generate_gallery(folder):
    from project2.evaluation.attribution_checks import evaluation_figures

    folder = Path(folder)
    settings = json.loads((folder / "settings.json").read_text())
    runs, predictors, X, y, splits, manifest, tree = load_pair(settings["setup"], settings["batch"])
    if manifest["dataset_sha256"] != settings["dataset_sha256"]:
        raise ValueError("The saved explanations use a different dataset.")
    local, importance, scores = (pd.read_csv(folder / f"{name}.csv") for name in
                                 ("local_attributions", "global_importance", "diagnostics"))
    gallery = Gallery(folder)
    with threadpool_limits(limits=2):
        model_figures(gallery, runs, X, y, splits, tree, settings["seed"])
        for target in CLASSES:
            print(f"Rendering explanations for {target} ...", flush=True)
            attribution_figures(gallery, local, importance, scores, target, settings["seed"])
        evaluation_figures(gallery, local, scores, settings, X, predictors)
    report_panels(gallery)
    return gallery.finish()
