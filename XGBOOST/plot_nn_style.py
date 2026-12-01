"""Make XGBoost figures matching the neural-network appendix plot formats.

Run with XAI_01/.venv/Scripts/python.exe XAI_01/XGBOOST/plot_nn_style.py.
Uses the saved model and explanation values; no model is retrained.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
IMAGES = PROJECT.parent / "XAI_01_overleaf" / "Billeder"
OUTPUTS = PROJECT / "analysis_outputs"
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUTS / "mpl_cache"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(IMAGES / name, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close()


def deletion_curve(model, x: np.ndarray, attribution: np.ndarray,
                   background: np.ndarray, columns: list[str]) -> np.ndarray:
    """NN-style deletion: replace highest positive attributions first.

    Every deleted feature is replaced by its value in each of the same 100
    training records. Inputs remain in raw feature units for XGBoost.
    """
    d = len(x)
    order = np.argsort(attribution)[::-1]
    batch = np.broadcast_to(x, (d + 1, len(background), d)).copy()
    for rank, feature in enumerate(order):
        batch[rank + 1:, :, feature] = background[:, feature]
    probabilities = model.predict_proba(
        pd.DataFrame(batch.reshape(-1, d), columns=columns)
    )[:, 1]
    return probabilities.reshape(d + 1, len(background)).mean(axis=1)


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((HERE / "artifacts/metrics.json").read_text(encoding="utf-8"))
    results = json.loads((OUTPUTS / "results.json").read_text(encoding="utf-8"))
    names = metrics["feature_names"]
    values = np.load(OUTPUTS / "attributions.npz")
    indices = values["indices"]
    lime, tree_shap = values["XGBoost_LIME"], values["XGBoost_SHAP"]

    # The NN appendix displays separate global LIME and SHAP bar charts.
    for method, scores, colour in (
        ("LIME", np.abs(lime).mean(axis=0), "steelblue"),
        ("SHAP", np.abs(tree_shap).mean(axis=0), "#e06c00"),
    ):
        order = np.argsort(scores)
        _, ax = plt.subplots(figsize=(8, 5))
        ax.barh(np.asarray(names)[order], scores[order], color=colour)
        ax.set_xlabel(f"Mean |{method} {'weight' if method == 'LIME' else 'value'}| over 40 test instances")
        ax.set_title(
            "Approximate global feature importance via LIME"
            if method == "LIME" else "Global feature importance via SHAP"
        )
        save(f"XGB_{method}.png")

    frame = pd.read_csv(PROJECT / "data/diabetes-health-indicators-dataset.zip"
                        / "diabetes_binary_5050split_health_indicators_BRFSS2015.csv")
    X = frame[names]
    y = frame[metrics.get("target", "Diabetes_binary")].astype(int)
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = joblib.load(HERE / "artifacts/xgboost_model.joblib")
    case = X_test.iloc[int(indices[0])]
    probability = float(model.predict_proba(case.to_frame().T)[0, 1])
    assert abs(probability - results["case"]["scores"]["XGBoost"]) < 1e-5

    # The NN appendix also has separate local LIME and SHAP panels.
    local = lime[0]
    order = np.argsort(np.abs(local))[-10:]
    _, ax = plt.subplots(figsize=(8, 5))
    labels = [f"{names[j]} = {case.iloc[j]:g}" for j in order]
    ax.barh(labels, local[order],
            color=["green" if local[j] >= 0 else "red" for j in order])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Local LIME weight for class 1")
    ax.set_title(f"LIME explanation — predicted: 1.0 ({100 * probability:.1f}%)")
    save("XGB_LIME_local.png")

    explanation = shap.Explanation(
        values=tree_shap[0],
        base_values=results["explanation_diagnostics"]["XGBoost"]["shap_base"],
        data=case.to_numpy(),
        feature_names=names,
    )
    shap.plots.waterfall(explanation, max_display=10, show=False)
    save("XGB_SHAP_local.png")

    # Match the NN deletion algorithm and its 20-case/100-background layout.
    background = X_train.iloc[:100].to_numpy(dtype=float)
    curves = {}
    for method, attributions in (("LIME", lime), ("SHAP", tree_shap)):
        curves[method] = np.stack([
            deletion_curve(model, X_test.iloc[int(index)].to_numpy(dtype=float),
                           attributions[i], background, names)
            for i, index in enumerate(indices[:20])
        ])
    _, ax = plt.subplots(figsize=(8, 5))
    for method in ("LIME", "SHAP"):
        ax.plot(range(len(names) + 1), curves[method].mean(axis=0),
                marker="o", label=method)
    ax.set_xlabel("Number of deleted features")
    ax.set_ylabel("Mean predicted P(diabetes status)")
    ax.set_title("Deletion curves")
    ax.grid(alpha=0.3)
    ax.legend()
    save("deletion_XGB.png")

    overlaps, signs = [], []
    for a, b in zip(lime[:20], tree_shap[:20]):
        shared = set(np.argsort(np.abs(a))[-5:]) & set(np.argsort(np.abs(b))[-5:])
        overlaps.append(len(shared) / 5)
        signs.append(sum(np.sign(a[j]) == np.sign(b[j]) for j in shared) / 5)
    summary = {
        "case_index": int(indices[0]), "case_probability": probability,
        "global_explanations": 40, "deletion_cases": 20,
        "deletion_background_train_records": len(background),
        "mean_top_five_overlap": float(np.mean(overlaps)),
        "mean_sign_agreement_divided_by_five": float(np.mean(signs)),
        "deletion_auc": {
            method: float(np.trapezoid(curves[method].mean(axis=0)))
            for method in ("LIME", "SHAP")
        },
        "note": "Deletion uses raw XGBoost features and the first 100 training records as background.",
    }
    (OUTPUTS / "xgb_nn_style_validation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
