"""Analysis helpers: trade-off plots and precision-recall curves built from stored results only."""
import os

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from .metrics import evaluate

MODEL_ORDER = ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost"]
SCENARIO_ORDER = ["class_weight", "undersample"]
COLORS = {"LogisticRegression": "#1f77b4", "DecisionTree": "#ff7f0e",
          "RandomForest": "#2ca02c", "XGBoost": "#d62728"}
MARKERS = {"LogisticRegression": "o", "DecisionTree": "s",
           "RandomForest": "^", "XGBoost": "D"}


def plot_tradeoffs(summary, scenario, out_dir, run_id):
    """PR-AUC (mean +/- std over seeds) against each cost measure, one scenario (FR-25).

    summary : DataFrame from summarize_results (columns scenario, model, <col>_mean, <col>_std)
    Returns (figure, saved_path).
    """
    s = summary[summary["scenario"] == scenario].set_index("model").loc[MODEL_ORDER]
    panels = [
        ("train_time_s", "Training time (s, log scale)", True),
        ("predict_time_s", "Prediction time on the test set (s, log scale)", True),
        ("model_size_mb", "Model size (MB, log scale)", True),
        ("peak_mem_mb", "Peak memory increase during fit (MB, sampled estimate)", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for i, (ax, (col, label, logx)) in enumerate(zip(axes.ravel(), panels)):
        for name in MODEL_ORDER:
            ax.errorbar(s.loc[name, f"{col}_mean"], s.loc[name, "pr_auc_mean"],
                        yerr=s.loc[name, "pr_auc_std"], fmt=MARKERS[name], color=COLORS[name],
                        markersize=9, capsize=4, label=name)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        if i % 2 == 0:
            ax.set_ylabel("PR-AUC (mean, bar = std over seeds)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(f"PR-AUC against computational cost, scenario: {scenario} (experiment {run_id})")
    fig.text(0.5, 0.005,
             "Vertical bars show the std of PR-AUC over 5 seeds. Peak memory is noisy and is not used for model selection.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"tradeoff_{scenario}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path


def pr_curve_data(models_dir, run_id, X_test, y_test, scenario, seed=42):
    """Precision-recall curves of the saved seed-`seed` models on the untouched test set.

    Returns {model: {"precision": array, "recall": array, "metrics": evaluate(...)}}.
    """
    out = {}
    with threadpool_limits(limits=1):
        for name in MODEL_ORDER:
            path = os.path.join(models_dir, run_id, f"{scenario}__{name}__seed{seed}.joblib")
            model = joblib.load(path)
            score = model.predict_proba(X_test)[:, 1]
            p, r, _ = precision_recall_curve(y_test, score)
            out[name] = {"precision": p, "recall": r, "metrics": evaluate(y_test, score)}
    return out


def plot_pr_curves(curves, prevalence, out_dir, run_id, seed=42):
    """One precision-recall panel per scenario, one curve per model (FR-15).

    curves : {scenario: pr_curve_data(...)}; prevalence : fraud rate of the test set.
    Returns (figure, saved_path).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, scenario in zip(axes, SCENARIO_ORDER):
        for name in MODEL_ORDER:
            c = curves[scenario][name]
            ax.plot(c["recall"], c["precision"], color=COLORS[name], linewidth=2,
                    label=f"{name} (PR-AUC {c['metrics']['pr_auc']:.4f})")
        ax.axhline(prevalence, color="gray", linestyle=":", label=f"No skill ({prevalence:.4f})")
        ax.set_title(f"{scenario} (seed {seed} models)")
        ax.set_xlabel("Recall (fraud class)")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Precision (fraud class)")
    fig.suptitle(f"Precision-recall curves on the test set (experiment {run_id})")
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"pr_curves_seed{seed}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig, path
