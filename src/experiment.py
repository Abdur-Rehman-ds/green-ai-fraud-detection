"""Experiment helpers: one measured training run that returns one results row."""
from datetime import datetime, timezone

from sklearn.base import clone

from .measure import PeakMemory, Timer, model_size_mb
from .metrics import evaluate

# Results record, one row per run (Part C order).
RESULT_FIELDS = [
    "run_id", "timestamp", "scenario", "model", "run", "seed",
    "precision", "recall", "f1", "pr_auc",
    "train_time_s", "peak_mem_mb", "model_size_mb", "predict_time_s",
    "energy_kwh", "co2e_kg",
]


def run_one(model, model_name, scenario, seed, run,
            X_train, y_train, X_test, y_test, run_id, warmup=None):
    """Train one model once, measure it, evaluate it, return one results row.

    Parameters
    ----------
    model : an unfitted sklearn-style estimator with fit() and predict_proba()
    model_name, scenario : labels stored in the row (e.g. "LogisticRegression", "class_weight")
    seed, run : the seed used for this run and its repeat number (1..5)
    X_train, y_train : training data for this scenario (already scaled; resampled if needed)
    X_test, y_test : the untouched test set, used only for prediction and metrics
    run_id : identifier of the experiment this run belongs to
    warmup : optional (X_small, y_small) taken from TRAINING data. One small fit on a
             clone of the model is done first so one-time start-up costs do not
             distort the timed fit. Test data is never used here.

    energy_kwh and co2e_kg are None: energy is measured in a separate run (Step 13).
    """
    if warmup is not None:
        X_w, y_w = warmup
        clone(model).fit(X_w, y_w)

    # Training: time and peak memory increase measured around fit() only
    with PeakMemory() as pm:
        with Timer() as t_fit:
            model.fit(X_train, y_train)

    # Prediction on the full test set
    with Timer() as t_pred:
        y_score = model.predict_proba(X_test)[:, 1]

    metrics = evaluate(y_test, y_score, threshold=0.5)

    return {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scenario": scenario,
        "model": model_name,
        "run": int(run),
        "seed": int(seed),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "pr_auc": metrics["pr_auc"],
        "train_time_s": float(t_fit.elapsed_s),
        "peak_mem_mb": float(pm.peak_mem_mb),
        "model_size_mb": float(model_size_mb(model)),
        "predict_time_s": float(t_pred.elapsed_s),
        "energy_kwh": None,
        "co2e_kg": None,
    }
