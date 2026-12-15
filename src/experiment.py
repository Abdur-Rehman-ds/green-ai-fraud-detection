"""Experiment helpers: one measured run, repeats over seeds, append-only results storage."""
import csv
import ctypes
import gc
import os
from datetime import datetime, timezone

import joblib
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .data import undersample
from .measure import PeakMemory, Timer, model_size_mb
from .metrics import evaluate
from .models import get_models

SEEDS = [42, 43, 44, 45, 46]
HISTORY_FILE = "experiment_history.csv"

# Results record, one row per run (Part C order).
RESULT_FIELDS = [
    "run_id", "timestamp", "scenario", "model", "run", "seed",
    "precision", "recall", "f1", "pr_auc",
    "train_time_s", "peak_mem_mb", "model_size_mb", "predict_time_s",
    "energy_kwh", "co2e_kg",
]


def new_run_id():
    """Experiment identifier based on the UTC start time, e.g. exp_20261215_041500."""
    return "exp_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _release_memory():
    """Return freed memory to the OS so each run starts from a clean process footprint."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def make_warmup(X_train, y_train, n_legit=2000, seed=42):
    """Warm-up set from TRAINING data only: all fraud rows + n_legit random legit rows."""
    fraud_idx = y_train.index[y_train == 1]
    legit_idx = y_train.index[y_train == 0].to_series().sample(n=n_legit, random_state=seed).index
    idx = fraud_idx.append(legit_idx)
    return X_train.loc[idx], y_train.loc[idx]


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


def _row_key(row):
    return (str(row["run_id"]), str(row["scenario"]), str(row["model"]), str(row["run"]))


def append_rows(rows, history_path):
    """Append rows to the history CSV (FR-21, FR-22).

    Existing lines are never rewritten. Refuses a row whose (run_id, scenario,
    model, run) is already stored, so every run appears exactly once.
    """
    for row in rows:
        if list(row.keys()) != RESULT_FIELDS:
            raise ValueError("Row fields do not match RESULT_FIELDS (names and order).")

    os.makedirs(os.path.dirname(os.path.abspath(history_path)), exist_ok=True)
    exists = os.path.exists(history_path) and os.path.getsize(history_path) > 0

    existing_keys = set()
    if exists:
        with open(history_path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != RESULT_FIELDS:
                raise ValueError(f"History file header does not match RESULT_FIELDS: {history_path}")
            existing_keys = {_row_key(r) for r in reader}

    new_keys = [_row_key(r) for r in rows]
    duplicates = [k for k in new_keys if k in existing_keys]
    if duplicates or len(set(new_keys)) != len(new_keys):
        raise ValueError(f"Duplicate run(s), history is append-only and keeps each run once: {duplicates or new_keys}")

    with open(history_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row[k] is None else row[k]) for k in RESULT_FIELDS})
        f.flush()
        os.fsync(f.fileno())


def save_artifacts(model, scaler, run_id, scenario, model_name, seed, models_dir):
    """Save the trained model, and the fitted scaler once per experiment (FR-12)."""
    run_dir = os.path.join(models_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    scaler_path = os.path.join(run_dir, "scaler.joblib")
    if not os.path.exists(scaler_path):
        joblib.dump(scaler, scaler_path)

    model_path = os.path.join(run_dir, f"{scenario}__{model_name}__seed{seed}.joblib")
    if os.path.exists(model_path):
        raise FileExistsError(f"Model file already exists, not overwriting: {model_path}")
    joblib.dump(model, model_path)
    return model_path


def run_repeats(scenario, model_names, seeds, X_train, y_train, X_test, y_test,
                scaler, pos_weight, run_id, results_dir, models_dir,
                n_jobs=1, warmup=None):
    """Run every model in `model_names` for every seed, in one scenario.

    scenario : "class_weight" (full training set, class weights on) or
               "undersample" (training-only undersampling, no weights)
    Each run is appended to <results_dir>/experiment_history.csv immediately and the
    trained model is saved, so completed runs survive a disconnect.
    For "undersample", the legit rows are drawn with the run's seed and all models
    share that draw within a seed. Test data is only used for prediction and metrics.
    Returns the list of result rows produced by this call.
    """
    if scenario not in ("class_weight", "undersample"):
        raise ValueError(f"Unknown scenario: {scenario}")
    use_weights = scenario == "class_weight"
    history_path = os.path.join(results_dir, HISTORY_FILE)
    if warmup is None:
        warmup = make_warmup(X_train, y_train)

    rows = []
    with threadpool_limits(limits=1):
        for run_no, seed in enumerate(seeds, start=1):
            if use_weights:
                X_fit, y_fit = X_train, y_train
            else:
                X_fit, y_fit = undersample(X_train, y_train, ratio=10, seed=seed)
            models = get_models(seed=seed, n_jobs=n_jobs, pos_weight=pos_weight,
                                use_weights=use_weights)
            for name in model_names:
                _release_memory()
                row = run_one(models[name], name, scenario, seed, run_no,
                              X_fit, y_fit, X_test, y_test, run_id, warmup=warmup)
                append_rows([row], history_path)
                save_artifacts(models[name], scaler, run_id, scenario, name, seed, models_dir)
                rows.append(row)
                print(f"[{scenario}] run {run_no}/{len(seeds)} seed {seed} {name:18s} "
                      f"PR-AUC {row['pr_auc']:.4f} | train {row['train_time_s']:.2f} s | "
                      f"peak {row['peak_mem_mb']:.1f} MB", flush=True)
    return rows
