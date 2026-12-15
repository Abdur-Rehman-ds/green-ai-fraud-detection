"""Experiment helpers: one measured run, repeats over seeds, append-only results storage,
the full experiment runner, and the mean/std summary."""
import csv
import ctypes
import gc
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import joblib
import pandas as pd
import psutil
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .data import compute_pos_weight, load_data, make_split, undersample
from .measure import PeakMemory, Timer, model_size_mb
from .metrics import evaluate
from .models import get_models

SEEDS = [42, 43, 44, 45, 46]
HISTORY_FILE = "experiment_history.csv"
ALL_MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost"]
ALL_SCENARIOS = ["class_weight", "undersample"]

# Results record, one row per run (Part C order).
RESULT_FIELDS = [
    "run_id", "timestamp", "scenario", "model", "run", "seed",
    "precision", "recall", "f1", "pr_auc",
    "train_time_s", "peak_mem_mb", "model_size_mb", "predict_time_s",
    "energy_kwh", "co2e_kg",
]

# Columns summarised as mean and sample standard deviation (FR-23).
SUMMARY_COLS = ["precision", "recall", "f1", "pr_auc",
                "train_time_s", "peak_mem_mb", "model_size_mb", "predict_time_s"]

DEFAULT_CONFIG = {
    "data_path": "data/creditcard.csv",
    "results_dir": "results",
    "models_dir": "models",
    "scenarios": list(ALL_SCENARIOS),
    "models": list(ALL_MODELS),
    "seeds": list(SEEDS),
    "split_seed": 42,
    "test_size": 0.2,
    "n_jobs": 1,
    "run_id": None,   # None = new experiment; an existing run_id = resume that experiment
}


def new_run_id():
    """Experiment identifier based on the UTC start time, e.g. exp_20261215_041500."""
    return "exp_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
        "timestamp": _utc_now(),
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
        try:
            os.fsync(f.fileno())
        except OSError:
            pass  # some synced folders (e.g. Google Drive) do not support fsync; the row is still written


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
                n_jobs=1, warmup=None, done=None):
    """Run every model in `model_names` for every seed, in one scenario.

    scenario : "class_weight" (full training set, class weights on) or
               "undersample" (training-only undersampling, no weights)
    done : optional set of (scenario, model, run) already stored for this run_id;
           those runs are skipped (used to resume after a disconnect).
    Each run is appended to <results_dir>/experiment_history.csv immediately and the
    trained model is saved, so completed runs survive a disconnect.
    For "undersample", the legit rows are drawn with the run's seed and all models
    share that draw within a seed. Test data is only used for prediction and metrics.
    Returns the list of result rows produced by this call.
    """
    if scenario not in ALL_SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    use_weights = scenario == "class_weight"
    history_path = os.path.join(results_dir, HISTORY_FILE)
    done = done or set()
    if warmup is None:
        warmup = make_warmup(X_train, y_train)

    rows = []
    with threadpool_limits(limits=1):
        for run_no, seed in enumerate(seeds, start=1):
            todo = [n for n in model_names if (scenario, n, run_no) not in done]
            if not todo:
                continue
            if use_weights:
                X_fit, y_fit = X_train, y_train
            else:
                X_fit, y_fit = undersample(X_train, y_train, ratio=10, seed=seed)
            models = get_models(seed=seed, n_jobs=n_jobs, pos_weight=pos_weight,
                                use_weights=use_weights)
            for name in todo:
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


# ---------------------------------------------------------------- summary and environment

def summarize_results(history_path, run_id, summary_path=None):
    """Mean and sample standard deviation (n-1) per scenario and model for one experiment (FR-23).

    The summary is derived from the history, which stays the source of truth.
    """
    hist = pd.read_csv(history_path)
    h = hist[hist["run_id"] == run_id]
    if h.empty:
        raise ValueError(f"No rows for run_id {run_id} in {history_path}")
    g = h.groupby(["scenario", "model"])
    out = g.size().rename("n_runs").to_frame()
    for c in SUMMARY_COLS:
        out[f"{c}_mean"] = g[c].mean()
        out[f"{c}_std"] = g[c].std(ddof=1)
    out = out.reset_index()
    if summary_path:
        out.to_csv(summary_path, index=False)
    return out


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _library_versions():
    out = {}
    for name in ["numpy", "pandas", "sklearn", "xgboost", "psutil", "codecarbon",
                 "joblib", "threadpoolctl", "matplotlib"]:
        try:
            out[name] = getattr(importlib.import_module(name), "__version__", "unknown")
        except Exception:
            out[name] = "not installed"
    return out


def _git_commit():
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        r = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def environment_snapshot():
    """Hardware, Python and library versions of the machine running the experiment (FR-20)."""
    return {
        "captured_utc": _utc_now(),
        "in_colab": "google.colab" in sys.modules,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "libraries": _library_versions(),
        "git_commit": _git_commit(),
    }


def _write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def _normalise(obj):
    """JSON round trip, so values read back from a file compare equal to fresh ones."""
    return json.loads(json.dumps(obj, default=str))


def _count_runs(history_path, run_id):
    if not os.path.exists(history_path) or os.path.getsize(history_path) == 0:
        return 0
    h = pd.read_csv(history_path, usecols=["run_id"])
    return int((h["run_id"] == run_id).sum())


# ---------------------------------------------------------------- full runner

def run_experiment(config=None):
    """Run all scenarios, models and seeds; save every run, the environment and the summary.

    config keys (all optional, defaults in DEFAULT_CONFIG): data_path, results_dir,
    models_dir, scenarios, models, seeds, split_seed, test_size, n_jobs, run_id.
    Pass the run_id of an unfinished experiment to resume it: runs already stored are
    skipped, and the configuration and split must be identical to the original.

    Returns a dict with run_id, status, paths, number of new runs and the summary table.
    """
    config = config or {}
    unknown = sorted(set(config) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}")
    cfg = {**DEFAULT_CONFIG, **config}

    scenarios = list(cfg["scenarios"])
    model_names = list(cfg["models"])
    seeds = [int(s) for s in cfg["seeds"]]
    if not scenarios or not model_names or not seeds:
        raise ValueError("scenarios, models and seeds must not be empty.")
    if set(scenarios) - set(ALL_SCENARIOS):
        raise ValueError(f"Unknown scenario(s): {sorted(set(scenarios) - set(ALL_SCENARIOS))}")
    if set(model_names) - set(ALL_MODELS):
        raise ValueError(f"Unknown model(s): {sorted(set(model_names) - set(ALL_MODELS))}")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique.")

    results_dir, models_dir = cfg["results_dir"], cfg["models_dir"]
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    resumed = cfg["run_id"] is not None
    run_id = cfg["run_id"] or new_run_id()
    history_path = os.path.join(results_dir, HISTORY_FILE)
    env_path = os.path.join(results_dir, f"environment_{run_id}.json")
    summary_path = os.path.join(results_dir, f"summary_{run_id}.csv")
    expected_total = len(scenarios) * len(model_names) * len(seeds)

    # ---- data and split (identical for every model) ----
    df, stats = load_data(cfg["data_path"])
    X_train, X_test, y_train, y_test, scaler = make_split(
        df, seed=cfg["split_seed"], test_size=cfg["test_size"])
    pos_weight = compute_pos_weight(y_train)
    warmup = make_warmup(X_train, y_train)

    config_record = _normalise({
        "scenarios": scenarios, "models": model_names, "seeds": seeds,
        "split_seed": cfg["split_seed"], "test_size": cfg["test_size"], "n_jobs": cfg["n_jobs"],
    })
    split_record = _normalise({
        "n_train": len(y_train), "n_test": len(y_test),
        "fraud_train": int(y_train.sum()), "fraud_test": int(y_test.sum()),
        "pos_weight": pos_weight,
        "scaler_center": scaler.center_.tolist(), "scaler_scale": scaler.scale_.tolist(),
    })

    # ---- runs already stored (resume) ----
    done = set()
    if resumed and os.path.exists(history_path):
        h = pd.read_csv(history_path)
        h = h[h["run_id"] == run_id]
        done = {(str(r.scenario), str(r.model), int(r.run)) for r in h.itertuples(index=False)}

    # ---- environment file: written BEFORE the first run (FR-20) ----
    session = {"started_utc": _utc_now(), "finished_utc": None,
               "runs_completed": 0, "environment": environment_snapshot()}
    if resumed and os.path.exists(env_path):
        with open(env_path) as f:
            env = json.load(f)
        if env.get("config") != config_record or env.get("split") != split_record:
            raise ValueError("Cannot resume: configuration or split differs from the original experiment.")
        first = env["sessions"][0]["environment"]
        cur = session["environment"]
        changed = any(first[k] != cur[k] for k in ["cpu_model", "cpu_count", "ram_total_gb", "python", "libraries"])
        if changed:
            print("WARNING: hardware or library versions differ from the first session of this "
                  "experiment. Timings from different sessions are not comparable.")
        env["environment_changed_between_sessions"] = bool(env.get("environment_changed_between_sessions")) or changed
        env["sessions"].append(session)
        env["status"] = "resumed"
    else:
        env = {
            "run_id": run_id,
            "status": "started",
            "environment_changed_between_sessions": False,
            "config": config_record,
            "split": split_record,
            "dataset_stats": stats,
            "measurement_notes": {
                "threshold": 0.5,
                "memory_unit": "1 MB = 1,048,576 bytes",
                "peak_mem": "increase of process RSS during fit(), sampled every 5 ms; noisy, near 0 for small workloads",
                "threads": "maths libraries limited to 1 thread (threadpool_limits); n_jobs=1 for RandomForest and XGBoost",
                "warmup": "one fit of a model clone on all training frauds + 2,000 training legit rows before timing",
                "undersample": "all training frauds + 10 legit per fraud; legit rows drawn with the run seed, shared by all models within a seed",
                "energy": "not measured in this experiment (separate run, Step 13); energy_kwh and co2e_kg are empty",
            },
            "sessions": [session],
        }
    _write_json(env_path, env)

    print(f"Experiment {run_id}: {expected_total} runs planned "
          f"({len(scenarios)} scenarios x {len(model_names)} models x {len(seeds)} seeds); "
          f"{len(done)} already stored, {expected_total - len(done)} to run.", flush=True)

    # ---- run everything ----
    t0 = time.perf_counter()
    try:
        for scenario in scenarios:
            run_repeats(scenario, model_names, seeds, X_train, y_train, X_test, y_test,
                        scaler, pos_weight, run_id, results_dir, models_dir,
                        n_jobs=cfg["n_jobs"], warmup=warmup, done=done)
    finally:
        n_after = _count_runs(history_path, run_id)
        session["finished_utc"] = _utc_now()
        session["duration_min"] = round((time.perf_counter() - t0) / 60, 2)
        session["runs_completed"] = n_after - len(done)
        env["status"] = "complete" if n_after >= expected_total else "incomplete"
        _write_json(env_path, env)

    summary = summarize_results(history_path, run_id, summary_path)
    print(f"\nExperiment {run_id}: {env['status']} "
          f"({_count_runs(history_path, run_id)} of {expected_total} runs stored, "
          f"{session['duration_min']} min this session).")
    return {
        "run_id": run_id,
        "status": env["status"],
        "history_path": history_path,
        "environment_path": env_path,
        "summary_path": summary_path,
        "n_new_runs": session["runs_completed"],
        "summary": summary,
    }
