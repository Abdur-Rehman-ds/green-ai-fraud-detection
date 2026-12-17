"""Model selection rules (Part C): tolerance rule and weighted score.

Both rules use measured results only (the summary table from summarize_results).
Import this module as src.select (never put src/ itself on the Python path).
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

WEIGHT_KEYS = ["pr_auc", "recall", "train_time", "model_size", "predict_time"]
COLUMN_OF = {
    "pr_auc": "pr_auc_mean",
    "recall": "recall_mean",
    "train_time": "train_time_s_mean",
    "model_size": "model_size_mb_mean",
    "predict_time": "predict_time_s_mean",
}
HIGHER_IS_BETTER = {"pr_auc", "recall"}   # the other three are costs (lower is better)

# Starting profiles: to be confirmed or replaced by the researcher and supervisor.
WEIGHT_PROFILES = {
    "balanced":          {"pr_auc": 0.40, "recall": 0.20, "train_time": 0.20, "model_size": 0.10,  "predict_time": 0.10},
    "performance_first": {"pr_auc": 0.60, "recall": 0.30, "train_time": 0.05, "model_size": 0.025, "predict_time": 0.025},
    "cost_first":        {"pr_auc": 0.25, "recall": 0.10, "train_time": 0.35, "model_size": 0.15,  "predict_time": 0.15},
}
DEFAULT_WEIGHTS = WEIGHT_PROFILES["balanced"]

_TABLE_COLS = ["scenario", "model", "pr_auc_mean", "pr_auc_std", "recall_mean",
               "train_time_s_mean", "model_size_mb_mean", "predict_time_s_mean"]


def _candidates(summary, scenario):
    """Candidate rows: all scenario/model pairs, or one scenario. One row per pair is required."""
    need = ["scenario", "model"] + list(COLUMN_OF.values())
    missing = [c for c in need if c not in summary.columns]
    if missing:
        raise ValueError(f"Summary is missing columns: {missing}")
    df = summary.copy()
    if scenario is not None:
        df = df[df["scenario"] == scenario]
    if df.empty:
        raise ValueError(f"No candidates found for scenario={scenario!r}.")
    if df.duplicated(["scenario", "model"]).any():
        raise ValueError("Summary must have one row per scenario and model (use a single experiment).")
    return df.reset_index(drop=True)


def _scope(df, scenario):
    return scenario if scenario is not None else f"all scenarios ({len(df)} candidates)"


def _winner(row):
    return {"scenario": str(row["scenario"]), "model": str(row["model"])}


def pick_by_tolerance(summary, tol=0.02, scenario=None):
    """Cheapest model (lowest mean training time) whose mean PR-AUC is within `tol` of the best (FR-26).

    Returns a dict: rule, scope, parameters, winner, table, reason.
    Ties on training time are broken by smaller model size, then by name.
    """
    if tol < 0:
        raise ValueError("tol must be >= 0.")
    df = _candidates(summary, scenario)
    best = float(df["pr_auc_mean"].max())
    threshold = best - tol
    df["pr_auc_gap_to_best"] = best - df["pr_auc_mean"]
    df["eligible"] = df["pr_auc_mean"] >= threshold - 1e-12

    eligible = df[df["eligible"]].sort_values(
        ["train_time_s_mean", "model_size_mb_mean", "model", "scenario"])
    w = eligible.iloc[0]
    cols = [c for c in _TABLE_COLS if c in df.columns] + ["pr_auc_gap_to_best", "eligible"]
    table = df.sort_values("train_time_s_mean")[cols].reset_index(drop=True)

    reason = (f"Tolerance rule (tol={tol}): best mean PR-AUC is {best:.4f}, so candidates need at least "
              f"{threshold:.4f}. {len(eligible)} of {len(df)} candidate(s) qualify; the cheapest by mean "
              f"training time is {w['model']} ({w['scenario']}) with PR-AUC {w['pr_auc_mean']:.4f} and "
              f"{w['train_time_s_mean']:.2f} s.")
    return {"rule": "tolerance", "scope": _scope(df, scenario),
            "parameters": {"tol": tol, "best_pr_auc": best, "threshold": threshold},
            "winner": _winner(w), "table": table, "reason": reason}


def _minmax(x):
    """Scale to 0..1; a constant column becomes all zeros."""
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min()
    return np.zeros_like(x) if span == 0 else (x - x.min()) / span


def pick_by_weights(summary, weights=None, scenario=None):
    """Weighted score of PR-AUC, recall, training time, model size and prediction time (FR-27).

    PR-AUC and recall are min-max normalised (higher is better). Each cost value is
    log-scaled, min-max normalised and inverted (cheaper is better). Weights are
    rescaled to sum to 1. Normalisation is relative to the candidate set, so scores
    are only comparable within one call.
    Returns a dict: rule, scope, parameters, winner, table, reason.
    """
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    if set(weights) != set(WEIGHT_KEYS):
        raise ValueError(f"weights must have exactly these keys: {WEIGHT_KEYS}")
    if any(v < 0 for v in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("weights must be non-negative and sum to more than 0.")
    total = float(sum(weights.values()))
    w_norm = {k: float(v) / total for k, v in weights.items()}

    df = _candidates(summary, scenario)
    score = np.zeros(len(df))
    for key in WEIGHT_KEYS:
        values = df[COLUMN_OF[key]].to_numpy(dtype=float)
        if key in HIGHER_IS_BETTER:
            comp = _minmax(values)
        else:
            comp = 1.0 - _minmax(np.log(np.clip(values, 1e-12, None)))
        df[f"score_{key}"] = comp
        score += w_norm[key] * comp
    df["score"] = score

    ranked = df.sort_values(["score", "train_time_s_mean"], ascending=[False, True]).reset_index(drop=True)
    w = ranked.iloc[0]
    cols = [c for c in _TABLE_COLS if c in ranked.columns] + [f"score_{k}" for k in WEIGHT_KEYS] + ["score"]
    reason = (f"Weighted score with weights {w_norm}: {w['model']} ({w['scenario']}) has the highest score "
              f"({w['score']:.4f}) among {len(df)} candidate(s).")
    return {"rule": "weights", "scope": _scope(df, scenario),
            "parameters": {"weights": w_norm}, "winner": _winner(w),
            "table": ranked[cols], "reason": reason}


def record_selection(path, run_id, rule, scope, winner, reason, parameters=None):
    """Append the researcher's final decision and reason to an append-only JSON-lines file (FR-28)."""
    if not reason or not reason.strip():
        raise ValueError("A reason is required to record a selection.")
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "rule": rule,
        "scope": scope,
        "parameters": parameters or {},
        "winner": winner,
        "reason": reason.strip(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    return entry
