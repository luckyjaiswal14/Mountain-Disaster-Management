"""M6 evaluation helpers: discrimination, calibration, thresholds, block bootstrap."""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score, f1_score, accuracy_score)


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def pick_threshold(y_val, p_val):
    """Threshold maximising F1 on VALIDATION data (never on test)."""
    ts = np.unique(np.quantile(p_val, np.linspace(0.01, 0.99, 99)))
    return float(ts[int(np.argmax([f1_score(y_val, p_val >= t, zero_division=0) for t in ts]))])


def recall_at_flagged(y, p, frac=0.1):
    """Recall if we flag only the top `frac` of cell-days (alert-budget view)."""
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-np.asarray(p))[:k]
    return float(np.asarray(y)[top].sum() / max(1, np.asarray(y).sum()))


def summarize(y, p, thr):
    y = np.asarray(y); yhat = (np.asarray(p) >= thr).astype(int)
    return {
        "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "ece": ece(y, p),
        "accuracy": float(accuracy_score(y, yhat)), "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)), "f1": float(f1_score(y, yhat, zero_division=0)),
        "recall_top10pct": recall_at_flagged(y, p, 0.1), "threshold": float(thr),
        "confusion_matrix": confusion_matrix(y, yhat, labels=[0, 1]).tolist(),
        "n": int(len(y)), "n_pos": int(y.sum()), "base_rate": float(y.mean()),
    }


def block_bootstrap_pr_auc(y, preds: dict, blocks, n_boot=200, seed=0):
    """Resample whole spatial blocks. `preds` maps name -> probability array (same rows).

    Returns {name: (lo, hi)} 95% CIs and the same resamples are reused so paired
    differences between models are valid (see paired_diff_ci).
    """
    y, blocks = np.asarray(y), np.asarray(blocks)
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    where = {b: np.where(blocks == b)[0] for b in ub}
    draws = {k: [] for k in preds}
    for _ in range(n_boot):
        idx = np.concatenate([where[b] for b in rng.choice(ub, len(ub))])
        if y[idx].sum() == 0 or y[idx].sum() == len(idx):
            continue
        for k, p in preds.items():
            draws[k].append(average_precision_score(y[idx], np.asarray(p)[idx]))
    return {k: np.array(v) for k, v in draws.items()}


def ci(a):
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))


def prior_shift(p, pi_sample, pi_true):
    """Rescale probabilities from a sampled base rate to the true base rate (logit offset)."""
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    off = np.log(pi_true / (1 - pi_true)) - np.log(pi_sample / (1 - pi_sample))
    return 1 / (1 + np.exp(-(np.log(p / (1 - p)) + off)))
