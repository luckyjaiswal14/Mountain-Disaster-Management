"""Figures from out-of-fold predictions (saved by Phase 5) and importance tables. Matplotlib only; no data is generated here."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from src.evaluation.metrics import calibration_table  # noqa: E402


def _models(oof, prefix="S_"):
    return [c[len(prefix):] for c in oof.columns if c.startswith(prefix)]


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return str(path)


def curves(oof: pd.DataFrame, outdir: Path, tag: str, models=None):
    y = oof.label.to_numpy()
    models = models or _models(oof)
    out = []
    for kind in ("pr", "roc"):
        fig, ax = plt.subplots(figsize=(6, 5))
        for m in models:
            s = oof[f"S_{m}"].to_numpy(float)
            ok = np.isfinite(s)
            if kind == "pr":
                p, r, _ = precision_recall_curve(y[ok], s[ok]); ax.plot(r, p, label=m)
            else:
                f, t, _ = roc_curve(y[ok], s[ok]); ax.plot(f, t, label=m)
        if kind == "pr":
            ax.axhline(y.mean(), ls=":", c="grey", label="chance (prevalence)"); ax.set(xlabel="recall", ylabel="precision")
        else:
            ax.plot([0, 1], [0, 1], ls=":", c="grey"); ax.set(xlabel="false positive rate", ylabel="true positive rate")
        ax.set_title(f"{'Precision-recall' if kind == 'pr' else 'ROC'} ({tag}; sampled panel, exploratory)"); ax.legend(fontsize=7)
        out.append(_save(fig, Path(outdir) / f"{kind}_curves_{tag}.png"))
    return out


def calibration_plot(oof, outdir, tag, models=None):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls=":", c="grey")
    for m in models or _models(oof, "P_"):
        p = oof[f"P_{m}"]
        if p.notna().sum() < 20:
            continue
        t = calibration_table(oof.label, p)
        ax.plot(t.mean_predicted, t.observed_rate, marker="o", ms=3, label=m)
    ax.set(xlabel="mean predicted probability", ylabel="observed event share", title=f"Calibration ({tag}; probabilities refer to the sampled panel)")
    ax.legend(fontsize=7)
    return _save(fig, Path(outdir) / f"calibration_{tag}.png")


def confusion_tables(oof, models=None) -> pd.DataFrame:
    y = oof.label.to_numpy().astype(bool)
    rows = []
    for m in models or _models(oof, "A_"):
        a = oof[f"A_{m}"].to_numpy(float)
        if not np.isfinite(a).all():
            continue
        a = a.astype(bool)
        rows.append({"model": m, "TP": int((y & a).sum()), "FP": int((~y & a).sum()), "FN": int((y & ~a).sum()), "TN": int((~y & ~a).sum())})
    return pd.DataFrame(rows).set_index("model") if rows else pd.DataFrame()


def bar_with_ci(table: pd.DataFrame, outdir, name, title, xlabel):
    """table index = label; columns mean, std (or ci_low/ci_high)."""
    t = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(t) + 1.5))
    err = t["std"].fillna(0) if "std" in t else None
    ax.barh(t.index, t["mean"], xerr=err, color="#4c78a8")
    ax.axvline(0, c="k", lw=0.6); ax.set(xlabel=xlabel, title=title + " (association, not causation)")
    return _save(fig, Path(outdir) / f"{name}.png")


def bias_sensitivity_plot(df: pd.DataFrame, outdir, name="bias_sensitivity"):
    """df columns: setting, pr_auc, ci_low, ci_high."""
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(df) + 1.5))
    y = np.arange(len(df))
    ax.errorbar(df.pr_auc, y, xerr=[df.pr_auc - df.ci_low, df.ci_high - df.pr_auc], fmt="o", c="#4c78a8", capsize=3)
    ax.set_yticks(y); ax.set_yticklabels(df.setting, fontsize=8); ax.set(xlabel="PR-AUC (block-bootstrap 95% CI)", title="Label-location sensitivity (exploratory)")
    return _save(fig, Path(outdir) / f"{name}.png")
