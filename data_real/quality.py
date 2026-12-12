"""Band/feature quality checks: missingness, availability by year, variance, correlation, VIF, single-feature leakage screen."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def missingness(df, cols):
    return df[cols].isna().mean().sort_values(ascending=False).rename("missing_frac")


def availability_by_year(df, cols):
    y = pd.to_datetime(df["date"]).dt.year
    return df[cols].notna().groupby(y).mean().T


def correlated_pairs(df, cols, thr=0.9):
    c = df[cols].corr(method="spearman").abs()
    out = [(a, b, float(c.loc[a, b])) for i, a in enumerate(cols) for b in cols[i + 1:] if c.loc[a, b] >= thr]
    return sorted(out, key=lambda t: -t[2])


def vif(df, cols):
    X = df[cols].dropna()
    X = (X - X.mean()) / (X.std() + 1e-12)
    if len(X) < len(cols) + 5:
        return pd.Series(np.nan, index=cols)
    inv = np.linalg.pinv(np.corrcoef(X.to_numpy().T))
    return pd.Series(np.diag(inv), index=cols, name="VIF").sort_values(ascending=False)


def univariate_auc(df, cols, label="historical_disaster_label"):
    """AUC of each feature alone (orientation-free: max(AUC, 1-AUC)). Values > ~0.9 deserve a leakage investigation."""
    res = {}
    for c in cols:
        s = df[[c, label]].dropna()
        if s[label].nunique() == 2 and s[c].nunique() > 1:
            a = roc_auc_score(s[label], s[c])
            res[c] = max(a, 1 - a)
    return pd.Series(res, name="single_feature_auc").sort_values(ascending=False)


def report(df, cols, label="historical_disaster_label"):
    L = ["# Feature quality report", f"rows={len(df)}, positives={int(df[label].sum())}", ""]
    m = missingness(df, cols)
    L += ["## Missingness (fraction NaN)", m.to_frame().to_markdown(floatfmt=".3f"), ""]
    L += ["## Availability by year (fraction non-null)", availability_by_year(df, cols).to_markdown(floatfmt=".2f"), ""]
    const = [c for c in cols if df[c].nunique(dropna=True) <= 1]
    L += [f"## Constant features: {const or 'none'}", ""]
    L += ["## Highly correlated pairs (|Spearman| >= 0.9): drop or group one of each", ""]
    L += [f"- {a} ~ {b}: {r:.2f}" for a, b, r in correlated_pairs(df, [c for c in cols if c not in const])] or ["- none"]
    L += ["", "## VIF (>10 = strong multicollinearity)", vif(df, [c for c in cols if c not in const]).to_frame().to_markdown(floatfmt=".1f"), ""]
    L += ["## Single-feature AUC (leakage / bias screen)", univariate_auc(df, cols, label).to_frame().to_markdown(floatfmt=".3f"), ""]
    return "\n".join(L)
