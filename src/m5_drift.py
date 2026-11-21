"""Drift checks between places (training districts vs hold-out districts) and calibration curves.

No second survey wave exists, so covariate drift is measured across districts: KS for numeric features, chi-square with
Cramer's V for binary / categorical features, and PSI for every feature with 10 quantile bins fitted on the training side.
Effect sizes are the point; with 130k rows every p-value is tiny.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve


def ks_table(tr: pd.DataFrame, te: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for c in cols:
        a, b = tr[c].dropna().to_numpy(), te[c].dropna().to_numpy()
        if len(a) == 0 or len(b) == 0:
            continue
        d, p = stats.ks_2samp(a, b)
        rows.append({"feature": c, "test": "KS", "statistic": float(d), "effect_size": float(d), "p_value": float(p),
                     "train_mean": float(a.mean()), "holdout_mean": float(b.mean()), "n_train": int(len(a)), "n_holdout": int(len(b))})
    return pd.DataFrame(rows)


def chi2_table(tr: pd.DataFrame, te: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for c in cols:
        a, b = tr[c].dropna(), te[c].dropna()
        levels = sorted(set(a.unique()) | set(b.unique()))
        if len(levels) < 2:
            continue
        tab = np.array([[int((a == l).sum()) for l in levels], [int((b == l).sum()) for l in levels]], dtype=float)
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        n = tab.sum(); k = min(tab.shape) - 1
        v = float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan
        rows.append({"feature": c, "test": "chi-square", "statistic": float(chi2), "effect_size": v, "p_value": float(p),
                     "train_mean": float(a.mean()), "holdout_mean": float(b.mean()), "n_train": int(len(a)), "n_holdout": int(len(b))})
    return pd.DataFrame(rows)


def psi(train_vals, test_vals, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index with quantile bins from the training side; missing values form their own bin."""
    a = pd.Series(train_vals, dtype=float); b = pd.Series(test_vals, dtype=float)
    a_ok, b_ok = a.dropna().to_numpy(), b.dropna().to_numpy()
    edges = np.unique(np.quantile(a_ok, np.linspace(0, 1, bins + 1))) if len(a_ok) else np.array([0.0, 1.0])
    if len(edges) < 2:
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    edges[0], edges[-1] = -np.inf, np.inf
    ca = np.histogram(a_ok, bins=edges)[0].astype(float); cb = np.histogram(b_ok, bins=edges)[0].astype(float)
    ca = np.append(ca, a.isna().sum()); cb = np.append(cb, b.isna().sum())
    pa = ca / max(ca.sum(), 1); pb = cb / max(cb.sum(), 1)
    pa = np.clip(pa, eps, None); pb = np.clip(pb, eps, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def psi_table(tr: pd.DataFrame, te: pd.DataFrame, cols, bins: int = 10, bands=None) -> pd.DataFrame:
    bands = bands or {"stable": 0.10, "moderate": 0.25}
    rows = []
    for c in cols:
        v = psi(tr[c], te[c], bins)
        band = "stable" if v < bands["stable"] else ("moderate" if v < bands["moderate"] else "large")
        rows.append({"feature": c, "psi": v, "psi_band": band, "pct_missing_train": float(tr[c].isna().mean() * 100), "pct_missing_holdout": float(te[c].isna().mean() * 100)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    frac, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    counts = np.histogram(p, bins=edges)[0]
    return pd.DataFrame({"bin": np.arange(1, len(frac) + 1), "mean_predicted": mean_pred, "observed_rate": frac, "n": counts[:len(frac)]})


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    t = calibration_table(y, p, n_bins)
    w = t["n"] / t["n"].sum()
    return float(np.sum(w * np.abs(t["observed_rate"] - t["mean_predicted"])))
