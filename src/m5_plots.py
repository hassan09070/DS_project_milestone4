"""Milestone 5 figures: block ladder, block-level importance, drift densities, calibration, B0-vs-B4 fairness."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import m5_config as C5
import plots as P

sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)
STEP_COLORS = {"B0": "#7f7f7f", "B1": "#9467bd", "B2": "#1f77b4", "B3": "#2ca02c", "B4": "#ff7f0e"}
P.PALETTE.update(STEP_COLORS)
P.PALETTE.update({"xgb_B0": "#7f7f7f", "xgb_B4": "#ff7f0e", "logreg_B0": "#aec7e8", "logreg_B4": "#1f77b4"})


def _save(fig, name):
    path = C5.FIGURES_DIR / f"{name}.png"; fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig); return str(path)


def ladder_plot(ladder: pd.DataFrame, gains: pd.DataFrame, names: dict) -> str:
    """Hold-out ROC-AUC and PR-AUC by step for each model, with the step-over-previous bootstrap interval shown as error bars."""
    steps = [s for s in C5.STEP_NAMES if s in set(ladder.step)]
    models = list(dict.fromkeys(ladder.model))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, ttl in ((axes[0], "roc_auc", "Hold-out ROC-AUC"), (axes[1], "pr_auc", "Hold-out PR-AUC")):
        for m in models:
            d = ladder[(ladder.model == m) & (ladder.cutoff == "0.5")].set_index("step").reindex(steps)
            ax.plot(steps, d[col], "o-", color=P.PALETTE.get(m, "#333"), label=names[m])
            for s, v in zip(steps, d[col]):
                ax.annotate(f"{v:.3f}", (s, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=P.PALETTE.get(m, "#333"))
        ax.set(title=ttl, xlabel="Feature block added cumulatively", ylabel=col.replace("_", "-").upper())
        ax.set_xticks(range(len(steps))); ax.set_xticklabels([f"{s}\n{C5.BLOCK_LABELS[C5.STEP_NAMES[s]].split(' (')[0]}" for s in steps], fontsize=8)
    axes[0].legend(fontsize=9)
    fig.suptitle("Block ladder: same 29 hold-out districts at every step (cut-off independent metrics)", fontsize=12)
    return _save(fig, "m5_fig1_block_ladder")


def gain_plot(gains: pd.DataFrame, model: str, name: str) -> str:
    d = gains[gains.model == model].copy()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(d))
    ax.errorbar(d.diff_point, y, xerr=[d.diff_point - d.ci_low, d.ci_high - d.diff_point], fmt="o", color=P.PALETTE.get(model, "#333"), ecolor="k", capsize=3)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(d.comparison, fontsize=9); ax.invert_yaxis()
    ax.set(xlabel="Hold-out ROC-AUC gain (district bootstrap, 95% interval)", title=f"{name}: is each step's gain real?")
    return _save(fig, f"m5_fig2_gain_{model}")


def block_importance_plot(blk: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, col, ttl in ((axes[0], "gain_share", "Share of XGBoost split gain"), (axes[1], "perm_auc_drop", "Summed permutation drop in hold-out ROC-AUC")):
        d = blk.sort_values(col)
        ax.barh(d.block_label, d[col], color=["#d62728" if s == "supply" else "#1f77b4" for s in d.side])
        for i, v in enumerate(d[col]):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
        ax.set(title=ttl, xlim=(0, max(d[col].max() * 1.25, 1e-3)))
    fig.suptitle("Importance summed by block: blue = demand side (household), red = supply side (village and schools)", fontsize=11)
    return _save(fig, "m5_fig4_block_importance")


def drift_density_plots(tr: pd.DataFrame, te: pd.DataFrame, cols, psi_vals: dict) -> str:
    n = len(cols); ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.9 * nrow)); axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        a, b = tr[c].dropna(), te[c].dropna()
        if a.nunique() <= 12:
            lv = sorted(set(a.unique()) | set(b.unique()))
            pa = a.value_counts(normalize=True).reindex(lv, fill_value=0); pb = b.value_counts(normalize=True).reindex(lv, fill_value=0)
            x = np.arange(len(lv)); ax.bar(x - 0.2, pa, 0.4, label="training districts", color="#1f77b4"); ax.bar(x + 0.2, pb, 0.4, label="hold-out districts", color="#ff7f0e")
            ax.set_xticks(x); ax.set_xticklabels([str(l) for l in lv], fontsize=8)
        else:
            hi = np.nanpercentile(np.concatenate([a, b]), 99)
            ax.hist(a[a <= hi], bins=30, density=True, alpha=0.5, label="training districts", color="#1f77b4")
            ax.hist(b[b <= hi], bins=30, density=True, alpha=0.5, label="hold-out districts", color="#ff7f0e")
        ax.set_title(f"{c}  (PSI = {psi_vals[c]:.2f}, missing {tr[c].isna().mean():.0%} / {te[c].isna().mean():.0%})", fontsize=9)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=8)
    fig.suptitle("Features with the largest population stability index between training and hold-out districts", fontsize=11)
    return _save(fig, "m5_fig5_drift_densities")


def calibration_plot(tab_oof: pd.DataFrame, tab_ho: pd.DataFrame, ece_oof: float, ece_ho: float, title: str) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(tab_oof.mean_predicted, tab_oof.observed_rate, "o-", color="#1f77b4", label=f"training out-of-fold (ECE {ece_oof:.3f})")
    ax.plot(tab_ho.mean_predicted, tab_ho.observed_rate, "s-", color="#ff7f0e", label=f"hold-out districts (ECE {ece_ho:.3f})")
    lim = max(tab_oof.mean_predicted.max(), tab_ho.mean_predicted.max(), tab_oof.observed_rate.max(), tab_ho.observed_rate.max()) * 1.05
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Mean predicted probability (decile bins)", ylabel="Observed out-of-school share", title=title)
    ax.legend(fontsize=9)
    return _save(fig, "m5_fig6_calibration")


def fairness_b0_b4(aud: pd.DataFrame, metric: str, ref: float, title: str, fname: str) -> str:
    """One row per attribute, B0 and B4 side by side with CIs."""
    attrs = list(dict.fromkeys(aud.label)); steps = list(dict.fromkeys(aud.step))
    fig, ax = plt.subplots(figsize=(10, 0.8 * len(attrs) + 1.6))
    for ai, a in enumerate(attrs):
        for si, s in enumerate(steps):
            r = aud[(aud.label == a) & (aud.step == s)]
            if r.empty: continue
            r = r.iloc[0]; yy = ai + (si - (len(steps) - 1) / 2) * 0.3
            lo, hi = r.get(f"{metric}_ci_low", np.nan), r.get(f"{metric}_ci_high", np.nan)
            ax.errorbar(r[metric], yy, xerr=[[r[metric] - lo], [hi - r[metric]]] if not np.isnan(lo) else None, fmt="o" if s == "B4" else "s", ms=6,
                        color="#bbbbbb" if r.small_group else STEP_COLORS[s], ecolor="k", elinewidth=0.8, capsize=2, label=s if ai == 0 else None)
        if ai < len(attrs) - 1: ax.axhline(ai + 0.5, color="#dddddd", lw=0.8)
    ax.axvline(ref, color="k", ls="--", lw=1)
    if metric == "di_ratio": ax.axvspan(0.8, 1.25, color="green", alpha=0.08)
    first = aud.drop_duplicates("label").set_index("label")
    ax.set_yticks(range(len(attrs))); ax.set_yticklabels([a if " vs " in a else f"{a}: {first.loc[a, 'unpriv_name']} vs {first.loc[a, 'priv_name']}" for a in attrs], fontsize=9); ax.invert_yaxis()
    ax.set(xlabel=title, title=f"{title}\nB0 (core features) vs B4 (all features), XGBoost at cost-tuned cut-offs, district-bootstrap 95% intervals")
    ax.legend(fontsize=9, loc="lower right")
    return _save(fig, fname)


def threeway_plot(tw: pd.DataFrame) -> str:
    d = tw[(tw.model == "xgb") & (tw.cutoff == "cost-tuned")]
    metrics = ["roc_auc", "pr_auc", "recall", "precision", "f1"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(metrics)); w = 0.26
    for i, (_, r) in enumerate(d.iterrows()):
        ax.bar(x + (i - 1) * w, [r[m] for m in metrics], w, label=r.setting, color=["#7f7f7f", "#9ecae1", "#ff7f0e"][i])
        for xi, m in zip(x + (i - 1) * w, metrics): ax.text(xi, r[m] + 0.01, f"{r[m]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"]); ax.set(ylim=(0, 1), title="Three-way comparison, XGBoost at cost-tuned cut-offs")
    ax.legend(fontsize=8)
    return _save(fig, "m5_fig7_threeway")


def single_feature_drift_plot(tr: pd.DataFrame, te: pd.DataFrame, col: str, psi: float, label: str, cap: int = 9, fname: str | None = None) -> str:
    """One count feature, training vs hold-out districts: share of children at each count, counts of `cap` or more pooled."""
    a, b = tr[col].dropna(), te[col].dropna()
    def shares(s):
        s = s.clip(upper=cap); return s.value_counts(normalize=True).reindex(range(cap + 1), fill_value=0)
    pa, pb = shares(a), shares(b)
    x = np.arange(cap + 1); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ba = ax.bar(x - w / 2, pa, w, label=f"training districts (n = {len(a):,}, mean {a.mean():.2f})", color="#1f77b4")
    bb = ax.bar(x + w / 2, pb, w, label=f"hold-out districts (n = {len(b):,}, mean {b.mean():.2f})", color="#ff7f0e")
    for bars, vals in ((ba, pa), (bb, pb)):
        for r, v in zip(bars[:4], vals[:4]):                               # direct labels on the four largest classes only
            ax.text(r.get_x() + r.get_width() / 2, v + 0.006, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color="#333")
    ax.set_xticks(x); ax.set_xticklabels([str(i) for i in range(cap)] + [f"{cap}+"])
    ax.set(xlabel=label, ylabel="Share of children", ylim=(0, max(pa.max(), pb.max()) * 1.18))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color="#e5e5e5"); ax.grid(axis="x", visible=False); sns.despine(ax=ax, left=True)
    ax.set_title(f"{label}: training vs hold-out districts (PSI = {psi:.3f}, KS D = {abs(np.subtract(*[np.searchsorted(np.sort(s), np.arange(0, cap + 1), side='right') / len(s) for s in (a, b)])).max():.3f})", fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    return _save(fig, fname or f"m5_fig5b_drift_{col}")
