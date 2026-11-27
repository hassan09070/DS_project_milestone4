"""Poster figures P1-P5 at 300 DPI, sized to the poster slots (mm).

P1  out-of-school rate by province, 95% CI                 175 x 72 mm   (training file, district bootstrap)
P2  ROC curves, five models, hold-out districts            85 x 55 mm    (M4 models refitted from stored best params)
P3  XGBoost confusion matrix at cut-off 0.53, hold-out      85 x 55 mm    (counts checked against t10)
P4  fairness-cost Pareto frontier, residential area        175 x 57 mm   (t25_pareto_frontier.csv)
P5  block-ladder ROC-AUC gains, XGBoost, 95% CI             175 x 57 mm   (outputs_m5/tables/m5_t05_bootstrap_gains.csv)

Run:  .venv/bin/python tools/poster_plots.py          outputs -> outputs/poster/P*.png (+ .pdf)
"""
from __future__ import annotations

import ast
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C          # noqa: E402
import models as M          # noqa: E402
import m5_config as C5      # noqa: E402
from cv import make_holdout             # noqa: E402
from data import load_training, split_xy  # noqa: E402

OUT = ROOT / "outputs" / "poster"; OUT.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
DPI = 300
R4 = json.load(open(ROOT / "outputs" / "results.json"))

COL = {"logreg": "#1f77b4", "tree": "#d62728", "rf": "#2ca02c", "xgb": "#ff7f0e", "mlp": "#8c564b"}
SHORT = {"logreg": "Logistic regression", "tree": "Decision tree", "rf": "Random forest", "xgb": "XGBoost", "mlp": "Neural network (MLP)"}
PROV_NAME = {"Punjab": "Punjab", "Sindh": "Sindh", "Khyber Pakhtuknkhwa": "Khyber Pakhtunkhwa", "Balochistan": "Balochistan",
             "Islamabad Capital Territory": "Islamabad (ICT)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.6, "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.labelcolor": "#222222", "text.color": "#222222", "grid.color": "#dddddd", "grid.linewidth": 0.5,
    "legend.frameon": False, "savefig.facecolor": "white",
})


def new_fig(w_mm: float, h_mm: float, base_font: float):
    plt.rcParams["font.size"] = base_font
    fig, ax = plt.subplots(figsize=(w_mm * MM, h_mm * MM), layout="constrained")
    ax.tick_params(length=2, width=0.5, pad=1.5)
    return fig, ax


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI)
    w, h = fig.get_size_inches()
    print(f"  {name}: {w*25.4:.0f} x {h*25.4:.0f} mm -> {w*DPI:.0f} x {h*DPI:.0f} px")
    plt.close(fig)


# ----------------------------------------------------------------------------- P1 province rates
def p1_province_rates(df: pd.DataFrame, n_boot: int = 2000, seed: int = C.RANDOM_STATE) -> None:
    pc = [c for c in df.columns if c.startswith("province_")]
    prov = df[pc].idxmax(axis=1).str.replace("province_", "").where(df[pc].sum(axis=1) > 0, "Punjab")
    rng = np.random.default_rng(seed)
    rows = []
    for p, d in df.assign(province=prov).groupby("province"):
        rate = d.out_of_school.mean(); n = len(d); k = d.out_of_school.sum()
        dist = d.groupby("district").out_of_school.agg(["sum", "size"])
        if len(dist) >= 5:                                   # district-cluster bootstrap of the pooled rate
            idx = rng.integers(0, len(dist), size=(n_boot, len(dist)))
            s = dist["sum"].to_numpy()[idx].sum(1); m = dist["size"].to_numpy()[idx].sum(1)
            lo, hi = np.percentile(s / m, [2.5, 97.5]); method = "district bootstrap"
        else:                                                # one district: Wilson interval on children
            z = 1.96; ph = k / n; den = 1 + z**2 / n
            ctr = (ph + z**2 / (2 * n)) / den; half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / den
            lo, hi = ctr - half, ctr + half; method = "Wilson (one district)"
        rows.append({"province": p, "label": PROV_NAME.get(p, p), "n": n, "districts": len(dist), "rate": rate, "ci_low": lo, "ci_high": hi, "ci_method": method})
    t = pd.DataFrame(rows).sort_values("rate", ascending=False).reset_index(drop=True)
    t.to_csv(OUT / "P1_province_rates.csv", index=False)
    nat = df.out_of_school.mean()

    fig, ax = new_fig(175, 72, 8)
    x = np.arange(len(t))
    ax.bar(x, t.rate, width=0.62, color="#1f77b4", zorder=2)
    ax.errorbar(x, t.rate, yerr=[t.rate - t.ci_low, t.ci_high - t.rate], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=3)
    ax.axhline(nat, color="#666666", ls="--", lw=0.8, zorder=1)
    ax.text(len(t) - 0.55, nat, f"all children {nat:.1%}", ha="right", va="bottom", fontsize=7, color="#555555")
    for xi, r in t.iterrows():
        ax.text(xi, r.ci_high + 0.006, f"{r.rate:.1%}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([f"{r.label}\n{r.n:,} children\n{r.districts} district{'s' if r.districts > 1 else ''}" for _, r in t.iterrows()], fontsize=7)
    ax.set_ylim(0, t.ci_high.max() * 1.22); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Children aged 5-16 out of school", fontsize=8)
    ax.grid(axis="y", zorder=0); ax.set_axisbelow(True)
    ax.set_xlabel("Whiskers: 95% CI from a district bootstrap (Islamabad: Wilson interval, one district). ASER 2025, N = 161,803.", fontsize=6.5, color="#555555", labelpad=4)
    save(fig, "P1_out_of_school_by_province")


# ----------------------------------------------------------------------------- P2/P3 refit the M4 models
def refit_holdout_probas(df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    cache = OUT / "holdout_probas_m4.csv.gz"
    X, y, groups, _ = split_xy(df)
    tr, te = make_holdout(y, groups)
    yte = y[te]
    if cache.exists():
        P = pd.read_csv(cache); print(f"  using cached hold-out probabilities {cache.name}")
        return yte, P
    Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], y[tr]
    bp = R4["best_params"]; probas = {}
    for key in M.BASELINES:
        probas[key] = M.build_from_m3(key, C.M3_BEST_PARAMS[key]).fit(Xtr, ytr).predict_proba(Xte)[:, 1]; print(f"  refit {key}")
    xgb = M.build_xgb(); xgb.set_params(**{f"clf__{k}": v for k, v in bp["xgb"].items() if k != "n_estimators_used"})
    probas["xgb"] = xgb.fit(Xtr, ytr).predict_proba(Xte)[:, 1]; print("  refit xgb")
    mp = {"alpha": float(bp["mlp"]["alpha"]), "hidden_layer_sizes": ast.literal_eval(bp["mlp"]["hidden_layer_sizes"]), "learning_rate_init": float(bp["mlp"]["learning_rate_init"])}
    mlp = M.build_mlp(); mlp.set_params(**{f"clf__{k}": v for k, v in mp.items()})
    probas["mlp"] = mlp.fit(Xtr, ytr).predict_proba(Xte)[:, 1]; print("  refit mlp")
    P = pd.DataFrame(probas); P.insert(0, "y", yte); P.insert(0, "cid", df.iloc[te]["cid"].to_numpy())
    P.to_csv(cache, index=False)
    for key in M.ALL_MODELS:
        auc = roc_auc_score(yte, P[key]); ref = R4["holdout_05"][key]["roc_auc"]
        flag = "" if abs(auc - ref) < 1e-3 else "   <-- differs from results.json"
        print(f"  {key:7s} hold-out AUC refit {auc:.4f}  M4 report {ref:.4f}{flag}")
    return yte, P


def p2_roc(yte: np.ndarray, P: pd.DataFrame) -> None:
    fig, ax = new_fig(85, 55, 6.5)
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=0.7)
    for key in ("xgb", "rf", "mlp", "tree", "logreg"):           # legend ordered by AUC
        fpr, tpr, _ = roc_curve(yte, P[key])
        ax.plot(fpr, tpr, color=COL[key], lw=1.1, label=f"{SHORT[key]}  {roc_auc_score(yte, P[key]):.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.001), xlabel="False-positive rate (enrolled children flagged)", ylabel="True-positive rate (out-of-school found)")
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1])
    ax.legend(loc="lower right", fontsize=5.6, title="Hold-out ROC-AUC", title_fontsize=5.8, handlelength=1.4, borderaxespad=0.3)
    ax.grid(True); ax.set_axisbelow(True)
    save(fig, "P2_roc_holdout_five_models")


def p3_confusion(yte: np.ndarray, P: pd.DataFrame, thr: float = 0.53) -> None:
    yhat = (P["xgb"].to_numpy() >= thr).astype(int)
    tn = int(((yhat == 0) & (yte == 0)).sum()); fp = int(((yhat == 1) & (yte == 0)).sum())
    fn = int(((yhat == 0) & (yte == 1)).sum()); tp = int(((yhat == 1) & (yte == 1)).sum())
    ref = pd.read_csv(ROOT / "outputs/tables/t10_confusion_default_vs_recommended.csv").query("model == 'xgb' and threshold == @thr").iloc[0]
    if (tn, fp, fn, tp) != tuple(int(ref[k]) for k in ("tn", "fp", "fn", "tp")):
        print(f"  WARNING refit confusion {tn,fp,fn,tp} differs from t10 {tuple(int(ref[k]) for k in ('tn','fp','fn','tp'))}; using t10")
        tn, fp, fn, tp = (int(ref[k]) for k in ("tn", "fp", "fn", "tp"))
    cm = np.array([[tn, fp], [fn, tp]]); row = cm / cm.sum(1, keepdims=True)
    fig, ax = new_fig(85, 55, 7)
    ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted\nenrolled", "Predicted\nout of school"], fontsize=6.5); ax.set_yticklabels(["Actually\nenrolled", "Actually\nout of\nschool"], fontsize=6.5)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    names = [["true negatives", "false alarms"], ["missed children", "correctly flagged"]]
    for i in range(2):
        for j in range(2):
            c = "white" if row[i, j] > 0.55 else "#222222"
            ax.text(j, i - 0.06, f"{cm[i, j]:,}", ha="center", va="center", fontsize=10, fontweight="bold", color=c)
            ax.text(j, i + 0.2, f"{row[i, j]:.1%} of row\n{names[i][j]}", ha="center", va="center", fontsize=5.8, color=c)
    rec = tp / (tp + fn); prec = tp / (tp + fp); flagged = (tp + fp) / cm.sum()
    ax.set_title(f"XGBoost at cut-off {thr:.2f}, {cm.sum():,} hold-out children\nrecall {rec:.1%}  |  precision {prec:.1%}  |  {flagged:.0%} of children flagged", fontsize=6.2, pad=4, color="#444444")
    save(fig, "P3_xgb_confusion_matrix_0.53")


# ----------------------------------------------------------------------------- P4 Pareto, residential area
def p4_pareto_urban(chosen_gap: float = C.RECOMMENDED_TPR_GAP) -> None:
    d = pd.read_csv(ROOT / "outputs/tables/t25_pareto_frontier.csv").query("attribute == 'urban'")
    fig, ax = new_fig(175, 57, 7)
    for m in ("xgb", "tree"):
        f = d[d.model == m]; col = COL[m]
        g = f[f.point == "group thresholds"].sort_values("holdout_abs_gap")
        ax.plot(g.holdout_abs_gap, g.holdout_cost_per_1000, "-", color=col, lw=0.8, alpha=0.5)
        ax.scatter(g[g.pareto].holdout_abs_gap, g[g.pareto].holdout_cost_per_1000, color=col, s=16, zorder=3, label=f"{SHORT[m]}: group cut-offs, Pareto-optimal")
        ax.scatter(g[~g.pareto].holdout_abs_gap, g[~g.pareto].holdout_cost_per_1000, facecolors="white", edgecolors=col, s=16, lw=0.8, zorder=3, label=f"{SHORT[m]}: group cut-offs, dominated")
        s = f[f.point != "group thresholds"]
        ax.scatter(s.holdout_abs_gap, s.holdout_cost_per_1000, marker="*", s=110, color=col, edgecolors="k", lw=0.5, zorder=4, label=f"{SHORT[m]}: single cut-off {s.point.iloc[0].split()[-1]}")
        c = g[np.isclose(g.max_tpr_gap, chosen_gap)]
        if not c.empty:
            ax.annotate(f"allowed gap {chosen_gap:.2f}", (c.holdout_abs_gap.iloc[0], c.holdout_cost_per_1000.iloc[0]), textcoords="offset points", xytext=(5, 6) if m == "tree" else (-62, 8), fontsize=5.8, color=col)
    ax.set_xlabel("|Recall gap| between rural and urban children on the hold-out districts (0 = equal opportunity)", fontsize=7)
    ax.set_ylabel("Expected cost per 1,000 children\n(1 missed child = 5 false alarms)", fontsize=7)
    ax.grid(True); ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=5.8, handlelength=1.2, labelspacing=0.5)
    save(fig, "P4_pareto_frontier_area")


# ----------------------------------------------------------------------------- P5 block-ladder gains
def p5_ladder_gains(model: str = "xgb") -> None:
    g = pd.read_csv(ROOT / "outputs_m5/tables/m5_t05_bootstrap_gains.csv").query("model == @model").reset_index(drop=True)
    lab = {k: v.split(" (")[0] for k, v in C5.BLOCK_LABELS.items()}
    ylab = [f"{r.comparison}   + {lab.get(r.block_added, r.block_added).lower()}" if r.block_added in lab else f"{r.comparison}   {r.block_added}" for _, r in g.iterrows()]
    fig, ax = new_fig(175, 57, 7)
    y = np.arange(len(g))
    ax.axvline(0, color="#444444", ls="--", lw=0.8)
    ax.axhline(len(g) - 1.5, color="#bbbbbb", lw=0.6)
    ax.errorbar(g.diff_point, y, xerr=[g.diff_point - g.ci_low, g.ci_high - g.diff_point], fmt="o", ms=4, color=COL[model], ecolor="#222222", elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=3)
    for yi, r in g.iterrows():
        ax.text(r.ci_high + 0.0012, yi, f"{r.diff_point:+.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]", va="center", fontsize=6, color="#333333")
    ax.set_yticks(y); ax.set_yticklabels(ylab, fontsize=7); ax.invert_yaxis()
    lo, hi = g.ci_low.min(), g.ci_high.max(); ax.set_xlim(lo - 0.002, hi + 0.014)
    ax.set_xlabel(f"Change in hold-out ROC-AUC, {SHORT[model]} (whiskers: 95% CI, {int(g.n_boot[0]):,} district-bootstrap draws, {int(g.n_clusters[0])} hold-out districts)", fontsize=6.5)
    ax.grid(axis="x"); ax.set_axisbelow(True)
    save(fig, "P5_block_ladder_auc_gains")


if __name__ == "__main__":
    df = load_training()
    print("[P1] province rates"); p1_province_rates(df)
    print("[P2/P3] refitting the five Milestone 4 models for hold-out probabilities"); yte, P = refit_holdout_probas(df)
    p2_roc(yte, P); p3_confusion(yte, P)
    print("[P4] Pareto frontier, area"); p4_pareto_urban()
    print("[P5] block-ladder gains"); p5_ladder_gains()
    print("done ->", OUT)
