"""Poster figures P1-P5 at 300 DPI, sized to the poster slots (mm).

P1  out-of-school rate by province, 95% CI                 6.9 x 3.1 in   (training file, district bootstrap)
P2  ROC curves, five models, hold-out districts            3.35 x 2.45 in (M4 models refitted from stored best params)
P3  XGBoost confusion matrix at cut-off 0.53, hold-out      3.35 x 2.45 in (counts checked against t10)
P4  fairness-cost Pareto frontier, residential area        6.9 x 2.5 in   (t25_pareto_frontier.csv)
P5  block-ladder ROC-AUC gains, XGBoost, 95% CI             6.9 x 2.5 in   (outputs_m5/tables/m5_t05_bootstrap_gains.csv)
Poster type sizes: axis labels 16, ticks 14, legends 11-12; saved with bbox_inches="tight".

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


LAB, TICK, LEG = 16, 14, 11.5


def new_fig(w_in: float, h_in: float, base_font: float = TICK):
    plt.rcParams["font.size"] = base_font
    fig, ax = plt.subplots(figsize=(w_in, h_in), layout="constrained")
    ax.tick_params(length=3, width=0.6, pad=2, labelsize=TICK)
    return fig, ax


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    from PIL import Image
    w, h = Image.open(OUT / f"{name}.png").size
    print(f"  {name}: canvas {fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in -> saved {w} x {h} px ({w/DPI:.2f} x {h/DPI:.2f} in after tight crop)")
    plt.close(fig)


# ----------------------------------------------------------------------------- P1 province rates
PROV_SHORT = {"Punjab": "Punjab", "Sindh": "Sindh", "Khyber Pakhtuknkhwa": "KP", "Balochistan": "Balochistan", "Islamabad Capital Territory": "ICT"}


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
        rows.append({"province": p, "label": PROV_NAME.get(p, p), "short": PROV_SHORT.get(p, p), "n": n, "districts": len(dist), "rate": rate, "ci_low": lo, "ci_high": hi, "ci_method": method})
    t = pd.DataFrame(rows).sort_values("rate", ascending=False).reset_index(drop=True)
    t.to_csv(OUT / "P1_province_rates.csv", index=False)
    nat = df.out_of_school.mean()

    fig, ax = new_fig(6.9, 3.1)
    x = np.arange(len(t))
    ax.bar(x, t.rate, width=0.62, color="#1f77b4", zorder=2)
    ax.errorbar(x, t.rate, yerr=[t.rate - t.ci_low, t.ci_high - t.rate], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=4, capthick=1.2, zorder=3)
    ax.axhline(nat, color="#666666", ls="--", lw=1.0, zorder=1)
    ax.text(len(t) - 0.55, nat + 0.004, f"all children {nat:.1%}", ha="right", va="bottom", fontsize=10.5, color="#555555")
    for xi, r in t.iterrows():
        ax.text(xi, r.ci_high + 0.008, f"{r.rate:.1%}", ha="center", va="bottom", fontsize=TICK, fontweight="bold")
        ax.text(xi, 0.004, f"n = {r.n:,}\n{r.districts} district{'s' if r.districts > 1 else ''}", ha="center", va="bottom", fontsize=9, color="white", linespacing=1.1)
    ax.set_xticks(x); ax.set_xticklabels(t.short, fontsize=TICK)
    ax.set_ylim(0, t.ci_high.max() * 1.25); ax.set_yticks([0, .1, .2, .3, .4]); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Out of school", fontsize=LAB)
    ax.grid(axis="y", zorder=0); ax.set_axisbelow(True)
    ax.set_xlabel("KP = Khyber Pakhtunkhwa, ICT = Islamabad. 95% CI: district bootstrap (ICT: Wilson).", fontsize=10, color="#555555", labelpad=3)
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
    short = {"xgb": "XGBoost", "rf": "Random forest", "mlp": "Neural net", "tree": "Decision tree", "logreg": "Logistic reg."}
    fig, ax = new_fig(3.35, 2.45)
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=0.9)
    for key in ("xgb", "rf", "mlp", "tree", "logreg"):           # legend ordered by AUC
        fpr, tpr, _ = roc_curve(yte, P[key])
        ax.plot(fpr, tpr, color=COL[key], lw=1.5, label=f"{short[key]} {roc_auc_score(yte, P[key]):.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.001)); ax.set_xlabel("False-positive rate", fontsize=LAB); ax.set_ylabel("True-positive rate", fontsize=LAB)
    ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
    ax.legend(loc="lower right", fontsize=9, title="hold-out ROC-AUC", title_fontsize=9, handlelength=1.0, handletextpad=0.5, borderaxespad=0.1, labelspacing=0.25)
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
    fig, ax = new_fig(3.35, 2.45)
    ax.imshow(row, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Enrolled", "Out of school"], fontsize=13); ax.set_yticklabels(["Enrolled", "Out of\nschool"], fontsize=13)
    ax.set_xlabel("Predicted", fontsize=LAB); ax.set_ylabel("Actual", fontsize=LAB)
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    names = [["true negatives", "false alarms"], ["missed children", "correctly flagged"]]
    for i in range(2):
        for j in range(2):
            c = "white" if row[i, j] > 0.55 else "#222222"
            ax.text(j, i - 0.13, f"{cm[i, j]:,}", ha="center", va="center", fontsize=17, fontweight="bold", color=c)
            ax.text(j, i + 0.2, f"{row[i, j]:.1%} of row\n{names[i][j]}", ha="center", va="center", fontsize=8.5, color=c, linespacing=1.1)
    rec = tp / (tp + fn); prec = tp / (tp + fp); flagged = (tp + fp) / cm.sum()
    fig.suptitle(f"XGBoost, cut-off {thr:.2f}, n = {cm.sum():,}\nrecall {rec:.0%} | precision {prec:.0%} | {flagged:.0%} flagged", fontsize=9.5, color="#444444")
    save(fig, "P3_xgb_confusion_matrix_0.53")


# ----------------------------------------------------------------------------- P4 Pareto, residential area
def p4_pareto_urban(chosen_gap: float = C.RECOMMENDED_TPR_GAP) -> None:
    d = pd.read_csv(ROOT / "outputs/tables/t25_pareto_frontier.csv").query("attribute == 'urban'")
    fig, ax = new_fig(6.9, 2.5)
    for m in ("xgb", "tree"):
        f = d[d.model == m]; col = COL[m]
        g = f[f.point == "group thresholds"].sort_values("holdout_abs_gap")
        s = f[f.point != "group thresholds"]
        ax.plot(g.holdout_abs_gap, g.holdout_cost_per_1000, "-", color=col, lw=1.0, alpha=0.5, label=f"{SHORT[m]}, cut-off {s.point.iloc[0].split()[-1]}")
        ax.scatter(g[g.pareto].holdout_abs_gap, g[g.pareto].holdout_cost_per_1000, color=col, s=40, zorder=3)
        ax.scatter(g[~g.pareto].holdout_abs_gap, g[~g.pareto].holdout_cost_per_1000, facecolors="white", edgecolors=col, s=40, lw=1.1, zorder=3)
        ax.scatter(s.holdout_abs_gap, s.holdout_cost_per_1000, marker="*", s=260, color=col, edgecolors="k", lw=0.6, zorder=4)
        c = g[np.isclose(g.max_tpr_gap, chosen_gap)]
        if not c.empty:
            ax.annotate(f"gap ≤ {chosen_gap:.2f}", (c.holdout_abs_gap.iloc[0], c.holdout_cost_per_1000.iloc[0]), textcoords="offset points",
                        xytext=(6, 6) if m == "tree" else (-6, 8), ha="left" if m == "tree" else "right", fontsize=10.5, color=col)
    ax.text(0.99, 0.96, "1 miss = 5 false alarms", transform=ax.transAxes, ha="right", va="top", fontsize=10, color="#555555")
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    grey = "#666666"
    h += [Line2D([], [], marker="*", ms=13, color=grey, mec="k", mew=0.6, ls=""), Line2D([], [], marker="o", ms=7, color=grey, ls=""), Line2D([], [], marker="o", ms=7, mfc="white", mec=grey, mew=1.1, ls="")]
    l += ["single cut-off", "Pareto-optimal", "dominated"]
    ax.set_ylim(471.5, 502.5)
    ax.set_xlabel("|Recall gap| rural vs urban, hold-out (0 = equal)", fontsize=LAB)
    ax.set_ylabel("Cost per 1,000", fontsize=LAB)
    ax.set_xticks([.05, .10, .15, .20]); ax.set_yticks([480, 490, 500])
    ax.grid(True); ax.set_axisbelow(True)
    ax.legend(h, l, loc="lower right", ncol=2, fontsize=10, handlelength=1.3, labelspacing=0.2, columnspacing=1.0, borderaxespad=0.2)
    save(fig, "P4_pareto_frontier_area")


# ----------------------------------------------------------------------------- P5 block-ladder gains
def p5_ladder_gains(model: str = "xgb") -> None:
    g = pd.read_csv(ROOT / "outputs_m5/tables/m5_t05_bootstrap_gains.csv").query("model == @model").reset_index(drop=True)
    lab = {k: v.split(" (")[0].lower() for k, v in C5.BLOCK_LABELS.items()}
    ylab = [f"{r.comparison}\n+ {lab[r.block_added]}" if r.block_added in lab else f"{r.comparison}\n{r.block_added}" for _, r in g.iterrows()]
    fig, ax = new_fig(6.9, 2.5)
    y = np.arange(len(g))
    ax.axvline(0, color="#444444", ls="--", lw=1.0)
    ax.axhline(len(g) - 1.5, color="#bbbbbb", lw=0.8)
    ax.errorbar(g.diff_point, y, xerr=[g.diff_point - g.ci_low, g.ci_high - g.diff_point], fmt="o", ms=7, color=COL[model], ecolor="#222222", elinewidth=1.3, capsize=4, capthick=1.3, zorder=3)
    for yi, r in g.iterrows():
        ax.text(r.ci_high + 0.0012, yi, f"{r.diff_point:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]", va="center", fontsize=10.5, color="#333333")
    ax.set_yticks(y); ax.set_yticklabels(ylab, fontsize=12, linespacing=1.0); ax.invert_yaxis()
    lo, hi = g.ci_low.min(), g.ci_high.max(); ax.set_xlim(lo - 0.002, hi + 0.022)
    ax.set_xticks([-0.02, -0.01, 0, 0.01, 0.02])
    ax.set_xlabel(f"Hold-out ROC-AUC change, {SHORT[model]} (95% CI)", fontsize=LAB)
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
