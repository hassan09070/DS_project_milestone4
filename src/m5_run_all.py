"""Milestone 5 pipeline: enriched ASER 2025 file, block ladder B0-B4, bootstrap gains, three-way table, drift, importance, fairness.

    .venv/bin/python src/m5_run_all.py            # ~1 h (five XGBoost random searches)
    M5_QUICK=1 .venv/bin/python src/m5_run_all.py # smoke test (2 draws, 50 bootstrap draws)

Rules from the training protocol, all asserted or enforced in code: the hold-out districts come from running the Milestone 4 split on the
Milestone 3 file and are then selected BY NAME in the enriched file; blocks are added in the manifest order; imputation lives
inside the pipelines; cut-offs are chosen on training out-of-fold predictions and applied once to the hold-out.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                                     # noqa: E402  Milestone 4 constants
import m5_config as C5                                 # noqa: E402
import m5_data_checks as DC                            # noqa: E402
import m5_drift as D                                   # noqa: E402
import m5_plots as P5                                  # noqa: E402
import evaluate as ev                                  # noqa: E402
import fairness as F                                   # noqa: E402
import models as M                                     # noqa: E402
import plots                                           # noqa: E402
from cv import cv_table, fold_scores, make_holdout, make_inner_cv, tune, tune_random   # noqa: E402
from data import load_training, split_xy               # noqa: E402

QUICK = bool(int(os.environ.get("M5_QUICK", "0")))
N_BOOT = 50 if QUICK else C5.N_BOOT
XGB_N_ITER = 2 if QUICK else C5.XGB_N_ITER
T = C5.TABLES_DIR
NAMES = {"xgb": "XGBoost", "logreg": "Logistic regression"}
STEPS = list(C5.STEP_NAMES)                            # B0..B4


def save(df: pd.DataFrame, name: str) -> None: df.to_csv(T / f"{name}.csv", index=False)
def pyk(d: dict) -> dict: return {str(k): (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def main() -> dict:
    t0 = time.time(); R: dict = {"random_state": C.RANDOM_STATE, "quick": QUICK}
    plots.FIGURES_DIR = C5.FIGURES_DIR                 # Milestone 4 plot helpers write into the Milestone 5 figure folder

    # ================================================================== 1. hold-out recreated from the Milestone 3 file, applied by district name
    m3 = load_training(); _, y3, g3, _ = split_xy(m3)
    tr3, te3 = make_holdout(y3, g3)
    hold = sorted(set(g3[te3]))
    enr = pd.read_csv(C5.ENRICHED_CSV, low_memory=False)
    test_mask = enr[C5.GROUP_COL].isin(hold).to_numpy()
    te, tr = enr[test_mask].reset_index(drop=True), enr[~test_mask].reset_index(drop=True)
    assert len(hold) == C5.M4_HOLDOUT["districts"] and len(te) == C5.M4_HOLDOUT["rows"] and int(te[C5.TARGET].sum()) == C5.M4_HOLDOUT["positives"], "hold-out is not the Milestone 4 one"
    assert tr[C5.GROUP_COL].nunique() == C5.M4_HOLDOUT["train_districts"] and len(tr) == C5.M4_HOLDOUT["train_rows"]
    assert enr[C5.CORE_FEATURES].isna().sum().sum() == 0, "NaN in a core feature is a bug"
    pd.DataFrame({"district": hold}).to_csv(T / "m5_t00_holdout_districts.csv", index=False)
    # comparability with the Milestone 3 file, compared as SETS: ASER child IDs do not link the sheets, so row-by-row comparison is meaningless
    R["data_checks"] = DC.compute(m3, enr)
    R["comparability"] = {"district_totals_identical_to_m3": bool(R["data_checks"]["child_level_joint_multiset_identical"]),
                          "child_level_joint_multiset_identical": R["data_checks"]["child_level_joint_multiset_identical"],
                          "household_features_identical": {r["variable"]: r["identical_as_set"] for r in R["data_checks"]["set_comparison"] if r["level"] == "household"},
                          "note": "Every child-level variable (district, outcome, age, sex, area, B-form, disability, province) is identical to Milestone 3 as a multiset, "
                                  "so the 29-district hold-out is the Milestone 4 one. Only the three household features differ: they now arrive through the household-ID "
                                  "join. Child IDs do not link the sheets, so no child-level comparison with Milestone 4 is made; every comparison is with B0 on this file."}
    print(f"[split] hold-out {len(hold)} districts, {len(te):,} rows, {int(te[C5.TARGET].sum()):,} positives; train {tr[C5.GROUP_COL].nunique()} districts, {len(tr):,} rows")

    # ================================================================== 2. feature steps (manifest order); drop constant columns
    all_feats = [f for b in C5.BLOCK_ORDER for f in C5.BLOCKS[b]]
    constant = [f for f in all_feats if enr[f].nunique(dropna=True) <= 1]
    R["dropped_constant"] = constant
    blocks = {b: [f for f in C5.BLOCKS[b] if f not in constant] for b in C5.BLOCK_ORDER}
    steps, acc = {}, []
    for s, b in C5.STEP_NAMES.items():
        acc = acc + blocks[b]; steps[s] = list(acc)
    save(pd.DataFrame([{"step": s, "block_added": C5.STEP_NAMES[s], "n_features": len(f), "features": "; ".join(f)} for s, f in steps.items()]), "m5_t01_feature_steps")
    R["steps"] = {s: {"block": C5.STEP_NAMES[s], "n_features": len(f)} for s, f in steps.items()}
    R["missingness_by_area"] = pd.read_csv(C5.M5_DATA_DIR / "missingness.csv").to_dict(orient="records")
    print(f"[features] constant dropped {constant}; steps " + ", ".join(f"{s}={len(f)}" for s, f in steps.items()))

    ytr, yte = tr[C5.TARGET].to_numpy().astype(int), te[C5.TARGET].to_numpy().astype(int)
    gtr, gte = tr[C5.GROUP_COL].to_numpy(), te[C5.GROUP_COL].to_numpy()
    def X_of(df, feats): return df[feats].astype(float)

    # ================================================================== 3. models per step: XGBoost random search + logistic grid; OOF + hold-out predictions
    fitted, proba, oof, cvsum, search_rows = {}, {}, {}, [], {}
    for s in STEPS:
        feats = steps[s]; Xtr, Xte = X_of(tr, feats), X_of(te, feats)
        print(f"[tune] {s} ({len(feats)} features): XGBoost ...")
        rs = tune_random(M.build_xgb(), M.XGB_DIST, Xtr, ytr, gtr, n_iter=XGB_N_ITER)
        cv_table(rs).to_csv(T / f"m5_t02_search_xgb_{s}.csv", index=False)
        fitted[("xgb", s)] = rs.best_estimator_; proba[("xgb", s)] = rs.predict_proba(Xte)[:, 1]
        search_rows[("xgb", s)] = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()}
        search_rows[("xgb", s)]["n_estimators_used"] = int(rs.best_estimator_.named_steps["clf"].best_iteration_ + 1)
        print(f"        XGB best CV AUC {rs.best_score_:.4f} {search_rows[('xgb', s)]}")
        print(f"[tune] {s}: logistic regression (median imputer + indicators) ...")
        gs = tune(M.build_logreg_impute(), M.LOGREG_GRID, Xtr, ytr, gtr)
        cv_table(gs).to_csv(T / f"m5_t02_search_logreg_{s}.csv", index=False)
        fitted[("logreg", s)] = gs.best_estimator_; proba[("logreg", s)] = gs.predict_proba(Xte)[:, 1]
        search_rows[("logreg", s)] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        for m, obj in (("xgb", rs), ("logreg", gs)):
            row = {"model": m, "step": s, "block": C5.STEP_NAMES[s], "n_features": len(feats), "best_params": json.dumps(search_rows[(m, s)])}
            for met in ("roc_auc", "average_precision", "recall", "precision", "f1", "accuracy"):
                f = fold_scores(obj, met); row[f"cv_{met}_mean"], row[f"cv_{met}_sd"] = float(f.mean()), float(f.std(ddof=1))
            cvsum.append(row)
        for m in ("xgb", "logreg"):
            oof[(m, s)] = cross_val_predict(clone(fitted[(m, s)]), Xtr, ytr, groups=gtr, cv=make_inner_cv(), method="predict_proba", n_jobs=-1)[:, 1]
            pd.concat([pd.DataFrame({"cid": tr[C5.ID_COL], "district": gtr, "set": "train_oof", "y": ytr, "p": oof[(m, s)]}),
                       pd.DataFrame({"cid": te[C5.ID_COL], "district": gte, "set": "holdout", "y": yte, "p": proba[(m, s)]})]).to_csv(C5.PRED_DIR / f"pred_{m}_{s}.csv.gz", index=False, compression="gzip")
    cvsum = pd.DataFrame(cvsum); save(cvsum, "m5_t03_cv_summary"); R["cv_summary"] = cvsum.to_dict(orient="records")
    R["best_params"] = {f"{m}_{s}": v for (m, s), v in search_rows.items()}

    # ================================================================== 4. block ladder: metrics at 0.5 and at the OOF cost-tuned cut-off
    ladder, thr = [], {}
    for (m, s), p in proba.items():
        sw = ev.threshold_sweep(ytr, oof[(m, s)]); bt = ev.best_thresholds(sw).set_index("cost_ratio_fn_to_fp")
        t_cost = float(bt.loc[C.RECOMMENDED_COST_RATIO, "threshold"]); thr[(m, s)] = t_cost
        sh = ev.threshold_sweep(yte, p); col = f"cost_per_1000_ratio{C.RECOMMENDED_COST_RATIO}"
        for lab, t in (("0.5", 0.5), ("cost-tuned", t_cost)):
            mm = ev.metrics(yte, p, t); c = {k: mm[k] for k in ("tn", "fp", "fn", "tp")}
            ladder.append({"model": m, "step": s, "block": C5.STEP_NAMES[s], "n_features": len(steps[s]), "cutoff": lab, "threshold": t,
                           **{k: mm[k] for k in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "flagged_rate")},
                           "cost_per_1000": ev.expected_cost(c, C.RECOMMENDED_COST_RATIO), **ev.per_1000(c),
                           "oof_recall_at_cutoff": float(sw.loc[(sw.threshold - t).abs().idxmin(), "recall"]),
                           "holdout_oracle_threshold": float(sh.loc[sh[col].idxmin(), "threshold"]), "holdout_oracle_cost_per_1000": float(sh[col].min())})
    ladder = pd.DataFrame(ladder); save(ladder, "m5_t04_block_ladder"); R["ladder"] = ladder.round(5).to_dict(orient="records")
    R["thresholds"] = {f"{m}_{s}": v for (m, s), v in thr.items()}
    print("[ladder] XGB hold-out AUC by step: " + ", ".join(f"{s} {ladder[(ladder.model=='xgb')&(ladder.step==s)&(ladder.cutoff=='0.5')].roc_auc.iloc[0]:.4f}" for s in STEPS))

    # ================================================================== 5. is the gain real? district bootstrap of AUC gains
    gains = []
    for m in ("xgb", "logreg"):
        pairs = [(STEPS[i - 1], STEPS[i]) for i in range(1, len(STEPS))] + [(STEPS[0], STEPS[-1])]
        for a, b in pairs:
            bs = ev.cluster_bootstrap_auc_diff(yte, proba[(m, a)], proba[(m, b)], gte, n_boot=N_BOOT)
            gains.append({"model": m, "comparison": f"{b} vs {a}", "from": a, "to": b, "block_added": C5.STEP_NAMES[b] if b != STEPS[-1] or a != STEPS[0] else "all four blocks", **bs})
            print(f"[bootstrap] {m} AUC({b}) - AUC({a}) = {bs['diff_point']:+.4f} [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}] positive in {bs['share_positive']:.0%}")
    gains = pd.DataFrame(gains); save(gains, "m5_t05_bootstrap_gains"); R["gains"] = gains.round(5).to_dict(orient="records")

    # ================================================================== 6. leave-one-block-out (XGBoost, B4 settings, no re-search)
    lobo = []
    full_params = {f"clf__{k}": v for k, v in search_rows[("xgb", "B4")].items() if k != "n_estimators_used"}
    for b in C5.BLOCK_ORDER:
        feats = [f for f in steps["B4"] if f not in set(blocks[b])]
        pipe = M.build_xgb().set_params(**full_params).fit(X_of(tr, feats), ytr); p = pipe.predict_proba(X_of(te, feats))[:, 1]
        bs = ev.cluster_bootstrap_auc_diff(yte, p, proba[("xgb", "B4")], gte, n_boot=N_BOOT)
        lobo.append({"block_removed": b, "n_features": len(feats), "holdout_roc_auc": ev.metrics(yte, p)["roc_auc"], "holdout_pr_auc": ev.metrics(yte, p)["pr_auc"],
                     "auc_loss_vs_B4": bs["diff_point"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"], "share_positive": bs["share_positive"]})
    lobo = pd.DataFrame(lobo); save(lobo, "m5_t06_leave_one_block_out"); R["lobo"] = lobo.round(5).to_dict(orient="records")

    # ================================================================== 7. three-way comparison table
    tw = []
    for m in ("xgb", "logreg"):
        for lab, tsel in (("0.5", lambda ms: 0.5), ("cost-tuned", lambda ms: thr[ms])):
            mm = ev.metrics(ytr, oof[(m, "B0")], tsel((m, "B0"))); c = {k: mm[k] for k in ("tn", "fp", "fn", "tp")}
            tw.append({"model": m, "setting": "1. Initial model, initial data (B0, cross-validation on 109 training districts)", "cutoff": lab, "threshold": tsel((m, "B0")),
                       **{k: mm[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}, "cost_per_1000": ev.expected_cost(c, C.RECOMMENDED_COST_RATIO)})
            for lab2, s in (("2. Initial model, new data (B0, not retrained, 29 unseen hold-out districts)", "B0"), ("3. Retrained enriched model (B4, same 29 hold-out districts)", "B4")):
                r = ladder[(ladder.model == m) & (ladder.step == s) & (ladder.cutoff == lab)].iloc[0]
                tw.append({"model": m, "setting": lab2, "cutoff": lab, "threshold": r.threshold, **{k: r[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}, "cost_per_1000": r.cost_per_1000})
    tw = pd.DataFrame(tw); save(tw, "m5_t07_threeway"); R["threeway"] = tw.round(5).to_dict(orient="records")

    # ================================================================== 8. drift between places
    feats_all = steps["B4"]
    numeric = [f for f in feats_all if f not in C5.BINARY_FEATURES and f not in C5.ORDINAL_AS_CATEGORICAL]
    categorical = [f for f in feats_all if f in C5.BINARY_FEATURES or f in C5.ORDINAL_AS_CATEGORICAL]
    tests = pd.concat([D.ks_table(tr, te, numeric), D.chi2_table(tr, te, categorical)], ignore_index=True)
    psi = D.psi_table(tr, te, feats_all, C5.PSI_BINS, C5.PSI_BANDS)
    drift = psi.merge(tests, on="feature", how="left"); drift["block"] = drift.feature.map({f: b for b, fs in blocks.items() for f in fs})
    save(drift, "m5_t08_drift_train_vs_holdout"); R["drift"] = drift.round(5).to_dict(orient="records")
    R["drift_summary"] = {"n_features": int(len(drift)), **{k: int((drift.psi_band == k).sum()) for k in ("stable", "moderate", "large")},
                          "median_psi": float(drift.psi.median()), "max_psi_feature": drift.iloc[0].feature, "max_psi": float(drift.iloc[0].psi)}
    bal = tr[tr["province"] == "Balochistan"]; rest = tr[tr["province"] != "Balochistan"]
    psi_prov = D.psi_table(rest, bal, feats_all, C5.PSI_BINS, C5.PSI_BANDS); save(psi_prov, "m5_t08b_psi_balochistan_vs_rest"); R["psi_province_top"] = psi_prov.head(10).round(4).to_dict(orient="records")
    top = list(drift.feature.head(C5.TOP_DRIFT_PLOTS))
    fig_drift = P5.drift_density_plots(tr, te, top, dict(zip(drift.feature, drift.psi)))
    fig_drift_govt = P5.single_feature_drift_plot(tr, te, "v_n_govt_schools", float(drift.set_index("feature").loc["v_n_govt_schools", "psi"]), "Government schools in the child's village")
    tab_oof = D.calibration_table(ytr, oof[("xgb", "B4")]); tab_ho = D.calibration_table(yte, proba[("xgb", "B4")])
    ece_oof, ece_ho = D.expected_calibration_error(ytr, oof[("xgb", "B4")]), D.expected_calibration_error(yte, proba[("xgb", "B4")])
    tab_oof.insert(0, "set", "train_oof"); tab_ho.insert(0, "set", "holdout"); cal = pd.concat([tab_oof, tab_ho]); save(cal, "m5_t09_calibration_B4")
    R["calibration"] = {"ece_train_oof": ece_oof, "ece_holdout": ece_ho, "table": cal.round(4).to_dict(orient="records")}
    fig_cal = P5.calibration_plot(tab_oof, tab_ho, ece_oof, ece_ho, "Concept-drift check: XGBoost B4 calibration, training out-of-fold vs hold-out")
    print(f"[drift] PSI bands {R['drift_summary']}; ECE oof {ece_oof:.3f} hold-out {ece_ho:.3f}")

    # ================================================================== 9. what drives the predictions
    xgb4 = fitted[("xgb", "B4")]; Xte4 = X_of(te, feats_all)
    gain = pd.DataFrame({"feature": feats_all, "gain_share": xgb4.named_steps["clf"].feature_importances_})
    pi = permutation_importance(xgb4, Xte4, yte, scoring="roc_auc", n_repeats=10, random_state=C.RANDOM_STATE, n_jobs=-1)
    imp = gain.assign(perm_auc_drop=pi.importances_mean, perm_auc_drop_sd=pi.importances_std)
    imp["block"] = imp.feature.map({f: b for b, fs in blocks.items() for f in fs}); imp["side"] = imp.block.map(lambda b: "supply" if b in C5.SUPPLY_BLOCKS else "demand")
    imp["label"] = imp.feature.map(lambda f: C.LABELS.get(f, f)); imp = imp.sort_values("gain_share", ascending=False).reset_index(drop=True)
    save(imp, "m5_t10_importance_xgb_B4"); R["importance_xgb_B4"] = imp.round(5).to_dict(orient="records")
    blk = imp.groupby("block").agg(gain_share=("gain_share", "sum"), perm_auc_drop=("perm_auc_drop", "sum"), n_features=("feature", "size")).reindex(C5.BLOCK_ORDER).reset_index()
    blk["side"] = blk.block.map(lambda b: "supply" if b in C5.SUPPLY_BLOCKS else "demand"); blk["block_label"] = blk.block.map(C5.BLOCK_LABELS)
    side = blk.groupby("side")[["gain_share", "perm_auc_drop"]].sum().reset_index()
    save(blk, "m5_t11_importance_by_block"); save(side, "m5_t11b_importance_by_side")
    R["importance_by_block"] = blk.round(5).to_dict(orient="records"); R["importance_by_side"] = side.round(5).to_dict(orient="records")
    fig_blk = P5.block_importance_plot(blk)
    fig_imp = plots.ensemble_importance_bars(imp.rename(columns={"gain_share": "gini_importance"}).head(25).assign(label=lambda d: d.label),
                                             imp.rename(columns={"perm_auc_drop": "auc_drop_mean", "perm_auc_drop_sd": "auc_drop_std"}).sort_values("auc_drop_mean", ascending=False).head(25),
                                             "XGBoost B4 (top 25 of %d features)" % len(feats_all), plots.PALETTE["xgb"], "m5_fig3_xgb_importance")
    # logistic odds ratios (standardised) for the new variables: median-imputed, v_n_schools_total left out (sum of the other counts)
    lf = [f for f in feats_all if f not in C5.COLLINEAR_FOR_LOGIT]
    Xl = X_of(tr, lf); imp_med = SimpleImputer(strategy="median").fit(Xl); Xi = pd.DataFrame(imp_med.transform(Xl), columns=lf)
    Xs = pd.DataFrame(StandardScaler().fit_transform(Xi), columns=lf)
    res = sm.Logit(ytr, sm.add_constant(Xs)).fit(disp=0, maxiter=300); ci = res.conf_int()
    ors = pd.DataFrame({"feature": lf, "std_coef": res.params.values[1:], "odds_ratio_per_sd": np.exp(res.params.values[1:]),
                        "or_ci_low": np.exp(ci.iloc[1:, 0].values), "or_ci_high": np.exp(ci.iloc[1:, 1].values), "p_value": res.pvalues.values[1:]})
    ors["block"] = ors.feature.map({f: b for b, fs in blocks.items() for f in fs}); ors["new_in_m5"] = ors.block != "m4_core"; ors["pseudo_r2"] = res.prsquared
    ors = ors.reindex(ors.std_coef.abs().sort_values(ascending=False).index).reset_index(drop=True)
    save(ors, "m5_t12_logit_odds_ratios_B4"); R["odds_ratios_B4"] = ors.round(5).to_dict(orient="records"); R["pseudo_r2_B4"] = float(res.prsquared)
    core_only = sm.Logit(ytr, sm.add_constant(pd.DataFrame(StandardScaler().fit_transform(X_of(tr, steps["B0"])), columns=steps["B0"]))).fit(disp=0, maxiter=300)
    R["pseudo_r2_B0"] = float(core_only.prsquared)
    print(f"[importance] demand/supply gain share {side.set_index('side').gain_share.round(3).to_dict()}; pseudo-R2 B0 {R['pseudo_r2_B0']:.3f} -> B4 {R['pseudo_r2_B4']:.3f}")

    # ================================================================== 10. fairness re-audit: B0 vs B4 (XGBoost) at cost-tuned cut-offs
    A = {k: te[k].to_numpy() for k in ("female", "urban", "any_disability", "bform")}
    A["poor"] = (te["assets_n"] <= C5.POVERTY_ASSETS_LE).astype(int).to_numpy(); A["province"] = te["province"].to_numpy()
    specs = {}
    for k, s in C5.PROTECTED.items():
        specs[k] = {"values": A[k], "priv": s["priv"], "unpriv": s["unpriv"], "label": s["label"], "priv_name": s["names"][s["priv"]], "unpriv_name": s["names"][s["unpriv"]]}
    for prov in sorted(set(A["province"]) - {C5.PROVINCE_REF} - set(C5.PROVINCE_EXCLUDE)):
        specs[f"province:{prov}"] = {"values": A["province"], "priv": C5.PROVINCE_REF, "unpriv": prov, "label": f"Province: {prov} vs Punjab", "priv_name": "Punjab", "unpriv_name": prov}
    aud_rows, rate_rows = [], []
    for m in ("xgb", "logreg"):
        for s in ("B0", "B4"):
            yhat = (proba[(m, s)] >= thr[(m, s)]).astype(int)
            a = F.audit(yte, yhat, specs, clusters=gte if m == "xgb" else None, n_boot=N_BOOT); a.insert(0, "model", m); a.insert(1, "step", s); a.insert(2, "threshold", thr[(m, s)]); aud_rows.append(a)
            for k, sp in C5.PROTECTED.items():
                g = F.group_rates(yte, yhat, A[k], sp["names"]); g.insert(0, "model", m); g.insert(1, "step", s); g.insert(2, "attribute", k); rate_rows.append(g)
    aud = pd.concat(aud_rows, ignore_index=True); save(aud, "m5_t13_fairness_B0_vs_B4"); R["fairness"] = aud.round(5).to_dict(orient="records")
    rates = pd.concat(rate_rows, ignore_index=True); save(rates, "m5_t13b_group_rates")
    ax = aud[aud.model == "xgb"]
    side_by_side = ax.pivot_table(index=["attribute", "label", "priv_name", "unpriv_name"], columns="step", values=["tpr_priv", "tpr_unpriv", "eopp_gap", "eopp_gap_ci_low", "eopp_gap_ci_high", "di_ratio", "di_within_band", "dp_diff", "pe_gap", "eodds_diff", "small_group"], aggfunc="first")
    side_by_side.columns = [f"{a}_{b}" for a, b in side_by_side.columns]; side_by_side = side_by_side.reset_index()
    save(side_by_side, "m5_t13c_fairness_side_by_side_xgb"); R["fairness_side_by_side"] = side_by_side.round(5).to_dict(orient="records")
    # the disability question: does the school-side disability facility play a role?
    dis = te["any_disability"].to_numpy() == 1; fac = te["s_any_disability_facility"]
    rows = []
    for s in ("B0", "B4"):
        yhat = (proba[("xgb", s)] >= thr[("xgb", s)]).astype(int)
        for lab, msk in (("facility = 1", fac.eq(1).to_numpy()), ("facility = 0", fac.eq(0).to_numpy()), ("facility missing", fac.isna().to_numpy())):
            for grp, gm in (("disability", dis), ("no disability", ~dis)):
                mm = msk & gm; c = ev.confusion(yte[mm], yhat[mm]); k = ev.metrics_from_counts(c)
                rows.append({"step": s, "school_disability_facility": lab, "group": grp, "n": int(mm.sum()), "positives": int(c["tp"] + c["fn"]), "tpr": k["recall"], "fpr": 1 - k["specificity"], "selection_rate": k["flagged_rate"]})
    disfac = pd.DataFrame(rows); save(disfac, "m5_t14_disability_by_school_facility"); R["disability_by_facility"] = disfac.round(5).to_dict(orient="records")
    R["disability_facility_importance_rank"] = int(imp.index[imp.feature == "s_any_disability_facility"][0] + 1) if "s_any_disability_facility" in set(imp.feature) else None
    R["protected_attributes"] = {k: {"label": v["label"], "privileged": v["priv_name"], "unprivileged": v["unpriv_name"]} for k, v in specs.items()}
    u0 = ax[(ax.step == "B0") & (ax.attribute == "urban")].iloc[0]; u4 = ax[(ax.step == "B4") & (ax.attribute == "urban")].iloc[0]
    d0 = ax[(ax.step == "B0") & (ax.attribute == "any_disability")].iloc[0]; d4 = ax[(ax.step == "B4") & (ax.attribute == "any_disability")].iloc[0]
    print(f"[fairness] urban TPR B0 {u0.tpr_priv:.3f} -> B4 {u4.tpr_priv:.3f}; disability gap B0 {d0.eopp_gap:+.3f} (DI {d0.di_ratio:.2f}) -> B4 {d4.eopp_gap:+.3f} (DI {d4.di_ratio:.2f})")

    # ================================================================== 11. figures + results
    figs = {"ladder": P5.ladder_plot(ladder, gains, NAMES), "gain_xgb": P5.gain_plot(gains, "xgb", NAMES["xgb"]), "gain_logreg": P5.gain_plot(gains, "logreg", NAMES["logreg"]),
            "importance": fig_imp, "block_importance": fig_blk, "drift": fig_drift, "drift_govt": fig_drift_govt, "calibration": fig_cal, "threeway": P5.threeway_plot(tw),
            "fair_eopp": P5.fairness_b0_b4(ax, "eopp_gap", 0.0, "Equal-opportunity gap: TPR(unprivileged) - TPR(privileged)", "m5_fig8_fairness_eopp"),
            "fair_di": P5.fairness_b0_b4(ax, "di_ratio", 1.0, "Disparate-impact ratio: flag rate(unprivileged) / flag rate(privileged)", "m5_fig9_fairness_di"),
            "roc_pr": None}
    figs["roc_pr"] = plots.roc_pr_curves(yte, {"B0": proba[("xgb", "B0")], "B4": proba[("xgb", "B4")], "logreg_B0": proba[("logreg", "B0")], "logreg_B4": proba[("logreg", "B4")]},
                                          {"B0": "XGBoost B0 (core)", "B4": "XGBoost B4 (all)", "logreg_B0": "Logistic B0", "logreg_B4": "Logistic B4"}, float(yte.mean()))
    R["figures"] = figs; R["runtime_sec"] = round(time.time() - t0, 1)
    with open(C5.OUT_DIR / "results.json", "w") as fh:
        json.dump(R, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"[done] {R['runtime_sec']} s -> {C5.OUT_DIR / 'results.json'}")
    return R


if __name__ == "__main__":
    main()
