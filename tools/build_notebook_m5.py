"""Generate Milestone05_EnrichedData.ipynb from cell definitions, then execute it with nbconvert.

    .venv/bin/python tools/build_notebook_m5.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 Milestone05_EnrichedData.ipynb

The notebook imports src/ and replays m5_run_all.py in the training protocol's order: hold-out recreation, blocks, model ladder, bootstrap
gains, leave-one-block-out, three-way table, drift, importance, fairness re-audit, export. One-line purpose comment per code cell.
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook(); nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Milestone 05 - Enriched ASER 2025 (horizontal join): does richer information fix the model?

**Same children and districts as Milestone 4, 40 more columns per child** (parents, household extras, village, schools). The child-level
variables are identical to the Milestone 3 file as a set; the three household features now come through ASER's household-ID join, and that
join is imperfect (a child and its linked household agree on urban/rural about 85% of the time), which bears on how the results are read.
Three questions: (1) does the extra information improve prediction, which block helps, and is the gain larger than chance?
(2) does it shrink the blind spots (urban dropouts, children with disabilities)? (3) is being out of school partly a supply problem?

**Rules kept from Milestone 4, all asserted in code:** the hold-out is the same 29 districts, recreated by running the Milestone 4 split
on the *Milestone 3 file* and selecting the enriched rows by district name; 5-fold StratifiedGroupKFold by district; blocks added in the
manifest order; imputation inside the pipelines; cut-offs chosen on training out-of-fold predictions and applied once to the hold-out;
every gain carries a district-bootstrap interval. All code lives in `src/` (`m5_*.py` plus the Milestone 4 modules) and
`src/m5_run_all.py` reproduces everything from the command line.
""")
md("## 1. Setup, the enriched file, and the Milestone 4 hold-out recreated by district name")
code("""
# Imports; Milestone 4 modules are reused, Milestone 5 settings live in m5_config
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 3)
sys.path.insert(0, str(Path("src").resolve()))
import config as C, m5_config as C5, m5_drift as D, m5_plots as P5, evaluate as ev, fairness as F, models as M, plots
from cv import make_holdout, make_inner_cv, tune, tune_random, cv_table, fold_scores
from data import load_training, split_xy
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict
plots.FIGURES_DIR = C5.FIGURES_DIR
print("seed", C.RANDOM_STATE, "| blocks in order:", C5.BLOCK_ORDER)
""")
code("""
# Run the Milestone 4 split UNCHANGED on the Milestone 3 file, take the test districts by name, and filter the enriched file with them
m3 = load_training(); _, y3, g3, _ = split_xy(m3)
tr_idx, te_idx = make_holdout(y3, g3)
hold = sorted(set(g3[te_idx]))
enr = pd.read_csv(C5.ENRICHED_CSV, low_memory=False)
te = enr[enr.district.isin(hold)].reset_index(drop=True); tr = enr[~enr.district.isin(hold)].reset_index(drop=True)
assert len(hold) == 29 and len(te) == 32516 and te.out_of_school.sum() == 4068
assert tr.district.nunique() == 109 and len(tr) == 129287
assert enr[C5.CORE_FEATURES].isna().sum().sum() == 0
print("hold-out:", len(hold), "districts,", len(te), "children,", int(te.out_of_school.sum()), "out of school | train:", tr.district.nunique(), "districts,", len(tr))
""")
code("""
# Comparability with the Milestone 3 file, compared as SETS (row order means nothing: ASER child IDs do not link the sheets)
import m5_data_checks as DC
chk = DC.compute(m3, enr)
print("every child-level variable identical to Milestone 3 as a joint multiset:", chk["child_level_joint_multiset_identical"])
print("children carrying a 99/300 code in a village count:", chk["children_with_any_village_code"], "| private-school attendance ratio values:", chk["pvt_attendance"]["unique_values"])
pd.DataFrame(chk["set_comparison"])[["variable", "level", "identical_as_set", "districts_identical_as_set", "districts_total", "total_variation_distance"]]
""")
md("## 2. Feature blocks and missing values")
code("""
# Blocks in manifest order; constant columns dropped; cumulative steps B0..B4
all_feats = [f for b in C5.BLOCK_ORDER for f in C5.BLOCKS[b]]
constant = [f for f in all_feats if enr[f].nunique(dropna=True) <= 1]
blocks = {b: [f for f in C5.BLOCKS[b] if f not in constant] for b in C5.BLOCK_ORDER}
steps, acc = {}, []
for s, b in C5.STEP_NAMES.items():
    acc = acc + blocks[b]; steps[s] = list(acc)
print("constant, dropped:", constant); print({s: len(f) for s, f in steps.items()})
miss = pd.read_csv(C5.M5_DATA_DIR / "missingness.csv"); miss[miss.pct_missing_all > 0].sort_values("pct_missing_all", ascending=False).head(12)
""")
md("""
## 3. The block ladder: XGBoost random search and logistic regression at every step
XGBoost receives missing values as they are. Logistic regression gets a median imputer with missing indicators, then the scaler, inside the
pipeline. The same 30 seeded random draws are evaluated at every step, so steps differ only in their features. Out-of-fold and hold-out
predictions of every model are saved to `outputs_m5/predictions`.
""")
code("""
# Tune both models at each step on the same district-grouped folds; collect hold-out and out-of-fold probabilities
ytr, yte = tr.out_of_school.to_numpy(), te.out_of_school.to_numpy(); gtr, gte = tr.district.to_numpy(), te.district.to_numpy()
X = lambda df, feats: df[feats].astype(float)
fitted, proba, oof, best = {}, {}, {}, {}
for s, feats in steps.items():
    rs = tune_random(M.build_xgb(), M.XGB_DIST, X(tr, feats), ytr, gtr, n_iter=C5.XGB_N_ITER)
    gs = tune(M.build_logreg_impute(), M.LOGREG_GRID, X(tr, feats), ytr, gtr)
    for m, obj in (("xgb", rs), ("logreg", gs)):
        fitted[(m, s)] = obj.best_estimator_; proba[(m, s)] = obj.predict_proba(X(te, feats))[:, 1]; best[(m, s)] = obj.best_params_
        oof[(m, s)] = cross_val_predict(clone(obj.best_estimator_), X(tr, feats), ytr, groups=gtr, cv=make_inner_cv(), method="predict_proba", n_jobs=-1)[:, 1]
        pd.concat([pd.DataFrame({"cid": tr.cid, "district": gtr, "set": "train_oof", "y": ytr, "p": oof[(m, s)]}),
                   pd.DataFrame({"cid": te.cid, "district": gte, "set": "holdout", "y": yte, "p": proba[(m, s)]})]).to_csv(C5.PRED_DIR / f"nb_pred_{m}_{s}.csv.gz", index=False, compression="gzip")
    print(s, len(feats), "features | XGB CV AUC %.4f" % rs.best_score_, "| LR CV AUC %.4f" % gs.best_score_)
""")
code("""
# Ladder table: metrics at 0.5 and at the cost-tuned cut-off chosen on training out-of-fold predictions (cost ratio 5:1)
rows, thr = [], {}
for (m, s), p in proba.items():
    bt = ev.best_thresholds(ev.threshold_sweep(ytr, oof[(m, s)])).set_index("cost_ratio_fn_to_fp"); thr[(m, s)] = float(bt.loc[5, "threshold"])
    for lab, t in (("0.5", 0.5), ("cost-tuned", thr[(m, s)])):
        mm = ev.metrics(yte, p, t); c = {k: mm[k] for k in ("tn", "fp", "fn", "tp")}
        rows.append({"model": m, "step": s, "cutoff": lab, "threshold": t, **{k: mm[k] for k in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "flagged_rate")}, "cost_per_1000": ev.expected_cost(c, 5)})
ladder = pd.DataFrame(rows); ladder[ladder.cutoff == "cost-tuned"]
""")
md("## 4. Is the gain real? District bootstrap, and leave-one-block-out")
code("""
# Step-over-previous and B4-over-B0 ROC-AUC gains with intervals from re-sampling the 29 hold-out districts 1,000 times
S = list(C5.STEP_NAMES); gains = []
for m in ("xgb", "logreg"):
    for a, b in [(S[i - 1], S[i]) for i in range(1, len(S))] + [(S[0], S[-1])]:
        gains.append({"model": m, "comparison": f"{b} vs {a}", "from": a, "to": b, **ev.cluster_bootstrap_auc_diff(yte, proba[(m, a)], proba[(m, b)], gte)})
gains = pd.DataFrame(gains); display(gains[["model", "comparison", "diff_point", "ci_low", "ci_high", "share_positive"]])
display(Image(P5.ladder_plot(ladder, gains, {"xgb": "XGBoost", "logreg": "Logistic regression"}))); display(Image(P5.gain_plot(gains, "xgb", "XGBoost")))
""")
code("""
# Leave-one-block-out from B4 (XGBoost with the B4 settings, no re-search): each block's unique contribution
full = {k: v for k, v in best[("xgb", "B4")].items()}
lobo = []
for b in C5.BLOCK_ORDER:
    feats = [f for f in steps["B4"] if f not in set(blocks[b])]
    p = M.build_xgb().set_params(**full).fit(X(tr, feats), ytr).predict_proba(X(te, feats))[:, 1]
    bs = ev.cluster_bootstrap_auc_diff(yte, p, proba[("xgb", "B4")], gte)
    lobo.append({"block_removed": b, "holdout_roc_auc": ev.metrics(yte, p)["roc_auc"], "auc_loss_vs_B4": bs["diff_point"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"]})
pd.DataFrame(lobo)
""")
md("## 5. Three-way comparison: initial model on initial data (CV), initial model zero-shot on the hold-out, retrained enriched model on the hold-out")
code("""
# Setting 1 uses B0 out-of-fold predictions on the 109 training districts; settings 2 and 3 are B0 and B4 on the 29 hold-out districts
rows = []
for m in ("xgb", "logreg"):
    for lab, t in (("0.5", 0.5), ("cost-tuned", thr[(m, "B0")])):
        mm = ev.metrics(ytr, oof[(m, "B0")], t); rows.append({"model": m, "setting": "1 initial/initial (CV)", "cutoff": lab, **{k: mm[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}})
    for lab in ("0.5", "cost-tuned"):
        for name, s in (("2 initial/new (zero-shot)", "B0"), ("3 retrained enriched", "B4")):
            r = ladder[(ladder.model == m) & (ladder.step == s) & (ladder.cutoff == lab)].iloc[0]
            rows.append({"model": m, "setting": name, "cutoff": lab, **{k: r[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}})
pd.DataFrame(rows)
""")
md("## 6. Drift between places: KS, chi-square with Cramer's V, PSI; calibration as the concept-drift check")
code("""
# Effect sizes for every feature between training and hold-out districts; density plots for the largest PSI; calibration of B4
feats = steps["B4"]
numeric = [f for f in feats if f not in C5.BINARY_FEATURES and f not in C5.ORDINAL_AS_CATEGORICAL]; categorical = [f for f in feats if f not in numeric]
drift = D.psi_table(tr, te, feats, C5.PSI_BINS, C5.PSI_BANDS).merge(pd.concat([D.ks_table(tr, te, numeric), D.chi2_table(tr, te, categorical)]), on="feature", how="left")
display(drift.head(12)); print(drift.psi_band.value_counts().to_dict())
display(Image(P5.single_feature_drift_plot(tr, te, "v_n_govt_schools", float(drift.set_index("feature").loc["v_n_govt_schools", "psi"]), "Government schools in the child's village")))
display(Image(P5.drift_density_plots(tr, te, list(drift.feature.head(6)), dict(zip(drift.feature, drift.psi)))))
t_oof, t_ho = D.calibration_table(ytr, oof[("xgb", "B4")]), D.calibration_table(yte, proba[("xgb", "B4")])
display(Image(P5.calibration_plot(t_oof, t_ho, D.expected_calibration_error(ytr, oof[("xgb", "B4")]), D.expected_calibration_error(yte, proba[("xgb", "B4")]), "B4 calibration: training OOF vs hold-out")))
""")
md("## 7. What drives the predictions: importance by feature and by block, odds ratios of the new variables")
code("""
# XGBoost B4 split gain + hold-out permutation importance, summed by block and by side (demand vs supply)
from sklearn.inspection import permutation_importance
xgb4 = fitted[("xgb", "B4")]; pi = permutation_importance(xgb4, X(te, feats), yte, scoring="roc_auc", n_repeats=10, random_state=C.RANDOM_STATE, n_jobs=-1)
imp = pd.DataFrame({"feature": feats, "gain_share": xgb4.named_steps["clf"].feature_importances_, "perm_auc_drop": pi.importances_mean})
imp["block"] = imp.feature.map({f: b for b, fs in blocks.items() for f in fs}); imp["side"] = imp.block.map(lambda b: "supply" if b in C5.SUPPLY_BLOCKS else "demand")
display(imp.sort_values("gain_share", ascending=False).head(15))
blk = imp.groupby("block")[["gain_share", "perm_auc_drop"]].sum().reindex(C5.BLOCK_ORDER).reset_index(); blk["side"] = blk.block.map(lambda b: "supply" if b in C5.SUPPLY_BLOCKS else "demand"); blk["block_label"] = blk.block.map(C5.BLOCK_LABELS)
display(blk); display(imp.groupby("side")[["gain_share", "perm_auc_drop"]].sum())
display(Image(P5.block_importance_plot(blk)))
""")
code("""
# Logistic regression B4: standardised odds ratios for the new variables (median-imputed training data; v_n_schools_total left out as a sum of other counts)
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
lf = [f for f in feats if f not in C5.COLLINEAR_FOR_LOGIT]
Xs = pd.DataFrame(StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X(tr, lf))), columns=lf)
res = sm.Logit(ytr, sm.add_constant(Xs)).fit(disp=0, maxiter=300); ci = np.exp(res.conf_int().iloc[1:])
ors = pd.DataFrame({"feature": lf, "odds_ratio_per_sd": np.exp(res.params.values[1:]), "ci_low": ci.iloc[:, 0].values, "ci_high": ci.iloc[:, 1].values, "p": res.pvalues.values[1:]})
ors["new"] = ~ors.feature.isin(C5.CORE_FEATURES); print("pseudo-R2 B4:", round(res.prsquared, 3))
ors[ors.new].reindex(ors[ors.new].odds_ratio_per_sd.sub(1).abs().sort_values(ascending=False).index).head(12)
""")
md("## 8. Fairness re-audit: B0 against B4 at the cost-tuned cut-offs")
code("""
# Same six attributes as Milestone 4 (poverty = assets_n <= 2), district-bootstrap intervals; the disability and urban questions
A = {k: te[k].to_numpy() for k in ("female", "urban", "any_disability", "bform")}; A["poor"] = (te.assets_n <= 2).astype(int).to_numpy(); A["province"] = te.province.to_numpy()
specs = {k: {"values": A[k], "priv": s["priv"], "unpriv": s["unpriv"], "label": s["label"], "priv_name": s["names"][s["priv"]], "unpriv_name": s["names"][s["unpriv"]]} for k, s in C5.PROTECTED.items()}
for prov in sorted(set(A["province"]) - {"Punjab", "Islamabad Capital Territory"}):
    specs[f"province:{prov}"] = {"values": A["province"], "priv": "Punjab", "unpriv": prov, "label": f"Province: {prov} vs Punjab", "priv_name": "Punjab", "unpriv_name": prov}
aud = []
for s in ("B0", "B4"):
    a = F.audit(yte, (proba[("xgb", s)] >= thr[("xgb", s)]).astype(int), specs, clusters=gte, n_boot=1000); a.insert(0, "step", s); aud.append(a)
aud = pd.concat(aud, ignore_index=True)
display(aud[["step", "label", "tpr_priv", "tpr_unpriv", "eopp_gap", "eopp_gap_ci_low", "eopp_gap_ci_high", "di_ratio", "di_within_band", "eodds_diff"]])
display(Image(P5.fairness_b0_b4(aud, "eopp_gap", 0.0, "Equal-opportunity gap", "m5_fig8_fairness_eopp")))
""")
code("""
# Does the school disability facility play a role? Recall for children with / without a disability by facility presence in their area
dis = te.any_disability.to_numpy() == 1; fac = te.s_any_disability_facility
rows = []
for s in ("B0", "B4"):
    yhat = (proba[("xgb", s)] >= thr[("xgb", s)]).astype(int)
    for lab, msk in (("facility=1", fac.eq(1).to_numpy()), ("facility=0", fac.eq(0).to_numpy())):
        for grp, gm in (("disability", dis), ("no disability", ~dis)):
            mm = msk & gm; k = ev.metrics_from_counts(ev.confusion(yte[mm], yhat[mm])); rows.append({"step": s, "facility": lab, "group": grp, "n": int(mm.sum()), "tpr": k["recall"], "fpr": 1 - k["specificity"]})
pd.DataFrame(rows)
""")
md("## 9. Export and environment")
code("""
# Notebook copies of the main tables (the pipeline's authoritative versions are m5_t*.csv in outputs_m5/tables)
ladder.to_csv(C5.TABLES_DIR / "nb_m5_ladder.csv", index=False); gains.to_csv(C5.TABLES_DIR / "nb_m5_gains.csv", index=False); aud.to_csv(C5.TABLES_DIR / "nb_m5_fairness.csv", index=False)
import sklearn, xgboost, platform
print("python", platform.python_version(), "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__, "| xgboost", xgboost.__version__)
""")

nb.cells = cells
out = Path(__file__).resolve().parents[1] / "Milestone05_EnrichedData.ipynb"; nbf.write(nb, out); print("wrote", out, len(cells), "cells")
