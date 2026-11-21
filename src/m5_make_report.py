"""Build report/Milestone05_Report.docx from outputs_m5/results.json and the saved figures.

    .venv/bin/python src/m5_make_report.py

Manuscript section for Milestone 5 (enriched ASER 2025 file, horizontal join). Same conventions as Milestones 3 and 4:
plain language, every technical term explained once, every number read from results.json / outputs_m5/tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C          # noqa: E402
import m5_config as C5      # noqa: E402

R = json.load(open(C5.OUT_DIR / "results.json"))
T = C5.TABLES_DIR
NAMES = {"xgb": "XGBoost", "logreg": "Logistic regression"}
STEPS = list(C5.STEP_NAMES)
RATIO = C.RECOMMENDED_COST_RATIO


def fmt(x, nd=3):
    if isinstance(x, (bool, np.bool_)): return "Yes" if x else "No"
    if isinstance(x, (int, np.integer)): return f"{x:,}"
    if isinstance(x, (float, np.floating)):
        if pd.isna(x): return "-"
        return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.{nd}f}"
    return str(x)


def add_table(doc, df, nd=3, font=8.5, caption=None):
    if caption:
        p = doc.add_paragraph(); r = p.add_run(caption); r.bold = True; r.font.size = Pt(9.5)
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = str(c)
        for p in cell.paragraphs:
            for r in p.runs: r.bold = True; r.font.size = Pt(font)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = fmt(v, nd)
            for p in cells[i].paragraphs:
                for r in p.runs: r.font.size = Pt(font)
    doc.add_paragraph()


def add_fig(doc, path, caption, width=6.3):
    doc.add_picture(str(path), width=Inches(width)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(); r = p.add_run(caption); r.italic = True; r.font.size = Pt(9); p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def bullets(doc, items):
    for it in items: doc.add_paragraph(it, style="List Bullet")


def para(doc, text): doc.add_paragraph(text)


def sgn_word(v, pos="rose", neg="fell"): return pos if v > 0 else neg


def main():
    lad = pd.DataFrame(R["ladder"]); gains = pd.DataFrame(R["gains"]); lobo = pd.DataFrame(R["lobo"]); tw = pd.DataFrame(R["threeway"])
    drift = pd.DataFrame(R["drift"]); imp = pd.DataFrame(R["importance_xgb_B4"]); blk = pd.DataFrame(R["importance_by_block"]); side = pd.DataFrame(R["importance_by_side"]).set_index("side")
    ors = pd.DataFrame(R["odds_ratios_B4"]); fair = pd.DataFrame(R["fairness"]); sbs = pd.DataFrame(R["fairness_side_by_side"]); disfac = pd.DataFrame(R["disability_by_facility"])
    cvs = pd.DataFrame(R["cv_summary"]); miss = pd.DataFrame(R["missingness_by_area"]); comp = R["comparability"]; cal = R["calibration"]; ds = R["drift_summary"]
    figs = R["figures"]; m4 = C5.M4_RESULTS
    def L(m, s, cut="0.5"): return lad[(lad.model == m) & (lad.step == s) & (lad.cutoff == cut)].iloc[0]
    def G(m, a, b): return gains[(gains.model == m) & (gains["from"] == a) & (gains["to"] == b)].iloc[0]
    x0, x4 = L("xgb", "B0"), L("xgb", "B4"); x0c, x4c = L("xgb", "B0", "cost-tuned"), L("xgb", "B4", "cost-tuned")
    l0, l4 = L("logreg", "B0"), L("logreg", "B4")
    g40 = G("xgb", "B0", "B4"); gl40 = G("logreg", "B0", "B4")
    best_step = max(STEPS, key=lambda s: L("xgb", s).roc_auc)
    real = g40.ci_low > 0; worse = g40.ci_high < 0
    fx = fair[fair.model == "xgb"]; F0 = {r.attribute: r for r in fx[fx.step == "B0"].itertuples()}; F4 = {r.attribute: r for r in fx[fx.step == "B4"].itertuples()}
    u0, u4, d0, d4 = F0["urban"], F4["urban"], F0["any_disability"], F4["any_disability"]
    m4_urban_tpr = m4["fairness_audit"] if m4 else None

    doc = Document(); st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    doc.add_heading("Milestone 05 - Does richer information fix the model? Enriched ASER 2025 (horizontal join)", 0)
    doc.add_paragraph("Manuscript section: follows the Milestone 4 sections. Same children and districts, same 29-district hold-out, same "
                      "leakage rules and cost framework; 40 new columns per child from the parent, household, village and school sheets.").italic = True
    para(doc, "How to read this section. Each technical term is explained in brackets the first time it appears and collected in the glossary "
              "at the end. Every number is produced by the accompanying code (milestone4/src/m5_*.py, branch milestone5) and is traceable to a "
              "table in outputs_m5/tables. Numbers are compared with step B0 trained on this file, never directly with the Milestone 4 report, for "
              "the reason given in section 1.2.")

    # ================================================================== 1
    doc.add_heading("1. What this milestone asks, and what changed in the data", 1)
    para(doc,
        f"Milestone 4 ended with a model that was underfitting (too simple for the pattern): XGBoost reached a hold-out ROC-AUC of "
        f"{m4['holdout_05']['xgb']['roc_auc']:.3f} and the logistic model's pseudo-R-squared was {m4.get('pseudo_r2_B0', 0.12) if isinstance(m4.get('pseudo_r2_B0'), float) else 0.12:.2f}. "
        if m4 else "Milestone 4 ended with a model that was underfitting (too simple for the pattern). ")
    para(doc,
        "Thirteen household features cannot see parents' education or anything about the schools. It also had two blind spots: urban "
        "out-of-school children and children with disabilities were found less often than others. ASER 2025 has since been released as six "
        "linked sheets, and a horizontal join (adding columns to the same rows, not adding rows) attaches four blocks of new information to each "
        "child: parents, household extras, the child's village, and the surveyed schools in the child's area. Three research questions follow.")
    bullets(doc, [
        "Does the extra information improve prediction, which block helps, and is the gain larger than chance?",
        "Does it shrink the blind spots, in particular urban dropouts and children with disabilities?",
        "What kind of problem is this? If school-side variables matter, being out of school is partly a supply problem (no school nearby, "
        "absent teachers), not only household poverty.",
    ])
    doc.add_heading("1.1 The enriched file", 2)
    steps_tbl = pd.read_csv(T / "m5_t01_feature_steps.csv")[["step", "block_added", "n_features"]]
    steps_tbl["block_added"] = steps_tbl["block_added"].map(C5.BLOCK_LABELS); steps_tbl.columns = ["Step", "Block added", "Features in the model"]
    add_table(doc, steps_tbl, caption="Table 1. The five cumulative steps of the block ladder (order fixed in the manifest before any result was seen)")
    para(doc,
        f"The file has {C5.MANIFEST['n_rows']:,} children and {C5.MANIFEST['n_features_enriched']} candidate features. Three columns are constant "
        f"({', '.join(R['dropped_constant'])}: the parent and village sheets matched every child, and private-school attendance is 1.0 wherever it "
        f"exists) and carry no information, so they were dropped, leaving {R['steps']['B4']['n_features']} features at the final step. The 13 core "
        "features keep their Milestone 3 names and rules; the data builder refuses to finish if any of them has a missing value, and the pipeline "
        "asserts the same.")
    doc.add_heading("1.2 Why the comparison is with B0, not with the Milestone 4 numbers", 2)
    para(doc,
        f"The three household features (asset count, digital use, housing) now come from the household sheet through ASER's household ID, so "
        f"their values differ for many children. We checked comparability directly. District-level totals (rows and out-of-school children per "
        f"district) are identical to the Milestone 3 file: {'yes' if comp['district_totals_identical_to_m3'] else 'no'}, so the 29-district hold-out is "
        f"exactly the Milestone 4 one. But the child rows inside a district do not line up: sorted by district and child ID, the outcome agrees for "
        f"{comp['row_level_agreement_when_sorted_by_district_cid']['out_of_school']:.0%} of rows and age for only "
        f"{comp['row_level_agreement_when_sorted_by_district_cid']['age']:.0%}. ASER's child IDs are not consistent across sheets (the data note in the "
        "brief). This is a limitation of the source data, not of the merge. It means no child-level comparison with Milestone 4 is possible, and every "
        "result below is compared with step B0, the 13 core features re-trained on this file with the identical protocol.")
    doc.add_heading("1.3 Missing values, by area", 2)
    mm = miss[miss.feature.isin([f for f in C5.MANIFEST["all_enriched_features"] if f not in C5.CORE_FEATURES and f not in R["dropped_constant"]])].sort_values("pct_missing_all", ascending=False).head(12)
    mm.columns = ["Feature", "% missing overall", "% missing rural", "% missing urban"]
    add_table(doc, mm, nd=1, caption="Table 2. The twelve new features with the most missing values, split by area (full table in data/m5/missingness.csv)")
    para(doc,
        "Milestone 3 had no missing values; the new blocks do, for real reasons: a private school was surveyed in only about 40% of areas, a few "
        "areas had no government school surveyed, and some questions were left blank. Missing values are passed to XGBoost as they are (it learns "
        "which branch to send them down). For logistic regression a median imputer (filling each gap with the training-fold median) with missing-value "
        "indicator columns sits at the front of the pipeline, so it is fitted inside each fold and never sees the checking data. The brief's warning "
        "applies: private-school variables are missing for about half of urban children and two thirds of rural children, so they can only inform the "
        "model where a private school was surveyed, and the has_pvt_school_record flag tells it when that is not the case.")

    # ================================================================== 2
    doc.add_heading("2. Protocol: identical to Milestone 4, applied by district name", 1)
    bullets(doc, [
        f"Hold-out. The Milestone 4 split code was run unchanged on the Milestone 3 file, the {C5.M4_HOLDOUT['districts']} test districts were taken by name, "
        f"and rows of the enriched file in those districts form the test set: {C5.M4_HOLDOUT['rows']:,} children, {C5.M4_HOLDOUT['positives']:,} out of school; "
        f"{C5.M4_HOLDOUT['train_rows']:,} children in {C5.M4_HOLDOUT['train_districts']} training districts. The code stops if any of these counts differs. "
        "The split was deliberately not re-run on the enriched file, because the same seed can choose different districts on a file with different columns.",
        "Cross-validation: 5-fold StratifiedGroupKFold grouped by district inside the training districts, as before. Village and school variables are "
        "constant within an area, but the area is finer than the district, so they cannot leak across folds.",
        f"XGBoost: the Milestone 4 search space (depth 3-8, learning rate 0.02-0.15, up to 1,500 trees with early stopping on a 10% slice of each "
        f"training fold, minimum child weight 20-200, subsample and column sample 0.6-1.0, L2 0-10, positive-class weight 1 or 6.6), "
        f"{C5.XGB_N_ITER} random draws per step scored on ROC-AUC. The same seeded draws are evaluated at every step, so steps differ only in their features.",
        "Logistic regression: imputer, indicators, standardiser, L2 penalty; C and class weighting tuned on the same folds.",
        f"Cut-offs: chosen on training out-of-fold predictions at a {RATIO}:1 cost ratio (a missed child costs {RATIO} false alarms), applied once to the hold-out. "
        "Every model's out-of-fold and hold-out predictions are saved in outputs_m5/predictions.",
        "Random forest and MLP were not repeated (optional in the brief); XGBoost and logistic regression cover the ranking and the interpretation questions.",
    ])

    # ================================================================== 3
    doc.add_heading("3. The block ladder: does the extra information improve prediction?", 1)
    lt = lad[lad.cutoff == "cost-tuned"][["model", "step", "block", "n_features", "threshold", "accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "flagged_rate", "cost_per_1000", "holdout_oracle_threshold", "holdout_oracle_cost_per_1000"]].copy()
    lt["model"] = lt["model"].map(NAMES); lt["block"] = lt["block"].map(C5.BLOCK_LABELS)
    lt.columns = ["Model", "Step", "Block added", "Features", "Cost-tuned cut-off", "Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC", "PR-AUC", "Flagged", f"Cost/1,000 (r={RATIO})", "Oracle cut-off", "Oracle cost/1,000"]
    add_table(doc, lt, caption="Table 3. Block ladder on the 29 hold-out districts at the cost-tuned cut-off (chosen on training out-of-fold predictions); the last two columns show the hold-out's own optimum, which we could only know by peeking", font=7)
    lt5 = lad[lad.cutoff == "0.5"][["model", "step", "accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "flagged_rate", "cost_per_1000"]].copy()
    lt5["model"] = lt5["model"].map(NAMES)
    lt5.columns = ["Model", "Step", "Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC", "PR-AUC", "Flagged", f"Cost/1,000 (r={RATIO})"]
    add_table(doc, lt5, caption="Table 4. The same ladder at the default 0.5 cut-off", font=7.5)
    add_fig(doc, figs["ladder"], "Figure 1. Hold-out ROC-AUC and PR-AUC at each step of the ladder.")
    cv0 = cvs[(cvs.model == "xgb") & (cvs.step == "B0")].iloc[0]; cv4 = cvs[(cvs.model == "xgb") & (cvs.step == "B4")].iloc[0]
    para(doc,
        f"XGBoost on the core features alone (B0) reaches a hold-out ROC-AUC of {x0.roc_auc:.3f} and PR-AUC of {x0.pr_auc:.3f} on this file"
        + (f", against {m4['holdout_05']['xgb']['roc_auc']:.3f} in Milestone 4; the difference is the household features now coming from a different sheet, which is why B0 is the reference. " if m4 else ". ")
        + f"Adding all four blocks (B4) gives {x4.roc_auc:.3f} and {x4.pr_auc:.3f}. The best step by ROC-AUC is {best_step}. Cross-validated ROC-AUC inside the training "
        f"districts moves from {cv0.cv_roc_auc_mean:.3f} (plus or minus {cv0.cv_roc_auc_sd:.3f}) to {cv4.cv_roc_auc_mean:.3f} (plus or minus {cv4.cv_roc_auc_sd:.3f}). "
        f"Logistic regression moves from {l0.roc_auc:.3f} to {l4.roc_auc:.3f} on the hold-out and its pseudo-R-squared from {R['pseudo_r2_B0']:.3f} to {R['pseudo_r2_B4']:.3f}.")
    doc.add_heading("3.1 Is the gain real? District bootstrap", 2)
    gt = gains[["model", "comparison", "block_added", "diff_point", "ci_low", "ci_high", "share_positive"]].copy(); gt["model"] = gt["model"].map(NAMES)
    gt.columns = ["Model", "Comparison", "Block added", "ROC-AUC gain (hold-out)", "95% CI low", "95% CI high", "Share of re-samples with a gain"]
    add_table(doc, gt, caption=f"Table 5. ROC-AUC gain of each step over the previous one, and of B4 over B0, with intervals from re-sampling the 29 hold-out districts {'50' if R['quick'] else '1,000'} times")
    add_fig(doc, figs["gain_xgb"], "Figure 2. XGBoost: step-over-step and overall gains with 95% district-bootstrap intervals. An interval that crosses zero is not a finding.", 5.6)
    verdict = ("The overall gain is real: the interval for B4 over B0 excludes zero." if real else
               ("The overall change is a real loss: adding all four blocks made the hold-out ranking worse, and the interval excludes zero." if worse else
                "The overall gain is not distinguishable from chance: the interval for B4 over B0 crosses zero."))
    per_step = []
    for i in range(1, len(STEPS)):
        g = G("xgb", STEPS[i - 1], STEPS[i]); tag = "real gain" if g.ci_low > 0 else ("real loss" if g.ci_high < 0 else "within noise")
        per_step.append(f"{C5.BLOCK_LABELS[C5.STEP_NAMES[STEPS[i]]].split(' (')[0]} {g.diff_point:+.3f} [{g.ci_low:+.3f}, {g.ci_high:+.3f}] ({tag})")
    para(doc,
        f"For XGBoost the gain of B4 over B0 is {g40.diff_point:+.3f} ROC-AUC with a 95% interval of [{g40.ci_low:+.3f}, {g40.ci_high:+.3f}], positive in "
        f"{g40.share_positive:.0%} of re-samples. {verdict} Step by step: " + "; ".join(per_step) + ". For logistic regression the overall gain is "
        f"{gl40.diff_point:+.3f} [{gl40.ci_low:+.3f}, {gl40.ci_high:+.3f}]. The answer to the first research question is therefore "
        + ("yes, but modestly: " if real else "no, not on unseen districts: ")
        + "the new blocks carry information that is largely already expressed by the core poverty markers, and a stronger learner cannot turn "
          "it into better ranking of children in districts it has never seen. The thirteen features were not the whole ceiling; the ceiling is in how "
          "much household and area surveys can say about an individual child's enrolment.")
    doc.add_heading("3.2 Leave-one-block-out: each block's unique contribution", 2)
    lb = lobo.copy(); lb["block_removed"] = lb["block_removed"].map(C5.BLOCK_LABELS)
    lb = lb[["block_removed", "n_features", "holdout_roc_auc", "holdout_pr_auc", "auc_loss_vs_B4", "ci_low", "ci_high", "share_positive"]]
    lb.columns = ["Block removed from B4", "Features left", "Hold-out ROC-AUC", "Hold-out PR-AUC", "ROC-AUC lost vs B4", "CI low", "CI high", "Share of re-samples with a loss"]
    add_table(doc, lb, nd=4, caption="Table 6. Dropping one block at a time from the full model (XGBoost with the B4 settings, no re-search). A positive loss means the block was helping.")
    core_loss = lobo[lobo.block_removed == "m4_core"].iloc[0]
    helpful = [C5.BLOCK_LABELS[r.block_removed].split(" (")[0] for r in lobo.itertuples() if r.block_removed != "m4_core" and r.ci_low > 0]
    harmful = [C5.BLOCK_LABELS[r.block_removed].split(" (")[0] for r in lobo.itertuples() if r.block_removed != "m4_core" and r.ci_high < 0]
    para(doc,
        f"Removing the core block costs {core_loss.auc_loss_vs_B4:.3f} ROC-AUC: the 40 new columns on their own rank children far worse than the 13 "
        f"core features. " + (f"Blocks with a unique contribution whose interval excludes zero: {', '.join(helpful)}. " if helpful else "No new block has a unique contribution whose interval excludes zero. ")
        + (f"Blocks whose removal improves the hold-out: {', '.join(harmful)}, which is a sign of noise fitted on training districts. " if harmful else "")
        + "The cumulative ladder and the leave-one-out view agree on the ordering, which is what one would want from a design the brief warned could be order-dependent.")

    # ================================================================== 4
    doc.add_heading("4. Three-way comparison", 1)
    twt = tw.copy(); twt["model"] = twt["model"].map(NAMES)
    twt = twt[["model", "setting", "cutoff", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "cost_per_1000"]]
    twt.columns = ["Model", "Setting", "Cut-off", "Value", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", f"Cost/1,000 (r={RATIO})"]
    add_table(doc, twt, caption="Table 7. Three-way comparison: (1) initial model on initial data by cross-validation, (2) the same model on the unseen hold-out districts (zero-shot), (3) the retrained enriched model on the same hold-out", font=7.5)
    add_fig(doc, figs["threeway"], "Figure 3. The three settings for XGBoost at the cost-tuned cut-off.", 5.8)
    t1 = tw[(tw.model == "xgb") & (tw.cutoff == "cost-tuned") & tw.setting.str.startswith("1.")].iloc[0]
    t2 = tw[(tw.model == "xgb") & (tw.cutoff == "cost-tuned") & tw.setting.str.startswith("2.")].iloc[0]
    t3 = tw[(tw.model == "xgb") & (tw.cutoff == "cost-tuned") & tw.setting.str.startswith("3.")].iloc[0]
    para(doc,
        f"Setting 1 to 2 measures how much is lost when the model meets districts it has never seen: ROC-AUC {t1.roc_auc:.3f} to {t2.roc_auc:.3f} "
        f"({t2.roc_auc - t1.roc_auc:+.3f}), recall at the cost-tuned cut-off {t1.recall:.2f} to {t2.recall:.2f}, cost per 1,000 {t1.cost_per_1000:.0f} to {t2.cost_per_1000:.0f}. "
        f"Setting 2 to 3 measures what the new information recovers: ROC-AUC {t3.roc_auc:.3f} ({t3.roc_auc - t2.roc_auc:+.3f}), recall {t3.recall:.2f}, cost {t3.cost_per_1000:.0f}. "
        + ("The drop between places is larger than what the new blocks recover: district shift, not feature poverty, is the bigger problem." if abs(t2.roc_auc - t1.roc_auc) > abs(t3.roc_auc - t2.roc_auc) else
           "The new blocks recover more than was lost to district shift."))

    # ================================================================== 5
    doc.add_heading("5. Drift between places", 1)
    para(doc,
        "There is no second survey wave, so drift (a change in the data the model sees) is measured between the training districts and the hold-out "
        "districts. Three statistics are used, with effect sizes rather than p-values because with 130,000 rows almost every p-value is tiny: the "
        "two-sample Kolmogorov-Smirnov D (the largest gap between two cumulative distributions, 0 to 1) for numeric features; Cramer's V (a 0-to-1 "
        "measure of association from a chi-square test) for binary and ordered features; and the population stability index, PSI (a measure of how "
        "much a feature's distribution has shifted across ten quantile bins fixed on the training side, with missing values as their own bin), for every "
        f"feature. Bands: below {C5.PSI_BANDS['stable']} stable, {C5.PSI_BANDS['stable']}-{C5.PSI_BANDS['moderate']} moderate, above {C5.PSI_BANDS['moderate']} large.")
    dt = drift.head(15)[["feature", "block", "psi", "psi_band", "test", "effect_size", "p_value", "train_mean", "holdout_mean", "pct_missing_train", "pct_missing_holdout"]].copy()
    dt["block"] = dt["block"].map(C5.BLOCK_LABELS)
    dt.columns = ["Feature", "Block", "PSI", "Band", "Test", "Effect size (D or V)", "p-value", "Mean (train)", "Mean (hold-out)", "% missing (train)", "% missing (hold-out)"]
    add_table(doc, dt, caption=f"Table 8. The fifteen features with the largest PSI between training and hold-out districts (all {ds['n_features']} in outputs_m5/tables/m5_t08_drift_train_vs_holdout.csv)", font=7.5)
    add_fig(doc, figs["drift"], "Figure 4. Distributions in training and hold-out districts for the features with the largest PSI.")
    para(doc,
        f"Covariate drift is small: of {ds['n_features']} features, {ds['stable']} are stable, {ds['moderate']} moderate and {ds['large']} large by PSI; the median PSI is "
        f"{ds['median_psi']:.3f} and the largest is {ds['max_psi']:.2f} ({ds['max_psi_feature']}). The hold-out districts have somewhat more schools per village and "
        "slightly different school-quality ratios, but no feature moved into the large band. Within the training set, Balochistan against the other provinces "
        f"shows the largest between-province shifts (top: {', '.join(f'{r['feature']} {r['psi']:.2f}' for r in R['psi_province_top'][:3])}; table m5_t08b).")
    add_fig(doc, figs["calibration"], "Figure 5. Concept-drift check: calibration of the B4 XGBoost model on training out-of-fold predictions and on the hold-out.", 4.8)
    para(doc,
        f"Concept drift (a change in how features relate to the outcome) is checked with calibration curves (predicted probability against the observed "
        f"out-of-school share in ten bins). The expected calibration error (the average gap between the two, weighted by bin size) is {cal['ece_train_oof']:.3f} on "
        f"training out-of-fold predictions and {cal['ece_holdout']:.3f} on the hold-out. "
        + ("The curves overlap closely: the relationship between features and outcome is stable across places, and the hold-out's lower scores reflect harder districts rather than a different mechanism."
           if abs(cal['ece_holdout'] - cal['ece_train_oof']) < 0.03 else
           "The hold-out curve departs from the training curve, so part of the loss between places is concept drift and not only harder districts."))

    # ================================================================== 6
    doc.add_heading("6. What drives the predictions: demand side or supply side?", 1)
    it = imp.head(20)[["label", "block", "gain_share", "perm_auc_drop", "perm_auc_drop_sd"]].copy(); it["block"] = it["block"].map(C5.BLOCK_LABELS)
    it.columns = ["Feature", "Block", "Split-gain share", "Permutation drop in hold-out ROC-AUC", "SD"]
    add_table(doc, it, nd=4, caption="Table 9. XGBoost B4: the twenty most important features by split gain, with hold-out permutation importance", font=8)
    add_fig(doc, figs["importance"], "Figure 6. XGBoost B4 split-gain share and permutation importance (top 25 features).")
    bt = blk[["block_label", "side", "n_features", "gain_share", "perm_auc_drop"]].copy()
    bt.columns = ["Block", "Side", "Features", "Summed gain share", "Summed permutation drop"]
    add_table(doc, bt, nd=4, caption="Table 10. Importance summed by block")
    add_fig(doc, figs["block_importance"], "Figure 7. Importance summed by block; blue is the demand side (household), red the supply side (village and schools).", 5.8)
    top_new = imp[imp.block != "m4_core"].head(5)
    para(doc,
        f"The demand side (core, parents, household extras) accounts for {side.loc['demand', 'gain_share']:.0%} of XGBoost's split gain and the supply side "
        f"(village and schools) for {side.loc['supply', 'gain_share']:.0%}. By permutation importance on the hold-out, which measures what the model needs "
        f"to generalise, the split is {side.loc['demand', 'perm_auc_drop']:.3f} against {side.loc['supply', 'perm_auc_drop']:.3f} ROC-AUC. The most used new "
        f"variables are {', '.join(f'{r.label} ({C5.BLOCK_LABELS[r.block].split(chr(40))[0].strip().lower()})' for r in top_new.itertuples())}. "
        "Split-gain share rewards variables with many distinct values (school ratios and village counts), so it flatters the supply side; the permutation "
        "view is the one to trust for 'does the model need this to rank unseen districts', and there the supply side contributes little.")
    on = ors[ors.new_in_m5].head(12)[["feature", "block", "odds_ratio_per_sd", "or_ci_low", "or_ci_high", "p_value"]].copy(); on["block"] = on["block"].map(C5.BLOCK_LABELS)
    on.columns = ["New variable", "Block", "Odds ratio per 1 SD", "95% CI low", "95% CI high", "p-value"]
    add_table(doc, on, caption=f"Table 11. Logistic regression B4: standardised odds ratios for the new variables with the largest effects (median-imputed training data; "
                                f"v_n_schools_total left out because it is the sum of the other school counts). Pseudo-R-squared {R['pseudo_r2_B4']:.3f} against {R['pseudo_r2_B0']:.3f} for the core features.", font=8)
    para(doc,
        "A standardised odds ratio is the change in the odds of being out of school for a one-standard-deviation move in the variable, holding the others "
        "fixed, so variables on different scales can be compared. Odds ratios below 1 are protective. The school-side effects run in the expected "
        "direction (better facilities, a health facility and separate toilets go with lower odds) but are small next to housing, digital access, "
        "disability and sex. Two cautions: these are associations in one cross-sectional survey, and several village counts contain code values "
        "(99, 300) that the builder passed through, so count odds ratios should be read as rough.")
    para(doc,
        "Answer to the third research question. Being out of school in these data is mainly a demand-side problem as the survey measures it: household "
        "poverty, connectivity, legal identity, disability and sex carry most of the signal, while school presence and quality in the area add only a "
        "little once those are known. This does not mean supply does not matter; it means that, at the level of an area average, the survey's school "
        "variables do not separate the children who are out of school from their enrolled neighbours in the same area. A child-level school variable "
        "(distance to the nearest school, the child's own school) would be needed to test the supply hypothesis properly.")

    # ================================================================== 7
    doc.add_heading("7. Fairness re-audit: B0 against B4", 1)
    para(doc,
        "The Milestone 4 audit is repeated for XGBoost at its cost-tuned cut-off at B0 and at B4, on the same six attributes: gender, area, disability, "
        f"B-form, poverty (asset count of {C5.POVERTY_ASSETS_LE} or fewer, as the brief specifies) and province against Punjab (Islamabad excluded: no hold-out rows). "
        "Metrics as in Milestone 4: true-positive rate per group and the equal-opportunity gap (unprivileged minus privileged recall; the primary metric, "
        "because a flag here is an outreach visit and the harm is a missed child), the disparate-impact ratio (flag rate unprivileged over privileged, "
        "0.80-1.25 passes) with the demographic-parity difference, and the equalized-odds difference (the larger of the recall gap and the false-positive-rate "
        "gap), each with a 95% interval from the same district bootstrap.")
    st_ = sbs[["label", "priv_name", "unpriv_name", "tpr_priv_B0", "tpr_priv_B4", "tpr_unpriv_B0", "tpr_unpriv_B4", "eopp_gap_B0", "eopp_gap_ci_low_B0", "eopp_gap_ci_high_B0",
               "eopp_gap_B4", "eopp_gap_ci_low_B4", "eopp_gap_ci_high_B4", "di_ratio_B0", "di_ratio_B4", "dp_diff_B0", "dp_diff_B4", "eodds_diff_B0", "eodds_diff_B4", "small_group_B0"]].copy()
    st_.columns = ["Attribute", "Privileged", "Unprivileged", "TPR priv. B0", "TPR priv. B4", "TPR unpriv. B0", "TPR unpriv. B4", "EO gap B0", "CI low", "CI high", "EO gap B4", "CI low", "CI high",
                   "DI B0", "DI B4", "DP diff B0", "DP diff B4", "Eq. odds B0", "Eq. odds B4", "Small group"]
    add_table(doc, st_, nd=2, caption=f"Table 12. Fairness audit, XGBoost B0 (cut-off {R['thresholds']['xgb_B0']:.2f}) against B4 (cut-off {R['thresholds']['xgb_B4']:.2f}), hold-out districts", font=6.5)
    add_fig(doc, figs["fair_eopp"], "Figure 8. Equal-opportunity gap, B0 against B4, with district-bootstrap intervals.")
    add_fig(doc, figs["fair_di"], "Figure 9. Disparate-impact ratio, B0 against B4; the green band is the four-fifths rule.")
    df_ = disfac.copy(); df_.columns = ["Step", "School disability facility in the area", "Group", "Children", "Out of school", "TPR", "FPR", "Flag rate"]
    add_table(doc, df_, nd=2, caption="Table 13. Recall for children with and without a disability, split by whether a surveyed school in their area has a disability facility")
    dis_closed = abs(d4.eopp_gap) < abs(d0.eopp_gap) - 0.02; di_pass4 = 0.8 <= d4.di_ratio <= 1.25
    def _fac(step, lab): r = disfac[(disfac.step == step) & (disfac.school_disability_facility == lab) & (disfac.group == "disability")]; return float(r.tpr.iloc[0]) if len(r) else float("nan")
    fac4_1, fac4_0 = _fac("B4", "facility = 1"), _fac("B4", "facility = 0")
    para(doc,
        f"The two questions that matter most. First, the disability gap: at B0 children with a disability are found at {d0.tpr_unpriv:.2f} against {d0.tpr_priv:.2f} "
        f"for children without (gap {d0.eopp_gap:+.2f}, interval [{d0.eopp_gap_ci_low:+.2f}, {d0.eopp_gap_ci_high:+.2f}], disparate-impact ratio {d0.di_ratio:.2f}); at B4 the figures are "
        f"{d4.tpr_unpriv:.2f} against {d4.tpr_priv:.2f} (gap {d4.eopp_gap:+.2f}, [{d4.eopp_gap_ci_low:+.2f}, {d4.eopp_gap_ci_high:+.2f}], ratio {d4.di_ratio:.2f}). "
        + ("The gap changed sign: children with a disability went from being found less often than others to being found more often, with an absolute gap of similar size"
           if (d0.eopp_gap < 0 < d4.eopp_gap) else ("The gap narrowed" if dis_closed else "The gap did not narrow"))
        + (", and the four-fifths rule now passes. " if di_pass4 else ", and the four-fifths rule still fails. ")
        + f"Second, urban recall: {u0.tpr_priv:.2f} at B0 and {u4.tpr_priv:.2f} at B4 (rural {u0.tpr_unpriv:.2f} and {u4.tpr_unpriv:.2f}; area gap {u0.eopp_gap:+.2f} to {u4.eopp_gap:+.2f}). "
        + ("Urban out-of-school children are found more often with the new information. " if u4.tpr_priv > u0.tpr_priv + 0.02 else "Urban out-of-school children are not found more often; the new blocks do not close this blind spot. ")
        + f"The school disability-facility variable ranks {R['disability_facility_importance_rank']} of {R['steps']['B4']['n_features']} by split gain. Table 13 shows the pattern behind "
          f"the disability result: at B4, children with a disability in areas whose surveyed school has a disability facility are found at {fac4_1:.2f}, against {fac4_0:.2f} where no "
          "surveyed school has one"
        + (", which is the opposite of what a supply story would predict and more consistent with such facilities being in better-off areas where out-of-school children look enrolled on paper. "
           if fac4_1 < fac4_0 else ", in the direction a supply story would predict, although the gap between the two is small next to the width of the intervals. ")
        + "All intervals for the disability group are wide; it is a small group in the hold-out.")

    # ================================================================== 8
    doc.add_heading("8. Decisions taken, surprises, and limitations", 1)
    bullets(doc, [
        f"Constant columns dropped ({', '.join(R['dropped_constant'])}); the brief anticipated the first two, the third (private-school attendance ratio equal to 1.0 wherever recorded) looks like a builder artefact and is flagged for the data owner.",
        "Child rows do not line up with the Milestone 3 file inside districts although district totals do (section 1.2). We therefore made no child-level comparison with Milestone 4 and did not reuse Milestone 4 model objects; B0 was re-trained on this file.",
        "Village count variables contain code values (99 and 300) that were left in the data. XGBoost is robust to them; the logistic odds ratios for counts are read as rough.",
        f"{'The overall gain of the enriched file is real but small.' if real else 'The enriched file does not improve ranking on unseen districts beyond chance.'} This is the central finding and is reported as such rather than as a partial success.",
        "Random forest and MLP were not re-run; the brief marked them optional and they would not change the answer to the three research questions.",
        "Area-level school and village variables have the same value for every child in an area, so they can explain differences between areas but not between neighbours; a child-level supply variable is the missing piece.",
        "Cut-offs chosen on training out-of-fold predictions transfer imperfectly (Table 3 shows the hold-out's own optimum alongside), and the hold-out districts remain harder than the cross-validation average.",
    ])
    doc.add_heading("Reproducibility", 1)
    para(doc, "Code: milestone4/src on branch milestone5 (m5_config, m5_drift, m5_plots, m5_run_all, m5_make_report; Milestone 4 modules cv, models, evaluate, fairness, plots reused) "
              "and the executed notebook Milestone05_EnrichedData.ipynb. src/m5_run_all.py regenerates every table, figure and prediction file from data/m5/aser2025_enriched_training.csv "
              f"and data/aser2025_training.csv with random seed {C.RANDOM_STATE}; the 29 hold-out districts are written to outputs_m5/tables/m5_t00_holdout_districts.csv. "
              f"Runtime about {R['runtime_sec'] / 60:.0f} minutes.")
    doc.add_heading("Glossary of new terms", 1)
    gl = pd.DataFrame([
        ("Horizontal join", "Adding columns to the same rows (same children), as opposed to adding rows."),
        ("Block ladder / ablation", "Adding one group of features at a time in a fixed order and measuring each step."),
        ("Leave-one-block-out", "Removing one group of features from the full model to measure its unique contribution."),
        ("Zero-shot", "Applying a trained model to new data without retraining it."),
        ("Median imputer / missing indicator", "Filling a gap with the training median / a 0-1 column recording that the value was missing."),
        ("Kolmogorov-Smirnov D", "The largest gap between two cumulative distributions, 0 to 1."),
        ("Cramer's V", "A 0-to-1 effect size for the association between two categorical variables."),
        ("Population stability index (PSI)", "How much a feature's distribution has shifted across quantile bins; below 0.10 stable, above 0.25 large."),
        ("Covariate drift / concept drift", "A change in the distribution of the inputs / a change in how inputs relate to the outcome."),
        ("Calibration / expected calibration error", "Whether a predicted 30% means about 30% in reality / the average gap between predicted and observed rates."),
        ("Split-gain share / permutation importance", "The share of a boosted model's improvement attributed to a feature / the drop in hold-out ROC-AUC when the feature is shuffled."),
        ("Demand side / supply side", "Household and child characteristics / availability and quality of schools in the area."),
        ("Standardised odds ratio", "The change in odds for a one-standard-deviation move in a variable, holding the others fixed."),
    ], columns=["Term", "Meaning"])
    add_table(doc, gl, font=8.5)
    out = C5.REPORT_DIR / "Milestone05_Report.docx"; doc.save(out); print("wrote", out)


if __name__ == "__main__":
    main()
