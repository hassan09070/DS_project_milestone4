"""Build report/Milestone05_Report.docx from outputs_m5/results.json and the saved figures.

    .venv/bin/python src/m5_data_checks.py      # once, if results.json has no "data_checks" block yet
    .venv/bin/python src/m5_make_report.py

Manuscript section for Milestone 5 (enriched ASER 2025 file, horizontal join). Same conventions as Milestones 3 and 4:
plain language, every technical term explained once, every number read from results.json / outputs_m5/tables. Wide tables are
split into two narrower tables so they stay readable on a portrait page.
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
if "data_checks" not in R:
    import m5_data_checks as DC
    R["data_checks"] = DC.main()
T = C5.TABLES_DIR
NAMES = {"xgb": "XGBoost", "logreg": "Logistic regression"}
STEPS = list(C5.STEP_NAMES)
RATIO = C.RECOMMENDED_COST_RATIO
SHORT_SETTING = {"1.": "1 Initial model, initial data (CV)", "2.": "2 Initial model, unseen districts (zero-shot)", "3.": "3 Retrained enriched model, same districts"}


def fmt(x, nd=3):
    if isinstance(x, (bool, np.bool_)): return "Yes" if x else "No"
    if isinstance(x, (int, np.integer)): return f"{x:,}"
    if isinstance(x, (float, np.floating)):
        if pd.isna(x): return "-"
        return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.{nd}f}"
    return str(x)


def add_table(doc, df, nd=3, font=8.5, caption=None):
    assert len(df.columns) <= 10, f"table too wide for a portrait page: {list(df.columns)}"
    if caption:
        p = doc.add_paragraph(); r = p.add_run(caption); r.bold = True; r.font.size = Pt(9.5)
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"; t.autofit = True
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


def ci(v, lo, hi, nd=2): return f"{v:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def main():
    lad = pd.DataFrame(R["ladder"]); gains = pd.DataFrame(R["gains"]); lobo = pd.DataFrame(R["lobo"]); tw = pd.DataFrame(R["threeway"])
    drift = pd.DataFrame(R["drift"]); imp = pd.DataFrame(R["importance_xgb_B4"]); blk = pd.DataFrame(R["importance_by_block"]); side = pd.DataFrame(R["importance_by_side"]).set_index("side")
    ors = pd.DataFrame(R["odds_ratios_B4"]); fair = pd.DataFrame(R["fairness"]); sbs = pd.DataFrame(R["fairness_side_by_side"]); disfac = pd.DataFrame(R["disability_by_facility"])
    cvs = pd.DataFrame(R["cv_summary"]); miss = pd.DataFrame(R["missingness_by_area"]); cal = R["calibration"]; ds = R["drift_summary"]
    figs = R["figures"]; m4 = C5.M4_RESULTS; DCK = R["data_checks"]; link = DCK["link_agreement_source_check"]
    setc = pd.DataFrame(DCK["set_comparison"]); sheets = pd.DataFrame(DCK["sheets"]); codes = pd.DataFrame(DCK["village_code_values"])
    def L(m, s, cut="0.5"): return lad[(lad.model == m) & (lad.step == s) & (lad.cutoff == cut)].iloc[0]
    def G(m, a, b): return gains[(gains.model == m) & (gains["from"] == a) & (gains["to"] == b)].iloc[0]
    x0, x4 = L("xgb", "B0"), L("xgb", "B4"); l0, l4 = L("logreg", "B0"), L("logreg", "B4")
    g40 = G("xgb", "B0", "B4"); gl40 = G("logreg", "B0", "B4"); glv = G("logreg", "B2", "B3")
    best_step = max(STEPS, key=lambda s: L("xgb", s).roc_auc)
    real = g40.ci_low > 0; worse = g40.ci_high < 0
    fx = fair[fair.model == "xgb"]; F0 = {r.attribute: r for r in fx[fx.step == "B0"].itertuples()}; F4 = {r.attribute: r for r in fx[fx.step == "B4"].itertuples()}
    u0, u4, d0, d4 = F0["urban"], F4["urban"], F0["any_disability"], F4["any_disability"]
    bal = sbs[sbs.label.str.contains("Balochistan")].iloc[0]
    dis_unreliable = (d0.eopp_gap_ci_low < 0 < d0.eopp_gap_ci_high) and (d4.eopp_gap_ci_low < 0 < d4.eopp_gap_ci_high)
    m4_auc = m4["holdout_05"]["xgb"]["roc_auc"] if m4 else None
    hh_tv = DCK["household_total_variation"]; n_code = DCK["children_with_any_village_code"]; share_code = DCK["share_children_with_any_village_code"]
    unchanged = [r.label for r in sbs.itertuples() if abs(r.eopp_gap_B4 - r.eopp_gap_B0) < 0.03]

    doc = Document(); st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    doc.add_heading("Milestone 05 - Does richer information fix the model? Enriched ASER 2025 (horizontal join)", 0)
    para(doc, "This section continues the Milestone 4 report. It keeps the same children and districts, the same 29-district hold-out, the same "
              "leakage rules and the same cost framework, and adds 40 columns per child from the parent, household, village and school sheets of ASER 2025.")
    para(doc, "How to read this section. Each technical term is explained in brackets the first time it appears and collected in the glossary "
              "at the end. Every number is produced by the accompanying code (milestone4/src/m5_*.py, branch milestone5) and is traceable to a "
              "table in outputs_m5/tables. Model results are compared with step B0 trained on this file, never directly with the Milestone 4 "
              "numbers, for the reason given in section 1.2.")

    # ================================================================== 1
    doc.add_heading("1. What this milestone asks, and what changed in the data", 1)
    para(doc,
        (f"Milestone 4 ended with a model that was underfitting (too simple for the pattern): XGBoost reached a hold-out ROC-AUC of {m4_auc:.3f} and the "
         f"logistic model's pseudo-R-squared was about 0.12. " if m4 else "Milestone 4 ended with a model that was underfitting (too simple for the pattern). ")
        + "Thirteen household features cannot see parents' education or anything about the schools. The model also had two blind spots: urban "
          "out-of-school children and children with disabilities were found less often than others. ASER 2025 has since been released as six "
          "linked sheets, and a horizontal join (adding columns to the same rows, not adding rows) attaches four blocks of new information to each "
          "child: parents, household extras, the child's village, and the surveyed schools in the child's area. Three research questions follow.")
    bullets(doc, [
        "Does the extra information improve prediction, which block helps, and is the gain larger than chance?",
        "Does it shrink the blind spots, in particular urban dropouts and children with disabilities?",
        "What kind of problem is this? If school-side variables matter, being out of school is partly a supply problem (no school nearby, "
        "absent teachers), not only household poverty.",
    ])

    doc.add_heading("1.1 Data ingestion: six sheets, one horizontal join", 2)
    sh = sheets[["sheet", "grain", "rows", "join_key", "children_matched", "used_for"]].copy()
    sh.columns = ["ASER 2025 sheet", "One row per", "Rows", "Join key", "Children matched", "Used for"]
    add_table(doc, sh, nd=3, caption="Table 1. The six published sheets, the level each describes, the key used to attach it to the child rows, and the share of the 161,803 children that found a matching record", font=8)
    para(doc,
        f"The Child sheet defines the modelling frame: {DCK['attrition'][0]['rows']:,} child records, {DCK['n_rows_enriched']:,} after keeping ages 5-16 with a valid "
        "enrolment status (the same filters as Milestone 3; no child is lost to the join). Household-level sheets (Household, Parents) are attached on province, "
        "district, area (PSU, the survey's sampling unit, a village or urban block) and household ID, so every child in a household receives the same "
        "household values. Area-level sheets (Village, Govtschool, Pvtschool) are attached on province, district and PSU, so every child in an area receives "
        f"the same village and school values. Match rates are {sheets.loc[sheets.sheet == 'Household', 'children_matched'].iloc[0]:.0%} for Household, Parents and Village and "
        f"{sheets.loc[sheets.sheet == 'Govtschool', 'children_matched'].iloc[0]:.1%} for the school sheets (about 2% of areas had no school surveyed; the has_*_school_record "
        "flags carry that information). School records were aggregated to the area before the join (presence and attendance as ratios, pupil-teacher ratio, and "
        "'at least one surveyed school has it' flags for facilities); raw enrolment and attendance counts were not carried over.")
    para(doc,
        f"Leakage. Household questions that describe the child's own schooling or its cost were excluded before anything else: {DCK['leakage_excluded']}. "
        "They would have restated the outcome.")
    dropped = DCK["missing_rule"]["dropped"]
    para(doc,
        f"Missing-data rule. A new feature was kept if at most {DCK['missing_rule']['threshold_pct']}% of its values were missing overall, or at most 50% among children whose "
        f"area or household actually had the matching record. Three candidates failed and were dropped: " + ", ".join(f"{d['feature']} ({d['pct_missing_all']:.0f}% missing)" for d in dropped)
        + ". Three private-school ratios are missing for more than half of all children but for fewer than 20% of children in areas where a private school was "
          "surveyed, so they were kept with the has_pvt_school_record flag explaining the gaps.")
    para(doc,
        f"Size. N = {DCK['n_rows_enriched']:,} children, unchanged from Milestone 3. P = {DCK['p_core']} core + {DCK['p_new']} new = {DCK['p_total']} candidate features after the "
        f"missing-data rule. Three of these are constant in the file and carry no information ({', '.join(R['dropped_constant'])}: the parent and village sheets matched "
        f"every child, and the private-school attendance ratio is 1.0 wherever it exists, see section 8), so the models see {R['steps']['B4']['n_features']} features at the "
        "final step. The 13 core features keep their Milestone 3 names and rules; the data builder refuses to finish if any of them has a missing value, and the pipeline "
        "asserts the same.")
    steps_tbl = pd.read_csv(T / "m5_t01_feature_steps.csv")[["step", "block_added", "n_features"]]
    steps_tbl["block_added"] = steps_tbl["block_added"].map(C5.BLOCK_LABELS); steps_tbl.columns = ["Step", "Block added", "Features in the model"]
    add_table(doc, steps_tbl, caption="Table 2. The five cumulative steps of the block ladder (order fixed in the manifest before any result was seen)")

    doc.add_heading("1.2 How the file compares with the Milestone 3 file, and why the links matter", 2)
    sc = setc[["variable", "level", "identical_as_set", "districts_identical_as_set", "total_variation_distance"]].copy()
    sc["districts_identical_as_set"] = sc["districts_identical_as_set"].astype(str) + " of " + setc["districts_total"].astype(str)
    sc.columns = ["Variable", "Level", "Identical to Milestone 3 as a set", "Districts where identical", "Total variation distance"]
    add_table(doc, sc, nd=3, caption="Table 3. Set comparison of the enriched file with the Milestone 3 file: which values occur and how often, ignoring row order (total variation distance = half the summed absolute difference between the two value distributions; 0 means identical)", font=8)
    para(doc,
        "ASER's child IDs do not link its own sheets, so the two files cannot be compared child by child (sorting both by district and child ID lines up "
        f"different children and says nothing). Compared as sets they can. Every child-level variable (district, outcome, age, sex, area, B-form, disability, "
        f"province) {'is' if DCK['child_level_joint_multiset_identical'] else 'is not'} identical to the Milestone 3 file, one at a time and jointly (Table 3). So the "
        "children are the same children, the district totals are the same, and the 29-district hold-out is exactly the Milestone 4 one. Only the three household "
        f"features differ (asset count, digital use, housing), and they differ in {setc[setc.variable == 'assets_n'].districts_total.iloc[0] - setc[setc.variable == 'assets_n'].districts_identical_as_set.iloc[0]} "
        "of 138 districts for the asset and digital counts: in Milestone 3 they were read from the Child sheet, in this file they arrive from the Household sheet "
        "through the household-ID join.")
    para(doc,
        f"That join is imperfect. A check on the source sheets by the team member who built the file found that a child and the household record it was linked to "
        f"agree on urban/rural only about {link['child_vs_household_urban']:.0%} of the time, and a child and its linked village record only about "
        f"{link['child_vs_village_urban']:.0%} of the time (area is recorded on every sheet, so it works as a tracer for the link). The source sheets are not in this "
        "repository, so these two figures are quoted rather than recomputed; the set comparison above is consistent with them. The consequence runs through the whole "
        "section: when roughly one child in seven carries another household's information and one in three another village's, any real signal in the new "
        "features is diluted towards zero, and 'the new blocks do not help' cannot be separated from 'the links scrambled the signal'. The drop in the core model "
        + (f"itself, from a hold-out ROC-AUC of {m4_auc:.3f} in Milestone 4 to {x0.roc_auc:.3f} here with the same 13 feature names, is a symptom: the only thing that "
           "changed is where the household features came from. " if m4 else "between Milestone 4 and this file is a symptom of the same problem. ")
        + "Every result below is therefore compared with step B0, the 13 core features re-trained on this file with the identical protocol, and read as what this "
          "file can show given the linking errors.")

    doc.add_heading("1.3 Missing values, by area", 2)
    mm = miss[miss.feature.isin([f for f in C5.MANIFEST["all_enriched_features"] if f not in C5.CORE_FEATURES and f not in R["dropped_constant"]])].sort_values("pct_missing_all", ascending=False).head(12)
    mm.columns = ["Feature", "% missing overall", "% missing rural", "% missing urban"]
    add_table(doc, mm, nd=1, caption="Table 4. The twelve new features with the most missing values, split by area (full table in data/m5/missingness.csv)")
    para(doc,
        "Milestone 3 had no missing values; the new blocks do, for real reasons: a private school was surveyed in only about 40% of areas, a few "
        "areas had no government school surveyed, and some questions were left blank. Missing values are passed to XGBoost as they are (it learns "
        "which branch to send them down). For logistic regression a median imputer (filling each gap with the training-fold median) with missing-value "
        "indicator columns sits at the front of the pipeline, so it is fitted inside each fold and never sees the checking data. The training protocol's warning "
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
        "Random forest and MLP were not repeated (optional in the training protocol); XGBoost and logistic regression cover the ranking and the interpretation questions.",
    ])

    # ================================================================== 3
    doc.add_heading("3. The block ladder: does the extra information improve prediction?", 1)
    lc = lad[lad.cutoff == "cost-tuned"].copy(); lc["model"] = lc["model"].map(NAMES)
    t5a = lc[["model", "step", "threshold", "accuracy", "precision", "recall", "specificity", "f1", "flagged_rate", "cost_per_1000"]].copy()
    t5a.columns = ["Model", "Step", "Cut-off", "Accuracy", "Precision", "Recall", "Specificity", "F1", "Flagged", f"Cost/1,000 (r={RATIO})"]
    add_table(doc, t5a, caption="Table 5a. Block ladder on the 29 hold-out districts at the cost-tuned cut-off (chosen on training out-of-fold predictions). Steps are defined in Table 2", font=7.5)
    t5b = lc[["model", "step", "n_features", "roc_auc", "pr_auc", "holdout_oracle_threshold", "holdout_oracle_cost_per_1000"]].copy()
    t5b.columns = ["Model", "Step", "Features", "ROC-AUC", "PR-AUC", "Oracle cut-off", "Oracle cost/1,000"]
    add_table(doc, t5b, caption="Table 5b. The same ladder: cut-off-free metrics, and the hold-out's own best cut-off and cost (the 'oracle', which we could only know by peeking; shown to measure how much the chosen cut-offs lose in transfer)", font=8)
    lt5 = lad[lad.cutoff == "0.5"][["model", "step", "accuracy", "precision", "recall", "specificity", "f1", "flagged_rate", "cost_per_1000"]].copy()
    lt5["model"] = lt5["model"].map(NAMES)
    lt5.columns = ["Model", "Step", "Accuracy", "Precision", "Recall", "Specificity", "F1", "Flagged", f"Cost/1,000 (r={RATIO})"]
    add_table(doc, lt5, caption="Table 6. The same ladder at the default 0.5 cut-off (ROC-AUC and PR-AUC do not depend on the cut-off and are in Table 5b)", font=8)
    add_fig(doc, figs["ladder"], "Figure 1. Hold-out ROC-AUC and PR-AUC at each step of the ladder.")
    cv0 = cvs[(cvs.model == "xgb") & (cvs.step == "B0")].iloc[0]; cv4 = cvs[(cvs.model == "xgb") & (cvs.step == "B4")].iloc[0]
    para(doc,
        f"XGBoost on the core features alone (B0) reaches a hold-out ROC-AUC of {x0.roc_auc:.3f} and PR-AUC of {x0.pr_auc:.3f} on this file. "
        f"Adding all four blocks (B4) gives {x4.roc_auc:.3f} and {x4.pr_auc:.3f}. The best step by ROC-AUC is {best_step}. Cross-validated ROC-AUC inside the training "
        f"districts moves from {cv0.cv_roc_auc_mean:.3f} (plus or minus {cv0.cv_roc_auc_sd:.3f}) to {cv4.cv_roc_auc_mean:.3f} (plus or minus {cv4.cv_roc_auc_sd:.3f}). "
        f"Logistic regression moves from {l0.roc_auc:.3f} to {l4.roc_auc:.3f} on the hold-out and its pseudo-R-squared from {R['pseudo_r2_B0']:.3f} to {R['pseudo_r2_B4']:.3f}.")
    doc.add_heading("3.1 Is the gain real? District bootstrap", 2)
    gt = gains[["model", "comparison", "block_added", "diff_point", "ci_low", "ci_high", "share_positive"]].copy(); gt["model"] = gt["model"].map(NAMES)
    gt.columns = ["Model", "Comparison", "Block added", "ROC-AUC gain (hold-out)", "95% CI low", "95% CI high", "Share of re-samples with a gain"]
    add_table(doc, gt, caption=f"Table 7. ROC-AUC gain of each step over the previous one, and of B4 over B0, with intervals from re-sampling the 29 hold-out districts {'50' if R['quick'] else '1,000'} times")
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
        f"{gl40.diff_point:+.3f} [{gl40.ci_low:+.3f}, {gl40.ci_high:+.3f}]. Its village step is the closest thing to a positive finding in the ladder: "
        f"{glv.diff_point:+.3f} [{glv.ci_low:+.3f}, {glv.ci_high:+.3f}], positive in {glv.share_positive:.0%} of re-samples, but the interval still touches zero and "
        "XGBoost does not reproduce it.")
    para(doc,
        "What this does and does not show. On this file, the answer to the first research question is "
        + ("yes, but modestly. " if real else "no: the new blocks do not improve the ranking of children in districts the model has never seen. ")
        + "That is a statement about the enriched file as it was linked, not about the information itself. Section 1.2 showed that a sizeable share of "
          "children carry another household's or another village's values; a feature that is wrong for one child in seven, or one in three, loses most "
          "of its power to separate out-of-school children from their enrolled neighbours, so a real effect would look like noise here. The result is "
          "consistent with two readings that these data cannot tell apart: the new blocks add little beyond the core poverty markers, or the links scrambled "
          "whatever they add. A rebuilt file with verified child-household-village links is the only way to decide between them.")
    doc.add_heading("3.2 Leave-one-block-out: each block's unique contribution", 2)
    lb = lobo.copy(); lb["block_removed"] = lb["block_removed"].map(C5.BLOCK_LABELS)
    lb = lb[["block_removed", "n_features", "holdout_roc_auc", "holdout_pr_auc", "auc_loss_vs_B4", "ci_low", "ci_high", "share_positive"]]
    lb.columns = ["Block removed from B4", "Features left", "Hold-out ROC-AUC", "Hold-out PR-AUC", "ROC-AUC lost vs B4", "CI low", "CI high", "Share of re-samples with a loss"]
    add_table(doc, lb, nd=4, caption="Table 8. Dropping one block at a time from the full model (XGBoost with the B4 settings, no re-search). A positive loss means the block was helping.")
    core_loss = lobo[lobo.block_removed == "m4_core"].iloc[0]
    helpful = [C5.BLOCK_LABELS[r.block_removed].split(" (")[0] for r in lobo.itertuples() if r.block_removed != "m4_core" and r.ci_low > 0]
    harmful = [C5.BLOCK_LABELS[r.block_removed].split(" (")[0] for r in lobo.itertuples() if r.block_removed != "m4_core" and r.ci_high < 0]
    para(doc,
        f"Removing the core block costs {core_loss.auc_loss_vs_B4:.3f} ROC-AUC: the 40 new columns on their own rank children far worse than the 13 "
        f"core features. " + (f"Blocks with a unique contribution whose interval excludes zero: {', '.join(helpful)}. " if helpful else "No new block has a unique contribution whose interval excludes zero. ")
        + (f"Blocks whose removal improves the hold-out: {', '.join(harmful)}, which is a sign of noise fitted on training districts. " if harmful else "")
        + "The cumulative ladder and the leave-one-out view agree on the ordering, which is what one would want from a design the training protocol warned could be order-dependent.")

    # ================================================================== 4
    doc.add_heading("4. Three-way comparison", 1)
    twt = tw.copy(); twt["model"] = twt["model"].map(NAMES); twt["setting"] = twt["setting"].str[:2].map(SHORT_SETTING)
    t9a = twt[["model", "setting", "cutoff", "threshold", "accuracy", "precision", "recall", "f1", "cost_per_1000"]].copy()
    t9a.columns = ["Model", "Setting", "Cut-off", "Value", "Accuracy", "Precision", "Recall", "F1", f"Cost/1,000 (r={RATIO})"]
    add_table(doc, t9a, caption="Table 9a. Three-way comparison at each cut-off. Setting 1: the initial model (B0) on the initial data, by cross-validation on the 109 training districts. "
                                 "Setting 2: the same B0 model applied without retraining (zero-shot) to the 29 unseen hold-out districts. Setting 3: the retrained enriched model (B4) on the same hold-out", font=8)
    t9b = twt[twt.cutoff == "0.5"][["model", "setting", "roc_auc", "pr_auc"]].copy(); t9b.columns = ["Model", "Setting", "ROC-AUC", "PR-AUC"]
    add_table(doc, t9b, caption="Table 9b. The same three settings: cut-off-free metrics")
    add_fig(doc, figs["threeway"], "Figure 3. The three settings for XGBoost at the cost-tuned cut-off.", 5.8)
    t1 = tw[(tw.model == "xgb") & (tw.cutoff == "cost-tuned") & tw.setting.str.startswith("1.")].iloc[0]
    t2 = tw[(tw.model == "xgb") & (tw.cutoff == "cost-tuned") & tw.setting.str.startswith("2.")].iloc[0]
    t3 = tw[(tw.model == "xgb") & (tw.cutoff == "cost-tuned") & tw.setting.str.startswith("3.")].iloc[0]
    para(doc,
        f"Setting 1 to 2 measures how much is lost when the model meets districts it has never seen: ROC-AUC {t1.roc_auc:.3f} to {t2.roc_auc:.3f} "
        f"({t2.roc_auc - t1.roc_auc:+.3f}), recall at the cost-tuned cut-off {t1.recall:.2f} to {t2.recall:.2f}, cost per 1,000 {t1.cost_per_1000:.0f} to {t2.cost_per_1000:.0f}. "
        f"Setting 2 to 3 measures what the new information recovers: ROC-AUC {t3.roc_auc:.3f} ({t3.roc_auc - t2.roc_auc:+.3f}), recall {t3.recall:.2f}, cost {t3.cost_per_1000:.0f}. "
        + ("The loss between places is larger than anything the new blocks recover. Section 5 shows that this loss is not a shift in the data: the hold-out "
           "districts' feature distributions and calibration are close to the training districts'. The hold-out districts are simply harder, in that they "
           "differ in ways the features cannot see, and more columns of the same kind do not change that." if abs(t2.roc_auc - t1.roc_auc) > abs(t3.roc_auc - t2.roc_auc) else
           "The new blocks recover more than was lost between places."))

    # ================================================================== 5
    doc.add_heading("5. Drift between places", 1)
    para(doc,
        "There is no second survey wave, so drift (a change in the data the model sees) is measured between the training districts and the hold-out "
        "districts. Three statistics are used, with effect sizes rather than p-values because with 130,000 rows almost every p-value is tiny: the "
        "two-sample Kolmogorov-Smirnov D (the largest gap between two cumulative distributions, 0 to 1) for numeric features; Cramer's V (a 0-to-1 "
        "measure of association from a chi-square test) for binary and ordered features; and the population stability index, PSI (a measure of how "
        "much a feature's distribution has shifted across ten quantile bins fixed on the training side, with missing values as their own bin), for every "
        f"feature. Bands: below {C5.PSI_BANDS['stable']} stable, {C5.PSI_BANDS['stable']}-{C5.PSI_BANDS['moderate']} moderate, above {C5.PSI_BANDS['moderate']} large.")
    dt = drift.head(15)[["feature", "psi", "psi_band", "test", "effect_size", "train_mean", "holdout_mean", "pct_missing_train", "pct_missing_holdout"]].copy()
    dt.columns = ["Feature", "PSI", "Band", "Test", "Effect size (D or V)", "Mean (train)", "Mean (hold-out)", "% missing (train)", "% missing (hold-out)"]
    add_table(doc, dt, caption=f"Table 10. The fifteen features with the largest PSI between training and hold-out districts (all {ds['n_features']}, with blocks and p-values, in outputs_m5/tables/m5_t08_drift_train_vs_holdout.csv)", font=8)
    add_fig(doc, figs["drift_govt"], "Figure 4. Government schools in the child's village, training against hold-out districts: share of children at each count (nine or more pooled). "
                                     "The hold-out districts have fewer villages with no government school and more with two. The same comparison for the six largest-PSI features is in outputs_m5/figures/m5_fig5_drift_densities.png.", 6.0)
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
        + ("The curves overlap closely: the relationship between features and outcome is stable across places. Together with the small PSI values this means the "
           "loss between places in section 4 is not drift in either sense; the hold-out districts are harder because they differ in ways the features do not record."
           if abs(cal['ece_holdout'] - cal['ece_train_oof']) < 0.03 else
           "The hold-out curve departs from the training curve, so part of the loss between places is concept drift and not only harder districts."))

    # ================================================================== 6
    doc.add_heading("6. What drives the predictions: demand side or supply side?", 1)
    it = imp.head(20)[["label", "block", "gain_share", "perm_auc_drop", "perm_auc_drop_sd"]].copy(); it["block"] = it["block"].map(C5.BLOCK_LABELS)
    it.columns = ["Feature", "Block", "Split-gain share", "Permutation drop in hold-out ROC-AUC", "SD"]
    add_table(doc, it, nd=4, caption="Table 11. XGBoost B4: the twenty most important features by split gain, with hold-out permutation importance", font=8)
    add_fig(doc, figs["importance"], "Figure 6. XGBoost B4 split-gain share and permutation importance (top 25 features).")
    bt = blk[["block_label", "side", "n_features", "gain_share", "perm_auc_drop"]].copy()
    bt.columns = ["Block", "Side", "Features", "Summed gain share", "Summed permutation drop"]
    add_table(doc, bt, nd=4, caption="Table 12. Importance summed by block")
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
    add_table(doc, on, caption=f"Table 13. Logistic regression B4: standardised odds ratios for the new variables with the largest effects (median-imputed training data; "
                                f"v_n_schools_total left out because it is the sum of the other school counts). Pseudo-R-squared {R['pseudo_r2_B4']:.3f} against {R['pseudo_r2_B0']:.3f} for the core features.", font=8)
    para(doc,
        "A standardised odds ratio is the change in the odds of being out of school for a one-standard-deviation move in the variable, holding the others "
        "fixed, so variables on different scales can be compared. Odds ratios below 1 are protective. The school-side effects run in the expected "
        "direction (better facilities, a health facility and separate toilets go with lower odds) but are small next to housing, digital access, "
        f"disability and sex. Two cautions: these are associations in one cross-sectional survey, and several village counts contain code values "
        f"(99, 300) that the builder passed through ({n_code} children, {share_code:.2%}; section 8), so count odds ratios should be read as rough.")
    para(doc,
        "Answer to the third research question, as far as these data can give one. In this file, being out of school looks mainly like a demand-side problem: household "
        "poverty, connectivity, legal identity, disability and sex carry most of the signal, while school presence and quality in the area add little once "
        "those are known. Two things stop this from being a verdict on supply. First, the supply variables are area averages: they can explain differences "
        "between areas but not between a child and the enrolled neighbour who shares every one of them. Second, the supply side is the most exposed to the "
        f"linking problem of section 1.2: about {1 - link['child_vs_village_urban']:.0%} of children appear to carry another village's values, against about "
        f"{1 - link['child_vs_household_urban']:.0%} for household values, so the comparison is tilted against supply before any model is fitted. What can be said is "
        "that the survey's area-level school data, as linked here, do not separate out-of-school children from their enrolled neighbours. A child-level supply "
        "measure (distance or travel time to the nearest school, the child's own school) on correctly linked records is what a proper test needs.")

    # ================================================================== 7
    doc.add_heading("7. Fairness re-audit: B0 against B4", 1)
    para(doc,
        "The Milestone 4 audit is repeated for XGBoost at its cost-tuned cut-off at B0 and at B4, on the same six attributes: gender, area, disability, "
        f"B-form, poverty (asset count of {C5.POVERTY_ASSETS_LE} or fewer, as the training protocol specifies) and province against Punjab (Islamabad excluded: no hold-out rows). "
        "Metrics as in Milestone 4: true-positive rate per group and the equal-opportunity gap (unprivileged minus privileged recall; the primary metric, "
        "because a flag here is an outreach visit and the harm is a missed child), the disparate-impact ratio (flag rate unprivileged over privileged, "
        "0.80-1.25 passes) with the demographic-parity difference, and the equalized-odds difference (the larger of the recall gap and the false-positive-rate "
        "gap), each with a 95% interval from the same district bootstrap.")
    t14a = sbs[["label", "priv_name", "unpriv_name", "tpr_priv_B0", "tpr_priv_B4", "tpr_unpriv_B0", "tpr_unpriv_B4"]].copy()
    t14a["EO gap B0 [95% CI]"] = [ci(r.eopp_gap_B0, r.eopp_gap_ci_low_B0, r.eopp_gap_ci_high_B0) for r in sbs.itertuples()]
    t14a["EO gap B4 [95% CI]"] = [ci(r.eopp_gap_B4, r.eopp_gap_ci_low_B4, r.eopp_gap_ci_high_B4) for r in sbs.itertuples()]
    t14a.columns = ["Attribute", "Privileged", "Unprivileged", "Recall priv. B0", "Recall priv. B4", "Recall unpriv. B0", "Recall unpriv. B4", "EO gap B0 [95% CI]", "EO gap B4 [95% CI]"]
    add_table(doc, t14a, nd=2, caption=f"Table 14a. Fairness audit, recall by group and equal-opportunity gap: XGBoost B0 (cut-off {R['thresholds']['xgb_B0']:.2f}) against B4 (cut-off {R['thresholds']['xgb_B4']:.2f}), hold-out districts", font=7.5)
    t14b = sbs[["label", "di_ratio_B0", "di_ratio_B4", "di_within_band_B0", "di_within_band_B4", "dp_diff_B0", "dp_diff_B4", "eodds_diff_B0", "eodds_diff_B4"]].copy()
    t14b.columns = ["Attribute", "DI ratio B0", "DI ratio B4", "Four-fifths B0", "Four-fifths B4", "DP diff B0", "DP diff B4", "Eq. odds B0", "Eq. odds B4"]
    add_table(doc, t14b, nd=2, caption="Table 14b. The same audit: disparate-impact ratio and whether it sits in the 0.80-1.25 band, demographic-parity difference and equalized-odds difference", font=8)
    add_fig(doc, figs["fair_eopp"], "Figure 8. Equal-opportunity gap, B0 against B4, with district-bootstrap intervals.")
    add_fig(doc, figs["fair_di"], "Figure 9. Disparate-impact ratio, B0 against B4; the green band is the four-fifths rule.")
    para(doc,
        f"Did the expansion reduce or exacerbate disparities? In one sentence: mostly neither. The gaps for {len(unchanged)} of the {len(sbs)} comparisons moved by less than "
        f"0.03 (area {u0.eopp_gap:+.2f} to {u4.eopp_gap:+.2f}; urban recall {u0.tpr_priv:.2f} to {u4.tpr_priv:.2f}, so the urban blind spot is unchanged); the disability "
        f"ratio improved from {d0.di_ratio:.2f} to {d4.di_ratio:.2f} but without statistical support (below); and Balochistan, already the most over-flagged group, "
        f"got slightly worse (disparate-impact ratio {bal.di_ratio_B0:.2f} to {bal.di_ratio_B4:.2f}, recall {bal.tpr_unpriv_B0:.2f} to {bal.tpr_unpriv_B4:.2f} against Punjab's "
        f"{bal.tpr_priv_B0:.2f} to {bal.tpr_priv_B4:.2f}).")
    df_ = disfac.copy(); df_.columns = ["Step", "School disability facility in the area", "Group", "Children", "Out of school", "Recall", "FPR", "Flag rate"]
    add_table(doc, df_, nd=2, caption="Table 15 (exploratory). Recall for children with and without a disability, split by whether a surveyed school in their area has a disability facility. Each disability cell rests on about 200 out-of-school children, so differences of 0.1-0.2 are within noise")
    def _fac(step, lab): r = disfac[(disfac.step == step) & (disfac.school_disability_facility == lab) & (disfac.group == "disability")]; return float(r.tpr.iloc[0]) if len(r) else float("nan")
    fac4_1, fac4_0 = _fac("B4", "facility = 1"), _fac("B4", "facility = 0")
    para(doc,
        f"The disability question in detail. At B0 children with a disability are found at {d0.tpr_unpriv:.2f} against {d0.tpr_priv:.2f} for children without "
        f"(gap {ci(d0.eopp_gap, d0.eopp_gap_ci_low, d0.eopp_gap_ci_high)}, disparate-impact ratio {d0.di_ratio:.2f}); at B4 the figures are "
        f"{d4.tpr_unpriv:.2f} against {d4.tpr_priv:.2f} (gap {ci(d4.eopp_gap, d4.eopp_gap_ci_low, d4.eopp_gap_ci_high)}, ratio {d4.di_ratio:.2f}). "
        + ("Both intervals include zero, so there was no reliable change: the point estimate moved from slightly under-finding to slightly over-finding "
           "children with a disability, and the ratio moved into the four-fifths band, but a group of this size in 29 districts cannot establish either. "
           "It is a direction worth re-checking on a correctly linked file, not a result. "
           if dis_unreliable else
           ("The gap narrowed and the interval at B4 excludes zero. " if abs(d4.eopp_gap) < abs(d0.eopp_gap) and not (d4.eopp_gap_ci_low < 0 < d4.eopp_gap_ci_high)
            else "The change is not supported by the intervals. "))
        + f"The school disability-facility variable ranks {R['disability_facility_importance_rank']} of {R['steps']['B4']['n_features']} by split gain. Table 15 shows, "
          f"for what it is worth, the pattern behind the movement: at B4, children with a disability in areas whose surveyed school has a disability facility are found at "
          f"{fac4_1:.2f}, against {fac4_0:.2f} where no surveyed school has one"
        + (", the opposite of what a supply story would predict and more consistent with such facilities sitting in better-off areas where out-of-school children look enrolled on paper. "
           if fac4_1 < fac4_0 else ", in the direction a supply story would predict. ")
        + "With about 200 out-of-school children per cell and a third of children possibly linked to the wrong village, the table is exploratory.")

    # ================================================================== 8
    doc.add_heading("8. Decisions taken, surprises, and limitations", 1)
    pa = DCK["pvt_attendance"]
    bullets(doc, [
        f"Constant columns dropped ({', '.join(R['dropped_constant'])}). The training protocol anticipated the first two (every child matched a parent and a village record). "
        f"The third, the private-school attendance ratio, is 1.0 for every one of the {pa['n_present']:,} children where it exists. The builder divides attendance by "
        "enrolment and blanks ratios above 1, so a constant 1.0 means the private-school sheet records attendance equal to enrolment for every surveyed school. "
        "The raw sheet is not in this repository; the check that settles whether this is a source-data or a builder issue is the share of private-school rows with "
        "attendance equal to enrolment, (pvt.psattandance == pvt.psenr).mean(), near 1 meaning the source. Either way the column carries no information "
        f"(the government-school ratio, by contrast, averages {DCK['govt_attendance']['mean']:.2f} and equals 1 for {DCK['govt_attendance']['share_equal_1']:.0%} of children).",
        "ASER's child IDs do not link the sheets. The child-level variables are identical to the Milestone 3 file as a set, so the hold-out is the Milestone 4 one, but "
        "the three household features changed for most children and the area tracer shows the household and village links are wrong for a sizeable minority (section 1.2). "
        "We therefore made no child-level comparison with Milestone 4, did not reuse Milestone 4 model objects, re-trained B0 on this file, and read every null result "
        "as conditional on the links.",
        f"Village count variables contain code values (99 and 300, 'don't know'-style answers). The builder's script removed negative counts only, so these passed "
        f"through; they touch {n_code} children ({share_code:.2%}), with a maximum of {codes.max_value.max():.0f} against a plausible maximum of {codes.max_plausible.max():.0f}. "
        "They were left in place for this run and are stated as a limitation: XGBoost is robust to them, the logistic count odds ratios are read as rough, and the "
        "rebuild should set them to missing.",
        ("The overall gain of the enriched file is real but small." if real else "The enriched file, as linked, does not improve ranking on unseen districts beyond chance.")
        + " This is the central finding and is reported as such rather than as a partial success, with the linking caveat attached rather than hidden.",
        "Random forest and MLP were not re-run; the training protocol marked them optional and they would not change the answer to the three research questions.",
        "Area-level school and village variables have the same value for every child in an area, so they can explain differences between areas but not between "
        "neighbours; a child-level supply variable is the missing piece.",
        "Cut-offs chosen on training out-of-fold predictions transfer imperfectly (Table 5b shows the hold-out's own optimum alongside), and the hold-out districts remain "
        "harder than the cross-validation average for reasons the features do not record (sections 4 and 5).",
    ])

    # ================================================================== 9
    doc.add_heading("9. FATEN re-evaluated, and what changes for the living lab", 1)
    para(doc,
        "Milestone 4 scored the system against FATEN (Fairness, Autonomy, Trust, Equity, Non-maleficence) and proposed a living-lab pilot. The enriched file "
        "changes that assessment less through its results, which are null, than through what the attempt revealed about the data. Table 16 updates each principle.")
    faten = pd.DataFrame([
        {"Principle": "Fairness", "Milestone 4 position": "Partly met: area and disability gaps at the single cut-off; group cut-offs reduce the area gap.",
         "What Milestone 5 adds": f"Gaps mostly unchanged by the new information (area {u0.eopp_gap:+.2f} to {u4.eopp_gap:+.2f}); disability ratio {d0.di_ratio:.2f} to {d4.di_ratio:.2f} without statistical support; Balochistan ratio {bal.di_ratio_B0:.2f} to {bal.di_ratio_B4:.2f}.",
         "Status now": "Partly met, unchanged", "What follows": "More columns do not close the gaps; the Milestone 4 levers (group cut-offs, cost knob) remain the tools."},
        {"Principle": "Autonomy", "Milestone 4 position": "Met in design: the score advises, officers and families decide.",
         "What Milestone 5 adds": f"A flag may now rest on another household's assets or another village's schools (links agree on area {link['child_vs_household_urban']:.0%} / {link['child_vs_village_urban']:.0%} of the time).",
         "Status now": "Met in design, with a new condition", "What follows": "An officer must be able to see which facts drove a flag and confirm them with the family before acting; a contested flag is corrected, not defended."},
        {"Principle": "Trust", "Milestone 4 position": "Partly met: transparent logistic model, published code and seeds, hold-out never used for choices.",
         "What Milestone 5 adds": "The IDs ASER published do not link its own sheets: the child-level data reproduce Milestone 3 exactly, the household features changed for most children, and no child-level reconciliation is possible.",
         "Status now": "Weakened", "What follows": "The model card must state the linkage rate and that household features depend on an unverifiable join; ASER should be asked for a stable child-household-area key; publish the merge report with the model."},
        {"Principle": "Equity", "Milestone 4 position": "Partly met: children with disabilities served worst by the advanced models; urban children under-found.",
         "What Milestone 5 adds": f"Disability ratio moved into the four-fifths band ({d4.di_ratio:.2f}) but both gap intervals include zero; urban recall {u0.tpr_priv:.2f} to {u4.tpr_priv:.2f}, blind spot unchanged.",
         "Status now": "Not improved", "What follows": "The disability result is not reliable enough to act on; re-check on correctly linked records with the facility variable as a child-level measure."},
        {"Principle": "Non-maleficence", "Milestone 4 position": "Partly met: visits framed as support; false alarms fall mostly on poor households.",
         "What Milestone 5 adds": "Mis-linked records are a new way to do harm: outreach could be sent to the wrong family, or a child could be missed because a better-off household's record was attached to it.",
         "Status now": "New risk identified", "What follows": "Do not deploy household features that depend on the join until the join is verified; use the Milestone 4 core model read from the Child sheet; verify in the field before any visit."},
    ])
    add_table(doc, faten, caption="Table 16. FATEN scorecard re-evaluated after the enriched-data experiment", font=7.5)
    doc.add_heading("9.1 Updated living-lab deployment advice", 2)
    para(doc, "The Milestone 4 pilot design (three to five districts of mixed type, model list used alongside officers' lists for one cycle, human review, appeal channel, "
              "monitoring dashboard, no punitive use, data minimisation, model card) stands. Five points change or are added:")
    bullets(doc, [
        f"Deploy the core model, not the enriched one. B4 is no better than B0 on unseen districts ({g40.diff_point:+.3f} ROC-AUC, interval crossing zero), needs 40 more "
        "columns per child, and inherits the linkage risk. The pilot should run the Milestone 4 model on the 13 features read directly from the Child sheet, which "
        "requires no join at all.",
        "Do not collect area-level school data just for targeting. Village and school variables are the same for every child in an area, add nothing to the ranking "
        "within an area, and were the most exposed to mis-linking. The supply measure that is missing is child-level: distance or travel time to the nearest "
        "functioning school, whether that school admits girls, and the status of the child's own last school. The pilot is the place to collect it, for the children on "
        "the outreach list, and to test whether it separates out-of-school children from their enrolled neighbours.",
        "Fix the linkage at source and record it. The pilot should carry a persistent child-household-area key of its own, and ASER should be asked to publish one. Until "
        "then, the fraction of records whose household link fails the area check (about one in seven here) is the error budget that field verification has to absorb: "
        "every flag is checked against the family's own answers before a visit is scheduled.",
        "Keep the monitoring dashboard, with two additions: recall for children with a disability reported with its interval and marked as unreliable when the cell "
        "holds fewer than a few hundred out-of-school children, and the Balochistan disparate-impact ratio tracked as an over-flagging check, since it rose rather than fell.",
        f"Drift monitoring can be lighter than feared between places (median PSI {ds['median_psi']:.3f}, no feature in the large band) but is still needed between survey rounds, "
        "where asset and phone ownership move fast; the PSI table and calibration check here are the template, run on each ASER release.",
    ])

    doc.add_heading("Reproducibility", 1)
    para(doc, "Code: milestone4/src on branch milestone5 (m5_config, m5_data_checks, m5_drift, m5_plots, m5_run_all, m5_make_report; Milestone 4 modules cv, models, evaluate, fairness, plots reused) "
              "and the executed notebook Milestone05_EnrichedData.ipynb. src/m5_run_all.py regenerates every table, figure and prediction file from data/m5/aser2025_enriched_training.csv "
              f"and data/aser2025_training.csv with random seed {C.RANDOM_STATE}; the 29 hold-out districts are written to outputs_m5/tables/m5_t00_holdout_districts.csv; "
              "src/m5_data_checks.py produces the set comparison, the sheet table and the code-value counts (m5_t15-t17). "
              f"Runtime about {R['runtime_sec'] / 60:.0f} minutes.")
    doc.add_heading("Glossary of new terms", 1)
    gl = pd.DataFrame([
        ("Horizontal join", "Adding columns to the same rows (same children), as opposed to adding rows."),
        ("PSU", "Primary sampling unit: the village or urban block the survey sampled; the level at which village and school data exist."),
        ("Set (multiset) comparison", "Comparing which values occur and how often, ignoring row order; the only valid comparison when rows cannot be matched."),
        ("Total variation distance", "Half the summed absolute difference between two value distributions; 0 means identical, 1 means no overlap."),
        ("Linkage error", "A record attached to the wrong child because the key used to join the sheets is not reliable."),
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
        ("FATEN", "Fairness, Autonomy, Trust, Equity, Non-maleficence: five principles for responsible deployment."),
        ("Living lab", "A real-world pilot run with the intended users and measured as it runs."),
    ], columns=["Term", "Meaning"])
    add_table(doc, gl, font=8.5)
    out = C5.REPORT_DIR / "Milestone05_Report.docx"; doc.save(out); print("wrote", out)


if __name__ == "__main__":
    main()
