# Milestone 04 - Advanced Models, Fairness Audit, Bias Mitigation and Governance

Out-of-school prediction for children aged 5-16 in Pakistan (ASER 2025), continued from Milestone 3. This folder is
self-contained: the Milestone 2 inputs and a frozen copy of the Milestone 3 results are in `data/`, the Milestone 4 brief and the team
plan in `docs/`, and every Milestone 4 deliverable is produced from them.

## Deliverables

| Rubric item | Where |
|---|---|
| Executable notebook | `Milestone04_AdvancedModels.ipynb` (executed in place; sections: setup, baselines reproduced, advanced tuning, comparison + bootstrap, fairness audit, mitigation + threshold optimisation, Pareto, export) |
| Modular scripts | `src/` (see module map); `src/run_all.py` reproduces everything |
| Manuscript enhancement | `report/Milestone04_Report.docx` = Sections 5-9 to follow the Milestone 3 Section 4 draft (export to PDF from Word / Pages) |
| Tables and figures | `outputs/tables/t00..t26*.csv`, `outputs/figures/fig1..fig15*.png`, `outputs/results.json` |

## Reproduce

```bash
brew install libomp                      # macOS: XGBoost's wheel needs OpenMP
cd milestone4
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/run_all.py          # ~15 min: baselines re-created, XGBoost + MLP random search, bootstrap, OOF thresholds, audit, mitigation, Pareto, figures
.venv/bin/python src/make_report.py      # rebuild report/Milestone04_Report.docx from outputs/results.json
.venv/bin/jupyter nbconvert --to notebook --execute --inplace Milestone04_AdvancedModels.ipynb
.venv/bin/python tools/build_notebook.py # only if you edit the notebook cell definitions
M4_QUICK=1 .venv/bin/python src/run_all.py   # 4-minute smoke test (2 search draws, 50 bootstrap draws)
```

Random state 42 throughout. The hold-out is the identical 29 districts used in Milestone 3 (asserted in code); the full
district-to-fold assignment is written to `outputs/tables/t00_fold_assignment.csv` so every teammate gets the same split.

## Inputs (`data/`, read only)

Same seven Milestone 2 files as Milestone 3 (`aser2025_training.csv`, `feature_manifest.json`, `data_dictionary.csv`,
`encoding_log.txt`, `subgroup_counts.csv`, `attrition.csv`, codebook) plus `m3_results.json`, the frozen Milestone 3
`results.json` from which the baseline hyperparameters, cross-validation scores and subgroup recalls are read.

## Module map (`src/`)

| Module | Role |
|---|---|
| `config.py` | Milestone 3 constants plus: `M3_BEST_PARAMS` (from `data/m3_results.json`), `PROTECTED` attributes with privileged / unprivileged levels, province handling (ICT excluded), gap grid for the Pareto sweep, recommended TPR-gap tolerance 0.05, group FN-cost multipliers |
| `data.py`, `evaluate.py`, `importance.py` | Unchanged from Milestone 3 (`evaluate.expected_cost_rows` added for per-child FN costs) |
| `cv.py` | Milestone 3 grouped stratified CV plus `tune_random()` (RandomizedSearchCV on the same folds) and `fold_assignment()` |
| `models.py` | Milestone 3 builders plus `XGBEarlyStop` (XGBoost whose early-stopping slice is carved from its own training fold), `build_xgb` / `XGB_DIST`, `build_mlp` / `MLP_DIST`, `build_from_m3()` |
| `fairness.py` | Hand-coded audit: `group_rates`, `disparity` (DI ratio, DP difference, equal-opportunity gap, predictive-equality gap, equalized-odds difference), `bootstrap_disparity` (district-cluster CIs), `audit`; mitigation: `group_thresholds` (vectorised cost-minimising cut-offs under a TPR-gap constraint, binary or multi-level), `pareto_frontier`, `reweighing_weights` (Kamiran-Calders) |
| `plots.py` | Milestone 3 figures plus benchmark bars, fairness panels, disparity forest plots, Pareto plots, before/after bars, XGBoost importance |
| `run_all.py` | Pipeline in nine sections (split, baselines reproduced, random search, hold-out + bootstrap, OOF thresholds, audit, mitigation, importance, figures) -> `outputs/` |
| `make_report.py` | Builds the Word manuscript section from `outputs/results.json` |

## Where each rubric requirement is met

**A. Advanced architecture and optimisation (30)** - `models.py`; `cv.tune_random`; search spaces `results.json -> search_space` and report Table 12; grids `t03c`, `t03d`; baselines reproduced `t02`; CV summary `t05`; hold-out at both cut-offs `t07`, `t07b`; bootstrap gains `t06b`; figures `fig14`, `fig1`, `fig3`, `fig15`. Leakage: district-grouped split asserted, scaler and early-stopping slice inside folds, cut-offs on training OOF (`t09` with oracle columns).

**B. Bias and disparity audit (35)** - `fairness.py`; attributes `results.json -> protected_attributes`; audit at cost-tuned and 0.5 cut-offs with district-bootstrap CIs `t22`; group rates `t22b`; change vs Milestone 3 gaps `t23`; figures `fig11_*`, `fig11b`, `fig11c`; Pareto frontier `t25`, `fig12_*`.

**C. Mitigation and asymmetric thresholds (20)** - post-processing group cut-offs `t24` (+ province `t24c`), pre-processing reweighing `t26`, group FN-cost knob `t24b`; `fig13`.

**D. Report and reproducibility (15)** - report sections 8 (FATEN scorecard, living lab) and 9; executed notebook; this README.

## Headline results

See `HEADLINE.md` (generated by `tools/make_headline.py`) or report Tables 14, 16, 19 and 21.

## Notes and caveats

- Recommended-by-cost model and mitigation-focus model can differ: group cut-offs need a smooth score, so the pipeline takes the best ranker among models within 1% of the lowest hold-out cost (`results.json -> mitigation_focus`, with `n_distinct_scores` as evidence; a decision tree gives one score per leaf).
- A positive prediction is a flag for outreach (a benefit); the harm is a missed child. Equal opportunity (TPR gap) is the primary fairness metric; demographic parity / disparate impact are reported in the conventional direction too.
- Islamabad Capital Territory has no hold-out rows and is excluded from the province audit; groups with fewer than 100 positives are flagged.
- Cut-offs chosen on training OOF transfer imperfectly: hold-out gaps are larger than the training gaps the constraint was set on; both are reported. An earlier XGBoost configuration (learning rate 0.01, 800-tree cap) under-trained and compressed its scores around 0.5, which made per-group cut-offs meaningless; the search floor was raised to 0.02 with a 1,500-tree cap and 50-round early stopping.
- In-processing mitigation (fairlearn ExponentiatedGradient) and calibration were not implemented.
- The teammate plan's manuscript cross-reference fixes (Table 3 / Figure 16 numbering, 86.8% full-data enrolled share vs 87.5% hold-out majority accuracy) concern the team's merged draft, not this builder; the report states both percentages explicitly.

---

# Milestone 05 (branch `milestone5`) - Enriched ASER 2025, horizontal join

Same children and the same 29-district hold-out as Milestone 4; 40 new columns per child in four blocks (parents, household
extras, village, schools). Training protocol: `docs/M5_Training_Instructions.docx` (`docs/milestone5_brief.txt`). Inputs in `data/m5/`
(enriched training file, manifest, dictionary, missingness, merge report, attrition, subgroup counts, encoding log).

| Deliverable | Where |
|---|---|
| Notebook (runs top to bottom from the enriched file, seed 42) | `Milestone05_EnrichedData.ipynb` |
| Modular scripts | `src/m5_config.py`, `src/m5_data_checks.py`, `src/m5_drift.py`, `src/m5_plots.py`, `src/m5_run_all.py`, `src/m5_make_report.py` (reuse `cv`, `models`, `evaluate`, `fairness`, `plots`) |
| Block-ladder table B0-B4 at both cut-offs | `outputs_m5/tables/m5_t04_block_ladder.csv` (report Tables 5a, 5b, 6) |
| Bootstrap gain table | `m5_t05_bootstrap_gains.csv` (Table 7); leave-one-block-out `m5_t06_leave_one_block_out.csv` (Table 8) |
| Three-way comparison | `m5_t07_threeway.csv` (report Tables 9a, 9b) |
| Drift table and plots | `m5_t08_drift_train_vs_holdout.csv` (KS / chi-square + Cramer's V / PSI), `m5_t08b_psi_balochistan_vs_rest.csv`, `m5_fig5_drift_densities.png`, calibration `m5_t09_calibration_B4.csv` + `m5_fig6_calibration.png` |
| Importance figures and block summary | `m5_t10_importance_xgb_B4.csv`, `m5_t11_importance_by_block.csv`, `m5_t11b_importance_by_side.csv`, `m5_t12_logit_odds_ratios_B4.csv`, `m5_fig3`, `m5_fig4` |
| Data ingestion checks (set comparison with the M3 file, sheets and joins, 99/300 code counts) | `m5_t15_set_comparison_with_m3.csv`, `m5_t16_sheets_and_joins.csv`, `m5_t17_village_code_values.csv` (report Tables 1, 3) |
| Fairness table B0 vs B4 with intervals | `m5_t13_fairness_B0_vs_B4.csv`, `m5_t13c_fairness_side_by_side_xgb.csv`, `m5_t14_disability_by_school_facility.csv`, `m5_fig8`, `m5_fig9` (report Tables 14a, 14b, 15) |
| All predictions (out-of-fold and hold-out, every model and step) | `outputs_m5/predictions/pred_<model>_<step>.csv.gz` (gzip-compressed CSV) |
| Manuscript section | `report/Milestone05_Report.docx` (section 8 holds the decisions / surprises note, section 9 the FATEN re-evaluation and living-lab update) |

```bash
.venv/bin/python src/m5_run_all.py           # ~1 h: five XGBoost random searches (30 draws each) + logistic grids, bootstrap, drift, importance, fairness
.venv/bin/python src/m5_data_checks.py       # set comparison with the M3 file, sheet/join table, code-value counts -> results.json["data_checks"] (also run inside m5_run_all)
.venv/bin/python src/m5_make_report.py       # rebuild report/Milestone05_Report.docx from outputs_m5/results.json
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 Milestone05_EnrichedData.ipynb
M5_QUICK=1 .venv/bin/python src/m5_run_all.py   # ~8-minute smoke test
```

Decisions and gotchas (also in report section 8):
- The hold-out is recreated by running the Milestone 4 split on the **Milestone 3 file** and selecting enriched rows by district name; the asserts (29 / 32,516 / 4,068 / 109 / 129,287) pass.
- ASER child IDs do not link the sheets, so the file is compared with the Milestone 3 file **as a set**, never row by row: every child-level variable (district, outcome, age, sex, area, B-form, disability, province) is identical; only the three household features differ (they now come through the household-ID join). The team's check on the source sheets found child and linked household agree on urban/rural ~85% of the time, child and linked village ~68%, so null results are read as conditional on the links. Every model comparison is with B0 on this file, never with the Milestone 4 numbers.
- Constant columns dropped: `has_parent_record`, `has_village_record`, and `s_pvt_student_attendance` (1.0 wherever recorded; the builder blanks ratios > 1, so the source sheet records attendance = enrolment; owner's check `(pvt.psattandance == pvt.psenr).mean()`).
- Village count variables contain code values (99, 300): the builder removed negative counts only, so these passed through; 97 children (0.06%). Left in for this run and stated as a limitation; set to missing in any rebuild.
- XGBoost takes NaN as-is; logistic regression has a median imputer with missing indicators inside the pipeline.
- Random forest and MLP (optional in the training protocol) were not re-run.
