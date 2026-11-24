"""Milestone 5 data-ingestion facts and the set-based comparison with the Milestone 3 file.

    .venv/bin/python src/m5_data_checks.py      # writes outputs_m5/tables/m5_t15_*.csv and merges "data_checks" into results.json

Why a set comparison: ASER's child IDs do not link the sheets, so comparing the enriched file with the Milestone 3 file row by row
(sorted by district and child ID) lines up different children and says nothing. Compared as multisets (which values occur, how often,
ignoring row order), every child-level variable is either identical to Milestone 3 or it is not; only the three household features,
which now arrive through the household-ID join, can legitimately differ.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C          # noqa: E402
import m5_config as C5      # noqa: E402

CHILD_LEVEL = ["district", "out_of_school", "age", "female", "urban", "female_x_urban", "bform", "any_disability",
               "province_Sindh", "province_Khyber Pakhtuknkhwa", "province_Balochistan", "province_Islamabad Capital Territory"]
HOUSEHOLD_LEVEL = ["assets_n", "digital_n", "house"]
VILLAGE_COUNTS = ["v_n_govt_schools", "v_n_private_schools", "v_n_pef_schools", "v_n_ngo_schools", "v_n_special_schools", "v_n_madrassas", "v_n_schools_total"]
CODE_VALUES = (99, 300)
SHEETS = [  # the six published ASER 2025 sheets as the builder's log records them (rows after loading)
    ("Child", "child", 186_358, "-", "the modelling frame: 161,803 children aged 5-16 with a valid enrolment status"),
    ("Household", "household", 117_058, "prov + dist + psu + hhid", "asset count, digital count, housing (the three household core features) and the household-extras block"),
    ("Parents", "household", 117_058, "prov + dist + psu + hhid", "parents block"),
    ("Village", "PSU (area)", 5_863, "prov + dist + psu", "village block"),
    ("Govtschool", "PSU (area)", 5_632, "prov + dist + psu", "government-school part of the schools block"),
    ("Pvtschool", "PSU (area)", 2_684, "prov + dist + psu", "private-school part of the schools block"),
]
LEAKAGE_EXCLUDED = "H24, H28, H30a-H30f (household questions that describe the child's schooling or its cost, so they would restate the outcome)"
# Agreement between a child's own area code and the area code of the household / village record it was joined to. These come from the
# team's check on the source sheets, which are not in this repository (the builder ran on the data owner's machine); quoted, not recomputed.
LINK_AGREEMENT_SOURCE_CHECK = {"child_vs_household_urban": 0.85, "child_vs_village_urban": 0.68}


def multiset_equal(a: pd.Series, b: pd.Series) -> bool:
    return a.value_counts(dropna=False).sort_index().equals(b.value_counts(dropna=False).sort_index())


def total_variation(a: pd.Series, b: pd.Series) -> float:
    pa, pb = a.value_counts(normalize=True, dropna=False), b.value_counts(normalize=True, dropna=False)
    idx = pa.index.union(pb.index); return float(0.5 * (pa.reindex(idx, fill_value=0) - pb.reindex(idx, fill_value=0)).abs().sum())


def compute(m3: pd.DataFrame | None = None, enr: pd.DataFrame | None = None) -> dict:
    """All checks as one dict (and the m5_t15-t17 tables); nothing is written to results.json here."""
    m3 = pd.read_csv(C5.M3_CSV, low_memory=False) if m3 is None else m3
    enr = pd.read_csv(C5.ENRICHED_CSV, low_memory=False) if enr is None else enr
    out: dict = {"n_rows_m3": len(m3), "n_rows_enriched": len(enr), "p_core": len(C5.CORE_FEATURES),
                 "p_new": len(C5.MANIFEST["all_enriched_features"]) - len(C5.CORE_FEATURES), "p_total": len(C5.MANIFEST["all_enriched_features"])}

    # 1. set comparison, column by column and jointly ---------------------------------------------------------------
    rows = []
    for c in CHILD_LEVEL + HOUSEHOLD_LEVEL:
        same = multiset_equal(m3[c], enr[c])
        by_d = [multiset_equal(g3[c], ge[c]) for (_, g3), (_, ge) in zip(m3.sort_values("district").groupby("district"), enr.sort_values("district").groupby("district"))]
        rows.append({"variable": c, "level": "child" if c in CHILD_LEVEL else "household", "identical_as_set": same,
                     "districts_identical_as_set": int(sum(by_d)), "districts_total": len(by_d), "total_variation_distance": total_variation(m3[c], enr[c]),
                     "mean_m3": float(m3[c].astype(float).mean()) if c != "district" else np.nan, "mean_enriched": float(enr[c].astype(float).mean()) if c != "district" else np.nan})
    joint_m3 = m3.groupby(CHILD_LEVEL).size().sort_index(); joint_en = enr.groupby(CHILD_LEVEL).size().sort_index()
    out["child_level_joint_multiset_identical"] = bool(joint_m3.equals(joint_en))
    out["child_level_variables"] = CHILD_LEVEL; out["household_variables"] = HOUSEHOLD_LEVEL
    comp = pd.DataFrame(rows); comp.to_csv(C5.TABLES_DIR / "m5_t15_set_comparison_with_m3.csv", index=False)
    out["set_comparison"] = comp.to_dict(orient="records")
    # how many children carry a different household value? Not knowable child by child (no link), but the share of value mass that moved is
    out["household_total_variation"] = {c: total_variation(m3[c], enr[c]) for c in HOUSEHOLD_LEVEL}
    out["link_agreement_source_check"] = LINK_AGREEMENT_SOURCE_CHECK

    # 2. ingestion facts ----------------------------------------------------------------------------------------------
    merge = pd.read_csv(C5.M5_DATA_DIR / "merge_report.csv"); rules = pd.read_csv(C5.M5_DATA_DIR / "missing_rule_decisions.csv"); attr = pd.read_csv(C5.M5_DATA_DIR / "attrition.csv")
    sheets = pd.DataFrame(SHEETS, columns=["sheet", "grain", "rows", "join_key", "used_for"])
    match = {"core_household_items": "Household", "household_extra": "Household", "parents": "Parents", "village": "Village", "school": "Govtschool / Pvtschool"}
    sheets["children_matched"] = sheets.sheet.map({"Household": merge.set_index("block").loc["household_extra", "match_rate"], "Parents": merge.set_index("block").loc["parents", "match_rate"],
                                                   "Village": merge.set_index("block").loc["village", "match_rate"], "Govtschool": merge.set_index("block").loc["school", "match_rate"],
                                                   "Pvtschool": merge.set_index("block").loc["school", "match_rate"], "Child": 1.0})
    sheets.to_csv(C5.TABLES_DIR / "m5_t16_sheets_and_joins.csv", index=False)
    out["sheets"] = sheets.to_dict(orient="records"); out["merge_report"] = merge.to_dict(orient="records"); out["attrition"] = attr.to_dict(orient="records")
    out["leakage_excluded"] = LEAKAGE_EXCLUDED
    dropped = rules[rules.decision.str.startswith("DROPPED")]
    out["missing_rule"] = {"threshold_pct": 50, "dropped": [{"feature": r.feature, "block": r.block, "pct_missing_all": float(r.pct_missing_all)} for r in dropped.itertuples()],
                           "kept_by_record_indicator": rules[rules.decision.str.contains("record indicator")].feature.tolist()}
    out["n_candidates_after_missing_rule"] = int(len(rules) - len(dropped))

    # 3. code values (99, 300) in the village counts; the builder removed negative counts only ----------------------------
    cv = []
    for c in VILLAGE_COUNTS:
        s = enr[c]; is_code = s.isin(CODE_VALUES) | (s >= 99)
        cv.append({"feature": c, "children_with_code": int(is_code.sum()), "share_children": float(is_code.mean()),
                   "psus_with_code": int(enr.loc[is_code, "psu"].nunique()) if "psu" in enr else None, "max_value": float(s.max()),
                   "max_plausible": float(s[~is_code].max())})
    cv = pd.DataFrame(cv); cv.to_csv(C5.TABLES_DIR / "m5_t17_village_code_values.csv", index=False)
    out["village_code_values"] = cv.to_dict(orient="records")
    any_code = enr[VILLAGE_COUNTS].ge(99).any(axis=1); out["children_with_any_village_code"] = int(any_code.sum()); out["share_children_with_any_village_code"] = float(any_code.mean())

    # 4. private-school attendance ratio -------------------------------------------------------------------------------
    att = enr["s_pvt_student_attendance"]
    out["pvt_attendance"] = {"n_present": int(att.notna().sum()), "share_present": float(att.notna().mean()), "unique_values": [float(v) for v in sorted(att.dropna().unique())][:5],
                             "note": "Constant 1.0 wherever present. The builder divides attendance by enrolment and blanks ratios above 1, so a constant 1.0 means "
                                     "the private-school sheet records attendance equal to enrolment. The raw sheet is not in this repository; the owner's check is "
                                     "(pvt.psattandance == pvt.psenr).mean(): near 1 means a source-data issue, not a builder artefact."}
    gov = enr["s_govt_student_attendance"]; out["govt_attendance"] = {"mean": float(gov.mean()), "share_equal_1": float((gov == 1).mean()), "n_present": int(gov.notna().sum())}

    return out


def main() -> dict:
    """Run the checks and merge them into outputs_m5/results.json under "data_checks" (the full pipeline does the same inside m5_run_all)."""
    out = compute()
    path = C5.OUT_DIR / "results.json"
    R = json.load(open(path)) if path.exists() else {}
    R["data_checks"] = out; json.dump(R, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: v for k, v in out.items() if k not in ("set_comparison", "sheets", "merge_report")}, indent=1, default=str))
    print(pd.DataFrame(out["set_comparison"]).round(4).to_string()); print(pd.DataFrame(out["village_code_values"]).to_string())
    return out


if __name__ == "__main__":
    main()
