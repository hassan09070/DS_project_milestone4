"""Milestone 5 settings: enriched ASER 2025 file, feature blocks, ablation order, protected attributes.

Everything not listed here is inherited from the Milestone 4 `config` module (paths, RANDOM_STATE, threshold grid, cost ratios).
"""
from __future__ import annotations

import json

import config as C

M5_DATA_DIR = C.ROOT / "data" / "m5"
OUT_DIR = C.ROOT / "outputs_m5"
TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"
PRED_DIR = OUT_DIR / "predictions"
REPORT_DIR = C.REPORT_DIR
for _d in (TABLES_DIR, FIGURES_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ENRICHED_CSV = M5_DATA_DIR / "aser2025_enriched_training.csv"
M3_CSV = C.TRAINING_CSV                                   # the Milestone 3/4 file: the hold-out split is run on THIS file only
MANIFEST = json.load(open(M5_DATA_DIR / "feature_manifest.json"))

TARGET: str = MANIFEST["target"]
ID_COL: str = MANIFEST["id_col"]
GROUP_COL: str = MANIFEST["group_col"]
WEIGHT_COL: str = MANIFEST["weight_col"]
CORE_FEATURES: list[str] = MANIFEST["features"]
BLOCKS: dict[str, list[str]] = MANIFEST["feature_blocks"]
BLOCK_ORDER: list[str] = MANIFEST["block_order_for_ablation"]        # fixed before seeing results; never reordered
BINARY_FEATURES: set[str] = set(MANIFEST["binary_features"])
ORDINAL_AS_CATEGORICAL = {"house", "disaster_impact"}
STEP_NAMES = {f"B{i}": b for i, b in enumerate(BLOCK_ORDER)}         # B0 = m4_core ... B4 = school
BLOCK_LABELS = {"m4_core": "Core (Milestone 3/4 features)", "parents": "Parents", "household_extra": "Household extras",
                "village": "Village (supply)", "school": "Schools (supply)"}
DEMAND_BLOCKS = ["m4_core", "parents", "household_extra"]
SUPPLY_BLOCKS = ["village", "school"]
COLLINEAR_FOR_LOGIT = ["v_n_schools_total"]                          # sum of the other village counts: left out of the odds-ratio model

# Hold-out figures from the Milestone 4 report; the recreated split must reproduce them exactly
M4_HOLDOUT = {"districts": 29, "rows": 32_516, "positives": 4_068, "train_districts": 109, "train_rows": 129_287}
M4_RESULTS = json.load(open(C.OUT_DIR / "results.json")) if (C.OUT_DIR / "results.json").exists() else None

# Fairness audit (same six attributes as Milestone 4; poverty is assets_n <= 2 as the brief specifies)
POVERTY_ASSETS_LE = 2
PROTECTED = {
    "female":         {"label": "Gender",         "priv": 0, "unpriv": 1, "names": {0: "Boys", 1: "Girls"}},
    "urban":          {"label": "Area",           "priv": 1, "unpriv": 0, "names": {1: "Urban", 0: "Rural"}},
    "any_disability": {"label": "Disability",     "priv": 0, "unpriv": 1, "names": {0: "No disability", 1: "Disability"}},
    "bform":          {"label": "Legal identity", "priv": 1, "unpriv": 0, "names": {1: "B-form registered", 0: "Unregistered"}},
    "poor":           {"label": "Poverty",        "priv": 0, "unpriv": 1, "names": {0: "More than 2 assets", 1: "2 assets or fewer"}},
}
PROVINCE_REF = MANIFEST["reference_province"]
PROVINCE_EXCLUDE = ["Islamabad Capital Territory"]                   # no hold-out rows

# Searches
XGB_N_ITER = 30
PSI_BINS = 10
PSI_BANDS = {"stable": 0.10, "moderate": 0.25}                      # < 0.10 stable, 0.10-0.25 moderate, > 0.25 large
TOP_DRIFT_PLOTS = 6
N_BOOT = 1000
