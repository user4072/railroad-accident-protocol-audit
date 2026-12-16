"""Central config: paths, splits, features, targets."""
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW_FILES = [BASE / "RailIncidentData.csv", BASE / "2023.csv", BASE / "2024.csv"]
PROCESSED = BASE / "processed"
PROCESSED.mkdir(exist_ok=True)

# Temporal splits (no shuffling across years -> tests drift)
TRAIN_YEARS = list(range(2012, 2019))   # 2012-2018
VAL_YEARS = [2019, 2020]
TEST_YEARS = [2021, 2022, 2023, 2024]

RANDOM_STATE = 42

# Leakage-safe antecedent features only (nothing assigned post-investigation)
NUMERIC = ["MONTH", "DAY", "TIMEHR", "TIMEMIN", "TEMP", "TRNSPD", "TONS",
           "TRKDNSTY", "Latitude", "Longitud"]
CATEGORICAL_LOW = ["AMPM", "VISIBLTY", "WEATHER", "TYPSPD", "TRNDIR", "TYPEQ",
                   "EQATT", "TRKCLAS", "TYPTRK", "SIGNAL", "MOPERA",
                   "ADJUNCT1", "ADJUNCT2", "ADJUNCT3", "REGION", "STATE"]
CATEGORICAL_HIGH = ["RAILROAD", "STCNTY"]  # frequency/target-encoded

# Post-hoc columns — NEVER as inputs for Task A
FORBIDDEN = ["CAUSE", "CAUSE2", "ACCAUSE", "ACCTRK", "ACCTRKCL", "EQPDMG",
             "TRKDMG", "ACCDMG", "TOTINJ", "TOTKLD", "CASKLD", "CASINJ",
             "CASKLDRR", "CASINJRR"] + [f"NARR{i}" for i in range(1, 16)]

TYPE_NAMES = {
    "1": "Derailment", "2": "Head-on", "3": "Rear-end", "4": "Side",
    "5": "Raking", "6": "Broken-train", "7": "Hwy-rail-xing",
    "8": "RR-xing", "9": "Obstruction", "10": "Explosion",
    "11": "Fire-rupture", "12": "Other-impact", "13": "Other",
}
