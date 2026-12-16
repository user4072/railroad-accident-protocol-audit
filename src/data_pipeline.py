"""Leakage-safe data pipeline: load -> clean -> targets -> temporal splits.
Outputs to processed/: features.parquet, labels.csv, splits.json, report.json
Run: python src/data_pipeline.py
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from config import (BASE, RAW_FILES, PROCESSED, TRAIN_YEARS, VAL_YEARS,
                    TEST_YEARS, TYPE_NAMES)

YEAR_COL = "YEAR4"


def load_raw() -> pd.DataFrame:
    # NOTE: 2023/2024 files have a trailing extra empty field (146 vs 145 cols)
    # and pandas misparses them (drops first field). csv module parses correctly,
    # so load with csv and truncate to header width.
    import csv as _csv
    frames = []
    for f in RAW_FILES:
        with open(f, "r", encoding="latin1", newline="") as fh:
            rdr = _csv.reader(fh)
            hdr = next(rdr)
            rows = [r[: len(hdr)] for r in rdr]  # drop trailing extra field
        frames.append(pd.DataFrame(rows, columns=hdr))
    df = pd.concat(frames, ignore_index=True)
    return df


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.strip().replace({"": np.nan, ".": np.nan}),
                         errors="coerce")


def normalize_type(s: pd.Series) -> pd.Series:
    """'01' and '1' -> '1'. Unknown -> 'other'."""
    out = []
    for v in s.fillna("").astype(str):
        v = v.strip()
        if v == "":
            out.append("unknown")
            continue
        try:
            out.append(str(int(float(v))))
        except ValueError:
            out.append("unknown")
    return pd.Series(out, index=s.index)


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    accdmg = to_num(df["ACCDMG"]).fillna(0)
    totinj = to_num(df["TOTINJ"]).fillna(0)
    totkld = to_num(df["TOTKLD"]).fillna(0)
    year = to_num(df[YEAR_COL])

    # Severity tier: High if costly or any casualty
    sev = pd.Series("Medium", index=df.index)
    low_mask = (accdmg < 50_000) & (totinj == 0) & (totkld == 0)
    high_mask = (accdmg >= 250_000) | (totinj > 0) | (totkld > 0)
    sev[low_mask] = "Low"
    sev[high_mask] = "High"

    cause = df["ACCAUSE"].fillna("").str.strip()
    fallback = df["CAUSE"].fillna("").str.strip()
    cause = cause.where(cause != "", fallback)
    cause_group = cause.str[:1].where(cause.str[:1].isin(list("HTEMS")), "Unknown")

    return pd.DataFrame({
        "YEAR": year,
        "TYPE_NORM": normalize_type(df["TYPE"]),
        "CAUSE_GROUP": cause_group,
        "ACCDMG": accdmg,
        "LOG_DMG": np.log1p(accdmg),
        "TOTINJ": totinj,
        "TOTKLD": totkld,
        "SEVERITY": sev,
    })


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    from config import NUMERIC, CATEGORICAL_LOW, CATEGORICAL_HIGH
    feat = pd.DataFrame(index=df.index)
    for c in NUMERIC:
        feat[c] = to_num(df[c]) if c in df.columns else np.nan
    for c in CATEGORICAL_LOW + CATEGORICAL_HIGH:
        feat[c] = df[c].astype(str).str.strip() if c in df.columns else ""
        feat[c] = feat[c].replace({"": "MISSING", "nan": "MISSING", ".": "MISSING"})
    # time sanity
    feat["TIMEHR"] = feat["TIMEHR"].clip(0, 23)
    feat["TRNSPD"] = feat["TRNSPD"].clip(0, 150)
    return feat


def main():
    PROCESSED.mkdir(exist_ok=True)
    print("Loading raw ...")
    df = load_raw()
    print(f"rows={len(df)} cols={len(df.columns)}")
    labels = build_targets(df)
    feats = clean_features(df)
    labels["YEAR"] = labels["YEAR"].astype(int)

    # temporal splits
    train_m = labels["YEAR"].isin(TRAIN_YEARS)
    val_m = labels["YEAR"].isin(VAL_YEARS)
    test_m = labels["YEAR"].isin(TEST_YEARS)
    print(f"train={train_m.sum()} val={val_m.sum()} test={test_m.sum()}")
    assert train_m.sum() > 0 and val_m.sum() > 0 and test_m.sum() > 0

    feats.to_parquet(PROCESSED / "features.parquet", index=False)
    labels.to_csv(PROCESSED / "labels.csv", index=False)
    (PROCESSED / "splits.json").write_text(json.dumps({
        "train_idx": np.flatnonzero(train_m.values).tolist(),
        "val_idx": np.flatnonzero(val_m.values).tolist(),
        "test_idx": np.flatnonzero(test_m.values).tolist(),
        "train_years": TRAIN_YEARS, "val_years": VAL_YEARS,
        "test_years": TEST_YEARS,
    }))
    report = {
        "n_total": int(len(df)),
        "severity_dist": labels["SEVERITY"].value_counts().to_dict(),
        "severity_by_split": {
            "train": labels.loc[train_m, "SEVERITY"].value_counts().to_dict(),
            "val": labels.loc[val_m, "SEVERITY"].value_counts().to_dict(),
            "test": labels.loc[test_m, "SEVERITY"].value_counts().to_dict(),
        },
        "cause_group_dist": labels["CAUSE_GROUP"].value_counts().to_dict(),
        "type_norm_top": labels["TYPE_NORM"].value_counts().head(15).to_dict(),
        "accdmg_median": float(labels["ACCDMG"].median()),
        "accdmg_p90": float(labels["ACCDMG"].quantile(0.9)),
        "totinj_sum": float(labels["TOTINJ"].sum()),
        "totkld_sum": float(labels["TOTKLD"].sum()),
    }
    (PROCESSED / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("Wrote processed/features.parquet, labels.csv, splits.json, report.json")


if __name__ == "__main__":
    main()
