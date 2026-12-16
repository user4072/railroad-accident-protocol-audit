"""Decompose the 0.84 -> 0.63 gap: leakage effect vs split effect.

Cell C: leaky inputs + temporal split  (isolates split effect: A - C)
Cell D: clean inputs + random 80/20     (isolates leakage effect: A - D)
Together with reproduce_thesis.py: full 2x2 table for the manuscript.
Run: python src/decompose_effects.py
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.reproduce_thesis import freq_append, leaky_frame, report, xgb_thesis
from src.data_pipeline import load_raw


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    ytype = labels["TYPE_NORM"].astype(str)
    classes = np.array(sorted(ytype.unique()))
    cmap = {c: i for i, c in enumerate(classes)}
    y = ytype.map(cmap).to_numpy()
    out = json.loads((PROCESSED / "thesis_reproduction.json").read_text())
    res = {k: v for k, v in out.items() if k != "classes"}

    raw = load_raw()
    lk = leaky_frame(raw)
    num_lk = ["EQPDMG", "TRKDMG", "ACCDMG", "HIGHSPD", "TOTINJ", "TOTKLD"]
    from sklearn.preprocessing import StandardScaler

    # ---------- Cell C: leaky + temporal ----------
    print("\n== Cell C (leaky inputs + temporal split) ==")
    Xt0, Xv0, Xe0 = build_X(feats, itr, iva, ite)
    sc = StandardScaler().fit(lk[num_lk].iloc[itr].to_numpy())
    Ntr = sc.transform(lk[num_lk].iloc[itr].to_numpy())
    Nv = sc.transform(lk[num_lk].iloc[iva].to_numpy())
    Nte = sc.transform(lk[num_lk].iloc[ite].to_numpy())
    XtrC, XvC, XteC = freq_append(
        np.hstack([Xt0, Ntr]), np.hstack([Xv0, Nv]), np.hstack([Xe0, Nte]),
        lk["CAUSE"].iloc[itr], lk["CAUSE"].iloc[iva], lk["CAUSE"].iloc[ite])
    XtrC, XvC, XteC = freq_append(
        XtrC, XvC, XteC,
        lk["ACCAUSE"].iloc[itr], lk["ACCAUSE"].iloc[iva], lk["ACCAUSE"].iloc[ite])
    tr_classes = np.array(sorted(set(y[itr])))
    remap = {c: i for i, c in enumerate(tr_classes)}
    ytr = np.array([remap[v] for v in y[itr]])
    te_m = np.isin(y[ite], tr_classes)
    yte = np.array([remap[v] for v in y[ite][te_m]])
    mC = xgb_thesis()
    mC.fit(XtrC, ytr)
    res["cellC_leaky_temporal_test"] = report("C: leaky + temporal (2021-2024)",
                                              yte, mC.predict(XteC[te_m]))

    # ---------- Cell D: clean + random ----------
    print("\n== Cell D (clean inputs + random 80/20) ==")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    trD, teD = next(sss.split(feats, y))
    XtrD, XteD, _ = build_X(feats, trD, teD, teD)
    mD = xgb_thesis()
    mD.fit(XtrD, y[trD])
    res["cellD_clean_random_test"] = report("D: clean + random 80/20",
                                            y[teD], mD.predict(XteD))
    res["classes"] = list(classes)
    (PROCESSED / "thesis_reproduction.json").write_text(json.dumps(res, indent=2))
    print("\n2x2 table:")
    for k, v in res.items():
        if isinstance(v, dict) and "accuracy" in v:
            print(f"  {k}: acc={v['accuracy']:.3f} macroF1={v['macroF1']:.3f}")


if __name__ == "__main__":
    main()
