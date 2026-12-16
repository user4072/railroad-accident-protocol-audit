"""Reproduce the thesis 0.90 setup vs the honest protocol — same target, same model.

Target (from thesis Ch.4): accident TYPE (TYPE_NORM).
Setup A (thesis-like): random stratified 80/20 + leaky post-accident inputs
    (CAUSE, ACCAUSE, EQPDMG, TRKDMG, ACCDMG, TOTINJ, TOTKLD, HIGHSPD)
    + XGBoost(300, lr=0.1, depth=6, min_child_weight=1).
Setup B (honest): antecedent-only inputs + temporal split (2012-18/19-20/21-24)
    + identical XGBoost hyperparameters.
Run: python src/reproduce_thesis.py
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw, to_num


def leaky_frame(raw: pd.DataFrame) -> pd.DataFrame:
    lk = pd.DataFrame(index=raw.index)
    lk["CAUSE"] = raw["CAUSE"].astype(str).str.strip().replace({"": "MISSING"})
    lk["ACCAUSE"] = raw["ACCAUSE"].astype(str).str.strip().replace({"": "MISSING"})
    for c in ["EQPDMG", "TRKDMG", "ACCDMG", "HIGHSPD", "TOTINJ", "TOTKLD"]:
        lk[c] = np.log1p(to_num(raw[c]).fillna(0).clip(0))
    return lk


def freq_append(Xtr, Xva, Xte, strs_tr, strs_va, strs_te):
    freq = strs_tr.value_counts(normalize=True)
    cols = [strs_tr.map(freq).fillna(0.0).to_numpy().reshape(-1, 1),
            strs_va.map(freq).fillna(0.0).to_numpy().reshape(-1, 1),
            strs_te.map(freq).fillna(0.0).to_numpy().reshape(-1, 1)]
    return (np.hstack([Xtr, cols[0]]), np.hstack([Xva, cols[1]]),
            np.hstack([Xte, cols[2]]))


def xgb_thesis():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                         min_child_weight=1, tree_method="hist",
                         random_state=42, n_jobs=4)


def report(name, yt, yp):
    acc = accuracy_score(yt, yp)
    mf1 = f1_score(yt, yp, average="macro", zero_division=0)
    print(f"[{name}] accuracy={acc:.3f} macro-F1={mf1:.3f}")
    return {"accuracy": float(acc), "macroF1": float(mf1)}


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
    print("TYPE classes:", list(classes),
          "dist:", dict(zip(*np.unique(y, return_counts=True))))
    out = {}

    # ---------- Setup A: thesis-like ----------
    print("\n== Setup A (thesis-like: random 80/20 + leaky inputs) ==")
    raw = load_raw()
    lk = leaky_frame(raw)
    featsA = pd.concat([feats.reset_index(drop=True),
                        lk.reset_index(drop=True)], axis=1)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    trA, teA = next(sss.split(featsA, y))
    # numeric leaky cols scale badly vs one-hots: standardize via build_X-style;
    # simplest: build antecedent part with build_X then append leaky parts.
    Xa_tr0, Xa_te0, _ = build_X(feats, trA, teA, teA)
    num_lk = ["EQPDMG", "TRKDMG", "ACCDMG", "HIGHSPD", "TOTINJ", "TOTKLD"]
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(lk[num_lk].iloc[trA].to_numpy())
    Ntr = sc.transform(lk[num_lk].iloc[trA].to_numpy())
    Nte = sc.transform(lk[num_lk].iloc[teA].to_numpy())
    XtrA, XteA, _ = freq_append(
        np.hstack([Xa_tr0, Ntr]), np.hstack([Xa_te0, Nte]), np.hstack([Xa_te0, Nte]),
        lk["CAUSE"].iloc[trA], lk["CAUSE"].iloc[teA], lk["CAUSE"].iloc[teA])
    # second freq col for ACCAUSE
    XtrA, XteA, _ = freq_append(
        XtrA, XteA, XteA,
        lk["ACCAUSE"].iloc[trA], lk["ACCAUSE"].iloc[teA], lk["ACCAUSE"].iloc[teA])
    mA = xgb_thesis()
    mA.fit(XtrA, y[trA])
    out["setupA_thesis_like"] = report("A: random80/20 + CAUSE/ACCAUSE/*DMG/TOT*/HIGHSPD",
                                       y[teA], mA.predict(XteA))

    # ---------- Setup B: honest ----------
    print("\n== Setup B (honest: antecedent-only + temporal split) ==")
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    tr_classes = np.array(sorted(set(y[itr])))
    remap = {c: i for i, c in enumerate(tr_classes)}
    ytrB = np.array([remap[v] for v in y[itr]])
    va_m = np.isin(y[iva], tr_classes)
    te_m = np.isin(y[ite], tr_classes)
    yvaB = np.array([remap[v] for v in y[iva][va_m]])
    yteB = np.array([remap[v] for v in y[ite][te_m]])
    print(f"Setup B: {len(tr_classes)} train classes; "
          f"dropped {len(y[iva]) - va_m.sum()} val / {len(y[ite]) - te_m.sum()} test rare-class rows")
    mB = xgb_thesis()
    mB.fit(Xt, ytrB)
    out["setupB_val"] = report("B-val: antecedent-only, 2019-2020", yvaB,
                               mB.predict(Xv[va_m]))
    out["setupB_test"] = report("B-test: antecedent-only, 2021-2024", yteB,
                                mB.predict(Xe[te_m]))
    out["classes"] = list(classes)
    (PROCESSED / "thesis_reproduction.json").write_text(json.dumps(out, indent=2))
    print("\nWrote processed/thesis_reproduction.json")


if __name__ == "__main__":
    main()
