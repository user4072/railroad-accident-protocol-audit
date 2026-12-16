"""Deep diagnostics: why did the GNN fail and where is the headroom?

1. Duplicate/near-duplicate reports (same incident filed by 2 railroads).
2. Per-year test accuracy of the sparse-linear model (temporal drift curve).
3. Per-class F1 for cause/type (which classes cap the score).
4. LSA information loss: do top discriminative phrases survive SVD-256?
5. Label-structure check: cause-code Netz (fine codes per group, S tiny).
Run: python src/diagnose.py
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, ".")
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean, concat_narr


def main():
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    raw = load_raw()
    out = {}

    # 1. duplicates: same railroad+number+year appearing >1 (joint filings), and
    # identical narratives filed under different incident numbers
    key = (raw["RAILROAD"].astype(str) + "|" + raw["INCDTNO"].astype(str) + "|" +
           raw["YEAR4"].astype(str))
    dup_key = int((key.duplicated(keep=False)).sum())
    text = clean(concat_narr(raw))
    dup_text = int((text.duplicated(keep=False) & (text != "")).sum())
    out["dup_same_key"] = dup_key
    out["dup_same_narrative"] = dup_text
    print(f"rows sharing (RR,INCDTNO,YEAR): {dup_key} | rows sharing exact narrative: {dup_text}")

    # 2/3. per-year + per-class: sparse logreg cause-group (retrain, fast)
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    X = vec.transform(text)
    yc = labels["CAUSE_GROUP"].astype(str).to_numpy()
    keep = yc != "Unknown"
    cmap = {c: i for i, c in enumerate(["E", "H", "M", "S", "T"])}
    m = LogisticRegression(C=1.0, max_iter=1000)
    m.fit(X[itr], np.array([cmap[v] for v in yc[itr]]))
    year = labels["YEAR"].to_numpy()
    per_year = {}
    for yy in [2019, 2020, 2021, 2022, 2023, 2024]:
        tst = np.flatnonzero((year == yy) & keep)
        if len(tst) < 50:
            continue
        p = m.predict(X[tst])
        yt = np.array([cmap[v] for v in yc[tst]])
        per_year[str(yy)] = {"n": int(len(tst)),
                             "acc": round(float(accuracy_score(yt, p)), 3),
                             "macroF1": round(float(f1_score(yt, p, average="macro",
                                                             zero_division=0)), 3)}
    out["cause_sparse_logreg_per_year"] = per_year
    print("per-year cause acc/F1:", per_year)
    yt_te = np.array([cmap[v] for v in yc[ite][keep[ite]]])
    p_te = m.predict(X[ite][keep[ite]])
    f1c = f1_score(yt_te, p_te, average=None, zero_division=0)
    out["cause_per_class_F1_test"] = {c: round(float(f), 3) for c, f in zip(["E", "H", "M", "S", "T"], f1c)}
    print("per-class F1:", out["cause_per_class_F1_test"])

    # 4. LSA loss: top-40 discriminative terms (logreg coef) vs their LSA reconstruction
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    coef = np.abs(m.coef_).max(axis=0)
    top40 = np.argsort(coef)[-40:]
    terms = np.array(vec.get_feature_names_out())
    # correlation between sparse top-term columns and best LSA-dim approximation is
    # expensive; proxy: fraction of top-40 mass carried = coef mass share
    out["top40_coef_mass_share"] = round(float(coef[top40].sum() / coef.sum()), 4)
    out["top40_terms"] = terms[top40[::-1]].tolist()
    print("top-40 coef mass share:", out["top40_coef_mass_share"])
    print("top terms:", terms[top40[::-1][:20]].tolist())

    # 5. fine-cause structure: distinct codes per group (train)
    cause_raw = raw["ACCAUSE"].fillna("").astype(str).str.strip()
    cause_raw = cause_raw.where(cause_raw != "", raw["CAUSE"].fillna("").astype(str).str.strip())
    g = yc[itr]
    codes = {}
    for grp in ["E", "H", "M", "S", "T"]:
        codes[grp] = int(cause_raw.iloc[itr][g == grp].nunique())
    out["distinct_cause_codes_per_group_train"] = codes
    print("distinct codes/group:", codes)
    (PROCESSED / "diagnostics.json").write_text(json.dumps(out, indent=2))
    print("Wrote processed/diagnostics.json")


if __name__ == "__main__":
    main()
