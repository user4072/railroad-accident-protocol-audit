"""Literature-matched binary tasks (same task, same metrics as published work).

T1 derail-vs-rest (Bridgelall: XGB CA 0.828 / AUC 0.888 / F1 0.875; ANN 0.786/0.838).
T2 human-caused-vs-rest (Zhang: RF AUC 0.872 struct / 0.889 text; MLP 0.820).
Feature sets: antecedent-only (their setting) vs +narratives (our coding setting).
Models: logreg / HGB / XGB (+ sparse-logreg for narrative sets). Temporal splits.
Metrics mirror Bridgelall Table 13: AUC, CA, F1, PR, RC. Saves binary_lit.json.
Run: python src/binary_lit.py
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean as _clean, concat_narr as _concat


def scores(yt, pp):
    pr = (pp >= 0.5).astype(int)
    return {"AUC": round(float(roc_auc_score(yt, pp)), 4),
            "CA": round(float(accuracy_score(yt, pr)), 4),
            "F1": round(float(f1_score(yt, pr, zero_division=0)), 4),
            "PR": round(float(precision_score(yt, pr, zero_division=0)), 4),
            "RC": round(float(recall_score(yt, pr, zero_division=0)), 4)}


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    T = vec.transform(_clean(_concat(load_raw())))
    sc_tab = StandardScaler(with_mean=False).fit(csr_matrix(Xt))
    Atr = hstack([T[itr], sc_tab.transform(csr_matrix(Xt))]).tocsr()
    Av = hstack([T[iva], sc_tab.transform(csr_matrix(Xv))]).tocsr()
    Ate = hstack([T[ite], sc_tab.transform(csr_matrix(Xe))]).tocsr()
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc = StandardScaler().fit(Z[itr])
    Ftr = np.hstack([Xt, sc.transform(Z[itr])])
    Fv = np.hstack([Xv, sc.transform(Z[iva])])
    Fte = np.hstack([Xe, sc.transform(Z[ite])])
    tasks = {"derail_vs_rest": (labels["TYPE_NORM"].astype(str) == "1").to_numpy().astype(int),
             "human_vs_rest": (labels["CAUSE_GROUP"].astype(str) == "H").to_numpy().astype(int)}
    print({k: round(float(v[itr].mean()), 3) for k, v in tasks.items()})
    from sklearn.ensemble import HistGradientBoostingClassifier
    from xgboost import XGBClassifier
    out = {}
    for tname, y in tasks.items():
        ytr, yva, yte = y[itr], y[iva], y[ite]
        # antecedent-only (literature setting): logreg / HGB / XGB on tabular
        lr = LogisticRegression(C=0.5, max_iter=2000).fit(Xt, ytr)
        out[f"{tname}/tab/logreg"] = {"val": scores(yva, lr.predict_proba(Xv)[:, 1]),
                                      "test": scores(yte, lr.predict_proba(Xe)[:, 1])}
        hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                             random_state=42).fit(Xt, ytr)
        out[f"{tname}/tab/hgb"] = {"val": scores(yva, hgb.predict_proba(Xv)[:, 1]),
                                   "test": scores(yte, hgb.predict_proba(Xe)[:, 1])}
        xgb = XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist",
                            random_state=42, n_jobs=4).fit(Xt, ytr)
        out[f"{tname}/tab/xgb"] = {"val": scores(yva, xgb.predict_proba(Xv)[:, 1]),
                                   "test": scores(yte, xgb.predict_proba(Xe)[:, 1])}
        # +narratives (our coding setting): sparse logreg + dense HGB/XGB fusion
        sp_lr = LogisticRegression(C=1.0, max_iter=1000).fit(Atr, ytr)
        out[f"{tname}/narr/sparse-logreg"] = {
            "val": scores(yva, sp_lr.predict_proba(Av)[:, 1]),
            "test": scores(yte, sp_lr.predict_proba(Ate)[:, 1])}
        hgb2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              random_state=42).fit(Ftr, ytr)
        out[f"{tname}/narr/hgb-fusion"] = {
            "val": scores(yva, hgb2.predict_proba(Fv)[:, 1]),
            "test": scores(yte, hgb2.predict_proba(Fte)[:, 1])}
        xgb2 = XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist",
                             random_state=42, n_jobs=4).fit(Ftr, ytr)
        out[f"{tname}/narr/xgb-fusion"] = {
            "val": scores(yva, xgb2.predict_proba(Fv)[:, 1]),
            "test": scores(yte, xgb2.predict_proba(Fte)[:, 1])}
        print(f"== {tname} (test) ==")
        for k, v in out.items():
            if k.startswith(tname):
                print(f"  {k}: " + " ".join(f"{a}={b}" for a, b in v["test"].items()))
    (PROCESSED / "binary_lit.json").write_text(json.dumps(out, indent=2))
    print("Wrote processed/binary_lit.json")


if __name__ == "__main__":
    main()
