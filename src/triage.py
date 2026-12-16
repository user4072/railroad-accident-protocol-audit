"""Binary triage tasks (diagnosis track): operational report-routing problems.

- DERAIL: TYPE_NORM == '1' vs rest (derailment routing)
- TRACK_CAUSE: CAUSE_GROUP == 'T' vs rest (track-crew dispatch)
Inputs: sparse TF-IDF + standardized tabular (honest: narratives + antecedents only).
Temporal splits. Models: LogReg(sparse fusion) + XGB(dense LSA fusion).
Run: python src/triage.py
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean, concat_narr


def run(name, y, itr, iva, ite, Atr, Av, At):
    print(f"\n== {name} (pos_rate train={y[itr].mean():.3f}) ==")
    m = LogisticRegression(C=1.0, max_iter=1000)
    m.fit(Atr, y[itr])
    out = {}
    for split, yt, A in [("val", y[iva], Av), ("test", y[ite], At)]:
        p = m.predict(A)
        s = m.decision_function(A)
        out[split] = {"accuracy": float(accuracy_score(yt, p)),
                      "F1": float(f1_score(yt, p, zero_division=0)),
                      "AUROC": float(roc_auc_score(yt, s)),
                      "AUPRC": float(average_precision_score(yt, s))}
        print(f"[triage/{name}/logreg-sparse-fusion] {split}: " + " ".join(
            f"{k}={v:.3f}" for k, v in out[split].items()))
    return out


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    sc = StandardScaler().fit(Xt)
    Ds = [csr_matrix(sc.transform(M)) for M in (Xt, Xv, Xe)]
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    print("Transforming narratives ...")
    T = vec.transform(clean(concat_narr(load_raw())))
    Atr = hstack([T[itr], Ds[0]]).tocsr()
    Av, At = hstack([T[iva], Ds[1]]).tocsr(), hstack([T[ite], Ds[2]]).tocsr()
    print("fusion:", Atr.shape)
    res = {}
    res["derail"] = run("derail_vs_rest",
                        (labels["TYPE_NORM"].astype(str) == "1").to_numpy().astype(int),
                        itr, iva, ite, Atr, Av, At)
    res["track_cause"] = run("track_cause_vs_rest",
                             (labels["CAUSE_GROUP"].astype(str) == "T").to_numpy().astype(int),
                             itr, iva, ite, Atr, Av, At)
    (PROCESSED / "triage_results.json").write_text(json.dumps(res, indent=2))
    print("\nWrote processed/triage_results.json")


if __name__ == "__main__":
    main()
