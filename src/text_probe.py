"""Sparse TF-IDF + linear probe: ceiling check for narrative signal (diagnosis track).

Full 17k-dim sparse TF-IDF (train-fit vectorizer reloaded) + LogisticRegression.
Targets: CAUSE_GROUP | TYPE_NORM. Temporal splits. Fast (<2 min).
Run: python src/text_probe.py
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


def run_target(y_all, itr, iva, ite, Xtr, Xva, Xte, name, drop=()):
    keep = sorted(set(y_all[itr]) - set(drop))
    cmap = {c: i for i, c in enumerate(keep)}
    va_m = np.isin(y_all[iva], keep)
    te_m = np.isin(y_all[ite], keep)
    ytr = np.array([cmap[v] for v in y_all[itr]])
    yva = np.array([cmap[v] for v in y_all[iva][va_m]])
    yte = np.array([cmap[v] for v in y_all[ite][te_m]])
    m = LogisticRegression(C=1.0, max_iter=1000)
    m.fit(Xtr, ytr)
    for split, yt, X in [("val", yva, Xva[va_m]), ("test", yte, Xte[te_m])]:
        p = m.predict(X)
        print(f"[{name}] {split}: acc={accuracy_score(yt, p):.3f} "
              f"macroF1={f1_score(yt, p, average='macro', zero_division=0):.3f}")
    return m


def main():
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    print("Transforming narratives ...")
    raw = load_raw()
    X = vec.transform(clean(concat_narr(raw)))
    print("sparse matrix:", X.shape)
    run_target(labels["CAUSE_GROUP"].astype(str).to_numpy(), itr, iva, ite,
               X[itr], X[iva], X[ite], "cause_group/sparse-tfidf-logreg", drop=("Unknown",))
    run_target(labels["TYPE_NORM"].astype(str).to_numpy(), itr, iva, ite,
               X[itr], X[iva], X[ite], "acc_type/sparse-tfidf-logreg")


if __name__ == "__main__":
    main()
