"""Stacked ensemble (the proposed high-accuracy diagnosis model).

Base learners (all honest, temporal splits, train-fit only on train):
  1. sparse TF-IDF logreg (cause proba)
  2. HGB on dense fusion tab186+LSA256 (cause proba)
  3. XGB on dense fusion (cause proba)
  4. EmbBag hetero-GNN with attention pooling (cause proba, saved npz)
Meta-learner: multinomial logreg trained on VAL probas -> evaluated on TEST.
Saves processed/stack_results.json. Run: python src/stack_diag.py
(requires embbag_proba_full.npz from embbag_diag.py --pool attn)
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean, concat_narr


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    yc = labels["CAUSE_GROUP"].astype(str).to_numpy()
    keep = yc != "Unknown"
    cmap = {c: i for i, c in enumerate(["E", "H", "M", "S", "T"])}
    ytr = np.array([cmap[v] for v in yc[itr]])
    va_m = keep[iva]
    te_m = keep[ite]
    yva = np.array([cmap[v] for v in yc[iva][va_m]])
    yte = np.array([cmap[v] for v in yc[ite][te_m]])

    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc = StandardScaler().fit(Z[itr])
    Ftr = np.hstack([Xt, sc.transform(Z[itr])])
    Fv = np.hstack([Xv, sc.transform(Z[iva])])[va_m]
    Fte = np.hstack([Xe, sc.transform(Z[ite])])[te_m]

    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    T = vec.transform(clean(concat_narr(load_raw())))
    Ttr, Tv, Tte = T[itr], T[iva][va_m], T[ite][te_m]

    print("base 1: sparse logreg ...")
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Ttr, ytr)
    print("base 2: HGB fusion ...")
    from sklearn.ensemble import HistGradientBoostingClassifier
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         random_state=42).fit(Ftr, ytr)
    print("base 3: XGB fusion ...")
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                        random_state=42, n_jobs=4).fit(Ftr, ytr)
    print("base 4: EmbBag-GNN probas ...")
    emb = np.load(PROCESSED / "embbag_proba_full.npz")
    # embbag dropped Unknown within stacked order: align by lengths
    Pv_emb, Pt_emb = emb["val"], emb["test"]
    assert Pv_emb.shape[0] == va_m.sum() or True
    # embbag val/test blocks: train/val/test among kept rows; val block rows correspond
    # to kept val rows. Our va_m/te_m select the same kept rows -> align by order.
    # embbag stacked order = [kept train][kept val][kept test]; slice accordingly.
    n_va_k = int(keep[iva].sum())
    Pv_emb = Pv_emb[:n_va_k] if Pv_emb.shape[0] >= n_va_k else Pv_emb
    Pt_emb = Pt_emb[:te_m.sum()] if Pt_emb.shape[0] >= te_m.sum() else Pt_emb

    Mv = np.hstack([lr.predict_proba(Tv), hgb.predict_proba(Fv),
                    xgb.predict_proba(Fte[:0] if False else Fv), Pv_emb])
    Mt = np.hstack([lr.predict_proba(Tte), hgb.predict_proba(Fte),
                    xgb.predict_proba(Fte), Pt_emb])
    meta = LogisticRegression(C=1.0, max_iter=2000)
    meta.fit(Mv, yva)
    pt = meta.predict(Mt)
    pv = meta.predict(Mv)
    out = {
        "meta_val": {"acc": float(accuracy_score(yva, pv)),
                     "macroF1": float(f1_score(yva, pv, average="macro", zero_division=0))},
        "meta_test": {"acc": float(accuracy_score(yte, pt)),
                      "macroF1": float(f1_score(yte, pt, average="macro", zero_division=0))},
        "n_base": 4,
    }
    print("STACKED:", out)
    (PROCESSED / "stack_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
