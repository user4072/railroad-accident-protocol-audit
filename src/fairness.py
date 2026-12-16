"""U3: per-railroad fairness slices (severity + cause-group).

Groups: top-4 railroads by volume + rest (shortlines/regionals pooled).
Models: severity HGB (antecedent-only) + cause sparse-logreg (narratives).
Reports per-slice acc/macro-F1 + predicted-vs-actual High/severity rates (parity).
Temporal test only. Saves processed/fairness.json. Run: python src/fairness.py
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED, RANDOM_STATE
from src.data_pipeline import load_raw
from src.text_features import clean as _clean, concat_narr as _concat


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    rr = feats["RAILROAD"].astype(str).to_numpy()
    top4 = pd.Series(rr[itr]).value_counts().head(4).index.tolist()
    print("top railroads:", top4)
    grp = np.array([r if r in top4 else "OTHER" for r in rr])

    # severity HGB
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    y = labels["SEVERITY"].astype(str)
    cls = np.array(sorted(y.unique()))
    cmap = {c: i for i, c in enumerate(cls)}
    yi = y.map(cmap).to_numpy()
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                         random_state=RANDOM_STATE).fit(Xt, yi[itr])
    ps = hgb.predict(Xe)
    # cause sparse logreg
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    T = vec.transform(_clean(_concat(load_raw())))
    yc = labels["CAUSE_GROUP"].astype(str).to_numpy()
    keep = yc != "Unknown"
    cmap2 = {c: i for i, c in enumerate(["E", "H", "M", "S", "T"])}
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(T[itr], np.array([cmap2[v] for v in yc[itr]]))
    te_keep = keep[ite]
    pc = lr.predict(T[ite][te_keep])
    out = {"top_railroads": top4, "slices": {}}
    for gname in top4 + ["OTHER"]:
        m = (grp[ite] == gname)
        d = {"n": int(m.sum())}
        if m.sum() > 100:
            d["sev_acc"] = round(float(accuracy_score(yi[ite][m], ps[m])), 4)
            d["sev_macroF1"] = round(float(f1_score(yi[ite][m], ps[m], average="macro",
                                                    zero_division=0)), 4)
            d["actual_high_rate"] = round(float((yi[ite][m] == cmap["High"]).mean()), 4)
            d["pred_high_rate"] = round(float((ps[m] == cmap["High"]).mean()), 4)
        m2 = (grp[ite][te_keep] == gname)
        if m2.sum() > 100:
            yt2 = np.array([cmap2[v] for v in yc[ite][te_keep][m2]])
            d["cause_n"] = int(m2.sum())
            d["cause_acc"] = round(float(accuracy_score(yt2, pc[m2])), 4)
            d["cause_macroF1"] = round(float(f1_score(yt2, pc[m2], average="macro",
                                                     zero_division=0)), 4)
        out["slices"][gname] = d
    f1s = [v["sev_macroF1"] for v in out["slices"].values() if "sev_macroF1" in v]
    accs = [v["cause_acc"] for v in out["slices"].values() if "cause_acc" in v]
    out["gaps"] = {"sev_F1_maxmin": round(float(max(f1s) - min(f1s)), 4),
                   "cause_acc_maxmin": round(float(max(accs) - min(accs)), 4)}
    print(json.dumps(out, indent=2))
    (PROCESSED / "fairness.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
