"""U2: severity stack (HGB + XGB + MLP + hetero-GNN; logreg meta on val probas).

Temporal splits; meta never sees test. Saves processed/stack_sev_results.json.
Requires gnn_sev_proba.npz (gnn_model.py --variant full). Run: python src/stack_sev.py
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, ".")
from src.baselines import auprc_ovr, build_X
from src.config import PROCESSED, RANDOM_STATE


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    y = labels["SEVERITY"].astype(str)
    cls = np.array(sorted(y.unique()))
    cmap = {c: i for i, c in enumerate(cls)}
    ytr, yva, yte = (y.iloc[itr].map(cmap).to_numpy(), y.iloc[iva].map(cmap).to_numpy(),
                     y.iloc[ite].map(cmap).to_numpy())
    print("base: HGB/XGB/MLP ...")
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                         random_state=RANDOM_STATE).fit(Xt, ytr)
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, tree_method="hist",
                        random_state=RANDOM_STATE, n_jobs=4).fit(Xt, ytr)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
                        alpha=1e-4, max_iter=500, early_stopping=True, validation_fraction=0.15,
                        n_iter_no_change=10, random_state=RANDOM_STATE).fit(Xt, ytr)
    g = np.load(PROCESSED / "gnn_sev_proba.npz")
    Mv = np.hstack([hgb.predict_proba(Xv), xgb.predict_proba(Xv), mlp.predict_proba(Xv),
                    g["val"]])
    Mt = np.hstack([hgb.predict_proba(Xe), xgb.predict_proba(Xe), mlp.predict_proba(Xe),
                    g["test"]])
    assert (g["yval"] == yva).all() and (g["ytest"] == yte).all()
    meta = LogisticRegression(C=1.0, max_iter=2000).fit(Mv, yva)
    out = {}
    for name, M, yt in [("meta_val", Mv, yva), ("meta_test", Mt, yte)]:
        pp = meta.predict_proba(M)
        pr = pp.argmax(1)
        out[name] = {"acc": round(float(accuracy_score(yt, pr)), 4),
                     "macroF1": round(float(f1_score(yt, pr, average="macro",
                                                    zero_division=0)), 4),
                     "auprc": round(auprc_ovr(yt, pp, list(range(3))), 4)}
    # leave-one-base-out on test (meta refit on val each time)
    names = ["hgb", "xgb", "mlp", "gnn"]
    for drop in names:
        keep = [i for i, b in enumerate(names) if b != drop]
        cols = np.concatenate([np.arange(i * 3, (i + 1) * 3) for i in keep])
        m2 = LogisticRegression(C=1.0, max_iter=2000).fit(Mv[:, cols], yva)
        pt = m2.predict(Mt[:, cols])
        out[f"minus_{drop}"] = {"acc": round(float(accuracy_score(yte, pt)), 4),
                                "macroF1": round(float(f1_score(yte, pt, average="macro",
                                                               zero_division=0)), 4)}
    print(out)
    (PROCESSED / "stack_sev_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
