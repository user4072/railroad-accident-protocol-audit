"""Diagnosis-track baselines: post-accident cause/type coding from report content.

Inputs (legitimate at coding time): narratives (LSA-256) + antecedent tabular.
Excluded: CAUSE/ACCAUSE (targets' source). Temporal splits (train 12-18 / val 19-20 / test 21-24).
Feature sets: tab | text | fusion. Targets: CAUSE_GROUP | TYPE_NORM.
Models: HGB + LogReg (fast); XGB on fusion for the headline number.
Run: python src/diagnosis_baselines.py
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import auprc_ovr, build_X
from src.config import PROCESSED


def prep_target(y_all, itr, iva, ite, drop=()):
    keep_cls = sorted(set(y_all[itr]) - set(drop))
    cmap = {c: i for i, c in enumerate(keep_cls)}
    va_m = np.isin(y_all[iva], keep_cls)
    te_m = np.isin(y_all[ite], keep_cls)
    return (np.array([cmap[v] for v in y_all[itr]]),
            np.array([cmap[v] for v in y_all[iva][va_m]]),
            np.array([cmap[v] for v in y_all[ite][te_m]]),
            va_m, te_m, keep_cls)


def evaluate(name, yva, pva, yte, pte, n_cls):
    from sklearn.metrics import log_loss
    out = {}
    for split, yt, pp in [("val", yva, pva), ("test", yte, pte)]:
        pr = pp.argmax(axis=1)
        out[split] = {
            "accuracy": float(accuracy_score(yt, pr)),
            "macroF1": float(f1_score(yt, pr, average="macro", zero_division=0)),
            "auprc_macro": auprc_ovr(yt, pp, list(range(n_cls))),
            "logloss": float(log_loss(yt, pp, labels=list(range(n_cls)))),
        }
    print(f"[{name}] " + " | ".join(
        f"{s}: acc={m['accuracy']:.3f} F1={m['macroF1']:.3f}" for s, m in out.items()))
    return out


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc = StandardScaler().fit(Z[itr])
    Zt, Zv, Ze = sc.transform(Z[itr]), sc.transform(Z[iva]), sc.transform(Z[ite])
    F = {"tab": (Xt, Xv, Xe), "text": (Zt, Zv, Ze),
         "fusion": (np.hstack([Xt, Zt]), np.hstack([Xv, Zv]), np.hstack([Xe, Ze]))}
    print({k: v[0].shape for k, v in F.items()})
    results = {}
    tasks = {"cause_group": (labels["CAUSE_GROUP"].astype(str).to_numpy(), ("Unknown",)),
             "acc_type": (labels["TYPE_NORM"].astype(str).to_numpy(), ())}
    for task, (y_all, drop) in tasks.items():
        ytr, yva, yte, va_m, te_m, keep = prep_target(y_all, itr, iva, ite, drop)
        print(f"\n== {task} classes={keep} ==")
        n_cls = len(keep)
        for fset, (Atr, Avv, Ate) in F.items():
            Av, At = Avv[va_m], Ate[te_m]
            hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                 random_state=42)
            hgb.fit(Atr, ytr)
            results[f"{task}/{fset}/hgb"] = evaluate(
                f"{task}/{fset}/hgb", yva, hgb.predict_proba(Av),
                yte, hgb.predict_proba(At), n_cls)
        # headline: XGB on fusion
        try:
            from xgboost import XGBClassifier
            Atr, Avv, Ate = F["fusion"]
            xgb = XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                random_state=42, n_jobs=4)
            xgb.fit(Atr, ytr)
            results[f"{task}/fusion/xgb"] = evaluate(
                f"{task}/fusion/xgb", yva, xgb.predict_proba(Avv[va_m]),
                yte, xgb.predict_proba(Ate[te_m]), n_cls)
        except Exception as e:
            print("xgb skipped:", e)
        results[f"{task}/classes"] = list(keep)
    (PROCESSED / "diagnosis_results.json").write_text(json.dumps(results, indent=2))
    print("\nWrote processed/diagnosis_results.json")


if __name__ == "__main__":
    main()
