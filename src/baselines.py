"""Tabular baselines, leakage-safe, temporal splits.
Tasks: A) SEVERITY 3-class, B) CAUSE_GROUP 5-class(+Unknown), C) LOG_DMG regression.
Run: python src/baselines.py  (reads processed/)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (balanced_accuracy_score, f1_score, log_loss,
                             matthews_corrcoef, mean_absolute_error,
                             mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import PROCESSED, NUMERIC, CATEGORICAL_LOW, RANDOM_STATE


def freq_encode(train: pd.Series, others: list[pd.Series]) -> list:
    freq = train.value_counts(normalize=True)
    return [s.map(freq).fillna(0.0).to_numpy().reshape(-1, 1) for s in [train] + others]


def build_X(feats: pd.DataFrame, idx_tr, idx_va, idx_te):
    num = [c for c in NUMERIC if c in feats.columns]
    cat = [c for c in CATEGORICAL_LOW if c in feats.columns]
    high = ["RAILROAD", "STCNTY"]
    high = [c for c in high if c in feats.columns]

    pre = ColumnTransformer([
        ("num", Pipeline([("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    Xt = pre.fit_transform(feats.iloc[idx_tr])
    Xv = pre.transform(feats.iloc[idx_va])
    Xe = pre.transform(feats.iloc[idx_te])
    # append frequency features for high-cardinality cols
    for c in high:
        f_tr, f_va, f_te = freq_encode(feats[c].iloc[idx_tr],
                                       [feats[c].iloc[idx_va], feats[c].iloc[idx_te]])
        Xt = np.hstack([Xt, f_tr]); Xv = np.hstack([Xv, f_va]); Xe = np.hstack([Xe, f_te])
    # median-impute any residual NaN (from numeric scaler)
    med = np.nanmedian(Xt, axis=0)
    Xt = np.where(np.isnan(Xt), med, Xt)
    Xv = np.where(np.isnan(Xv), med, Xv)
    Xe = np.where(np.isnan(Xe), med, Xe)
    return Xt, Xv, Xe


def auprc_ovr(y_true, proba, classes):
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import label_binarize
    Y = label_binarize(y_true, classes=list(range(len(classes))))
    return float(np.mean([average_precision_score(Y[:, i], proba[:, i])
                          for i in range(len(classes))]))


def clf_report(name, y_va, p_va, y_te, p_te, classes):
    # pad proba if a model never saw a rare class (e.g. single-sample 'Unknown')
    def align(pp, yt):
        n = len(classes)
        if pp.shape[1] == n:
            return pp
        # model.classes_ path handled by caller; fallback: uniform for missing cols
        full = np.full((pp.shape[0], n), 1.0 / n)
        return full  # conservative; caller should prefer predict_proba aligned below
    out = {}
    for split, yt, pp in [("val", y_va, p_va), ("test", y_te, p_te)]:
        if pp.shape[1] != len(classes):
            pp = np.full((len(yt), len(classes)), 1.0 / len(classes))
        pred = np.argmax(pp, axis=1)
        out[split] = {
            "macroF1": float(f1_score(yt, pred, average="macro", zero_division=0)),
            "balAcc": float(balanced_accuracy_score(yt, pred)),
            "mcc": float(matthews_corrcoef(yt, pred)),
            "logloss": float(log_loss(yt, pp, labels=list(range(len(classes))))),
            "auprc_macro": auprc_ovr(yt, pp, classes),
        }
    print(f"[{name}] " + " | ".join(
        f"{s}: F1={m['macroF1']:.3f} bAcc={m['balAcc']:.3f} AUPRC={m['auprc_macro']:.3f}"
        for s, m in out.items()))
    return out


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = np.array(sp["train_idx"]), np.array(sp["val_idx"]), np.array(sp["test_idx"])
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    print(f"X: train={Xt.shape} val={Xv.shape} test={Xe.shape}")
    results = {}

    for task, col in [("severity", "SEVERITY"), ("cause_group", "CAUSE_GROUP")]:
        y = labels[col].astype(str)
        if task == "cause_group":
            # single-sample 'Unknown' (1/32099) cannot be learned/evaluated — drop it
            keep = (y != "Unknown").to_numpy()
            print(f"cause_group: dropped {(~keep).sum()} 'Unknown' rows")
            mask_tr = np.zeros(len(feats), dtype=bool); mask_tr[itr] = True
            mask_va = np.zeros(len(feats), dtype=bool); mask_va[iva] = True
            mask_te = np.zeros(len(feats), dtype=bool); mask_te[ite] = True
            order = np.concatenate([np.flatnonzero(keep & mask_tr),
                                    np.flatnonzero(keep & mask_va),
                                    np.flatnonzero(keep & mask_te)])
            feats_t = feats.iloc[order].reset_index(drop=True)
            yt = y.iloc[order].reset_index(drop=True)
            n_tr, n_va = int((keep & mask_tr).sum()), int((keep & mask_va).sum())
            idx_tr = np.arange(n_tr)
            idx_va = np.arange(n_tr, n_tr + n_va)
            idx_te = np.arange(n_tr + n_va, len(feats_t))
            Xtr, Xva, Xte = build_X(feats_t, idx_tr, idx_va, idx_te)
        else:
            Xtr, Xva, Xte = Xt, Xv, Xe
            yt, idx_tr, idx_va, idx_te = y, itr, iva, ite
        classes = np.array(sorted(yt.iloc[idx_tr].unique()))
        cmap = {c: i for i, c in enumerate(classes)}
        # keep only rows whose label is in train classes (guards rare-class drift)
        ytr = yt.iloc[idx_tr].map(cmap).to_numpy()
        va_mask = yt.iloc[idx_va].isin(classes).to_numpy()
        te_mask = yt.iloc[idx_te].isin(classes).to_numpy()
        yva = yt.iloc[idx_va][va_mask].map(cmap).to_numpy()
        yte = yt.iloc[idx_te][te_mask].map(cmap).to_numpy()
        Xva_e = Xva[va_mask] if task == "cause_group" else Xva
        Xte_e = Xte[te_mask] if task == "cause_group" else Xte
        print(f"\n== {task} classes={list(classes)} ==")
        models = {
            "dummy_strat": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
            "logreg": LogisticRegression(max_iter=2000, C=0.5, n_jobs=None),
            "hgb": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                  max_depth=None, random_state=RANDOM_STATE),
        }
        try:
            from xgboost import XGBClassifier
            models["xgb"] = XGBClassifier(n_estimators=600, max_depth=7,
                                          learning_rate=0.05, subsample=0.8,
                                          colsample_bytree=0.8, tree_method="hist",
                                          random_state=RANDOM_STATE, n_jobs=4)
        except Exception as e:
            print("xgb skipped:", e)
        task_res = {}
        for name, m in models.items():
            m.fit(Xtr, ytr)
            # align proba columns to train classes via model.classes_
            def aligned_proba(model, X):
                pp = model.predict_proba(X)
                if hasattr(model, "classes_") and len(model.classes_) == len(classes) \
                        and (np.array(model.classes_) == np.arange(len(classes))).all():
                    return pp
                full = np.zeros((X.shape[0], len(classes)))
                try:
                    idx = np.array([int(c) for c in model.classes_])
                    full[:, idx] = pp
                    # missing columns stay 0 -> renormalize rows
                    rs = full.sum(axis=1, keepdims=True)
                    full = np.where(rs > 0, full / np.maximum(rs, 1e-12),
                                    np.full_like(full, 1.0 / len(classes)))
                except Exception:
                    full = np.full((X.shape[0], len(classes)), 1.0 / len(classes))
                return full
            task_res[name] = clf_report(f"{task}/{name}",
                                        yva, aligned_proba(m, Xva_e),
                                        yte, aligned_proba(m, Xte_e), classes)
        task_res["classes"] = list(classes)
        results[task] = task_res

    # Task C: log-damage regression
    print("\n== log_damage regression ==")
    y = labels["LOG_DMG"].to_numpy()
    ytr, yva, yte = y[itr], y[iva], y[ite]
    regs = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=1.0),
        "hgbr": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                              random_state=RANDOM_STATE),
    }
    try:
        from xgboost import XGBRegressor
        regs["xgbr"] = XGBRegressor(n_estimators=600, max_depth=7, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8,
                                    tree_method="hist", random_state=RANDOM_STATE, n_jobs=4)
    except Exception as e:
        print("xgbr skipped:", e)
    reg_res = {}
    for name, m in regs.items():
        m.fit(Xt, ytr)
        pv, pt = m.predict(Xv), m.predict(Xe)
        reg_res[name] = {
            "val": {"MAE": float(mean_absolute_error(yva, pv)),
                    "RMSE": float(mean_squared_error(yva, pv) ** 0.5)},
            "test": {"MAE": float(mean_absolute_error(yte, pt)),
                     "RMSE": float(mean_squared_error(yte, pt) ** 0.5)},
        }
        print(f"[logdmg/{name}] val MAE={reg_res[name]['val']['MAE']:.3f} "
              f"RMSE={reg_res[name]['val']['RMSE']:.3f} | test MAE={reg_res[name]['test']['MAE']:.3f} "
              f"RMSE={reg_res[name]['test']['RMSE']:.3f}")
    results["log_damage"] = reg_res
    (PROCESSED / "baseline_results.json").write_text(json.dumps(results, indent=2))
    print("\nWrote processed/baseline_results.json")


if __name__ == "__main__":
    main()
