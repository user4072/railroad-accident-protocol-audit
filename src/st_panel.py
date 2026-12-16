"""ST stage 1: county-month panel + classical forecasting baselines.

Panel: every (county, month) 2012-01..2024-12 with counts, casualty counts,
log-damage sums. Features use PAST ONLY (lags 1,2,3,6,12; rolling means;
same-month-last-year; calendar month; static centroid + train-period rate).
Targets: next-month count (regression) + hotspot flag (>=2 accidents).
Splits by TIME: train <2020 / val 2020-21 / test 2022-24. No shuffling.
Baselines: lag1, lag12 (seasonal naive), hist-mean, HGB (count + hotspot).
Saves processed/st_panel.npz + st_baselines.json.
Run: python src/st_panel.py
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             roc_auc_score)

sys.path.insert(0, ".")
from src.config import PROCESSED

MONTHS = pd.period_range("2012-01", "2024-12", freq="M")


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    ct_labels = [str(x) for x in g["ct_labels"].tolist()]
    cmap = {c: i for i, c in enumerate(ct_labels)}
    n_ct, n_m = len(ct_labels), len(MONTHS)

    st = feats["STCNTY"].fillna("MISSING").astype(str).to_numpy()
    yr = pd.to_numeric(feats["YEAR4"] if "YEAR4" in feats.columns else labels["YEAR"],
                       errors="coerce").to_numpy() if "YEAR4" in feats.columns else None
    # YEAR/MONTH from labels YEAR + feats MONTH
    yy = labels["YEAR"].to_numpy()
    mm = pd.to_numeric(feats["MONTH"], errors="coerce").fillna(1).astype(int).to_numpy().clip(1, 12)
    ci = np.array([cmap.get(s, -1) for s in st])
    mi = (yy - 2012) * 12 + (mm - 1)
    ok = (ci >= 0) & (mi >= 0) & (mi < n_m)
    print(f"rows usable: {ok.sum()}/{len(feats)}")
    cnt = np.zeros((n_ct, n_m))
    inj = np.zeros((n_ct, n_m))
    dmg = np.zeros((n_ct, n_m))
    np.add.at(cnt, (ci[ok], mi[ok]), 1)
    np.add.at(inj, (ci[ok], mi[ok]), pd.to_numeric(labels["TOTINJ"], errors="coerce").fillna(0).to_numpy()[ok])
    np.add.at(dmg, (ci[ok], mi[ok]), labels["LOG_DMG"].to_numpy()[ok])
    print(f"count>0 cells: {(cnt > 0).sum()} / {cnt.size} "
          f"({(cnt > 0).mean() * 100:.2f}%), max cell={cnt.max():.0f}")
    print("count histogram:", dict(zip(*np.unique(cnt, return_counts=True))) if (cnt <= 5).all() else
          {int(k): int((cnt == k).sum()) for k in [0, 1, 2, 3, 4, 5]})

    # features per (county, month t): lags of cnt/inj/dmg + calendar + static
    LAGS = [1, 2, 3, 6, 12]
    feat_rows, targ_c, targ_h, meta = [], [], [], []
    for t in range(12, n_m - 1):  # need 12 lags + next-month target
        C = cnt[:, t - np.array(LAGS)]
        I = inj[:, t - np.array(LAGS)]
        D = dmg[:, t - np.array(LAGS)]
        roll3 = cnt[:, t - 3:t].mean(1)
        roll12 = cnt[:, t - 12:t].mean(1)
        mon = np.full(n_ct, MONTHS[t].month)
        F = np.column_stack([C, I, D, roll3, roll12, mon])
        feat_rows.append(F)
        targ_c.append(cnt[:, t + 1])
        targ_h.append((cnt[:, t + 1] >= 2).astype(int))
        meta.append(np.column_stack([np.arange(n_ct), np.full(n_ct, t)]))
    X = np.vstack(feat_rows).astype(np.float32)
    yc = np.concatenate(targ_c)
    yh = np.concatenate(targ_h)
    M = np.vstack(meta).astype(int)
    year_of_t = np.array([MONTHS[t].year for t in M[:, 1]])
    year_of_target = np.array([MONTHS[t + 1].year for t in M[:, 1]])
    print(f"panel rows={len(X)} hotspot rate={yh.mean():.4f}")
    np.savez_compressed(PROCESSED / "st_panel.npz", X=X, yc=yc, yh=yh,
                        county=M[:, 0], month=M[:, 1], year=year_of_t,
                        target_year=year_of_target, n_ct=n_ct, lags=np.array(LAGS))
    tr = year_of_target < 2020
    va = (year_of_target == 2020) | (year_of_target == 2021)
    te = year_of_target >= 2022
    print(f"train={tr.sum()} val={va.sum()} test={te.sum()}")
    res = {"hotspot_rate_test": float(yh[te].mean()), "n_test": int(te.sum())}

    # naive baselines on counts
    lag1 = X[:, 0]
    lag12 = X[:, 4]
    hist_mean = X[:, 15]
    for nm, pr in [("lag1", lag1), ("lag12", lag12), ("hist_mean3", hist_mean)]:
        res[f"count_{nm}"] = {
            "test_MAE": float(mean_absolute_error(yc[te], pr[te])),
            "test_RMSE": float(mean_squared_error(yc[te], pr[te]) ** 0.5)}
    # hotspot from count proxies
    for nm, pr in [("lag1", lag1), ("lag12", lag12)]:
        ph = (pr[te] >= 2).astype(int)
        res[f"hotspot_{nm}"] = {"test_acc": float(accuracy_score(yh[te], ph)),
                                "test_F1": float(f1_score(yh[te], ph, zero_division=0))}
    print("naive:", {k: v for k, v in res.items() if k.startswith(("count_", "hotspot_"))})

    # HGB on lags
    print("HGB count ...")
    r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)
    r.fit(X[tr], yc[tr])
    pv, pt = r.predict(X[va]), r.predict(X[te])
    res["count_hgb"] = {"val_MAE": float(mean_absolute_error(yc[va], pv)),
                        "test_MAE": float(mean_absolute_error(yc[te], pt)),
                        "test_RMSE": float(mean_squared_error(yc[te], pt) ** 0.5)}
    print("HGB hotspot ...")
    c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42)
    c.fit(X[tr], yh[tr])
    pv = c.predict_proba(X[va])[:, 1]
    pt = c.predict_proba(X[te])[:, 1]
    best_t, best_f = 0.5, -1.0
    for t_ in np.arange(0.02, 0.99, 0.01):
        f_ = f1_score(yh[va], (pv >= t_).astype(int), zero_division=0)
        if f_ > best_f:
            best_f, best_t = f_, float(t_)
    for nm, pp, yy_ in [("val", pv, yh[va]), ("test", pt, yh[te])]:
        res[f"hotspot_hgb_{nm}"] = {
            "acc": float(accuracy_score(yy_, pp >= best_t)),
            "F1": float(f1_score(yy_, pp >= best_t, zero_division=0)),
            "F1_default": float(f1_score(yy_, pp >= 0.5, zero_division=0)),
            "AUROC": float(roc_auc_score(yy_, pp)),
            "AUPRC": float(average_precision_score(yy_, pp)),
            "threshold": best_t}
    np.savez_compressed(PROCESSED / "hgb_hotspot_proba.npz",
                        val_y=yh[va], val_p=pv, test_y=yh[te], test_p=pt,
                        threshold=np.array(best_t))
    print({k: v for k, v in res.items() if "hgb" in k})
    (PROCESSED / "st_baselines.json").write_text(json.dumps(res, indent=2))
    print("Wrote processed/st_panel.npz + st_baselines.json")


if __name__ == "__main__":
    main()
