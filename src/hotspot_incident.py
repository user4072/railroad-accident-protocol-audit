"""Incident-level hotspot re-analysis (reviewer response, RQ4 track).

The county-month "hotspot" benchmark counted FRA RECORDS (filing rows) per
county-month, so joint filings of the same accident (RAILROAD/IYR/IMO/INCDTNO
linked through the RR2/RR3 secondary keys) inflate the >=2 "hotspot" label.
This script:

  1. builds the incident linkage with union-find and reports collapse stats;
  2. rebuilds the county-month panel TWO ways over identical model code:
     RECORD-level counts (old) and INCIDENT-level counts (corrected),
     hotspot target = ">=2 in the following month" in each case;
  3. runs baselines, all scored identically and threshold-free where possible:
     lag-1 copy rule, 3-month historical mean, Poisson/empirical-Bayes shrunk
     county rate (new classical competitor), HGB classifier on lag features,
     the temporal neural ranker (st_gnn architecture, no_graph variant, seeds
     42/7/123 + 3-seed probability mean) and the full graph variant seed 123;
  4. under TWO split conventions:
     S1 = train target-year <2020 / val 2020-2021 / test 2022-2024 (old code)
     S2 = train target-year <=2018 / val 2019-2020 / test 2021-2024 (manuscript)
  5. computes per model/label/split: AUROC, AUPRC, precision@200/@500, F1 at a
     validation-only-tuned threshold (same tuning rule for every model),
     calibration-in-the-large, a 10-bin reliability table, and count MAE/RMSE
     for every count head.

Phases (run from repo root):
  py -3.12 src/hotspot_incident.py link          # linkage + panels + base rates
  py -3.12 src/hotspot_incident.py cheap         # rule/EB/HGB baselines
  py -3.12 src/hotspot_incident.py neural --label record|incident \
      --split S1|S2 --variant no_graph|full --seeds 42,7,123
  py -3.12 src/hotspot_incident.py finalize      # merge -> hotspot_incident.json

Outputs (processed/): hotspot_linkage.json, hotspot_panel_{record,incident}.npz,
hotspot_static.npz, hotspot_cheap.json, hotspot_neural_{label}_{split}.json,
hotspot_neural_proba_{label}_{split}_{variant}.npz, hotspot_incident.json.
Archived st_*.json files are inputs for comparison only and are never modified.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, roc_auc_score)

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))

from src.config import PROCESSED, RANDOM_STATE           # noqa: E402
from src.data_pipeline import load_raw                   # noqa: E402

MONTHS = pd.period_range("2012-01", "2024-12", freq="M")
N_M = len(MONTHS)
LAGS = [1, 2, 3, 6, 12]
WARM = 12                       # panel rows start at t=12 (needs 12 lags)
K_LIST = (200, 500)             # operational inspection capacities
THR_GRID = np.round(np.arange(0.01, 1.00, 0.01), 4)   # same rule, every model
JUNK_INCDTNO = {"INDUSTRY", "ZZZZZZZZZZ"}             # non-accident filler values

SPLITS = {
    # name -> (train target years, val target years, test target years)
    "S1": (list(range(2013, 2020)), [2020, 2021], [2022, 2023, 2024]),
    "S2": (list(range(2013, 2019)), [2019, 2020], [2021, 2022, 2023, 2024]),
}
# S1 == "target year <2020 / 2020-2021 / >=2022" (what st_panel/st_gnn do)
# S2 == manuscript TRAIN_YEARS 2012-2018 / VAL 2019-2020 / TEST 2021-2024.
# Both are workable for every model: panel feature rows start at t=12, so the
# earliest target month is 2013-02 and the 12-month lag warm-up never bites;
# S2 only loses the 2019 training months and gains 12 test months.


# ---------------------------------------------------------------- linkage ----
def _normnum(x):
    """Normalize a key field: strip, numeric ('05'->'5'), else upper text."""
    x = str(x).strip()
    if x == "":
        return ""
    try:
        return str(int(float(x)))
    except ValueError:
        return x.upper()


def build_linkage():
    """Union-find over (RAILROAD, IYR, IMO, INCDTNO) key nodes.

    Assumptions (documented in the returned stats):
      * every row's normalized 4-tuple primary key is a node; rows sharing an
        identical primary key (same reporting RR + incident no.) are the SAME
        incident by definition (re-filed / equipment rows of one filing);
      * a row's secondary keys (RR2/IYR2/IMO2/INCDTNO2) and
        (RR3/IYR3/IMO3/INCDTNO3) link its node to the node of the matching
        PRIMARY key when (a) all four fields non-empty, (b) the target node
        exists in the dataset, (c) it is not the row's own primary key
        (self-references are frequent in RR3 and are no-ops anyway);
      * secondary keys whose INCDTNO part is filler ('INDUSTRY', 'ZZZZZZZZZZ')
        are ignored to avoid spurious merges (note: no PRIMARY key uses those
        values, so this guard only drops links, never nodes);
      * rows are never dropped: every row gets an incident id.
    """
    df = load_raw()
    n = len(df)
    prim = [tuple(map(_normnum, r)) for r in
            zip(df["RAILROAD"], df["IYR"], df["IMO"], df["INCDTNO"])]
    sec2 = [tuple(map(_normnum, r)) for r in
            zip(df["RR2"], df["IYR2"], df["IMO2"], df["INCDTNO2"])]
    sec3 = [tuple(map(_normnum, r)) for r in
            zip(df["RR3"], df["IYR3"], df["IMO3"], df["INCDTNO3"])]

    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    first_by_key = {}
    dup_rows = 0
    for i, k in enumerate(prim):
        if k in first_by_key:
            union(first_by_key[k], i)
            dup_rows += 1
        else:
            first_by_key[k] = i

    n_usable = sum(1 for k in prim if all(f != "" for f in k))
    links2 = links3 = 0
    skipped_self = skipped_junk = skipped_orphan = 0
    for i, s in enumerate(sec2):
        if not all(f != "" for f in s):
            continue
        if s == prim[i]:
            skipped_self += 1
            continue
        if s[3] in JUNK_INCDTNO:
            skipped_junk += 1
            continue
        if s not in first_by_key:
            skipped_orphan += 1
            continue
        union(i, first_by_key[s])
        links2 += 1
    for i, s in enumerate(sec3):
        if not all(f != "" for f in s):
            continue
        if s == prim[i]:
            skipped_self += 1
            continue
        if s[3] in JUNK_INCDTNO:
            skipped_junk += 1
            continue
        if s not in first_by_key:
            skipped_orphan += 1
            continue
        union(i, first_by_key[s])
        links3 += 1

    roots = np.array([find(i) for i in range(n)])
    _, comp_codes = np.unique(roots, return_inverse=True)
    comp_sizes = Counter(Counter(comp_codes.tolist()).values())
    n_inc = sum(comp_sizes.values())
    stats = {
        "n_rows_total": int(n),
        "n_rows_usable_primary_key": int(n_usable),
        "pct_rows_usable_primary_key": float(100.0 * n_usable / n),
        "n_unique_primary_keys": len(first_by_key),
        "n_extra_rows_sharing_a_primary_key": int(dup_rows),
        "n_sec2_nonempty": int(sum(1 for s in sec2 if all(f != "" for f in s))),
        "n_sec3_nonempty": int(sum(1 for s in sec3 if all(f != "" for f in s))),
        "links_applied_sec2": int(links2),
        "links_applied_sec3": int(links3),
        "secondary_skipped_self_reference": int(skipped_self),
        "secondary_skipped_junk_incdtno": int(skipped_junk),
        "secondary_skipped_no_matching_primary": int(skipped_orphan),
        "n_incidents": int(n_inc),
        "n_rows_collapsed": int(n - n_inc),
        "pct_rows_collapsed": float(100.0 * (n - n_inc) / n),
        "incident_component_size_dist": {str(k): int(v)
                                         for k, v in sorted(comp_sizes.items())},
        "linkage_assumptions": [
            "rows sharing an identical normalized primary key "
            "(RAILROAD,IYR,IMO,INCDTNO) are one incident",
            "IYR/IMO zero-padding normalized to ints; RAILROAD/INCDTNO upper-cased",
            "secondary keys RR2/RR3 link to existing primary-key nodes only",
            "self-referencing secondary keys (common in RR3) are no-ops",
            "filler INCDTNO2/3 values INDUSTRY / ZZZZZZZZZZ never create links",
            "no row is unlinked: rows with unusable/missing secondary keys stay "
            "single-row incidents; every row got a primary key in this dataset",
        ],
    }
    return stats, prim, comp_codes


# ----------------------------------------------------------------- panels ----
def base_matrices():
    """Row->(county,month) indices, shared inj/dmg matrices, county geometry."""
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    ct_labels = [str(x) for x in g["ct_labels"].tolist()]
    cmap = {c: i for i, c in enumerate(ct_labels)}
    n_ct = len(ct_labels)
    st = feats["STCNTY"].fillna("MISSING").astype(str).to_numpy()
    yy = labels["YEAR"].to_numpy()
    mm = (pd.to_numeric(feats["MONTH"], errors="coerce").fillna(1)
          .astype(int).to_numpy().clip(1, 12))
    ci = np.array([cmap.get(s, -1) for s in st])
    mi = (yy - 2012) * 12 + (mm - 1)
    ok = (ci >= 0) & (mi >= 0) & (mi < N_M)
    inj = np.zeros((n_ct, N_M))
    dmg = np.zeros((n_ct, N_M))
    np.add.at(inj, (ci[ok], mi[ok]),
              pd.to_numeric(labels["TOTINJ"], errors="coerce").fillna(0).to_numpy()[ok])
    np.add.at(dmg, (ci[ok], mi[ok]), labels["LOG_DMG"].to_numpy()[ok])
    geo = feats[["Latitude", "Longitud"]].apply(pd.to_numeric,
                                                errors="coerce").fillna(0).to_numpy()
    acc_ct = np.array([cmap.get(s, 0) for s in st])
    cent = np.array([geo[acc_ct == i].mean(0) if (acc_ct == i).sum() else [0, 0]
                     for i in range(n_ct)])
    ei = g["county_edge_index"]
    A_raw = np.eye(n_ct)
    A_raw[ei[:, 0], ei[:, 1]] = 1
    A_raw = np.maximum(A_raw, A_raw.T)
    return ct_labels, ci, mi, ok, inj, dmg, cent, A_raw, n_ct


def build_count_matrix(ci, mi, ok, n_ct, inc_ids=None):
    cnt = np.zeros((n_ct, N_M))
    if inc_ids is None:                       # RECORD level
        np.add.at(cnt, (ci[ok], mi[ok]), 1)
    else:                                     # INCIDENT level: distinct ids
        pairs = np.unique(np.stack([ci[ok], mi[ok], inc_ids[ok]], 1), axis=0)
        np.add.at(cnt, (pairs[:, 0], pairs[:, 1]), 1)
    return cnt


def build_features(cnt, inj, dmg):
    """Identical to st_panel.py: rows for t in 12..N_M-2, target = month t+1."""
    feat_rows, targ_c, targ_h, meta = [], [], [], []
    for t in range(WARM, N_M - 1):
        C = cnt[:, t - np.array(LAGS)]
        I = inj[:, t - np.array(LAGS)]
        D = dmg[:, t - np.array(LAGS)]
        roll3 = cnt[:, t - 3:t].mean(1)
        roll12 = cnt[:, t - 12:t].mean(1)
        mon = np.full(cnt.shape[0], MONTHS[t].month)
        feat_rows.append(np.column_stack([C, I, D, roll3, roll12, mon]))
        targ_c.append(cnt[:, t + 1])
        targ_h.append((cnt[:, t + 1] >= 2).astype(np.int64))
        meta.append(np.column_stack([np.arange(cnt.shape[0]), np.full(cnt.shape[0], t)]))
    X = np.vstack(feat_rows).astype(np.float32)
    yc = np.concatenate(targ_c)
    yh = np.concatenate(targ_h)
    M = np.vstack(meta).astype(int)
    target_year = np.array([MONTHS[t + 1].year for t in M[:, 1]])
    return X, yc, yh, M[:, 0], M[:, 1], target_year


def split_masks(target_year, name):
    tr_y, va_y, te_y = SPLITS[name]
    return (np.isin(target_year, tr_y), np.isin(target_year, va_y),
            np.isin(target_year, te_y))


def p_ge2_poisson(lam):
    lam = np.clip(lam, 0.0, None)
    return 1.0 - np.exp(-lam) * (1.0 + lam)


# ---------------------------------------------------------------- metrics ----
def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def brier_score(y, p):
    """Mean squared error of the probability against the 0/1 label."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def topk_rank_overlap(y_true_count, score, k=200):
    """Fraction of the model's top-k cells (by ranking score) that are in the
    true top-k by next-month count -- the operational 'did my 200-cell alert
    list cover the 200 worst county-months' metric (mirrors st_gnn.py)."""
    k = int(min(k, len(score)))
    top_pred = set(np.argsort(-np.asarray(score), kind="stable")[:k])
    top_true = set(np.argsort(-np.asarray(y_true_count), kind="stable")[:k])
    return float(len(top_pred & top_true) / k)


def fit_temperature(y_val, p_val):
    """Single-parameter Platt temperature, fit on VALIDATION log-loss only.
    Never touches test. A monotone rescale: it cannot change AUROC/AUPRC/@K,
    only calibration (Brier / reliability / in-the-large)."""
    z = np.clip(_logit(p_val), -30.0, 30.0)
    yv = np.asarray(y_val, float)

    def val_loss(T):
        pp = np.clip(1.0 / (1.0 + np.exp(np.clip(-z / max(T, 1e-6), -30, 30))),
                     1e-9, 1 - 1e-9)
        return -float(np.mean(yv * np.log(pp) + (1 - yv) * np.log(1 - pp)))

    grid = np.exp(np.linspace(np.log(1e-2), np.log(1e3), 120))
    best_i = int(np.argmin([val_loss(T) for T in grid]))
    lo, hi = grid[max(0, best_i - 1)], grid[min(len(grid) - 1, best_i + 1)]
    refine = np.exp(np.linspace(np.log(lo), np.log(hi), 80))
    return float(refine[int(np.argmin([val_loss(T) for T in refine]))])


def apply_temperature(p, T):
    z = np.clip(_logit(p), -30.0, 30.0)
    return np.clip(1.0 / (1.0 + np.exp(np.clip(-z / max(T, 1e-6), -30, 30))), 0.0, 1.0)


def reliability_bins(y, p, n_bins=10):
    order = np.argsort(p)
    bins = []
    for idx in np.array_split(order, n_bins):
        if len(idx) == 0:
            continue
        bins.append({"n": int(len(idx)),
                     "mean_pred": float(p[idx].mean()),
                     "observed": float(y[idx].mean())})
    return bins


def tune_threshold(y_val, p_val):
    best_t, best_f = 0.5, -1.0
    for t_ in THR_GRID:
        f_ = f1_score(y_val, (p_val >= t_).astype(int), zero_division=0)
        if f_ > best_f:
            best_f, best_t = f_, float(t_)
    return best_t, float(best_f)


def prec_at_k(y, p, k):
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].mean()), int(y[top].sum())


def score_model(yv, pv, yt, pt, name, yt_cnt=None, pt_cnt=None):
    """Threshold-free ranking metrics + val-tuned F1 + Brier + top-200 rank
    overlap + calibration + 10-bin reliability, plus a validation-fit Platt
    temperature and its recalibrated Brier/reliability (rank-preserving, so
    AUROC/AUPRC/@K are identical before and after)."""
    res = {"model": name}
    for tag, y, p in [("val", yv, pv), ("test", yt, pt)]:
        d = {"n": int(len(y)), "positives": int(y.sum()),
             "base_rate": float(y.mean())}
        if len(np.unique(y)) > 1:
            d["AUROC"] = float(roc_auc_score(y, p))
            d["AUPRC"] = float(average_precision_score(y, p))
        else:
            d["AUROC"] = d["AUPRC"] = None
        for k in K_LIST:
            pr, hits = prec_at_k(y, p, k)
            d[f"precision@{k}"] = pr
            d[f"hits@{k}"] = hits
        d["mean_pred_prob"] = float(p.mean())
        d["Brier"] = brier_score(y, p)
        res[tag] = d
    # top-200 rank overlap vs the true next-month-count ranking (test)
    true_rank = yt_cnt if yt_cnt is not None else yt
    res["top200_rank_overlap_test"] = topk_rank_overlap(true_rank, pt, 200)
    if yt_cnt is not None:
        res["top500_rank_overlap_test"] = topk_rank_overlap(true_rank, pt, 500)
    thr, f1_val = tune_threshold(yv, pv)
    res["threshold_val_tuned"] = thr
    res["F1_val_at_thr"] = f1_val
    res["F1_test_at_thr"] = float(f1_score(yt, (pt >= thr).astype(int), zero_division=0))
    res["F1_test_at_0.5"] = float(f1_score(yt, (pt >= 0.5).astype(int), zero_division=0))
    res["calibration_in_the_large"] = {
        "mean_pred_prob_test": float(pt.mean()),
        "observed_base_rate_test": float(yt.mean()),
        "gap_test": float(pt.mean() - yt.mean())}
    res["reliability_10bin_test"] = reliability_bins(yt.astype(float), pt)
    # validation-fit temperature (never uses test labels) -> recalibrated scores
    T = fit_temperature(yv, pv)
    pt_t = apply_temperature(pt, T)
    res["temperature_val_fit"] = T
    res["Brier_test_raw"] = res["test"]["Brier"]
    res["Brier_test_temperature_scaled"] = brier_score(yt, pt_t)
    res["calibration_in_the_large_temperature_scaled"] = {
        "mean_pred_prob_test": float(pt_t.mean()),
        "observed_base_rate_test": float(yt.mean()),
        "gap_test": float(pt_t.mean() - yt.mean())}
    res["reliability_10bin_test_temperature_scaled"] = reliability_bins(
        yt.astype(float), pt_t)
    if yt_cnt is not None and pt_cnt is not None:
        res["count_test"] = {"MAE": float(mean_absolute_error(yt_cnt, pt_cnt)),
                             "RMSE": float(mean_squared_error(yt_cnt, pt_cnt) ** 0.5)}
    return res


# ------------------------------------------------------------------- link ----
def phase_link(save=True):
    stats, prim, inc_ids = build_linkage()
    ct_labels, ci, mi, ok, inj, dmg, cent, A_raw, n_ct = base_matrices()
    n = len(prim)
    assert n == len(ci), "raw rows vs features rows misaligned"
    cnt_rec = build_count_matrix(ci, mi, ok, n_ct, None)
    cnt_inc = build_count_matrix(ci, mi, ok, n_ct, inc_ids)

    def cellstats(cnt):
        ge2 = int((cnt >= 2).sum())
        return {"cells_ge2": ge2, "cells_ge1": int((cnt >= 1).sum()),
                "max_cell": float(cnt.max()), "total_count": float(cnt.sum())}
    stats["panel_counties"] = n_ct
    stats["panel_months"] = int(N_M)
    stats["panel_cells_full_grid"] = int(n_ct * N_M)
    stats["panel_nonzero_cell_fraction_record"] = float((cnt_rec > 0).mean())
    stats["panel_nonzero_cell_fraction_incident"] = float((cnt_inc > 0).mean())
    stats["panel_rows_usable"] = int(ok.sum())
    stats["cells_all_months_record_ge2"] = cellstats(cnt_rec)["cells_ge2"]
    stats["cells_all_months_incident_ge2"] = cellstats(cnt_inc)["cells_ge2"]
    stats["pct_cells_ge2_that_are_single_incident"] = float(
        100.0 * (1 - stats["cells_all_months_incident_ge2"]
                 / stats["cells_all_months_record_ge2"]))
    # cross-county-incident diagnostic: explains the reviewer's 3,483 vs our 3,485
    cell_inc_rec = np.unique(np.stack([ci[ok], mi[ok], inc_ids[ok]], 1),
                             axis=0, return_counts=True)
    triples, rec_counts = cell_inc_rec[0], cell_inc_rec[1]
    inc_to_cells = defaultdict(list)
    for (c, m, i), rc in zip(triples.tolist(), rec_counts.tolist()):
        inc_to_cells[i].append(((c, m), rc))
    stats["incidents_in_panel"] = len(inc_to_cells)
    stats["incidents_spanning_multiple_county_months"] = int(
        sum(1 for cells in inc_to_cells.values() if len(cells) > 1))
    # alternative: assign each incident to its record-heaviest single cell
    alt = np.zeros((n_ct, N_M))
    for cells in inc_to_cells.values():
        (c, m), _ = max(cells, key=lambda t: (t[1], -t[0][0], -t[0][1]))
        alt[c, m] += 1
    stats["cells_all_months_incident_ge2_single_assignment"] = int((alt >= 2).sum())
    panels = {}
    for label, cnt in [("record", cnt_rec), ("incident", cnt_inc)]:
        X, yc, yh, county, month, ty = build_features(cnt, inj, dmg)
        panels[label] = (X, yc, yh, county, month, ty)
        entry = {"n_feature_rows": int(len(X)),
                 "n_incident_cells_note": "count target = next-month "
                 + ("RECORDS" if label == "record" else "DISTINCT INCIDENTS")}
        for sname in SPLITS:
            tr, va, te = split_masks(ty, sname)
            entry[f"split_{sname}"] = {
                "n_train": int(tr.sum()), "n_val": int(va.sum()),
                "n_test": int(te.sum()),
                "val_base_rate": float(yh[va].mean()),
                "val_positives": int(yh[va].sum()),
                "test_base_rate": float(yh[te].mean()),
                "test_positives": int(yh[te].sum()),
                "train_count_mean": float(yc[tr].mean()),
                "test_count_mean": float(yc[te].mean()),
                "test_count_max": float(yc[te].max())}
        stats[f"panel_{label}"] = entry
        if save:
            np.savez_compressed(PROCESSED / f"hotspot_panel_{label}.npz",
                                X=X, yc=yc, yh=yh, county=county, month=month,
                                target_year=ty, cnt=cnt.astype(np.float32))
    if save:
        np.savez_compressed(PROCESSED / "hotspot_static.npz",
                            inj=inj.astype(np.float32), dmg=dmg.astype(np.float32),
                            cent=cent.astype(np.float32), A_raw=A_raw.astype(np.int8))
        (PROCESSED / "hotspot_linkage.json").write_text(json.dumps(stats, indent=2))
        print("wrote hotspot_panel_record.npz, hotspot_panel_incident.npz, "
              "hotspot_static.npz, hotspot_linkage.json")
    print(json.dumps(stats, indent=2)[:4000])
    return stats


# ----------------------------------------------------------------- cheap ----
def fit_eb_gamma_poisson(N, T):
    """Empirical-Bayes Gamma-Poisson shrinkage. Grid-search prior strength k
    (prior mean = global rate mu) by maximizing the negative-binomial marginal
    likelihood of county training-period totals."""
    from scipy.special import gammaln
    mu = float(N.sum() / T.sum())
    best_ll, best_k = -np.inf, 1.0
    for k in np.exp(np.linspace(np.log(0.01), np.log(1e4), 200)):
        a, b = k * mu, k
        # NB log-pmf: Gamma(a+N)/(Gamma(a) N!) * (b/(b+T))^a * (T/(b+T))^N
        ll = (gammaln(a + N) - gammaln(a) - gammaln(N + 1)
              + a * (np.log(b) - np.log(b + T))
              + N * (np.log(T + 1e-300) - np.log(b + T)))
        tot = float(ll.sum())
        if tot > best_ll:
            best_ll, best_k = tot, k
    lam = (N + best_k * mu) / (T + best_k)
    return lam, mu, best_k, best_ll


def _cheap_cell_done(cell):
    """A cell is 'refreshed' only if its HGB entry already carries the new
    metrics (Brier/temperature), so an interrupted run resumes correctly."""
    return (isinstance(cell, dict) and "hgb_classifier" in cell
            and "Brier_test_raw" in cell.get("hgb_classifier", {}))


def _hgb_proba(label, sname):
    return PROCESSED / f"hotspot_hgb_proba_{label}_{sname}.npz"


def phase_cheap():
    """Rule/EB/HGB baselines for every label x split. Incremental + resumable:
    hotspot_cheap.json is rewritten after each cell, HGB val/test probabilities
    are cached to disk so a retry never refits an already-computed cell. This
    matters because the host may be busy with unrelated jobs and an HGB fit can
    take several minutes; partial progress is always on disk."""
    t0 = time.time()
    stats = json.loads((PROCESSED / "hotspot_linkage.json").read_text())
    cf = PROCESSED / "hotspot_cheap.json"
    if cf.exists():
        prev = json.loads(cf.read_text())
        out = {"linkage": stats,
               "results": prev.get("results", {}) if isinstance(prev, dict) else {}}
    else:
        out = {"linkage": stats, "results": {}}
    out["linkage"] = stats
    out.setdefault("results", {})
    for label in ("record", "incident"):
        d = np.load(PROCESSED / f"hotspot_panel_{label}.npz")
        X, yc, yh, ty, cnt = d["X"], d["yc"], d["yh"], d["target_year"], d["cnt"]
        n_ct = cnt.shape[0]
        out["results"].setdefault(label, {})
        for sname in SPLITS:
            cell = out["results"][label].get(sname)
            if _cheap_cell_done(cell):
                print(f"[{label}/{sname}] already refreshed, skip", flush=True)
                continue
            tr, va, te = split_masks(ty, sname)
            yv, yt, yct = yh[va], yh[te], yc[te]
            res = {}
            # --- rule baselines: lambda -> Poisson P(N>=2) probability ------
            for mname, lam_col in [("lag1_copy_rule", 0), ("hist_mean_3m", 15)]:
                lam = X[:, lam_col]
                pv, pt = p_ge2_poisson(lam[va]), p_ge2_poisson(lam[te])
                res[mname] = score_model(yv, pv, yt, pt, mname,
                                         yt_cnt=yct, pt_cnt=lam[te])
            # --- Poisson / empirical-Bayes shrunk county rate --------------
            val_start = SPLITS[sname][1][0]
            pre_months = [m for m in range(N_M) if MONTHS[m].year < val_start]
            N_c = cnt[:, pre_months].sum(1)
            T_c = np.full(n_ct, len(pre_months), dtype=float)
            lam_c, mu, k, ll = fit_eb_gamma_poisson(N_c, T_c)
            lam_row = lam_c[d["county"]]
            pv, pt = p_ge2_poisson(lam_row[va]), p_ge2_poisson(lam_row[te])
            res["poisson_eb_shrunk_rate"] = score_model(yv, pv, yt, pt,
                                                        "poisson_eb_shrunk_rate",
                                                        yt_cnt=yct, pt_cnt=lam_row[te])
            res["poisson_eb_shrunk_rate"]["eb_params"] = {
                "global_rate_mu": mu, "prior_strength_k": float(k),
                "n_prior_months": len(pre_months),
                "marginal_loglik": ll}
            # --- HGB classifier + regressor (identical params to st_panel) --
            hp = _hgb_proba(label, sname)
            if hp.exists():
                z = np.load(hp)
                pv, pt, pt_reg = z["val_p"], z["test_p"], z["test_cnt"]
                print(f"[{label}/{sname}] HGB proba cache hit, no refit", flush=True)
            else:
                c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                   random_state=42)
                c.fit(X[tr], yh[tr])
                pv, pt = c.predict_proba(X[va])[:, 1], c.predict_proba(X[te])[:, 1]
                r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                  random_state=42)
                r.fit(X[tr], yc[tr])
                pt_reg = r.predict(X[te])
                np.savez_compressed(hp, val_p=pv, test_p=pt, test_cnt=pt_reg)
            res["hgb_classifier"] = score_model(yv, pv, yt, pt, "hgb_classifier",
                                                 yt_cnt=yct, pt_cnt=pt_reg)
            out["results"][label][sname] = res
            cf.write_text(json.dumps(out, indent=2))
            print(f"[{label}/{sname}] done "
                  f"({', '.join(res.keys())}) t={time.time()-t0:.0f}s", flush=True)
    cf.write_text(json.dumps(out, indent=2))
    print("wrote processed/hotspot_cheap.json")


# ---------------------------------------------------------------- neural ----
def phase_neural(label, sname, variant, seeds, epochs=60):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from src.st_gnn import STGNN          # identical model class

    d = np.load(PROCESSED / f"hotspot_panel_{label}.npz")
    st = np.load(PROCESSED / "hotspot_static.npz")
    cnt = d["cnt"].astype(np.float64)
    inj, dmg = st["inj"].astype(np.float64), st["dmg"].astype(np.float64)
    cent, A_raw = st["cent"].astype(np.float64), st["A_raw"].astype(np.float64)
    n_ct, n_m = cnt.shape
    ty = d["target_year"]
    months_all = sorted(set(d["month"]))
    tr_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[sname][0]]
    va_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[sname][1]]
    te_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[sname][2]]
    print(f"{label}/{sname}/{variant}: months train={len(tr_m)} val={len(va_m)} "
          f"test={len(te_m)} counties={n_ct}", flush=True)

    val_start = SPLITS[sname][1][0]
    static_rate = cnt[:, [t for t in range(n_m) if MONTHS[t].year < val_start]].mean(1)
    cent_n = (cent - cent.mean(0)) / (cent.std(0) + 1e-9)
    static = np.column_stack([cent_n, static_rate,
                              (static_rate > 0).astype(float)]).astype(np.float32)
    # row-normalized diffusion adjacency, exactly as st_gnn.load_matrices
    A = A_raw.copy()
    A = A / A.sum(1, keepdims=True)
    A = torch.from_numpy(A).float()

    WIN = 12

    def batch(t_list):
        S = np.stack([np.stack([cnt[:, t - WIN:t], inj[:, t - WIN:t],
                                dmg[:, t - WIN:t]], -1) for t in t_list])
        M = len(t_list)
        seq = torch.from_numpy(S.reshape(M * n_ct, WIN, 3)).float()
        county_ = torch.from_numpy(np.tile(np.arange(n_ct), M)).long()
        mon = torch.from_numpy(np.repeat([MONTHS[t + 1].month for t in t_list],
                                         n_ct)).long()
        stt = torch.from_numpy(np.tile(static, (M, 1))).float()
        yc_ = torch.from_numpy(np.stack([cnt[:, t + 1] for t in t_list])
                               .reshape(-1)).float()
        yh_ = (yc_ >= 2).float()
        return seq, county_, mon, stt, yc_, yh_

    use_graph = variant == "full"
    res_file = PROCESSED / f"hotspot_neural_{label}_{sname}.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else {}
    proba_store = {}
    pf = PROCESSED / f"hotspot_neural_proba_{label}_{sname}_{variant}.npz"
    if pf.exists():
        z = np.load(pf)
        proba_store = {k: z[k] for k in z.files}

    for seed in seeds:
        key = f"{variant}_s{seed}"
        if key in results:
            print(f"skip {key}, already done", flush=True)
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = STGNN(n_ct, use_graph=use_graph)
        with torch.no_grad():
            model.head_hot.bias.fill_(float(np.log(0.021 / 0.979)))
        base_w = 10.0
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(base_w))
        mse = nn.MSELoss()
        cnt_w = 0.2
        rng = np.random.default_rng(RANDOM_STATE)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.tensor(tr_m)), batch_size=4,
                            shuffle=True)
        best, best_state, pat = -1, None, 0
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            tl = 0.0
            for (bt,) in loader:
                tm = bt.numpy().tolist()
                seq, county_, mon, stt, yc_, yh_ = batch(tm)
                yp = (yh_.numpy() == 1)
                yn = np.flatnonzero(yh_.numpy() == 0)
                keep = np.concatenate([np.flatnonzero(yp),
                                       rng.choice(yn, size=min(len(yn),
                                                              6 * max(yp.sum(), 1)),
                                                   replace=False)])
                keep_t = torch.from_numpy(keep).long()
                opt.zero_grad()
                lh, lc = model(seq, county_, mon, stt, A)
                loss = (bce(lh[keep_t], yh_[keep_t])
                        + cnt_w * mse(lc[keep_t], torch.log1p(yc_[keep_t])))
                loss.backward()
                opt.step()
                tl += float(loss.detach())
            model.eval()
            with torch.no_grad():
                seq, county_, mon, stt, yc_, yh_ = batch(va_m)
                lh, lc = model(seq, county_, mon, stt, A)
                pv = torch.sigmoid(lh).numpy()
                auprc = average_precision_score(yh_.numpy(), pv)
            if ep % 10 == 0:
                print(f"  ep {ep}: loss={tl/len(loader):.3f} "
                      f"val_AUPRC={auprc:.3f} best={best:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            if auprc > best + 1e-4:
                best, best_state, pat = auprc, {k: v.cpu().clone()
                                                for k, v in
                                                model.state_dict().items()}, 0
            else:
                pat += 1
            if pat >= 10:
                break
        model.load_state_dict(best_state)
        model.eval()
        store = {}
        with torch.no_grad():
            for name, tm in [("val", va_m), ("test", te_m)]:
                seq, county_, mon, stt, yc_, yh_ = batch(tm)
                lh, lc = model(seq, county_, mon, stt, A)
                p = torch.sigmoid(lh).numpy()
                pc = torch.expm1(lc).numpy().clip(min=0)
                store[name] = (yh_.numpy().astype(int), yc_.numpy(), p, pc)
        yv, _, pv, pvc = store["val"]
        yt, ytc, pt, ptc = store["test"]
        mres = score_model(yv, pv, yt, pt, f"neural_{variant}_seed{seed}",
                           yt_cnt=ytc, pt_cnt=ptc)
        mres["epochs_run"] = ep + 1
        mres["best_val_AUPRC_epoch_select"] = float(best)
        results[key] = mres
        proba_store[f"{variant}_s{seed}_val_p"] = pv
        proba_store[f"{variant}_s{seed}_test_p"] = pt
        proba_store[f"{variant}_s{seed}_val_cnt"] = pvc
        proba_store[f"{variant}_s{seed}_test_cnt"] = ptc
        proba_store["val_y"] = yv
        proba_store["test_y"] = yt
        proba_store["test_ycount"] = ytc
        res_file.write_text(json.dumps(results, indent=2))
        np.savez_compressed(pf, **proba_store)
        print(f"{key}: test AUROC={mres['test']['AUROC']:.4f} "
              f"AUPRC={mres['test']['AUPRC']:.4f} "
              f"F1@thr={mres['F1_test_at_thr']:.4f} "
              f"thr={mres['threshold_val_tuned']:.2f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # 3-seed probability mean (no_graph, seeds 42/7/123)
    need = [f"no_graph_s{s}" for s in (42, 7, 123)]
    if variant == "no_graph" and all(k in results for k in need) \
            and "no_graph_mean3" not in results:
        pv = np.mean([proba_store[f"{k}_val_p"] for k in need], 0)
        pt = np.mean([proba_store[f"{k}_test_p"] for k in need], 0)
        pvc = np.mean([proba_store[f"{k}_val_cnt"] for k in need], 0)
        ptc = np.mean([proba_store[f"{k}_test_cnt"] for k in need], 0)
        yv = proba_store["val_y"]; yt = proba_store["test_y"]
        ytc = proba_store["test_ycount"]
        results["no_graph_mean3"] = score_model(yv, pv, yt, pt,
                                                "neural_no_graph_mean3",
                                                yt_cnt=ytc, pt_cnt=ptc)
        aucs = [results[k]["test"]["AUROC"] for k in need]
        aupcs = [results[k]["test"]["AUPRC"] for k in need]
        results["no_graph_mean3"]["per_seed_test_AUROC"] = aucs
        results["no_graph_mean3"]["per_seed_test_AUPRC"] = aupcs
        results["no_graph_mean3"]["auroc_seed_std"] = float(np.std(aucs))
        res_file.write_text(json.dumps(results, indent=2))
        print("added no_graph_mean3", flush=True)


# --------------------------------------------------------------- rescore ----
def phase_rescore():
    """Recompute every neural model's metrics from the STORED test/val proba +
    count arrays in hotspot_neural_proba_*.npz (no retraining), using the
    current score_model. Preserves training metadata (epochs_run, best-val AUPRC)
    from the existing json and rebuilds the no_graph 3-seed probability mean."""
    for label in ("record", "incident"):
        for sname in ("S1", "S2"):
            res_file = PROCESSED / f"hotspot_neural_{label}_{sname}.json"
            old = json.loads(res_file.read_text()) if res_file.exists() else {}
            results = {}
            for variant in ("no_graph", "full"):
                pf = PROCESSED / f"hotspot_neural_proba_{label}_{sname}_{variant}.npz"
                if not pf.exists():
                    continue
                z = np.load(pf)
                files = set(z.files)
                yv = z["val_y"].astype(int)
                yt = z["test_y"].astype(int)
                ytc = z["test_ycount"].astype(float)
                store = {}
                for seed in (42, 7, 123):
                    key = f"{variant}_s{seed}"
                    if f"{key}_test_p" not in files:
                        continue
                    pv = z[f"{key}_val_p"]; pt = z[f"{key}_test_p"]
                    pvc = z[f"{key}_val_cnt"]; ptc = z[f"{key}_test_cnt"]
                    m = score_model(yv, pv, yt, pt,
                                    f"neural_{variant}_seed{seed}",
                                    yt_cnt=ytc, pt_cnt=ptc)
                    for mk in ("epochs_run", "best_val_AUPRC_epoch_select"):
                        if key in old and mk in old[key]:
                            m[mk] = old[key][mk]
                    results[key] = m
                    store[key] = (pv, pt, pvc, ptc)
                need = [f"{variant}_s{s}" for s in (42, 7, 123)]
                if variant == "no_graph" and all(k in store for k in need):
                    pv = np.mean([store[k][0] for k in need], 0)
                    pt = np.mean([store[k][1] for k in need], 0)
                    pvc = np.mean([store[k][2] for k in need], 0)
                    ptc = np.mean([store[k][3] for k in need], 0)
                    mm = score_model(yv, pv, yt, pt, "neural_no_graph_mean3",
                                     yt_cnt=ytc, pt_cnt=ptc)
                    aucs = [results[k]["test"]["AUROC"] for k in need]
                    aupcs = [results[k]["test"]["AUPRC"] for k in need]
                    mm["per_seed_test_AUROC"] = aucs
                    mm["per_seed_test_AUPRC"] = aupcs
                    mm["auroc_seed_std"] = float(np.std(aucs))
                    results["no_graph_mean3"] = mm
            res_file.write_text(json.dumps(results, indent=2))
            print(f"rescored {label}/{sname}: {len(results)} model entries",
                  flush=True)


# --------------------------------------------------------------- finalize ----
NEURAL_RENAME = {"no_graph_s42": "neural_no_graph_seed42",
                 "no_graph_s7": "neural_no_graph_seed7",
                 "no_graph_s123": "neural_no_graph_seed123",
                 "no_graph_mean3": "neural_no_graph_mean3",
                 "full_s123": "neural_full_seed123",
                 "full_s42": "neural_full_seed42",
                 "full_s7": "neural_full_seed7"}


def phase_finalize():
    link = json.loads((PROCESSED / "hotspot_linkage.json").read_text())
    cheap = json.loads((PROCESSED / "hotspot_cheap.json").read_text())
    archived = {}
    for f in ("st_baselines.json", "st_gnn_full.json", "st_gnn_no_graph.json",
              "st_seed_stability.json", "st_ensemble.json"):
        p = PROCESSED / f
        if p.exists():
            archived[f] = json.loads(p.read_text())
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "description": "incident-level hotspot re-analysis; label fix "
                          "(RECORD vs INCIDENT county-month counts) x split "
                          "convention (S1 old-code, S2 manuscript) x baselines",
           "linkage": link,
           "splits": {k: {"train_target_years": v[0], "val_target_years": v[1],
                          "test_target_years": v[2]} for k, v in SPLITS.items()},
           "archived_record_level_reference": archived,
           "results": cheap["results"]}
    seed_stability = {}
    for label in ("record", "incident"):
        seed_stability[label] = {}
        for sname in SPLITS:
            f = PROCESSED / f"hotspot_neural_{label}_{sname}.json"
            if not f.exists():
                continue
            nz = json.loads(f.read_text())
            merged = {}
            for k, v in nz.items():
                merged[NEURAL_RENAME.get(k, f"neural_{k}")] = v
            out["results"][label][sname].update(merged)
            ss = {}
            for group, keys in [("no_graph_seeds", ["no_graph_s42", "no_graph_s7",
                                                    "no_graph_s123"]),
                                ("full_seeds", [k for k in nz if k.startswith("full_")])]:
                got = [k for k in keys if k in nz]
                if got:
                    ss[group] = {
                        "per_seed_test_AUROC": {k: nz[k]["test"]["AUROC"] for k in got},
                        "per_seed_test_AUPRC": {k: nz[k]["test"]["AUPRC"] for k in got},
                        "auroc_range": [min(v["test"]["AUROC"] for v in
                                            (nz[k] for k in got)),
                                        max(v["test"]["AUROC"] for v in
                                            (nz[k] for k in got))]}
            seed_stability[label][sname] = ss
    out["seed_stability"] = seed_stability
    (PROCESSED / "hotspot_incident.json").write_text(json.dumps(out, indent=2))
    print("wrote processed/hotspot_incident.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["link", "cheap", "all", "neural",
                                      "rescore", "finalize"])
    ap.add_argument("--label", default="incident", choices=["record", "incident"])
    ap.add_argument("--split", default="S1", choices=list(SPLITS))
    ap.add_argument("--variant", default="no_graph", choices=["no_graph", "full"])
    ap.add_argument("--seeds", default="42,7,123")
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    if a.phase in ("link", "all"):
        phase_link()
    if a.phase in ("cheap", "all"):
        phase_cheap()
    if a.phase == "neural":
        phase_neural(a.label, a.split, a.variant,
                     [int(s) for s in a.seeds.split(",")], a.epochs)
    if a.phase == "rescore":
        phase_rescore()
    if a.phase == "finalize":
        phase_finalize()


if __name__ == "__main__":
    main()
