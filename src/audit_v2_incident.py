"""audit_v2_incident: incident-level contamination control for the protocol audit.

The referee point (M4): the audit's contamination control is row-level, but
19.7% of filings collapse into shared incidents (union-find over the
joint-filing key), so a random 80/20 split can place joint filings of the SAME
incident on both sides of the boundary. This script quantifies that and closes
it three ways:

  1. incident-twin overlap: how many of the 1,917 held-out shared-evaluation
     rows share their incident with a row of the random-split training set
     (vs the 7,564 row-level overlap);
  2. a GROUP-AWARE random split as a fifth pair of cells: the 80/20 split is
     drawn at the incident level (all rows of one incident stay on one side),
     fitted for post-investigation and antecedent inputs, and scored on the
     shared-evaluation rows outside its training incidents, with the row-level
     random cells re-scored on the identical subset for a paired contrast;
  3. incident-clustered bootstraps for the headline effects: the paired
     bootstrap resamples INCIDENTS (clusters) instead of rows, on both the
     full shared evaluation set and the 1,917 held-out rows, so the 6,309
     dependent rows no longer understate CI width.

Run:  py -3.12 src/audit_v2_incident.py
Writes processed/audit_v2_incident.json. Touches no other artifact.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, ".")
from src.audit_v2 import (CELLS, METRICS, build_cell_X, make_models, metrics4,
                          metrics_from_confusion, random_split, restrict_predict)
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.hotspot_incident import build_linkage
from src.reproduce_thesis import leaky_frame

SEED = 42
N_BOOT = 2000
EFF_NAMES = ["input_at_random", "input_at_temporal", "split_at_post",
             "split_at_ant", "interaction", "input_mean", "split_mean"]


def boot_ci(vals, lo=2.5, hi=97.5):
    return [float(np.percentile(vals, lo)), float(np.percentile(vals, hi))]


def effects_from(met):
    A, D = met["A_post_random"], met["D_ant_random"]
    C, B = met["C_post_temporal"], met["B_ant_temporal"]
    ev = {"input_at_random": {m: A[m] - D[m] for m in METRICS},
          "input_at_temporal": {m: C[m] - B[m] for m in METRICS},
          "split_at_post": {m: A[m] - C[m] for m in METRICS},
          "split_at_ant": {m: D[m] - B[m] for m in METRICS},
          "interaction": {m: (A[m] - D[m]) - (C[m] - B[m]) for m in METRICS},
          "input_mean": {m: ((A[m] - D[m]) + (C[m] - B[m])) / 2 for m in METRICS},
          "split_mean": {m: ((A[m] - C[m]) + (D[m] - B[m])) / 2 for m in METRICS}}
    return ev


def cluster_bootstrap(preds, y, K, cluster_ids, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap resampling INCIDENTS (clusters) instead of rows.

    preds: dict cell -> per-row predicted label over the evaluation rows;
    cluster_ids: per-row incident id. Each replicate draws incidents with
    replacement and concatenates all rows of the drawn incidents, so rows of
    one incident always move together.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(cluster_ids)
    rows_of = {c: np.where(cluster_ids == c)[0] for c in uniq}
    sizes = np.array([len(rows_of[c]) for c in uniq])
    store = {c: {m: np.empty(n_boot) for m in METRICS} for c in preds}
    store_eff = {e: {m: np.empty(n_boot) for m in METRICS} for e in EFF_NAMES}
    total = sizes.sum()
    for b in range(n_boot):
        draw = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[uniq[d]] for d in draw])
        yb = y[idx]
        met = {}
        for c, p in preds.items():
            r = metrics_from_confusion(yb, p[idx], K)
            for m in METRICS:
                store[c][m][b] = r[m]
            met[c] = r
        ev = effects_from(met)
        for e, r in ev.items():
            for m in METRICS:
                store_eff[e][m][b] = r[m]
    out_cells = {c: {m: boot_ci(store[c][m]) for m in METRICS} for c in preds}
    out_eff = {e: {m: boot_ci(store_eff[e][m]) for m in METRICS}
               for e in EFF_NAMES}
    return out_cells, out_eff, {"n_clusters": int(len(uniq)),
                                "mean_cluster_size": round(float(total / len(uniq)), 3),
                                "max_cluster_size": int(sizes.max())}


def main():
    t0 = time.time()
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, ite = np.array(sp["train_idx"]), np.array(sp["test_idx"])
    ytype = labels["TYPE_NORM"].astype(str)
    classes_all = np.array(sorted(ytype.unique()))
    cmap = {c: i for i, c in enumerate(classes_all)}
    y = ytype.map(cmap).to_numpy()
    tr_class_ids = np.array(sorted(set(y[itr])))
    remap = {gid: i for i, gid in enumerate(tr_class_ids.tolist())}
    shared_idx = ite[np.isin(y[ite], tr_class_ids)]
    yshared = np.array([remap[v] for v in y[shared_idx]])
    K = len(tr_class_ids)
    trA, teA = random_split(feats, y)
    keep_out = ~np.isin(shared_idx, trA)
    shared_ho = shared_idx[keep_out]
    yho = yshared[keep_out]

    print("[incident] building union-find linkage over 32,099 rows ...", flush=True)
    lk_stats, _prim, comp = build_linkage()
    assert len(comp) == len(feats) == y.shape[0], "row alignment broken"
    print(f"[incident] n_incidents={lk_stats['n_incidents']}", flush=True)

    # ---------------- 1. incident-twin overlap -----------------------------
    comp_shared = comp[shared_idx]
    comp_ho = comp[shared_ho]
    train_comps = set(comp[trA].tolist())
    in_sample = ~keep_out
    ho_twins = np.array([c in train_comps for c in comp_ho])
    is_twins = np.array([c in train_comps for c in comp_shared[in_sample]])
    overlap = {
        "held_out_n": int(len(shared_ho)),
        "held_out_rows_with_incident_twin_in_random_train": int(ho_twins.sum()),
        "held_out_pct_with_incident_twin": round(float(ho_twins.mean()), 4),
        "held_out_row_level_overlap_rows": 0,
        "row_level_note": ("row-level overlap is zero on the held-out set by "
                           "construction; the incident-level count above is the "
                           "residual dependence the row-level control misses"),
        "in_sample_n": int(in_sample.sum()),
        "in_sample_rows_with_incident_twin_in_train": int(is_twins.sum()),
        "in_sample_pct_with_incident_twin": round(float(is_twins.mean()), 4),
        "n_shared_rows_in_multi_row_incidents": int(
            (np.bincount(comp_shared)[comp_shared] > 1).sum()),
        "note": ("every shared row shares its primary key with its incident "
                 "members by construction of the linkage; 'twin' here means the "
                 "incident also contains a row of the random-split training set"),
    }

    # ---------------- 2. group-aware random split (fifth cell) -------------
    first_row_of_comp = {}
    for i, c in enumerate(comp):
        if c not in first_row_of_comp:
            first_row_of_comp[c] = i
    comp_list = np.array(sorted(first_row_of_comp))
    first_rows = np.array([first_row_of_comp[c] for c in comp_list])
    y_inc = y[first_rows]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    inc_tr, inc_te = next(sss.split(comp_list.reshape(-1, 1), y_inc))
    tr_inc = set(comp_list[inc_tr].tolist())
    rows_g_train = np.where(np.isin(comp, comp_list[inc_tr]))[0]
    rows_g_test = np.where(np.isin(comp, comp_list[inc_te]))[0]
    print(f"[incident] group-aware split: {len(inc_tr)} train incidents / "
          f"{len(inc_te)} test incidents; rows {len(rows_g_train)}/"
          f"{len(rows_g_test)}", flush=True)

    # evaluation subset for the group-aware contrast: shared evaluation rows
    # whose incident is OUTSIDE the group-aware training set (rows the
    # group-aware random model never saw, in any incident form)
    g_keep = ~np.isin(comp_shared, np.array(sorted(tr_inc)))
    shared_g = shared_idx[g_keep]
    yg = yshared[g_keep]

    leaky_cache = leaky_frame(load_raw())
    post_cell = {"A_post_random": (trA, teA, True), "D_ant_random": (trA, teA, False),
                 "C_post_temporal": (itr, ite, True), "B_ant_temporal": (itr, ite, False),
                 "G_post_grandom": (rows_g_train, rows_g_test, True),
                 "G_ant_grandom": (rows_g_train, rows_g_test, False)}
    models = make_models()
    out_models = {}
    for name in ["xgb", "logreg_l2", "hgb"]:
        res = {}
        preds_shared, preds_ho = {}, {}
        for cell in post_cell:
            fit_idx, native_idx, post = post_cell[cell]
            Xf, _Xn, Xs = build_cell_X(feats, leaky_cache, fit_idx, native_idx,
                                       shared_idx, post)
            m = models[name]()
            t1 = time.time()
            if cell.endswith("temporal"):
                m.fit(Xf, np.array([remap[v] for v in y[fit_idx]]))
                p_full = m.predict(Xs)
            elif cell.startswith("G_"):
                m.fit(Xf, y[fit_idx])
                ps, _miss = restrict_predict(m, Xs, tr_class_ids)
                p_full = ps
            else:
                m.fit(Xf, y[fit_idx])
                ps, _miss = restrict_predict(m, Xs, tr_class_ids)
                p_full = ps
            preds_shared[cell] = p_full
            preds_ho[cell] = p_full[keep_out]
            del Xf, m
            print(f"[incident] {name} {cell} fitted ({time.time()-t1:.0f}s)",
                  flush=True)
        cells_g = {"G_post_grandom": metrics4(yg, preds_shared["G_post_grandom"][g_keep]),
                   "G_ant_grandom": metrics4(yg, preds_shared["G_ant_grandom"][g_keep]),
                   "A_row_random_on_same_rows": metrics4(
                       yg, preds_shared["A_post_random"][g_keep]),
                   "B_temporal_on_same_rows": metrics4(
                       yg, preds_shared["B_ant_temporal"][g_keep])}
        res["group_aware_cells_on_shared_g"] = cells_g
        res["shared_g_n"] = int(g_keep.sum())
        res["shared_g_definition"] = ("shared evaluation rows whose incident is "
                                      "outside the group-aware random training set")
        res["effects_g"] = {
            "input_at_grandom": {m: cells_g["G_post_grandom"][m]
                                 - cells_g["G_ant_grandom"][m] for m in METRICS},
            "split_at_grandom": {m: cells_g["G_post_grandom"][m]
                                 - cells_g["B_temporal_on_same_rows"][m]
                                 for m in METRICS},
            "split_row_random_on_same_rows": {m: cells_g["A_row_random_on_same_rows"][m]
                                              - cells_g["B_temporal_on_same_rows"][m]
                                              for m in METRICS}}
        # clustered bootstrap on the full shared set (four original cells)
        cb_cells, cb_eff, cb_info = cluster_bootstrap(
            {c: preds_shared[c] for c in CELLS}, yshared, K, comp_shared)
        res["clustered_bootstrap_shared"] = {"cells_ci95": cb_cells,
                                             "effects_ci95": cb_eff, **cb_info}
        # clustered bootstrap on the 1,917 held-out rows
        cbh_cells, cbh_eff, cbh_info = cluster_bootstrap(
            {c: preds_ho[c] for c in CELLS}, yho, K, comp_ho)
        res["clustered_bootstrap_held_out"] = {"cells_ci95": cbh_cells,
                                               "effects_ci95": cbh_eff, **cbh_info}
        out_models[name] = res
        e = res["effects_g"]
        print(f"[incident] {name}: G-split acc="
              f"{e['split_at_grandom']['accuracy']:+.4f} "
              f"(row-random same rows {e['split_row_random_on_same_rows']['accuracy']:+.4f}) "
              f"G-input acc={e['input_at_grandom']['accuracy']:+.4f}", flush=True)

    out = {"meta": {"script": "src/audit_v2_incident.py", "seed": SEED,
                    "n_boot": N_BOOT,
                    "run_command": "py -3.12 src/audit_v2_incident.py",
                    "linkage_stats": lk_stats,
                    "runtime_seconds": round(time.time() - t0, 1)},
           "incident_overlap": overlap,
           "group_aware_split": {
               "n_train_incidents": int(len(inc_tr)),
               "n_test_incidents": int(len(inc_te)),
               "n_train_rows": int(len(rows_g_train)),
               "n_test_rows": int(len(rows_g_test)),
               "stratification": "first-row TYPE_NORM of each incident",
               "definition": ("fifth pair of audit cells: the 80/20 split is drawn "
                              "at the incident level so all rows of one incident "
                              "stay on one side of the boundary")},
           "models": out_models}
    (PROCESSED / "audit_v2_incident.json").write_text(json.dumps(out, indent=1))
    print(f"[incident] wrote processed/audit_v2_incident.json "
          f"({out['meta']['runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
