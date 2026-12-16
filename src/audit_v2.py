"""audit_v2: central-experiment audit for the evaluation-protocol manuscript.

Strengthens the headline 2x2 (input availability x split protocol) by:
  1. exact reproduction of the four published cells (hard stop on mismatch);
  2. a shared-evaluation-set control (paired decomposition on identical rows);
  3. model replication (XGBoost / L2 logistic regression / HistGradientBoosting);
  4. 2000-replicate paired bootstrap CIs + McNemar for the temporal contrast;
  5. per-class tables for the two extreme cells;
  6. label-space sensitivity (<50 pooled instances collapsed into 'rare').

Run from the repo root with:  py -3.12 src/audit_v2.py
(plain `python` on PATH has a broken numpy install).
Writes processed/audit_v2.json with every raw number. Does not modify any
other artifact.

Cell naming (manuscript Table 2):
  A = post-investigation inputs + random 80/20 split   (thesis-like, optimistic)
  D = antecedent-only inputs        + random 80/20 split
  C = post-investigation inputs     + temporal split (2012-18 / 19-20 / 21-24)
  B = antecedent-only inputs        + temporal split   (honest protocol)

Memory discipline: feature matrices are rebuilt per cell and released after
each phase (peak ~= one cell at a time); matrices are float32 (XGBoost and
HGB convert internally anyway; the two sklearn linear/GBM models are not
part of the exact-reproduction gate).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # before numpy/sklearn import

import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from scipy.stats import binomtest, chi2

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.reproduce_thesis import freq_append, leaky_frame, xgb_thesis

SEED = 42
N_BOOT = 2000
METRICS = ["accuracy", "macroF1", "balAcc", "weightedF1"]
CELLS = ["A_post_random", "D_ant_random", "C_post_temporal", "B_ant_temporal"]

# published values, processed/thesis_reproduction.json
ORIGINAL_TARGETS = {
    "A_post_random":   {"accuracy": 0.8394080996884735, "macroF1": 0.6538130237043699},
    "D_ant_random":    {"accuracy": 0.7068535825545171, "macroF1": 0.44331431489396406},
    "C_post_temporal": {"accuracy": 0.7524522729669866, "macroF1": 0.38437804418616595},
    "B_ant_temporal":  {"accuracy": 0.6260942938508596, "macroF1": 0.2166449276758323},
}

NUM_LK = ["EQPDMG", "TRKDMG", "ACCDMG", "HIGHSPD", "TOTINJ", "TOTKLD"]


def log(msg):
    print(f"[audit_v2] {msg}", flush=True)


# ----------------------------------------------------------------- factories
def make_models():
    """Three classifiers; identical hyperparameters across all four cells of a
    given model; nothing tuned on test (published XGBoost config; sklearn
    defaults + convergence-safe max_iter for logreg; seeds fixed)."""
    return {
        "xgb": xgb_thesis,
        "logreg_l2": lambda: LogisticRegression(max_iter=2000, C=1.0,
                                                random_state=SEED),
        "hgb": lambda: HistGradientBoostingClassifier(random_state=SEED),
    }


# ---------------------------------------------------------------- preprocessing
def random_split(feats, y):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    return next(sss.split(feats, y))


def build_cell_X(feats, lk, fit_idx, native_idx, shared_idx, post: bool):
    """Feature matrices for one cell: (X_fit, X_native, X_shared), float32.

    Antecedent part = baselines.build_X recipe (StandardScaler + OneHot on the
    low-cardinality categoricals + frequency encoding of RAILROAD/STCNTY, NaN
    imputed with medians of the fit rows), all fit on fit_idx.  Post cells add
    the 8 leaky columns exactly as reproduce_thesis.py / decompose_effects.py
    did (6 log1p numerics standardized vs fit_idx, then CAUSE and ACCAUSE
    frequency encodings).  Every transform is row-wise, so X_shared holds the
    identical vectors the original code scored on its native eval rows.
    """
    Xf, Xn, Xs = build_X(feats, fit_idx, native_idx, shared_idx)
    if post:
        sc = StandardScaler().fit(lk[NUM_LK].iloc[fit_idx].to_numpy())
        parts = [
            np.hstack([Xf, sc.transform(lk[NUM_LK].iloc[fit_idx].to_numpy())]),
            np.hstack([Xn, sc.transform(lk[NUM_LK].iloc[native_idx].to_numpy())]),
            np.hstack([Xs, sc.transform(lk[NUM_LK].iloc[shared_idx].to_numpy())]),
        ]
        Xf, Xn, Xs = parts
        for col in ["CAUSE", "ACCAUSE"]:
            Xf, Xn, Xs = freq_append(Xf, Xn, Xs, lk[col].iloc[fit_idx],
                                     lk[col].iloc[native_idx], lk[col].iloc[shared_idx])
    return (np.ascontiguousarray(Xf, dtype=np.float32),
            np.ascontiguousarray(Xn, dtype=np.float32),
            np.ascontiguousarray(Xs, dtype=np.float32))


# ------------------------------------------------------------------- metrics
def metrics4(yt, yp):
    """Headline metric quartet on the eval rows (sklearn ground truth)."""
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macroF1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "balAcc": float(balanced_accuracy_score(yt, yp)),
        "weightedF1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
    }


def metrics_from_confusion(yb, pb, K):
    """Same quartet from one bincount (fast path for the bootstrap loop).
    K = full fixed label space; macroF1 averages all K classes; every shared
    eval class has nonzero support, matching sklearn's labels=present
    semantics (verified against sklearn on the full sample in main())."""
    acc = float((yb == pb).mean())
    cm = np.bincount(yb * K + pb, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    sup = cm.sum(axis=1).astype(float)
    prd = cm.sum(axis=0).astype(float)
    denom = 2 * tp + (prd - tp) + (sup - tp)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1.0), 0.0)
    rec = np.where(sup > 0, tp / np.maximum(sup, 1.0), 0.0)
    present = sup > 0
    return {
        "accuracy": acc,
        "macroF1": float(f1.mean()),
        "balAcc": float(rec[present].mean()),
        "weightedF1": float((sup * f1).sum() / max(sup.sum(), 1.0)),
    }


def restrict_predict(model, X, space_ids):
    """Predictions confined to a fixed label space: argmax of the class
    probabilities restricted to space_ids (model-column ids), in order.
    Used so random-split models (14-class) are scored in the shared 12-class
    space: out-of-space predictions are disallowed rather than mishandled."""
    pp = model.predict_proba(X)
    col_of = {int(c): i for i, c in enumerate(model.classes_)}
    restricted = np.full((pp.shape[0], len(space_ids)), -np.inf)
    missing = []
    for j, sid in enumerate(space_ids):
        if int(sid) in col_of:
            restricted[:, j] = pp[:, col_of[int(sid)]]
        else:
            missing.append(int(sid))
    return restricted.argmax(axis=1), missing


# ------------------------------------------------------------------ bootstrap
def paired_bootstrap(preds_by_cell, yshared, K, n_boot=N_BOOT, seed=SEED):
    """2000-replicate PAIRED bootstrap over shared evaluation ROWS (the same
    resampled row index set is used for every cell, so effects are paired).
    Models are fixed: this captures evaluation-set sampling variability, not
    model-training variability (disclosed in NOTES)."""
    rng = np.random.default_rng(seed)
    n = len(yshared)
    store = {c: {m: np.empty(n_boot) for m in METRICS} for c in preds_by_cell}
    eff_names = ["input_at_random", "input_at_temporal", "split_at_post",
                 "split_at_ant", "interaction", "input_mean", "split_mean"]
    store_eff = {e: {m: np.empty(n_boot) for m in METRICS} for e in eff_names}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = yshared[idx]
        met = {}
        for c, preds in preds_by_cell.items():
            r = metrics_from_confusion(yb, preds[idx], K)
            for m in METRICS:
                store[c][m][b] = r[m]
            met[c] = r
        A, D = met["A_post_random"], met["D_ant_random"]
        C, B = met["C_post_temporal"], met["B_ant_temporal"]
        ev = {
            "input_at_random": {m: A[m] - D[m] for m in METRICS},
            "input_at_temporal": {m: C[m] - B[m] for m in METRICS},
            "split_at_post": {m: A[m] - C[m] for m in METRICS},
            "split_at_ant": {m: D[m] - B[m] for m in METRICS},
        }
        ev["interaction"] = {m: ev["input_at_random"][m] - ev["input_at_temporal"][m]
                             for m in METRICS}
        ev["input_mean"] = {m: 0.5 * (ev["input_at_random"][m] + ev["input_at_temporal"][m])
                            for m in METRICS}
        ev["split_mean"] = {m: 0.5 * (ev["split_at_post"][m] + ev["split_at_ant"][m])
                            for m in METRICS}
        for e, d in ev.items():
            for m in METRICS:
                store_eff[e][m][b] = d[m]
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out_cells = {c: {m: {"boot_mean": float(store[c][m].mean()),
                         "ci95": ci(store[c][m])} for m in METRICS}
                 for c in store}
    out_eff = {e: {m: {"boot_mean": float(store_eff[e][m].mean()),
                       "ci95": ci(store_eff[e][m])} for m in METRICS}
               for e in eff_names}
    return out_cells, out_eff


def effects_point(cells_met):
    """Signed 2x2 effects: input = post minus antecedent; split = random minus
    temporal (positive = optimism of the random protocol)."""
    g = lambda a, b: {m: cells_met[a][m] - cells_met[b][m] for m in METRICS}
    eff = {"input_at_random": g("A_post_random", "D_ant_random"),
           "input_at_temporal": g("C_post_temporal", "B_ant_temporal"),
           "split_at_post": g("A_post_random", "C_post_temporal"),
           "split_at_ant": g("D_ant_random", "B_ant_temporal")}
    eff["interaction"] = {m: eff["input_at_random"][m] - eff["input_at_temporal"][m]
                          for m in METRICS}
    eff["input_mean"] = {m: 0.5 * (eff["input_at_random"][m] + eff["input_at_temporal"][m])
                         for m in METRICS}
    eff["split_mean"] = {m: 0.5 * (eff["split_at_post"][m] + eff["split_at_ant"][m])
                         for m in METRICS}
    return eff


def mcnemar(y, p_post, p_ant):
    """Paired per-row McNemar on correctness (post vs antecedent, same rows)."""
    cp, ca = (p_post == y), (p_ant == y)
    b = int((cp & ~ca).sum())   # post correct, antecedent wrong
    c = int((~cp & ca).sum())   # post wrong, antecedent correct
    n = b + c
    res = {"b_post_correct_ant_wrong": b, "c_post_wrong_ant_correct": c,
           "n_discordant": n}
    if n == 0:
        res.update({"exact_binom_p_two_sided": 1.0, "chi2_cc": 0.0,
                    "chi2_p_two_sided": 1.0})
        return res
    res["exact_binom_p_two_sided"] = float(binomtest(min(b, c), n, 0.5).pvalue)
    chi = (abs(b - c) - 1) ** 2 / n
    res["chi2_cc"] = float(chi)
    res["chi2_p_two_sided"] = float(chi2.sf(chi, 1))
    return res


# ------------------------------------------------------------------------ main
def main():
    t0 = time.time()
    out = {"meta": {
        "script": "src/audit_v2.py", "seed": SEED, "n_boot": N_BOOT,
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "scipy": scipy.__version__,
                "xgboost": __import__("xgboost").__version__},
        "run_command": "py -3.12 src/audit_v2.py",
    }}

    log("loading processed data + raw leaky frame ...")
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    ytype = labels["TYPE_NORM"].astype(str)
    classes_all = np.array(sorted(ytype.unique()))
    cmap = {c: i for i, c in enumerate(classes_all)}
    y = ytype.map(cmap).to_numpy()
    raw = load_raw()
    lk = leaky_frame(raw)
    del raw
    assert len(lk) == len(feats) == y.shape[0]

    # ---------------- label spaces / shared evaluation set -----------------
    tr_class_ids = np.array(sorted(set(y[itr])))             # global label ids
    tr_classes = classes_all[tr_class_ids]                   # class-name strings
    remap = {gid: i for i, gid in enumerate(tr_class_ids.tolist())}
    te_m = np.isin(y[ite], tr_class_ids)
    shared_idx = ite[te_m]
    yshared = np.array([remap[v] for v in y[shared_idx]])
    K = len(tr_classes)
    trA, teA = random_split(feats, y)
    out["data"] = {
        "n_total": int(len(feats)), "n_train_temporal": int(len(itr)),
        "n_val_temporal": int(len(iva)), "n_test_temporal": int(len(ite)),
        "n_random_train": int(len(trA)), "n_random_test": int(len(teA)),
        "classes_all": list(classes_all),
        "counts_all": {c: int((ytype == c).sum()) for c in classes_all},
        "temporal_train_classes": list(tr_classes), "K_shared_label_space": int(K),
        "shared_eval_n": int(len(shared_idx)),
        "temporal_test_rows_dropped": int((~te_m).sum()),
        "dropped_test_classes": sorted(set(ytype.iloc[ite]) - set(tr_classes)),
        "dropped_test_rows_by_class": {
            c: int((ytype.iloc[ite][~te_m] == c).sum())
            for c in sorted(set(ytype.iloc[ite]) - set(tr_classes))},
        "random_split_reprovenance": (
            "StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42) "
            "over y with feats (original code split featsA in reproduce_thesis.py "
            "and feats in decompose_effects.py; verified identical partition)."),
        "shared_eval_definition": (
            "2021-2024 test rows whose TYPE_NORM appears in the 2012-2018 train "
            "window, scored in the fixed 12-class temporal-train label space."),
    }

    # ---------------- per-cell design --------------------------------------
    post_cell = {"A_post_random": (trA, teA, True), "D_ant_random": (trA, teA, False),
                 "C_post_temporal": (itr, ite, True), "B_ant_temporal": (itr, ite, False)}

    def temporal_labels(arr_idx):
        return np.array([remap[v] for v in y[arr_idx]])

    def ytr_for(cell, labels_map, remap_map):
        """Native-protocol training labels for one cell."""
        fit_idx = post_cell[cell][0]
        if cell.endswith("temporal"):
            return np.array([remap_map[v] for v in labels_map[fit_idx]])
        return labels_map[fit_idx]

    # ========== PHASE A - TASK 1: exact reproduction (XGBoost) =============
    log("Task 1: reproducing the four published cells (XGBoost, native eval) ...")
    repro, shared_pred = {}, {"xgb": {}}
    missing_space_log = {}
    feats_dims = {}
    for cell in CELLS:
        fit_idx, native_idx, post = post_cell[cell]
        Xf, Xn, Xs = build_cell_X(feats, lk, fit_idx, native_idx, shared_idx, post)
        feats_dims[cell] = {"n_fit_rows": int(Xf.shape[0]),
                            "n_features": int(Xf.shape[1])}
        m = xgb_thesis()
        t1 = time.time()
        m.fit(Xf, ytr_for(cell, y, remap))
        is_random = cell.endswith("random")
        if is_random:
            ynat = y[native_idx]
            pn = m.predict(Xn)
        else:
            keep = np.isin(y[native_idx], tr_class_ids)
            ynat = temporal_labels(native_idx[keep])
            pn = m.predict(Xn[keep])
        met = metrics4(ynat, pn)
        if is_random:
            ps, miss = restrict_predict(m, Xs, tr_class_ids)
            if miss:
                missing_space_log.setdefault("xgb", []).append([cell, miss])
            shared_pred["xgb"][cell] = ps
        else:
            shared_pred["xgb"][cell] = m.predict(Xs)
        del Xf, Xn, Xs, m
        n_drop = 0 if is_random else int(len(ite) - te_m.sum())
        repro[cell] = {
            "accuracy": met["accuracy"], "macroF1": met["macroF1"],
            "balAcc": met["balAcc"], "weightedF1": met["weightedF1"],
            "eval_n": int(len(ynat)),
            "n_label_classes": int(len(set(ynat.tolist()))),
            "label_space": list(classes_all) if is_random else list(tr_classes),
            "rows_dropped_train_unseen": n_drop,
            "dropping_rule": ("none: random-split cells never drop train-unseen "
                              "test rows" if is_random else
                              "test rows whose class is absent from the 2012-2018 "
                              "train window are dropped before scoring (this was "
                              "silent in the original pipeline)"),
            "target_accuracy": ORIGINAL_TARGETS[cell]["accuracy"],
            "target_macroF1": ORIGINAL_TARGETS[cell]["macroF1"],
            "accuracy_match": abs(met["accuracy"] - ORIGINAL_TARGETS[cell]["accuracy"]) < 1e-9,
            "macroF1_match": abs(met["macroF1"] - ORIGINAL_TARGETS[cell]["macroF1"]) < 1e-9,
        }
        log(f"  {cell}: acc={met['accuracy']:.6f} macroF1={met['macroF1']:.6f} "
            f"eval_n={len(ynat)} dropped={n_drop} (fit {time.time()-t1:.0f}s)")
    all_match = all(repro[c]["accuracy_match"] and repro[c]["macroF1_match"]
                    for c in CELLS)
    out["task1_reproduction"] = {"cells": repro, "all_match": bool(all_match)}
    out["feature_dims"] = feats_dims
    if not all_match:
        out["fatal"] = "reproduction mismatch - stopped before extension analyses"
        (PROCESSED / "audit_v2.json").write_text(json.dumps(out, indent=2))
        raise SystemExit("REPRODUCTION FAILED: see processed/audit_v2.json")
    log("Task 1: all four cells reproduce exactly (|delta| < 1e-9).")

    # ==== PHASE B - TASKS 2-4: shared eval x other models (per cell) ======
    log("Tasks 2-4 phase B: fitting logreg + HGB on the four cells ...")
    models = make_models()
    for model_name in ["logreg_l2", "hgb"]:
        preds = {}
        for cell in CELLS:
            fit_idx, native_idx, post = post_cell[cell]
            Xf, Xn, Xs = build_cell_X(feats, lk, fit_idx, native_idx, shared_idx, post)
            m = models[model_name]()
            t1 = time.time()
            m.fit(Xf, ytr_for(cell, y, remap))
            if cell.endswith("random"):
                ps, miss = restrict_predict(m, Xs, tr_class_ids)
                if miss:
                    missing_space_log.setdefault(model_name, []).append([cell, miss])
                preds[cell] = ps
            else:
                preds[cell] = m.predict(Xs)
            del Xf, Xn, Xs, m
            log(f"  {model_name} {cell}: fitted+predicted ({time.time()-t1:.0f}s)")
        shared_pred[model_name] = preds

    validation = {"confusion_vs_sklearn_max_abs_diff": 0.0}
    shared = {}
    for model_name in shared_pred:
        preds = shared_pred[model_name]
        cells_met = {c: metrics4(yshared, preds[c]) for c in CELLS}
        for c in CELLS:   # verify the fast bootstrap path vs sklearn, full data
            fast = metrics_from_confusion(yshared, preds[c], K)
            for mt in METRICS:
                validation["confusion_vs_sklearn_max_abs_diff"] = max(
                    validation["confusion_vs_sklearn_max_abs_diff"],
                    abs(fast[mt] - cells_met[c][mt]))
        eff = effects_point(cells_met)
        t1 = time.time()
        boot_cells, boot_eff = paired_bootstrap(preds, yshared, K)
        log(f"  bootstrap {model_name} done ({time.time()-t1:.0f}s)")
        shared[model_name] = {
            "shared_eval_n": int(len(yshared)), "K": int(K),
            "cells": cells_met, "cells_ci95": boot_cells,
            "effects_point": eff, "effects_ci95": boot_eff,
            "mcnemar_temporal_ant_vs_post": mcnemar(
                yshared, preds["C_post_temporal"], preds["B_ant_temporal"]),
            "mcnemar_random_ant_vs_post_for_reference": mcnemar(
                yshared, preds["A_post_random"], preds["D_ant_random"]),
        }
        log(f"  {model_name}: A={cells_met['A_post_random']['accuracy']:.4f} "
            f"D={cells_met['D_ant_random']['accuracy']:.4f} "
            f"C={cells_met['C_post_temporal']['accuracy']:.4f} "
            f"B={cells_met['B_ant_temporal']['accuracy']:.4f} | "
            f"int_acc={eff['interaction']['accuracy']:+.4f} "
            f"int_mf1={eff['interaction']['macroF1']:+.4f}")
    out["task2_3_4_shared_eval"] = shared
    out["task3_model_matrix"] = {
        mt: {mod: {c: shared[mod]["cells"][c][mt] for c in CELLS} for mod in shared}
        for mt in METRICS}
    out["missing_label_space_columns"] = missing_space_log

    # =================== TASK 5: per-class extreme cells ===================
    log("Task 5: per-class tables, extreme cells (XGB, shared eval) ...")
    perclass = {}
    for cell in ["A_post_random", "B_ant_temporal"]:
        prec, rec, f1v, sup = precision_recall_fscore_support(
            yshared, shared_pred["xgb"][cell], labels=list(range(K)), zero_division=0)
        perclass[cell] = {
            str(tr_classes[j]): {
                "shared_eval_support": int(sup[j]),
                "precision": float(prec[j]), "recall": float(rec[j]),
                "f1": float(f1v[j]),
                "pooled_corpus_count": int((ytype == tr_classes[j]).sum()),
                "temporal_train_count_2012_2018": int((ytype.iloc[itr] == tr_classes[j]).sum()),
                "test_2021_2024_count": int((ytype.iloc[ite] == tr_classes[j]).sum()),
            } for j in range(K)}
    out["task5_perclass_xgb_shared_eval"] = {
        "cells": perclass,
        "excluded_classes": {
            c: {"pooled_corpus_count": int((ytype == c).sum()),
                "test_2021_2024_count": int((ytype.iloc[ite] == c).sum()),
                "note": "absent from 2012-2018 train; excluded from the shared "
                        "eval set by construction"}
            for c in out["data"]["dropped_test_classes"]},
        "fragile_classes_note": (
            "class '8' has 20 pooled / 7 shared-eval instances and class '6' has "
            "54 pooled / 10 shared-eval instances: their F1 dominates macro-F1 "
            "movement; classes '10' and 'unknown' (3 and 2 pooled instances) are "
            "unlearnable and excluded from the shared label space."),
    }

    # = PHASE C - TASK 6: label-space sensitivity (refit, collapsed labels) =
    log("Task 6: collapse classes with <50 pooled instances into 'rare' ...")
    counts = ytype.value_counts()
    rare_src = sorted([c for c in classes_all if counts[c] < 50])
    ynew_str = ytype.replace({c: "rare" for c in rare_src})
    classes_new = sorted(set(ynew_str.unique()))
    cmap_new = {c: i for i, c in enumerate(classes_new)}
    ynew = ynew_str.map(cmap_new).to_numpy()
    tr_ids_new = np.array(sorted(set(ynew[itr])))            # global ids, new space
    tr_classes_new = np.array(classes_new)[tr_ids_new]       # name strings
    remap_new = {gid: i for i, gid in enumerate(tr_ids_new.tolist())}
    te_m_new = np.isin(ynew[ite], tr_ids_new)
    shared_new = ite[te_m_new]
    yshared_new = np.array([remap_new[v] for v in ynew[shared_new]])
    Kn = len(tr_classes_new)
    task6 = {
        "collapsed_into_rare": {c: int(counts[c]) for c in rare_src},
        "threshold": 50, "new_classes": list(classes_new), "K_new": int(Kn),
        "shared_eval_n_new": int(len(shared_new)),
        "test_rows_dropped_new": int((~te_m_new).sum()),
        "models": {},
    }
    preds6 = {mod: {} for mod in models}
    for cell in CELLS:
        fit_idx, native_idx, post = post_cell[cell]
        # NOTE: the collapsed eval set is larger than the 12-class shared set
        # (train-unseen classes merge into 'rare'), so the collapsed shared
        # rows need their own transformed matrix (row-wise transforms, same
        # preprocessing fitted on the cell's fit_idx).
        Xf, _, _ = build_cell_X(feats, lk, fit_idx, native_idx, shared_idx, post)
        _, _, Xs_new = build_cell_X(feats, lk, fit_idx, shared_new, shared_new, post)
        for model_name, factory in models.items():
            m = factory()
            t1 = time.time()
            m.fit(Xf, ytr_for(cell, ynew, remap_new))
            if cell.endswith("random"):
                ps, _ = restrict_predict(m, Xs_new, tr_ids_new)
            else:
                ps = m.predict(Xs_new)
            preds6[model_name][cell] = ps
            log(f"  task6 refit {model_name} {cell} ({time.time()-t1:.0f}s)")
        del Xf, Xs_new
    for model_name in models:
        cm = {c: metrics4(yshared_new, preds6[model_name][c]) for c in CELLS}
        eff = effects_point(cm)
        t1 = time.time()
        bc, be = paired_bootstrap(preds6[model_name], yshared_new, Kn)
        log(f"  task6 bootstrap {model_name} ({time.time()-t1:.0f}s)")
        task6["models"][model_name] = {"cells": cm, "effects_point": eff,
                                       "cells_ci95": bc, "effects_ci95": be}
        log(f"  {model_name} collapsed: input@rand acc="
            f"{eff['input_at_random']['accuracy']:+.4f} split@ant acc="
            f"{eff['split_at_ant']['accuracy']:+.4f} int_mf1="
            f"{eff['interaction']['macroF1']:+.4f}")
    out["task6_labelspace_sensitivity"] = task6

    out["validation"] = validation
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    (PROCESSED / "audit_v2.json").write_text(json.dumps(out, indent=2))
    log(f"wrote processed/audit_v2.json ({out['meta']['runtime_seconds']}s)")


if __name__ == "__main__":
    main()
