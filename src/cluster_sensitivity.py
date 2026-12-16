"""Incident-cluster bootstrap for record-level headline claims.

Test filings are not independent: joint filings collapse into shared incidents
(3,905 of 9,485 test rows are in multi-row incidents; 7,469 test incident
clusters). This script recomputes the severity family contrast, the operator
slice gap, and the cause-group stack contrast with an incident-cluster
bootstrap (resampling incidents, retaining all their test filings) alongside
the row bootstrap. Triage and fine-code cluster intervals are produced in
src/final_stats.py and src/hcc_metrics_v2.py respectively.

Run: py -3.12 src/cluster_sensitivity.py
Writes processed/cluster_sensitivity.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from config import PROCESSED  # noqa: E402

SEED = 42
N_BOOT = 2000


def macro_f1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    tp = np.diag(cm)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return float(f1.mean())


def cluster_cm(y, p, clusters, k):
    uniq, inv = np.unique(clusters, return_inverse=True)
    cm = np.zeros((len(uniq), k, k), dtype=np.int32)
    np.add.at(cm, (inv, y, p), 1)
    return uniq, cm


def row_ci_and_cluster_ci(y, pA, pB, clusters, k, rng_seed=SEED):
    point = macro_f1(y, pA, k) - macro_f1(y, pB, k)
    rng = np.random.default_rng(rng_seed)
    n = len(y)
    row = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        row[b] = macro_f1(y[idx], pA[idx], k) - macro_f1(y[idx], pB[idx], k)
    uniq, cmA = cluster_cm(y, pA, clusters, k)
    _, cmB = cluster_cm(y, pB, clusters, k)
    ncl = len(uniq)
    cl = np.empty(N_BOOT)
    rng2 = np.random.default_rng(rng_seed + 1)
    for b in range(N_BOOT):
        w = np.bincount(rng2.integers(0, ncl, ncl), minlength=ncl)
        cA = np.tensordot(w, cmA, axes=(0, 0))
        cB = np.tensordot(w, cmB, axes=(0, 0))
        cl[b] = _macro_from_cm(cA) - _macro_from_cm(cB)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"point": float(point), "row_ci95": q(row), "cluster_ci95": q(cl),
            "n_clusters": int(ncl),
            "rows_in_multi_row_incidents": int(
                (np.bincount(np.unique(clusters, return_inverse=True)[1])
                 [np.unique(clusters, return_inverse=True)[1]] > 1).sum())}


def _macro_from_cm(cm):
    tp = np.diag(cm).astype(float)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return float(f1.mean())


def main():
    labels = pd.read_csv(PROCESSED / "labels.csv")
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"]); ite = np.array(sp["test_idx"])
    comp = np.load(PROCESSED / "incident_ids.npy")
    clusters_test = comp[ite]
    out = {"meta": {
        "script": "src/cluster_sensitivity.py", "seed": SEED, "n_boot": N_BOOT,
        "run_command": "py -3.12 src/cluster_sensitivity.py",
        "resampling_unit": "incident cluster (all test filings of an incident retained)",
        "n_test_rows": int(len(ite)),
        "n_test_clusters": int(len(np.unique(clusters_test))),
        "n_test_rows_in_multi_row_incidents": int(
            (np.bincount(clusters_test)[clusters_test] > 1).sum()),
    }}

    # ---------------- severity: tuned HGB vs multitask MLP -----------------
    z = np.load(PROCESSED / "severity_v2_proba.npz")
    sv = json.loads((PROCESSED / "severity_v2.json").read_text())
    ysev = z["ytest"].astype(int)
    preds_sev = {}
    for name, key in [("hgb", "hgb"), ("mlp_multitask", "mlp_128_64_128_aux")]:
        P = z[f"{key}__test__seedavg"].astype(float)
        off = np.array(sv["discrimination_vs_decision"][key]["val_threshold_offsets"])
        preds_sev[name] = (np.log(np.clip(P, 1e-12, 1)) + off).argmax(1)
    out["severity_tuned"] = {
        "metric": "macro-F1",
        "mlp_minus_hgb": row_ci_and_cluster_ci(
            ysev, preds_sev["mlp_multitask"], preds_sev["hgb"],
            clusters_test, 3),
        "hgb_macroF1": macro_f1(ysev, preds_sev["hgb"], 3),
        "mlp_macroF1": macro_f1(ysev, preds_sev["mlp_multitask"], 3),
    }
    print("[cluster] severity", out["severity_tuned"]["mlp_minus_hgb"], flush=True)

    # ---------------- operator slice gap under both headline models --------
    order = ["High", "Low", "Medium"]
    yi = labels["SEVERITY"].astype(str).map({c: i for i, c in enumerate(order)}).to_numpy()
    ytest = yi[ite]
    assert np.array_equal(ytest, ysev)
    rr = feats["RAILROAD"].astype(str).to_numpy()
    top4 = pd.Series(rr[itr]).value_counts().head(4).index.tolist()
    grp = np.array([r if r in top4 else "OTHER" for r in rr])
    gl = ["UP", "BNSF", "CSX", "NS", "OTHER"]
    gtest = grp[ite]
    ops = {}
    for name in ["hgb", "mlp_multitask"]:
        pr = preds_sev[name]
        slice_f1 = {g: macro_f1(ytest[gtest == g], pr[gtest == g], 3) for g in gl}
        gap = max(slice_f1.values()) - min(slice_f1.values())
        # cluster bootstrap of the gap
        uniq = np.unique(clusters_test)
        inv = np.searchsorted(uniq, clusters_test)
        ncl = len(uniq)
        # per-cluster per-slice confusion matrices: (ncl, 5, 3, 3)
        cm = np.zeros((ncl, len(gl), 3, 3), dtype=np.int32)
        gidx = np.array([gl.index(g) for g in gtest])
        np.add.at(cm, (inv, gidx, ytest, pr), 1)
        rng = np.random.default_rng(SEED + 7)
        boots = np.empty(N_BOOT)
        for b in range(N_BOOT):
            w = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl)
            c = np.tensordot(w, cm, axes=(0, 0))
            f1s = [_macro_from_cm(c[j]) for j in range(len(gl))]
            boots[b] = max(f1s) - min(f1s)
        ops[name] = {
            "slice_macroF1": {g: round(float(v), 4) for g, v in slice_f1.items()},
            "gap_point": round(float(gap), 4),
            "gap_cluster_ci95": [float(np.percentile(boots, 2.5)),
                                 float(np.percentile(boots, 97.5))],
            "best": max(slice_f1, key=slice_f1.get),
            "worst": min(slice_f1, key=slice_f1.get),
        }
        print("[cluster] operator", name, ops[name], flush=True)
    out["operator_gap"] = ops

    # ---------------- cause-group stack vs sparse logistic ------------------
    spath = PROCESSED / "stack_test_preds.npz"
    if spath.exists():
        q = np.load(spath)
        yst = q["yte"].astype(int)
        sparse_pred = q["sparse_proba"].argmax(1)
        stack_pred = q["stack_proba"].argmax(1)
        cst = comp[q["test_idx_kept"]]
        out["cause_group_stack"] = {
            "metric": "macro-F1",
            "stack_minus_sparse": row_ci_and_cluster_ci(
                yst, stack_pred, sparse_pred, cst, 5),
            "stack_minus_sparse_accuracy": {
                "point": float((stack_pred == yst).mean() - (sparse_pred == yst).mean()),
            },
            "sparse_macroF1": macro_f1(yst, sparse_pred, 5),
            "stack_macroF1": macro_f1(yst, stack_pred, 5),
            "n_rows": int(len(yst)),
        }
        print("[cluster] stack", out["cause_group_stack"]["stack_minus_sparse"], flush=True)
    (PROCESSED / "cluster_sensitivity.json").write_text(json.dumps(out, indent=2))
    print("wrote processed/cluster_sensitivity.json")


if __name__ == "__main__":
    main()
