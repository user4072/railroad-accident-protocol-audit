"""audit_v2_holdout: clean paired split effect for the protocol audit.

audit_v2.py re-scores the four protocol cells on one shared evaluation set of
9,481 rows so that every contrast is computed on identical rows. For the two
*split* contrasts that control is not yet enough: the random-split models are
fitted on the pooled 80% of all records, and 7,564 of those 9,481 rows (79.8%,
see processed/audit_v2_overlap.json) sit inside their training data. The paired
split effect (+0.187 accuracy) is therefore an upper bound that contains an
in-sample memorisation component, while the published cross-row-set difference
(+0.087) is a lower bound computed on rows each model never saw.

This script closes the gap by re-fitting all four cells and scoring them on the
1,917 shared rows that are out-of-sample for BOTH protocols, which is the one
setting where a paired split contrast is unambiguous. Input contrasts are
unaffected (both cells share the same fit rows, so the overlap cancels), but
they are recomputed here as a consistency check.

Run from the repo root:  py -3.12 src/audit_v2_holdout.py
Writes processed/audit_v2_holdout.json. Touches no other artifact.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, ".")
from src.audit_v2 import (CELLS, METRICS, build_cell_X, make_models, metrics4,
                          metrics_from_confusion, random_split, restrict_predict)
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.reproduce_thesis import leaky_frame

SEED = 42
N_BOOT = 2000
leaky_cache = None


def boot_ci(vals, lo=2.5, hi=97.5):
    return [float(np.percentile(vals, lo)), float(np.percentile(vals, hi))]


def main():
    global leaky_cache
    t0 = time.time()
    leaky_cache = leaky_frame(load_raw())
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, ite = np.array(sp["train_idx"]), np.array(sp["test_idx"])
    ytype = labels["TYPE_NORM"].astype(str)
    y = ytype.map({c: i for i, c in enumerate(sorted(ytype.unique()))}).to_numpy()
    classes_all = np.array(sorted(ytype.unique()))
    tr_class_ids = np.array(sorted(set(y[itr])))
    remap = {gid: i for i, gid in enumerate(tr_class_ids.tolist())}
    shared_idx = ite[np.isin(y[ite], tr_class_ids)]
    yshared = np.array([remap[v] for v in y[shared_idx]])
    K = len(tr_class_ids)
    trA, teA = random_split(feats, y)
    keep_out = ~np.isin(shared_idx, trA)          # rows the random model never saw
    shared_ho = shared_idx[keep_out]
    yho = yshared[keep_out]
    print(f"[holdout] shared={len(shared_idx)} held-out={len(shared_ho)} "
          f"in-sample={int((~keep_out).sum())}", flush=True)

    post_cell = {"A_post_random": (trA, teA, True), "D_ant_random": (trA, teA, False),
                 "C_post_temporal": (itr, ite, True), "B_ant_temporal": (itr, ite, False)}

    def ytr_for(cell):
        fit_idx = post_cell[cell][0]
        if cell.endswith("temporal"):
            return np.array([remap[v] for v in y[fit_idx]])
        return y[fit_idx]

    models = make_models()
    preds = {}
    for name in ["xgb", "logreg_l2", "hgb"]:
        preds[name] = {}
        for cell in CELLS:
            fit_idx, native_idx, post = post_cell[cell]
            Xf, _Xn, Xs = build_cell_X(feats, leaky_cache, fit_idx, native_idx,
                                       shared_idx, post)
            m = models[name]()
            t1 = time.time()
            m.fit(Xf, ytr_for(cell))
            if cell.endswith("random"):
                ps, _miss = restrict_predict(m, Xs, tr_class_ids)
            else:
                ps = m.predict(Xs)
            preds[name][cell] = ps
            del Xf, Xs, m
            print(f"[holdout] {name} {cell} fitted ({time.time()-t1:.0f}s)",
                  flush=True)

    out = {"meta": {"script": "src/audit_v2_holdout.py", "seed": SEED,
                    "n_boot": N_BOOT,
                    "run_command": "py -3.12 src/audit_v2_holdout.py",
                    "runtime_seconds": None},
           "row_sets": {"shared_eval_n": int(len(shared_idx)),
                        "held_out_n": int(len(shared_ho)),
                        "in_sample_n": int((~keep_out).sum()),
                        "frac_in_sample": round(float((~keep_out).mean()), 4),
                        "definition": ("held-out set = shared evaluation rows not in "
                                       "the pooled 80% random-split training set; all "
                                       "2021-2024 rows are out-of-sample for the "
                                       "temporal cells by construction")}}

    for name in preds:
        p = preds[name]
        res = {"cells_held_out": {}, "cells_in_sample": {}, "effects_held_out": {},
               "effects_held_out_ci95": {}, "mcnemar_split_held_out": {}}
        for cell in CELLS:
            pc = p[cell]
            res["cells_held_out"][cell] = metrics4(yho, pc[keep_out])
            res["cells_in_sample"][cell] = metrics4(yshared[~keep_out],
                                                    pc[~keep_out])
        # paired bootstrap on the held-out rows
        rng = np.random.default_rng(SEED)
        n = len(yho)
        store = {c: {m: np.empty(N_BOOT) for m in METRICS} for c in CELLS}
        eff_names = ["input_at_random", "input_at_temporal", "split_at_post",
                     "split_at_ant", "interaction", "input_mean", "split_mean"]
        store_eff = {e: {m: np.empty(N_BOOT) for m in METRICS} for e in eff_names}
        pho = {c: p[c][keep_out] for c in CELLS}
        for b in range(N_BOOT):
            idx = rng.integers(0, n, n)
            yb = yho[idx]
            met = {}
            for c in CELLS:
                r = metrics_from_confusion(yb, pho[c][idx], K)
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
                "interaction": {m: (A[m] - D[m]) - (C[m] - B[m]) for m in METRICS},
                "input_mean": {m: ((A[m] - D[m]) + (C[m] - B[m])) / 2 for m in METRICS},
                "split_mean": {m: ((A[m] - C[m]) + (D[m] - B[m])) / 2 for m in METRICS},
            }
            for e, r in ev.items():
                for m in METRICS:
                    store_eff[e][m][b] = r[m]
        for e, r in store_eff.items():
            res["effects_held_out"][e] = {m: float(np.mean(r[m])) for m in METRICS}
            res["effects_held_out_ci95"][e] = {m: boot_ci(r[m]) for m in METRICS}
        for tag, key in [("post_investigation", "split_at_post"),
                         ("antecedent", "split_at_ant")]:
            a_key = "A_post_random" if tag == "post_investigation" else "D_ant_random"
            c_key = "C_post_temporal" if tag == "post_investigation" else "B_ant_temporal"
            pa, pc = pho[a_key], pho[c_key]
            b_ = int(((pa == yho) & (pc != yho)).sum())
            c_ = int(((pa != yho) & (pc == yho)).sum())
            nd = b_ + c_
            res["mcnemar_split_held_out"][tag] = {
                "b_random_only_correct": b_, "c_temporal_only_correct": c_,
                "n_discordant": nd,
                "exact_binom_p_two_sided": (1.0 if nd == 0 else
                                            float(binomtest(min(b_, c_), nd, 0.5).pvalue)),
                "effect_point": key}
        res["cells_held_out_bootstrap"] = {
            c: {m: boot_ci(store[c][m]) for m in METRICS} for c in CELLS}
        out[name] = res

    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    (PROCESSED / "audit_v2_holdout.json").write_text(json.dumps(out, indent=1))
    print(f"[holdout] wrote processed/audit_v2_holdout.json "
          f"({out['meta']['runtime_seconds']}s)", flush=True)
    for name in preds:
        e = out[name]["effects_held_out"]
        print(f"  {name}: split_mean acc={e['split_mean']['accuracy']:+.4f} "
              f"ci={out[name]['effects_held_out_ci95']['split_mean']['accuracy']} "
              f"input_mean acc={e['input_mean']['accuracy']:+.4f}")


if __name__ == "__main__":
    main()
