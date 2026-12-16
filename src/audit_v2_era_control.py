"""audit_v2_era_control: is the split effect a split effect, or future-era exposure?

The original random cell trains on a pooled 2012-2024 sample, so it has seen
other 2019-2024 rows even when the 1,917 held-out rows are excluded. That makes
the +0.081 estimate a combined split + era-exposure effect. This script trains
the random 80/20 model *within 2012-2018* and scores the same 2021-2024 shared
rows, holding the training era fixed. The temporal model is trained on all
2012-2018 rows. The residual difference is the era-controlled split contrast.

Replicated over XGBoost, HGB, and sparse logistic regression.

Run:  py -3.12 src/audit_v2_era_control.py
Writes processed/audit_v2_era_control.json. Touches no other artifact.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, ".")
sys.path.insert(0, "src")

import audit_v2 as A  # noqa: E402
from config import PROCESSED  # noqa: E402
from data_pipeline import load_raw  # noqa: E402
from reproduce_thesis import leaky_frame  # noqa: E402

OUT = PROCESSED / "audit_v2_era_control.json"
SEED = 42
N_BOOT = 2000


def split_within(itr, y, seed=SEED):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    fit_local, _ = next(sss.split(itr.reshape(-1, 1), y[itr]))
    return itr[fit_local]


def main():
    t0 = time.time()
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"], dtype=np.int64)
    ite = np.array(sp["test_idx"], dtype=np.int64)
    ytype = labels["TYPE_NORM"].astype(str)
    classes_all = np.array(sorted(ytype.unique()))
    cmap = {c: i for i, c in enumerate(classes_all)}
    y = ytype.map(cmap).to_numpy()
    raw = load_raw()
    lk = leaky_frame(raw)
    del raw

    tr_class_ids = np.array(sorted(set(y[itr])))
    remap = {gid: i for i, gid in enumerate(tr_class_ids.tolist())}
    te_m = np.isin(y[ite], tr_class_ids)
    shared_idx = ite[te_m]
    yshared = np.array([remap[v] for v in y[shared_idx]])
    fit_rand = split_within(itr, y)
    # Matched-size temporal reference: a different 80% subsample of the same
    # 2012-2018 era, so the comparison controls both era and training size.
    fit_temp80 = split_within(itr, y, seed=SEED + 1)
    print(f"train={len(itr)} random_within_train={len(fit_rand)} "
          f"temporal80_train={len(fit_temp80)} shared={len(shared_idx)}", flush=True)

    out = {"meta": {"script": "src/audit_v2_era_control.py", "seed": SEED,
                    "n_boot": N_BOOT,
                    "run_command": "py -3.12 src/audit_v2_era_control.py",
                    "definition": (
                        "Random 80/20 split drawn within the 2012-2018 training "
                        "window, scored on the same 2021-2024 shared rows as the "
                        "temporal protocol. Both models train on the same era; "
                        "the temporal model uses all 2012-2018 rows, the random "
                        "model 80% of them, so the remaining difference is the "
                        "split protocol plus the 20% training-size difference."),
                    "n_train_temporal": int(len(itr)),
                    "n_train_random_within": int(len(fit_rand)),
                    "n_train_temporal80": int(len(fit_temp80)),
                    "n_shared": int(len(shared_idx))},
           "models": {}}

    for mname, factory in A.make_models().items():
        cells = {}
        for name, fit_idx, post in [
                ("R_post_random_within", fit_rand, True),
                ("R_ant_random_within", fit_rand, False),
                ("T_post_temporal", itr, True),
                ("T_ant_temporal", itr, False),
                ("T_post_temporal80", fit_temp80, True),
                ("T_ant_temporal80", fit_temp80, False)]:
            Xf, Xn, Xs = A.build_cell_X(feats, lk, fit_idx, shared_idx,
                                        shared_idx, post)
            if "temporal" in name:
                ytr = np.array([remap[v] for v in y[fit_idx]])
                local = None
            else:
                ytr_global = y[fit_idx]
                uniq = np.unique(ytr_global)
                local = {int(v): i for i, v in enumerate(uniq)}
                ytr = np.array([local[int(v)] for v in ytr_global])
            m = factory()
            m.fit(Xf, ytr)
            if "random" in name:
                pp = m.predict_proba(Xs)
                restricted = np.full((pp.shape[0], len(tr_class_ids)), -np.inf)
                for j, sid in enumerate(tr_class_ids):
                    if int(sid) in local:
                        restricted[:, j] = pp[:, local[int(sid)]]
                ps = restricted.argmax(1)
            else:
                ps = m.predict(Xs)
            cells[name] = {"pred": ps, "metrics": A.metrics4(yshared, ps),
                           "n_features": int(Xs.shape[1])}
            print(f"[{mname}] {name}: acc={cells[name]['metrics']['accuracy']:.4f} "
                  f"mF1={cells[name]['metrics']['macroF1']:.4f}", flush=True)
            del Xf, Xn, Xs, m

        def e(a, b, metric):
            return cells[a]["metrics"][metric] - cells[b]["metrics"][metric]

        def effect_map(pairmap):
            return {name: {m: e(a, b, m) for m in A.METRICS}
                    for name, (a, b) in pairmap.items()}

        pairmap = {
            "input_at_random_within": ("R_post_random_within", "R_ant_random_within"),
            "input_at_temporal": ("T_post_temporal", "T_ant_temporal"),
            "split_at_post_era_controlled": ("R_post_random_within", "T_post_temporal"),
            "split_at_ant_era_controlled": ("R_ant_random_within", "T_ant_temporal"),
            "split_at_post_era_controlled_matched": ("R_post_random_within", "T_post_temporal80"),
            "split_at_ant_era_controlled_matched": ("R_ant_random_within", "T_ant_temporal80"),
        }
        effects = effect_map(pairmap)
        for prefix, matched in [("split_mean_era_controlled", False),
                                ("split_mean_era_controlled_matched", True)]:
            if matched:
                a1, b1 = pairmap["split_at_post_era_controlled_matched"]
                a2, b2 = pairmap["split_at_ant_era_controlled_matched"]
            else:
                a1, b1 = pairmap["split_at_post_era_controlled"]
                a2, b2 = pairmap["split_at_ant_era_controlled"]
            effects[prefix] = {m: 0.5 * (e(a1, b1, m) + e(a2, b2, m))
                               for m in A.METRICS}

        # Paired row bootstrap CIs for EVERY effect (accuracy, macroF1, balAcc,
        # weightedF1), not only split_at_post.
        rng = np.random.default_rng(SEED)
        n = len(yshared)
        K = len(tr_class_ids)
        boot = {name: {m: np.empty(N_BOOT) for m in A.METRICS}
                for name in list(pairmap) + ["split_mean_era_controlled",
                                             "split_mean_era_controlled_matched"]}
        cell_names = list(cells)
        for b in range(N_BOOT):
            idx = rng.integers(0, n, n)
            yb = yshared[idx]
            met = {c: A.metrics_from_confusion(yb, cells[c]["pred"][idx], K)
                   for c in cell_names}
            for name, (a, bb) in pairmap.items():
                for m in A.METRICS:
                    boot[name][m][b] = met[a][m] - met[bb][m]
            for prefix, matched in [("split_mean_era_controlled", False),
                                    ("split_mean_era_controlled_matched", True)]:
                if matched:
                    a1, b1 = pairmap["split_at_post_era_controlled_matched"]
                    a2, b2 = pairmap["split_at_ant_era_controlled_matched"]
                else:
                    a1, b1 = pairmap["split_at_post_era_controlled"]
                    a2, b2 = pairmap["split_at_ant_era_controlled"]
                for m in A.METRICS:
                    boot[prefix][m][b] = 0.5 * ((met[a1][m] - met[b1][m])
                                                + (met[a2][m] - met[b2][m]))
        for name in boot:
            effects[name + "_ci95"] = {
                m: [float(np.percentile(boot[name][m], 2.5)),
                    float(np.percentile(boot[name][m], 97.5))]
                for m in A.METRICS}

        out["models"][mname] = {
            "cells": {k: {"metrics": v["metrics"], "n_features": v["n_features"]}
                      for k, v in cells.items()},
            "effects": effects}

    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT} ({out['meta']['runtime_seconds']}s)", flush=True)
    for mname, v in out["models"].items():
        e = v["effects"]
        print(f"[{mname}] era-controlled split acc="
              f"{e['split_at_post_era_controlled']['accuracy']:+.4f} "
              f"{e['split_at_post_era_controlled_ci95']['accuracy']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
