"""audit_v2_highspd: is the HIGHSPD field actually post-investigation?

The audit's post-investigation bundle includes HIGHSPD (maximum speed reported
for equipment involved). The FRA codebook defines it as a reported maximum
speed, not an investigation outcome. This script reruns the four audit cells
with and without HIGHSPD in the leaky bundle, on the same shared rows and the
same out-of-sample rows, so the input effect can be compared directly.

Run:  py -3.12 src/audit_v2_highspd.py
Writes processed/audit_v2_highspd.json. Touches no other artifact.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "src")

import audit_v2 as A  # noqa: E402
from config import PROCESSED  # noqa: E402
from data_pipeline import load_raw  # noqa: E402
from reproduce_thesis import leaky_frame  # noqa: E402

OUT = PROCESSED / "audit_v2_highspd.json"
SEED = 42
CELLS = ["A_post_random", "D_ant_random", "C_post_temporal", "B_ant_temporal"]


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
    assert len(lk) == len(feats) == len(y)

    tr_class_ids = np.array(sorted(set(y[itr])))
    remap = {gid: i for i, gid in enumerate(tr_class_ids.tolist())}
    te_m = np.isin(y[ite], tr_class_ids)
    shared_idx = ite[te_m]
    yshared = np.array([remap[v] for v in y[shared_idx]])
    trA, _teA = A.random_split(feats, y)
    holdout = shared_idx[~np.isin(shared_idx, trA)]
    yhold = np.array([remap[y[i]] for i in holdout])
    print(f"shared={len(shared_idx)} holdout={len(holdout)} "
          f"train={len(itr)} random_train={len(trA)}", flush=True)

    post_cell = {
        "A_post_random": (trA, True),
        "D_ant_random": (trA, False),
        "C_post_temporal": (itr, True),
        "B_ant_temporal": (itr, False),
    }
    out = {"meta": {"script": "src/audit_v2_highspd.py", "seed": SEED,
                    "run_command": "py -3.12 src/audit_v2_highspd.py",
                    "n_shared": int(len(shared_idx)),
                    "n_holdout": int(len(holdout))},
           "field_note": {
               "HIGHSPD_codebook": "Maximum speed reported for equipment "
                                   "involved: Blank=unknown (FRA codebook, p. 4)",
               "issue": "The field is a reported maximum speed, not a value "
                        "created by the investigation. Treating it as "
                        "post-investigation is an assumption; this ablation "
                        "tests whether the input effect depends on it."},
           "modes": {}}

    for mode, num_lk in [
            ("with_highspd", ["EQPDMG", "TRKDMG", "ACCDMG", "HIGHSPD",
                              "TOTINJ", "TOTKLD"]),
            ("without_highspd", ["EQPDMG", "TRKDMG", "ACCDMG",
                                 "TOTINJ", "TOTKLD"])]:
        A.NUM_LK = num_lk
        preds = {}
        cells = {}
        for cell in CELLS:
            fit_idx, post = post_cell[cell]
            Xf, Xh, Xs = A.build_cell_X(feats, lk, fit_idx, holdout,
                                        shared_idx, post)
            ytr = (np.array([remap[v] for v in y[fit_idx]])
                   if cell.endswith("temporal") else y[fit_idx])
            m = A.xgb_thesis()
            m.fit(Xf, ytr)
            if cell.endswith("random"):
                ps, miss = A.restrict_predict(m, Xs, tr_class_ids)
                ph, miss_h = A.restrict_predict(m, Xh, tr_class_ids)
                assert not miss and not miss_h
            else:
                ps = m.predict(Xs)
                ph = m.predict(Xh)
            preds[cell] = ps
            cells[cell] = {"shared": A.metrics4(yshared, ps),
                           "holdout": A.metrics4(yhold, ph),
                           "n_features": int(Xs.shape[1])}
            print(f"[{mode}] {cell}: shared acc={cells[cell]['shared']['accuracy']:.4f} "
                  f"holdout acc={cells[cell]['holdout']['accuracy']:.4f}", flush=True)
            del Xf, Xh, Xs, m

        def eff(a, b, metric):
            return cells[a]["shared"][metric] - cells[b]["shared"][metric]

        def eff_h(a, b, metric):
            return cells[a]["holdout"][metric] - cells[b]["holdout"][metric]

        out["modes"][mode] = {
            "num_lk": num_lk,
            "cells": cells,
            "effects_shared": {
                "input_at_random": {m: eff("A_post_random", "D_ant_random", m)
                                    for m in A.METRICS},
                "input_at_temporal": {m: eff("C_post_temporal", "B_ant_temporal", m)
                                      for m in A.METRICS},
                "split_at_post": {m: eff("A_post_random", "C_post_temporal", m)
                                  for m in A.METRICS},
                "split_at_ant": {m: eff("D_ant_random", "B_ant_temporal", m)
                                 for m in A.METRICS},
                "input_mean": {m: 0.5 * (eff("A_post_random", "D_ant_random", m)
                                         + eff("C_post_temporal", "B_ant_temporal", m))
                               for m in A.METRICS},
                "split_mean": {m: 0.5 * (eff("A_post_random", "C_post_temporal", m)
                                         + eff("D_ant_random", "B_ant_temporal", m))
                               for m in A.METRICS},
            },
            "effects_holdout": {
                "input_at_random": {m: eff_h("A_post_random", "D_ant_random", m)
                                    for m in A.METRICS},
                "input_at_temporal": {m: eff_h("C_post_temporal", "B_ant_temporal", m)
                                      for m in A.METRICS},
                "split_at_post": {m: eff_h("A_post_random", "C_post_temporal", m)
                                  for m in A.METRICS},
                "split_at_ant": {m: eff_h("D_ant_random", "B_ant_temporal", m)
                                 for m in A.METRICS},
                "input_mean": {m: 0.5 * (eff_h("A_post_random", "D_ant_random", m)
                                         + eff_h("C_post_temporal", "B_ant_temporal", m))
                               for m in A.METRICS},
                "split_mean": {m: 0.5 * (eff_h("A_post_random", "C_post_temporal", m)
                                         + eff_h("D_ant_random", "B_ant_temporal", m))
                               for m in A.METRICS},
            },
        }

    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT} ({out['meta']['runtime_seconds']}s)", flush=True)
    for mode in out["modes"]:
        e = out["modes"][mode]["effects_holdout"]
        print(f"[{mode}] holdout input={e['input_mean']['accuracy']:+.4f} "
              f"split={e['split_mean']['accuracy']:+.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
