"""rolling_origin: sensitivity of the headline conclusions to the temporal boundary.

Referee M3 asks for rolling-origin evidence. Full replication of every deep
model at every boundary is out of scope; this script measures the boundary
sensitivity of the three headline claims on the families that carry them:

  * audit: the input and split effects at three origins (declared, and two
    earlier train/validation/test boundaries), three model families;
  * hotspot: AUROC/AUPRC of the frozen EB rate, the rolling EB rate, and the
    two rule baselines at the declared origin and one earlier origin;
  * severity: macro-F1 (default and validation-tuned rules) of HGB, XGBoost,
    and L2 logistic regression at the declared origin and two earlier origins.

Deep neural models are not re-run; the scope note is carried into the
manuscript's limitations. The random-split pool is held fixed across origins
(it pools the full 2012-2024 corpus by definition), so the comparison isolates
the temporal boundary, not a change of random split.

Run:  py -3.12 src/rolling_origin.py
Writes processed/rolling_origin.json. Touches no other artifact.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.audit_v2 import (CELLS, build_cell_X, make_models, metrics4,
                          paired_bootstrap, random_split, restrict_predict)
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.hotspot_incident import (fit_eb_gamma_poisson, p_ge2_poisson,
                                  score_model)
from src.hotspot_rolling_eb import rolling_eb_probabilities
from src.reproduce_thesis import leaky_frame
from src.severity_v2 import SEV_CLASSES, tune_thresholds

SEED = 42
N_BOOT = 2000
# origin -> (train years, val years, test years)
ORIGINS = {
    "O1_declared": (list(range(2012, 2019)), [2019, 2020], [2021, 2022, 2023, 2024]),
    "O2": (list(range(2012, 2018)), [2018, 2019], [2020, 2021, 2022]),
    "O3": (list(range(2012, 2017)), [2017, 2018], [2019, 2020, 2021]),
}
MAIN = ["xgb", "hgb", "logreg_l2"]


def boot_ci(a, lo=2.5, hi=97.5):
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def main():
    t0 = time.time()
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    year = labels["YEAR"].to_numpy()
    ytype = labels["TYPE_NORM"].astype(str)
    classes_all = np.array(sorted(ytype.unique()))
    y = ytype.map({c: i for i, c in enumerate(classes_all)}).to_numpy()
    leaky = leaky_frame(load_raw())
    trA, teA = random_split(feats, y)          # fixed pooled random split

    out = {"meta": {"script": "src/rolling_origin.py", "seed": SEED,
                    "n_boot": N_BOOT,
                    "run_command": "py -3.12 src/rolling_origin.py",
                    "random_split": ("StratifiedShuffleSplit(seed 42) over the "
                                     "full 2012-2024 corpus, held fixed across "
                                     "origins"),
                    "runtime_seconds": None},
           "origins": {k: {"train_years": list(map(int, v[0])),
                           "val_years": list(map(int, v[1])),
                           "test_years": list(map(int, v[2]))}
                       for k, v in ORIGINS.items()},
           "audit": {}, "hotspot": {}, "severity": {}}

    # ------------------------------------------------ audit × origins
    for oname, (tr_y, va_y, te_y) in ORIGINS.items():
        itr = np.where(np.isin(year, tr_y))[0]
        iva = np.where(np.isin(year, va_y))[0]
        ite = np.where(np.isin(year, te_y))[0]
        tr_class_ids = np.array(sorted(set(y[itr])))
        remap = {gid: i for i, gid in enumerate(tr_class_ids.tolist())}
        te_m = np.isin(y[ite], tr_class_ids)
        shared_idx = ite[te_m]
        yshared = np.array([remap[v] for v in y[shared_idx]])
        K = len(tr_class_ids)
        post_cell = {"A_post_random": (trA, teA, True),
                     "D_ant_random": (trA, teA, False),
                     "C_post_temporal": (itr, ite, True),
                     "B_ant_temporal": (itr, ite, False)}

        def ytr_for(cell):
            fit_idx = post_cell[cell][0]
            if cell.endswith("temporal"):
                return np.array([remap[v] for v in y[fit_idx]])
            return y[fit_idx]

        models = make_models()
        preds_all = {}
        res = {"n_train": int(len(itr)), "n_val": int(len(iva)),
               "n_test": int(len(ite)), "n_shared": int(len(shared_idx)),
               "K_shared": int(K), "cells": {}}
        for name in MAIN:
            preds = {}
            for cell in CELLS:
                fit_idx, native_idx, post = post_cell[cell]
                Xf, _Xn, Xs = build_cell_X(feats, leaky, fit_idx, native_idx,
                                           shared_idx, post)
                m = models[name]()
                m.fit(Xf, ytr_for(cell))
                if cell.endswith("random"):
                    ps, _ = restrict_predict(m, Xs, tr_class_ids)
                else:
                    ps = m.predict(Xs)
                preds[cell] = ps
                del Xf, m
            preds_all[name] = preds
            cells_met = {c: metrics4(yshared, preds[c]) for c in CELLS}
            _bc, be = paired_bootstrap(preds, yshared, K)
            res["cells"][name] = cells_met
            res.setdefault("effects", {})[name] = {
                "point": {e: {m: (cells_met["A_post_random"][m]
                                  - cells_met["D_ant_random"][m]
                                  if e == "input_at_random" else
                                  cells_met["C_post_temporal"][m]
                                  - cells_met["B_ant_temporal"][m]
                                  if e == "input_at_temporal" else
                                  cells_met["A_post_random"][m]
                                  - cells_met["C_post_temporal"][m]
                                  if e == "split_at_post" else
                                  cells_met["D_ant_random"][m]
                                  - cells_met["B_ant_temporal"][m]
                                  if e == "split_at_ant" else
                                  cells_met["A_post_random"][m]
                                  - cells_met["D_ant_random"][m]
                                  - (cells_met["C_post_temporal"][m]
                                     - cells_met["B_ant_temporal"][m])
                                  if e == "interaction" else
                                  0.5 * ((cells_met["A_post_random"][m]
                                          - cells_met["D_ant_random"][m])
                                         + (cells_met["C_post_temporal"][m]
                                            - cells_met["B_ant_temporal"][m]))
                                  if e == "input_mean" else
                                  0.5 * ((cells_met["A_post_random"][m]
                                          - cells_met["C_post_temporal"][m])
                                         + (cells_met["D_ant_random"][m]
                                            - cells_met["B_ant_temporal"][m])))
                              for m in ("accuracy", "macroF1")}
                          for e in ("input_at_random", "input_at_temporal",
                                    "split_at_post", "split_at_ant",
                                    "interaction", "input_mean", "split_mean")},
                "ci95": {e: {m: be[e][m]["ci95"] for m in ("accuracy", "macroF1")}
                         for e in ("input_mean", "split_mean", "interaction")}}
        out["audit"][oname] = res
        print(f"[rolling] audit {oname}: shared={len(shared_idx)} K={K} "
              f"xgb split_mean={res['effects']['xgb']['point']['split_mean']['accuracy']:+.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ------------------------------------------------ hotspot × origins
    d = np.load(PROCESSED / "hotspot_panel_incident.npz")
    Xp, yc, yh, county, month, ty, cnt = (d["X"], d["yc"], d["yh"],
                                          d["county"], d["month"],
                                          d["target_year"], d["cnt"])
    n_ct = cnt.shape[0]
    for oname in ("O2", "O3"):
        tr_y, va_y, te_y = ORIGINS[oname]
        mtr = np.isin(ty, tr_y)
        mva = np.isin(ty, va_y)
        mte = np.isin(ty, te_y)
        res = {"n_train": int(mtr.sum()), "n_val": int(mva.sum()),
               "n_test": int(mte.sum())}
        # static EB frozen on months before the validation start
        pre_months = [m for m in range(month.max() + 2)
                      if 2012 + m // 12 < va_y[0]]
        N_c = cnt[:, pre_months].sum(1)
        lam_c, mu, k, _ll = fit_eb_gamma_poisson(
            N_c, np.full(n_ct, len(pre_months), dtype=float))
        lam_s = lam_c[county]
        p_static = p_ge2_poisson(lam_s)
        res["static_eb"] = {"params": {"n_prior_months": len(pre_months),
                                       "k": float(k), "mu": float(mu)},
                            "test": score_model(
                                yh[mva], p_static[mva], yh[mte], p_static[mte],
                                "static_eb", yt_cnt=yc[mte],
                                pt_cnt=lam_s[mte])["test"]}
        # rolling EB
        p_roll, lam_rows, info = rolling_eb_probabilities(
            cnt, month, county, mva | mte, 60)
        res["rolling_eb"] = {"params": info,
                             "test": score_model(
                                 yh[mva], p_roll[mva], yh[mte], p_roll[mte],
                                 "rolling_eb", yt_cnt=yc[mte],
                                 pt_cnt=lam_rows[mte])["test"]}
        # rule baselines
        for mname, lam_col in (("lag1_copy_rule", 0), ("hist_mean_3m", 15)):
            lam = Xp[:, lam_col]
            res[mname] = score_model(
                yh[mva], p_ge2_poisson(lam[mva]), yh[mte],
                p_ge2_poisson(lam[mte]), mname, yt_cnt=yc[mte],
                pt_cnt=lam[mte])["test"]
        out["hotspot"][oname] = res
        print(f"[rolling] hotspot {oname}: static AUROC="
              f"{res['static_eb']['test']['AUROC']:.3f} rolling="
              f"{res['rolling_eb']['test']['AUROC']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ------------------------------------------------ severity × origins
    ysev = labels["SEVERITY"].map({c: i for i, c in enumerate(SEV_CLASSES)}).to_numpy()
    for oname in ("O2", "O3"):
        tr_y, va_y, te_y = ORIGINS[oname]
        itr = np.where(np.isin(year, tr_y))[0]
        iva = np.where(np.isin(year, va_y))[0]
        ite = np.where(np.isin(year, te_y))[0]
        Xt, Xv, Xe = build_X(feats, itr, iva, ite)
        yt, yv, ye = ysev[itr], ysev[iva], ysev[ite]
        res = {"n_train": int(len(itr)), "n_val": int(len(iva)),
               "n_test": int(len(ite)), "models": {}}
        models = make_models()
        for name in MAIN:
            m = models[name]()
            m.fit(Xt, yt)
            pv, pe = m.predict_proba(Xv), m.predict_proba(Xe)
            off, _ = tune_thresholds(pv, yv)
            pt = (np.log(np.clip(pe, 1e-12, 1)) + off).argmax(1)
            from sklearn.metrics import f1_score
            res["models"][name] = {
                "macroF1_argmax": float(f1_score(ye, pe.argmax(1), average="macro")),
                "macroF1_tuned": float(f1_score(ye, pt, average="macro"))}
            del m
        out["severity"][oname] = res
        print(f"[rolling] severity {oname}: hgb tuned="
              f"{res['models']['hgb']['macroF1_tuned']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    out["scope_note"] = (
        "Audit effects are replicated at three origins for three model families "
        "with 2,000-replicate paired bootstraps; the hotspot and severity tracks "
        "are replicated at two earlier origins with the tabular families only. "
        "Deep neural models are not re-run at the alternative boundaries, and "
        "the random-split pool is held fixed by definition.")
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    (PROCESSED / "rolling_origin.json").write_text(json.dumps(out, indent=1))
    print(f"[rolling] wrote processed/rolling_origin.json "
          f"({out['meta']['runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
