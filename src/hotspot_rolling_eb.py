"""hotspot_rolling_eb: a rolling-window empirical-Bayes baseline, plus paired
intervals for the small-budget precision claims.

Referee points addressed (M7):
  * the static EB rate is frozen on pre-2019 counts while lag and learned models
    roll through the test era; the deployable classical competitor is a rolling
    EB that updates with trailing counts only (no future information);
  * T_c (county-months observed) is uniform on the complete county-month grid
    (the target is count smoothing, not an exposure rate) and is stated below;
  * the P@200 "win" of 3 county-months out of 200 is given a paired bootstrap
    interval over test county-months, or the comparative language is dropped.

The rolling EB re-fits the Gamma-Poisson shrinkage at every target month on the
trailing W months of counts ending at the feature month, so validation and test
scores never see the target month or later.

Run:  py -3.12 src/hotspot_rolling_eb.py
Writes processed/hotspot_rolling_eb.json. Touches no other artifact.
"""
import json
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, ".")
from src.config import PROCESSED
from src.hotspot_incident import (K_LIST, N_M, fit_eb_gamma_poisson,
                                  p_ge2_poisson, score_model, split_masks)

SEED = 42
N_BOOT = 2000
WINDOWS = (24, 36, 60)


def rolling_eb_probabilities(cnt, month_index, county, target_mask, W):
    """P(N>=2) for every row in target_mask, using counts from the W months
    ending at the feature month (months t-W+1..t; target is t+1).

    The panel is a complete county-by-month grid, so every county has a count
    in every month: T_c = W for all counties (count smoothing, not a rate with
    an exposure denominator).
    """
    p = np.full(len(month_index), np.nan)
    lam_rows = np.full(len(month_index), np.nan)
    months = np.unique(month_index[target_mask])
    ks, mus = [], []
    for t in months:
        rows_t = target_mask & (month_index == t)
        lo = t - W + 1
        if lo < 0:
            continue
        N_c = cnt[:, lo:t + 1].sum(1)
        T = np.full(cnt.shape[0], W, dtype=float)
        lam_c, mu, k, _ll = fit_eb_gamma_poisson(N_c, T)
        lam = lam_c[county[rows_t]]
        p[rows_t] = p_ge2_poisson(lam)
        lam_rows[rows_t] = lam
        ks.append(k)
        mus.append(mu)
    return p, lam_rows, {"W_months": W, "k_mean": float(np.mean(ks)),
                         "k_min": float(np.min(ks)), "k_max": float(np.max(ks)),
                         "mu_mean": float(np.mean(mus))}


def precision_at_k(y, score, k):
    top = np.argpartition(score, -k)[-k:]
    return float(y[top].mean())


def paired_global_bootstrap(models, y, n_boot=1000, seed=SEED):
    """Paired bootstrap for AUROC/AUPRC differences over test county-months."""
    rng = np.random.default_rng(seed)
    n = len(y)
    names = list(models)
    store = {(a, b, m): np.empty(n_boot)
             for a in names for b in names if a != b
             for m in ("AUROC", "AUPRC")}
    for bi in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        vals = {}
        for nm in names:
            sb = models[nm][idx]
            vals[nm] = {"AUROC": roc_auc_score(yb, sb),
                        "AUPRC": average_precision_score(yb, sb)}
        for a in names:
            for b in names:
                if a == b:
                    continue
                for m in ("AUROC", "AUPRC"):
                    store[(a, b, m)][bi] = vals[a][m] - vals[b][m]
    out = {}
    for a in names:
        out[a] = {}
        for b in names:
            if a == b:
                continue
            out[a][b] = {}
            for m in ("AUROC", "AUPRC"):
                arr = store[(a, b, m)]
                out[a][b][m] = {
                    "ci95": [float(np.percentile(arr, 2.5)),
                             float(np.percentile(arr, 97.5))]}
    # point estimates
    for a in names:
        for b in names:
            if a == b:
                continue
            for m, fn in (("AUROC", roc_auc_score), ("AUPRC", average_precision_score)):
                out[a][b][m]["point"] = float(fn(y, models[a]) - fn(y, models[b]))
    return out


def paired_block_bootstrap(models, y, blocks, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap over target months, retaining all counties in a month."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    names = list(models)
    store = {(a, b, m): np.empty(n_boot)
             for a in names for b in names if a != b
             for m in ("AUROC", "AUPRC")}
    idx_by = {b: np.flatnonzero(blocks == b) for b in uniq}
    for bi in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[b] for b in pick])
        yb = y[idx]
        vals = {}
        for nm in names:
            sb = models[nm][idx]
            vals[nm] = {"AUROC": roc_auc_score(yb, sb),
                        "AUPRC": average_precision_score(yb, sb)}
        for a in names:
            for b in names:
                if a == b:
                    continue
                for m in ("AUROC", "AUPRC"):
                    store[(a, b, m)][bi] = vals[a][m] - vals[b][m]
    out = {}
    for a in names:
        out[a] = {}
        for b in names:
            if a == b:
                continue
            out[a][b] = {}
            for m, fn in (("AUROC", roc_auc_score), ("AUPRC", average_precision_score)):
                arr = store[(a, b, m)]
                out[a][b][m] = {
                    "point": float(fn(y, models[a]) - fn(y, models[b])),
                    "ci95": [float(np.percentile(arr, 2.5)),
                             float(np.percentile(arr, 97.5))]}
    return out


def paired_precision_bootstrap(models, y, n_boot=N_BOOT, seed=SEED):
    """models: dict name -> score over the same test rows. For each replicate,
    resample rows with replacement, re-rank within the replicate, and compute
    precision@k per model; report the paired difference intervals."""
    rng = np.random.default_rng(seed)
    n = len(y)
    names = list(models)
    store = {a: {b: {k: np.empty(n_boot) for k in K_LIST}
                 for b in names if b != a} for a in names}
    for bi in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        pk = {}
        for nm in names:
            s = models[nm][idx]
            pk[nm] = {k: precision_at_k(yb, s, k) for k in K_LIST}
        for a in names:
            for b in names:
                if a == b:
                    continue
                for k in K_LIST:
                    store[a][b][k][bi] = pk[a][k] - pk[b][k]
    out = {}
    for a in names:
        out[a] = {}
        for b in names:
            if a == b:
                continue
            out[a][b] = {str(k): {"point": float(
                precision_at_k(y, models[a], k) - precision_at_k(y, models[b], k)),
                "ci95": [float(np.percentile(store[a][b][k], 2.5)),
                         float(np.percentile(store[a][b][k], 97.5))]}
                for k in K_LIST}
    return out


def main():
    t0 = time.time()
    d = np.load(PROCESSED / "hotspot_panel_incident.npz")
    X, yc, yh, county, month, ty, cnt = (d["X"], d["yc"], d["yh"], d["county"],
                                         d["month"], d["target_year"], d["cnt"])
    tr, va, te = split_masks(ty, "S2")
    yv, yt, yct = yh[va], yh[te], yc[te]
    print(f"[rolling-eb] rows val={va.sum()} test={te.sum()}", flush=True)

    # ---- static EB (frozen on months before validation start) -------------
    val_start = 2019
    pre = np.array([m for m in range(N_M) if m < 12 * (val_start - 2012)])
    N_c = cnt[:, pre].sum(1)
    T_c = np.full(cnt.shape[0], len(pre), dtype=float)
    lam_static, mu0, k0, ll0 = fit_eb_gamma_poisson(N_c, T_c)
    lam_s = lam_static[county]
    p_static = p_ge2_poisson(lam_s)
    out = {"meta": {"script": "src/hotspot_rolling_eb.py", "seed": SEED,
                    "n_boot": N_BOOT,
                    "run_command": "py -3.12 src/hotspot_rolling_eb.py",
                    "runtime_seconds": None},
           "T_c_definition": (
               "the hotspot panel is a complete 2,097-county x 156-month grid, so "
               "every county contributes a count in every month: T_c equals the "
               "window length for all counties. The estimate is count smoothing "
               "(Gamma-Poisson shrinkage of a monthly accident count), not an "
               "exposure-normalised rate; no traffic denominator exists in the "
               "extract."),
           "static_eb": {"params": {"n_prior_months": int(len(pre)),
                                    "global_rate_mu": float(mu0),
                                    "prior_strength_k": float(k0),
                                    "marginal_loglik": float(ll0)},
                         "test": score_model(yv, p_static[va], yt, p_static[te],
                                             "static_eb", yt_cnt=yct,
                                             pt_cnt=lam_s[te])["test"]},
           "rolling_eb": {}}
    print(f"[rolling-eb] static ok (k={k0:.1f})", flush=True)

    scores = {"eb_static": p_static[te]}
    for W in WINDOWS:
        p, lam_rows, info = rolling_eb_probabilities(cnt, month, county, va | te, W)
        res = score_model(yv, p[va], yt, p[te], f"rolling_eb_W{W}",
                          yt_cnt=yct, pt_cnt=lam_rows[te])
        out["rolling_eb"][f"W{W}"] = {"params": info, "val": res["val"],
                                      "test": res["test"],
                                      "count_test": res.get("count_test"),
                                      "F1_test_at_thr": res["F1_test_at_thr"]}
        scores[f"eb_roll{W}"] = p[te]
        print(f"[rolling-eb] W={W}: AUROC={res['test']['AUROC']:.4f} "
              f"AUPRC={res['test']['AUPRC']:.4f} "
              f"P@200={res['test']['precision@200']:.4f}", flush=True)

    # ---- neural ranker: three-seed mean of archived probabilities ---------
    z = np.load(PROCESSED / "hotspot_neural_proba_incident_S2_no_graph.npz")
    assert np.array_equal(z["test_y"], yt), "neural proba row order misaligned"
    p_neural = np.mean([z[f"no_graph_s{s}_test_p"] for s in (42, 7, 123)], axis=0)
    scores["neural_mean3"] = p_neural
    neur = score_model(yv, np.mean([z[f"no_graph_s{s}_val_p"] for s in (42, 7, 123)],
                                   axis=0), yt, p_neural, "neural_mean3",
                       yt_cnt=yct)
    out["neural_mean3"] = {"test": neur["test"]}

    # ---- paired intervals for the P@K claims ------------------------------
    best_w = max(out["rolling_eb"], key=lambda w:
                 out["rolling_eb"][w]["val"]["AUROC"])
    best_key = "eb_roll" + best_w[1:]
    out["selection"] = {
        "rule": "maximum 2019-2020 validation AUROC over W=24,36,60",
        "selected_window": best_w,
        "candidates": {w: {"val_AUROC": out["rolling_eb"][w]["val"]["AUROC"],
                           "val_AUPRC": out["rolling_eb"][w]["val"]["AUPRC"],
                           "test_AUROC": out["rolling_eb"][w]["test"]["AUROC"],
                           "test_AUPRC": out["rolling_eb"][w]["test"]["AUPRC"]}
                       for w in out["rolling_eb"]}}
    out["paired_precision"] = {
        "models": ["neural_mean3", "eb_static", best_key],
        "intervals": paired_precision_bootstrap(
            {k: scores[k] for k in ("neural_mean3", "eb_static", best_key)}, yt),
        "definition": ("paired bootstrap over test county-months (2,000 "
                       "replicates): within each replicate both models are "
                       "re-ranked and precision@k is recomputed, so the "
                       "difference interval reflects the same counties")}

    # paired global-ranking intervals: rolling vs frozen and vs neural
    out["paired_global"] = {
        "n_boot": N_BOOT,
        "models": [best_w, "eb_static", "neural_mean3"],
        "intervals": paired_global_bootstrap(
            {"rolling": scores[best_key], "eb_static": scores["eb_static"],
             "neural_mean3": scores["neural_mean3"]}, yt, n_boot=N_BOOT)}
    out["paired_block_global"] = {
        "n_boot": N_BOOT,
        "block": "target month (all counties retained)",
        "models": [best_w, "eb_static", "neural_mean3"],
        "intervals": paired_block_bootstrap(
            {"rolling": scores[best_key], "eb_static": scores["eb_static"],
             "neural_mean3": scores["neural_mean3"]}, yt, month[te], n_boot=N_BOOT)}

    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    (PROCESSED / "hotspot_rolling_eb.json").write_text(json.dumps(out, indent=1))
    print(f"[rolling-eb] wrote processed/hotspot_rolling_eb.json "
          f"({out['meta']['runtime_seconds']}s)", flush=True)
    for a, d2 in out["paired_precision"]["intervals"].items():
        for b, v in d2.items():
            print(f"  {a} - {b}: P@200 {v['200']['point']:+.4f} "
                  f"{v['200']['ci95']} | P@500 {v['500']['point']:+.4f} "
                  f"{v['500']['ci95']}")


if __name__ == "__main__":
    main()
