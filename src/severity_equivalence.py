"""severity_equivalence: per-seed paired equivalence test for the headline
severity comparison (tuned HGB vs tuned deep multitask MLP).

The manuscript's central equivalence claim ("no resolvable family advantage
after threshold tuning, 0.002") rested on a single seed-averaged-probability
pair and the seed SD heuristic. This script fits both models on the declared
split for the five seeds, tunes per-class offsets on each seed's validation
probabilities, and runs a paired TOST across seeds with a pre-specified
0.01 macro-F1 margin (the paper's 0.01 reporting resolution).

Run:  py -3.12 src/severity_equivalence.py
Writes processed/severity_equivalence.json. Touches no other artifact.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PROCESSED
from severity_v2 import SEEDS, load_data, train_torch_mlp, tune_thresholds

MARGIN = 0.01


def tuned_test_f1(pv, yv, pe, ye):
    off, _ = tune_thresholds(pv, yv)
    pt = (np.log(np.clip(pe, 1e-12, 1)) + off).argmax(1)
    return float(f1_score(ye, pt, average="macro"))


def main():
    _feats, _labels, (itr, iva, ite), (Xt, Xv, Xe), ysev, yc, yck = load_data()
    yt, yv, ye = ysev[itr], ysev[iva], ysev[ite]
    yc_tr = yc[itr].copy()
    yk_tr = yck[itr].copy()
    yc_tr[~yk_tr] = 0  # masked where unknown; loss ignores via mask

    # HGB baseline: exact headline configuration (max_iter=400, five seeds),
    # one fit per seed plus the seed-averaged probability model used in
    # Section 4.2. Seed-matched fits support the paired per-seed comparison;
    # the seed-averaged fit matches the headline 0.505 macro-F1.
    import torch
    hgb_seed_f1, hgb_val_probas, hgb_test_probas = {}, [], []
    for seed in SEEDS:
        hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                             random_state=seed).fit(Xt, yt)
        pv_h, pe_h = hgb.predict_proba(Xv), hgb.predict_proba(Xe)
        hgb_seed_f1[int(seed)] = tuned_test_f1(pv_h, yv, pe_h, ye)
        hgb_val_probas.append(pv_h); hgb_test_probas.append(pe_h)
    hgb_val = np.mean(hgb_val_probas, axis=0)
    hgb_test = np.mean(hgb_test_probas, axis=0)
    hgb_f1 = tuned_test_f1(hgb_val, yv, hgb_test, ye)

    rows = []
    mlp_test_probas, mlp_val_probas = [], []
    for seed in SEEDS:
        model, pv, _f1v, eps = train_torch_mlp((128, 64, 128), True, seed,
                                               Xt, yt, Xv, yv, yc_tr, yk_tr)
        with torch.no_grad():
            s, _ = model(torch.from_numpy(Xe).float())
        pe = torch.softmax(s, 1).numpy()
        mlp_test_probas.append(pe); mlp_val_probas.append(pv)
        mlp_f1 = tuned_test_f1(pv, yv, pe, ye)
        hgb_seed = hgb_seed_f1[int(seed)]
        rows.append({"seed": int(seed), "mlp_tuned_macroF1": mlp_f1,
                     "hgb_tuned_macroF1": hgb_seed,
                     "diff": mlp_f1 - hgb_seed})
        print(f"[equiv] seed {seed}: MLP {mlp_f1:.4f} vs HGB {hgb_seed:.4f} "
              f"(d={mlp_f1-hgb_seed:+.4f}, {eps} epochs)", flush=True)
    mlp_avg_f1 = tuned_test_f1(np.mean(mlp_val_probas, axis=0), yv,
                              np.mean(mlp_test_probas, axis=0), ye)

    d = np.array([r["diff"] for r in rows])
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    df = n - 1
    # TOST: H0_1 mu <= -margin, H0_2 mu >= +margin
    p1 = float(1 - tdist.cdf((mean + MARGIN) / se, df)) if se > 0 else 0.0
    p2 = float(tdist.cdf((mean - MARGIN) / se, df)) if se > 0 else 0.0
    tost_p = max(p1, p2)
    out = {"meta": {"script": "src/severity_equivalence.py", "seeds": SEEDS,
                    "margin": MARGIN, "df": df,
                    "run_command": "py -3.12 src/severity_equivalence.py"},
           "hgb_tuned_macroF1": hgb_f1,
           "hgb_config": "HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, five seeds); hgb_tuned_macroF1 uses seed-averaged probabilities as in Section 4.2",
           "hgb_seed_mean_tuned_macroF1": float(np.mean(list(hgb_seed_f1.values()))),
           "mlp_seedavg_tuned_macroF1": mlp_avg_f1,
           "per_seed": rows,
           "paired": {"mean_diff": mean, "sd_diff": sd, "se": se,
                      "ci95": [mean - tdist.ppf(0.975, df) * se,
                               mean + tdist.ppf(0.975, df) * se],
                      "tost_p": p1 if p1 > p2 else p2,
                      "tost_p_lower": p1, "tost_p_upper": p2,
                      "equivalent_at_margin_0.01": bool(tost_p < 0.05)}}
    (PROCESSED / "severity_equivalence.json").write_text(json.dumps(out, indent=1))
    print(f"[equiv] mean {mean:+.4f} sd {sd:.4f} TOST p={tost_p:.4f} "
          f"equivalent={out['paired']['equivalent_at_margin_0.01']}", flush=True)


if __name__ == "__main__":
    main()
