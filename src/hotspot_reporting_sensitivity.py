"""hotspot_reporting_sensitivity: does filing-level input aggregation change
the hotspot benchmarks?

The hotspot LABEL counts distinct incidents, but two input channels (injuries
TOTINJ and log-damage LOG_DMG) are accumulated over filing rows. Joint filings
of one accident therefore contribute their damage/injury more than once. The
primary rolling empirical-Bayes rate reads counts only and is untouched. This
script tests the two affected learned benchmarks under the declared split
(incident label, S2):

  record_inputs   the archived construction (injury/damage summed over rows)
  incident_dedup  one value per incident-county-month (max across its filings)
  count_only      injury and damage channels removed

HGB is deterministic; the neural ranker is refit for seeds 42, 7, and 123 under
the same early-stopping rule as the archived benchmark.
Everything else (panel rows, features, hyperparameters, validation-only early
stopping, metrics) is identical to hotspot_incident.py.

Run:  py -3.12 src/hotspot_reporting_sensitivity.py
Writes processed/hotspot_reporting_sensitivity.json.
"""
import json
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

BASE = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, BASE)
sys.path.insert(0, str(Path(BASE) / "src"))

from config import PROCESSED, RANDOM_STATE  # noqa: E402
from hotspot_incident import (MONTHS, N_M, SPLITS,  # noqa: E402
                              base_matrices, build_count_matrix, build_features,
                              build_linkage, score_model, split_masks)
from st_gnn import STGNN  # noqa: E402

OUT = PROCESSED / "hotspot_reporting_sensitivity.json"
SEED = 42
LABEL, SPLIT = "incident", "S2"


def main():
    t0 = time.time()
    labels = pd.read_csv(PROCESSED / "labels.csv")
    stats, _prim, inc_ids = build_linkage()
    ct_labels, ci, mi, ok, inj_rec, dmg_rec, cent, A_raw, n_ct = base_matrices()
    cnt = build_count_matrix(ci, mi, ok, n_ct, inc_ids)

    # ---- incident-cell dedup matrices: one max value per incident-cell ----
    inj_rows = pd.to_numeric(labels["TOTINJ"], errors="coerce").fillna(0).to_numpy()
    dmg_rows = labels["LOG_DMG"].to_numpy()
    key = pd.DataFrame({"inc": inc_ids[ok], "c": ci[ok], "m": mi[ok],
                        "inj": inj_rows[ok], "dmg": dmg_rows[ok]})
    g = key.groupby(["inc", "c", "m"], sort=False).agg(
        inj=("inj", "max"), dmg=("dmg", "max")).reset_index()
    inj_dedup = np.zeros((n_ct, N_M))
    dmg_dedup = np.zeros((n_ct, N_M))
    np.add.at(inj_dedup, (g["c"].to_numpy(), g["m"].to_numpy()), g["inj"].to_numpy())
    np.add.at(dmg_dedup, (g["c"].to_numpy(), g["m"].to_numpy()), g["dmg"].to_numpy())

    dup = {
        "incident_cells": int(len(g)),
        "multi_filing_cells": int((key.groupby(["inc", "c", "m"]).size() > 1).sum()),
        "injury_total_rows": float(inj_rec.sum()),
        "injury_total_incident": float(inj_dedup.sum()),
        "injury_inflation_pct": float(100 * (inj_rec.sum() / max(inj_dedup.sum(), 1e-9) - 1)),
        "damage_total_rows": float(dmg_rec.sum()),
        "damage_total_incident": float(dmg_dedup.sum()),
        "damage_inflation_pct": float(100 * (dmg_rec.sum() / max(dmg_dedup.sum(), 1e-9) - 1)),
    }
    print("duplication:", dup, flush=True)

    modes = {
        "record_inputs": (inj_rec, dmg_rec),
        "incident_dedup": (inj_dedup, dmg_dedup),
        "count_only": (np.zeros_like(inj_rec), np.zeros_like(dmg_rec)),
    }
    out = {"meta": {"script": "src/hotspot_reporting_sensitivity.py",
                    "label": LABEL, "split": SPLIT,
                    "neural_seeds": [42, 7, 123],
                    "note": "three-seed mean for the two learned benchmarks; "
                            "rolling EB uses counts only, unaffected"},
           "duplication": dup, "results": {}}
    OUT.write_text(json.dumps(out, indent=1))

    for mode, (inj_m, dmg_m) in modes.items():
        X, yc, yh, county, month, ty = build_features(cnt, inj_m, dmg_m)
        tr, va, te = split_masks(ty, SPLIT)
        print(f"[{mode}] X={X.shape} test={te.sum()} "
              f"pos={int(yh[te].sum())}", flush=True)

        # ---- HGB (same params as hotspot_incident.phase_cheap) ----
        c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                           random_state=42)
        c.fit(X[tr], yh[tr])
        pv, pt = c.predict_proba(X[va])[:, 1], c.predict_proba(X[te])[:, 1]
        r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          random_state=42)
        r.fit(X[tr], yc[tr])
        pt_reg = r.predict(X[te])
        hres = score_model(yh[va], pv, yh[te], pt, "hgb_classifier",
                           yt_cnt=yc[te], pt_cnt=pt_reg)
        print(f"[{mode}] HGB AUROC={hres['test']['AUROC']:.4f} "
              f"AUPRC={hres['test']['AUPRC']:.4f} "
              f"P200={hres['test']['precision@200']:.4f}", flush=True)

        # ---- neural ranker, three seeds, no graph (same recipe as phase_neural) ----
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.metrics import average_precision_score
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_m = cnt.shape[1]
        months_all = sorted(set(month))
        tr_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[SPLIT][0]]
        va_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[SPLIT][1]]
        te_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[SPLIT][2]]
        val_start = SPLITS[SPLIT][1][0]
        static_rate = cnt[:, [t for t in range(n_m)
                              if MONTHS[t].year < val_start]].mean(1)
        cent_n = (cent - cent.mean(0)) / (cent.std(0) + 1e-9)
        static = np.column_stack([cent_n, static_rate,
                                  (static_rate > 0).astype(float)]).astype(np.float32)
        A = A_raw.copy()
        A = A / A.sum(1, keepdims=True)
        A = torch.from_numpy(A).float().to(device)
        WIN = 12

        def batch(t_list):
            S = np.stack([np.stack([cnt[:, t - WIN:t],
                                    inj_m[:, t - WIN:t],
                                    dmg_m[:, t - WIN:t]], -1) for t in t_list])
            M = len(t_list)
            seq = torch.from_numpy(S.reshape(M * n_ct, WIN, 3)).float().to(device)
            county_ = torch.from_numpy(
                np.tile(np.arange(n_ct), M)).long().to(device)
            mon = torch.from_numpy(
                np.repeat([MONTHS[t + 1].month for t in t_list], n_ct)
            ).long().to(device)
            stt = torch.from_numpy(np.tile(static, (M, 1))).float().to(device)
            yc_ = torch.from_numpy(
                np.stack([cnt[:, t + 1] for t in t_list]).reshape(-1)
            ).float().to(device)
            return seq, county_, mon, stt, yc_, (yc_ >= 2).float()

        val_ps, test_ps, val_cs, test_cs = [], [], [], []
        seed_metrics = {}
        yv = yt = ytc = None
        for seed in (42, 7, 123):
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = STGNN(n_ct, use_graph=False).to(device)
            with torch.no_grad():
                model.head_hot.bias.fill_(float(np.log(0.021 / 0.979)))
            bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(10.0).to(device))
            mse = nn.MSELoss()
            opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
            loader = DataLoader(TensorDataset(torch.tensor(tr_m)), batch_size=4,
                                shuffle=True)
            rng = np.random.default_rng(RANDOM_STATE)
            best, best_state, pat = -1.0, None, 0
            ep = 0
            for ep in range(60):
                model.train()
                for (bt,) in loader:
                    seq, county_, mon, stt, yc_, yh_ = batch(bt.numpy().tolist())
                    yp = (yh_.cpu().numpy() == 1)
                    yn = np.flatnonzero(yh_.cpu().numpy() == 0)
                    keep = np.concatenate([np.flatnonzero(yp),
                                           rng.choice(yn, size=min(
                                               len(yn), 6 * max(yp.sum(), 1)),
                                               replace=False)])
                    keep_t = torch.from_numpy(keep).long().to(device)
                    opt.zero_grad()
                    lh, lc = model(seq, county_, mon, stt, A)
                    loss = (bce(lh[keep_t], yh_[keep_t])
                            + 0.2 * mse(lc[keep_t], torch.log1p(yc_[keep_t])))
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    seq, county_, mon, stt, yc_, yh_ = batch(va_m)
                    lh, _lc = model(seq, county_, mon, stt, A)
                    pv_n = torch.sigmoid(lh).cpu().numpy()
                    auprc = average_precision_score(yh_.cpu().numpy(), pv_n)
                if auprc > best + 1e-4:
                    best, best_state, pat = auprc, {k: v.detach().cpu().clone()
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
                    store[name] = (yh_.cpu().numpy().astype(int),
                                   yc_.cpu().numpy(),
                                   torch.sigmoid(lh).cpu().numpy(),
                                   torch.expm1(lc).cpu().numpy().clip(min=0))
            yv, _ycv, pv_n, pvc = store["val"]
            yt, ytc, pt_n, ptc = store["test"]
            seed_metrics[str(seed)] = score_model(
                yv, pv_n, yt, pt_n, f"neural_s{seed}", yt_cnt=ytc, pt_cnt=ptc)
            seed_metrics[str(seed)]["epochs_run"] = ep + 1
            val_ps.append(pv_n); test_ps.append(pt_n)
            val_cs.append(pvc); test_cs.append(ptc)
            print(f"[{mode}] neural seed {seed}: "
                  f"AUROC={seed_metrics[str(seed)]['test']['AUROC']:.4f} "
                  f"AUPRC={seed_metrics[str(seed)]['test']['AUPRC']:.4f} "
                  f"P200={seed_metrics[str(seed)]['test']['precision@200']:.4f} "
                  f"ep={ep + 1} ({time.time() - t0:.0f}s)", flush=True)

        pv_m = np.mean(val_ps, 0)
        pt_m = np.mean(test_ps, 0)
        pvc_m = np.mean(val_cs, 0)
        ptc_m = np.mean(test_cs, 0)
        nres = score_model(yv, pv_m, yt, pt_m, "neural_mean3",
                           yt_cnt=ytc, pt_cnt=ptc_m)
        nres["per_seed_test_AUROC"] = [seed_metrics[str(s)]["test"]["AUROC"]
                                       for s in (42, 7, 123)]
        nres["per_seed_test_AUPRC"] = [seed_metrics[str(s)]["test"]["AUPRC"]
                                       for s in (42, 7, 123)]
        nres["per_seed_test_P200"] = [seed_metrics[str(s)]["test"]["precision@200"]
                                      for s in (42, 7, 123)]
        nres["auroc_seed_sd"] = float(np.std(nres["per_seed_test_AUROC"]))
        print(f"[{mode}] neural mean3 AUROC={nres['test']['AUROC']:.4f} "
              f"AUPRC={nres['test']['AUPRC']:.4f} "
              f"P200={nres['test']['precision@200']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

        out["results"][mode] = {
            "HGB": {k: hres[k] for k in ("test", "threshold_val_tuned",
                                          "F1_test_at_thr", "count_test")},
            "neural_mean3": {k: nres[k] for k in (
                "test", "threshold_val_tuned", "F1_test_at_thr", "count_test",
                "per_seed_test_AUROC", "per_seed_test_AUPRC",
                "per_seed_test_P200", "auroc_seed_sd")},
            "neural_seeds": seed_metrics,
        }
        OUT.write_text(json.dumps(out, indent=1))

    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
