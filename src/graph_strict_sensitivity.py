"""Strict prospective sensitivity for the county graph contribution.

This is an exploratory backtest on the already-inspected S2 test period. It
removes temporal covariate leakage from graph construction and coordinate
normalization, broadens coordinate screening to a US envelope, and replaces
the shared static county rate with a causal pre-target expanding mean. The
model class, loss, optimizer, seeds, early stopping, and threshold tuning are
unchanged. A no-graph arm is retrained under the same strict inputs.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))

from src.config import PROCESSED, RANDOM_STATE
from src.hotspot_incident import MONTHS, SPLITS, score_model
from src.st_gnn import STGNN


def training_centroids(max_year):
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    n_ct = len(g["ct_labels"])
    acc_ct = g["acc_ct"]
    geo = feats[["Latitude", "Longitud"]].apply(
        pd.to_numeric, errors="coerce").to_numpy()
    years = pd.to_numeric(
        pd.read_csv(PROCESSED / "labels.csv")["YEAR"],
        errors="coerce").to_numpy()
    assert len(years) == len(feats)
    valid = (np.isfinite(geo).all(1)
             & np.isfinite(years)
             & (years >= 2012) & (years <= max_year)
             & (geo[:, 0] >= 18) & (geo[:, 0] <= 72)
             & (geo[:, 1] >= -180) & (geo[:, 1] <= -60)
             & (geo[:, 0] != 0) & (geo[:, 1] != 0))
    cent = np.full((n_ct, 2), np.nan)
    for i in range(n_ct):
        m = (acc_ct == i) & valid
        if m.any():
            cent[i] = geo[m].mean(0)
    ok = np.isfinite(cent).all(1)
    mean = cent[ok].mean(0)
    std = cent[ok].std(0) + 1e-9
    cent_n = np.where(ok[:, None], (cent - mean) / std, 0.0).astype(np.float32)
    diagnostics = {
        "coordinate_years": [2012, int(max_year)],
        "valid_records": int(valid.sum()),
        "excluded_records": int((~valid).sum()),
        "valid_counties": int(ok.sum()),
        "invalid_counties": int((~ok).sum()),
        "us_envelope": {"lat": [18, 72], "lon": [-180, -60]},
    }
    return cent, ok, cent_n, diagnostics


def strict_adjacency(metric, max_year):
    cent, ok, cent_n, diagnostics = training_centroids(max_year)
    n_ct = len(cent)
    ids = np.flatnonzero(ok)
    coords = cent[ok]
    if metric == "haversine":
        coords = np.radians(coords)
    nn = NearestNeighbors(n_neighbors=min(6, len(ids)), metric=metric).fit(coords)
    _, ind = nn.kneighbors(coords)
    edges = []
    for row, i in enumerate(ids):
        for j in ind[row]:
            if j != row:
                edges.append((i, ids[j]))
    A = np.eye(n_ct)
    if edges:
        ei = np.asarray(edges, dtype=np.int64)
        A[ei[:, 0], ei[:, 1]] = 1
    A = np.maximum(A, A.T)
    old = np.load(PROCESSED / "hotspot_static.npz")["A_raw"].astype(np.int64)
    old_nonself = old - np.eye(n_ct, dtype=np.int64)
    new_nonself = A - np.eye(n_ct, dtype=np.int64)
    diagnostics.update({
        "metric": metric,
        "directed_edges": int(new_nonself.sum()),
        "changed_directed_edges_vs_archived": int(
            np.logical_xor(old_nonself, new_nonself).sum()),
        "counties_with_changed_degree": int(
            (old_nonself.sum(1) != new_nonself.sum(1)).sum()),
        "isolated_counties": int((new_nonself.sum(1) == 0).sum()),
    })
    return A.astype(np.float32), cent_n, diagnostics


def train_strict(variant, split, A_raw, cent_n, use_graph=True,
                 seeds=(42, 7, 123), epochs=60):
    d = np.load(PROCESSED / "hotspot_panel_incident.npz")
    st = np.load(PROCESSED / "hotspot_static.npz")
    cnt = d["cnt"].astype(np.float64)
    inj = st["inj"].astype(np.float64)
    dmg = st["dmg"].astype(np.float64)
    n_ct, n_m = cnt.shape
    months_all = sorted(set(d["month"]))
    tr_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[split][0]]
    va_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[split][1]]
    te_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS[split][2]]
    A = A_raw / A_raw.sum(1, keepdims=True)
    A = torch.from_numpy(A).float()
    WIN = 12
    static_by_month = {}
    for t in months_all:
        prior = cnt[:, :t].mean(1)
        static_by_month[t] = np.column_stack(
            [cent_n, prior, (prior > 0).astype(float)]).astype(np.float32)

    def batch(t_list):
        S = np.stack([np.stack([cnt[:, t - WIN:t], inj[:, t - WIN:t],
                                dmg[:, t - WIN:t]], -1) for t in t_list])
        M = len(t_list)
        seq = torch.from_numpy(S.reshape(M * n_ct, WIN, 3)).float()
        county = torch.from_numpy(np.tile(np.arange(n_ct), M)).long()
        mon = torch.from_numpy(np.repeat([MONTHS[t + 1].month for t in t_list],
                                         n_ct)).long()
        stt = torch.from_numpy(np.concatenate(
            [static_by_month[t] for t in t_list], axis=0)).float()
        yc = torch.from_numpy(np.stack(
            [cnt[:, t + 1] for t in t_list]).reshape(-1)).float()
        yh = (yc >= 2).float()
        return seq, county, mon, stt, yc, yh

    out = {"variant": variant, "split": split, "label": "incident",
           "use_graph": bool(use_graph), "seeds": {}}
    store = {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = STGNN(n_ct, use_graph=use_graph)
        with torch.no_grad():
            model.head_hot.bias.fill_(float(np.log(0.021 / 0.979)))
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(10.0))
        mse = nn.MSELoss()
        rng = np.random.default_rng(RANDOM_STATE)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.tensor(tr_m)), batch_size=4,
                            shuffle=True)
        best, best_state, pat = -1, None, 0
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            tl = 0.0
            for (bt,) in loader:
                tm = bt.numpy().tolist()
                seq, county, mon, stt, yc, yh = batch(tm)
                yp = yh.numpy() == 1
                yn = np.flatnonzero(~yp)
                keep = np.concatenate([
                    np.flatnonzero(yp),
                    rng.choice(yn, size=min(len(yn), 6 * max(yp.sum(), 1)),
                               replace=False)])
                keep_t = torch.from_numpy(keep).long()
                opt.zero_grad()
                lh, lc = model(seq, county, mon, stt, A)
                loss = bce(lh[keep_t], yh[keep_t]) + 0.2 * mse(
                    lc[keep_t], torch.log1p(yc[keep_t]))
                loss.backward()
                opt.step()
                tl += float(loss.detach())
            model.eval()
            with torch.no_grad():
                seq, county, mon, stt, yc, yh = batch(va_m)
                pv = torch.sigmoid(model(seq, county, mon, stt, A)[0]).numpy()
                auprc = float(average_precision_score(yh.numpy(), pv))
            if ep % 10 == 0:
                print(f"{variant} s{seed} ep {ep}: loss={tl/len(loader):.3f} "
                      f"val_AUPRC={auprc:.4f} best={best:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            if auprc > best + 1e-4:
                best, best_state, pat = auprc, {
                    k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                pat += 1
            if pat >= 10:
                break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            vals = {}
            for name, tm in [("val", va_m), ("test", te_m)]:
                seq, county, mon, stt, yc, yh = batch(tm)
                lh, lc = model(seq, county, mon, stt, A)
                vals[name] = (yh.numpy().astype(int), yc.numpy(),
                              torch.sigmoid(lh).numpy(),
                              torch.expm1(lc).numpy().clip(min=0))
        yv, yvc, pv, pvc = vals["val"]
        yt, ytc, pt, ptc = vals["test"]
        mres = score_model(yv, pv, yt, pt, f"neural_{variant}_seed{seed}",
                           yt_cnt=ytc, pt_cnt=ptc)
        mres["epochs_run"] = ep + 1
        mres["best_val_AUPRC_epoch_select"] = float(best)
        mres["count_val"] = {
            "MAE": float(np.mean(np.abs(pvc - yvc))),
            "RMSE": float(np.sqrt(np.mean((pvc - yvc) ** 2))),
        }
        out["seeds"][str(seed)] = mres
        store[f"{variant}_s{seed}_val_p"] = pv
        store[f"{variant}_s{seed}_test_p"] = pt
        store[f"{variant}_s{seed}_val_cnt"] = pvc
        store[f"{variant}_s{seed}_test_cnt"] = ptc
        store["val_y"] = yv
        store["val_ycount"] = yvc
        store["test_y"] = yt
        store["test_ycount"] = ytc
        store["val_input_months"] = np.asarray(va_m)
        store["test_input_months"] = np.asarray(te_m)
        (PROCESSED / f"graph_strict_{variant}.json").write_text(
            json.dumps(out, indent=2))
        np.savez_compressed(PROCESSED / f"graph_strict_proba_{variant}.npz",
                            **store)
        print(f"{variant} s{seed}: test AUROC={mres['test']['AUROC']:.4f} "
              f"AUPRC={mres['test']['AUPRC']:.4f} "
              f"F1={mres['F1_test_at_thr']:.4f} "
              f"countRMSE={mres['count_test']['RMSE']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    keys = [f"{variant}_s{s}" for s in seeds]
    pv = np.mean([store[f"{k}_val_p"] for k in keys], axis=0)
    pt = np.mean([store[f"{k}_test_p"] for k in keys], axis=0)
    pvc = np.mean([store[f"{k}_val_cnt"] for k in keys], axis=0)
    ptc = np.mean([store[f"{k}_test_cnt"] for k in keys], axis=0)
    ens = score_model(store["val_y"], pv, store["test_y"], pt,
                      f"neural_{variant}_mean3", yt_cnt=store["test_ycount"],
                      pt_cnt=ptc)
    ens["count_val"] = {
        "MAE": float(np.mean(np.abs(pvc - store["val_ycount"]))),
        "RMSE": float(np.sqrt(np.mean((pvc - store["val_ycount"]) ** 2))),
    }
    out["ensemble"] = ens
    (PROCESSED / f"graph_strict_{variant}.json").write_text(
        json.dumps(out, indent=2))
    return out, store


def archived_ensemble(prefix):
    z = np.load(PROCESSED / f"hotspot_neural_proba_incident_S2_{prefix}.npz")
    keys = [f"{prefix}_s{s}" for s in ("42", "7", "123")]
    pv = np.mean([z[f"{k}_val_p"] for k in keys], axis=0)
    pt = np.mean([z[f"{k}_test_p"] for k in keys], axis=0)
    pvc = np.mean([z[f"{k}_val_cnt"] for k in keys], axis=0)
    ptc = np.mean([z[f"{k}_test_cnt"] for k in keys], axis=0)
    res = score_model(z["val_y"], pv, z["test_y"], pt,
                      f"archived_{prefix}_mean3", yt_cnt=z["test_ycount"],
                      pt_cnt=ptc)
    return res, z


def paired_bootstrap(control, variants, n_ct, replicates=2000):
    seeds = ("42", "7", "123")
    ckeys = [f"control_s{s}" for s in seeds]
    p0 = np.mean([control[f"{k}_test_p"] for k in ckeys], axis=0)
    c0 = np.mean([control[f"{k}_test_cnt"] for k in ckeys], axis=0)
    y = control["test_y"]
    yc = control["test_ycount"]
    months = np.repeat(control["test_input_months"], n_ct)
    groups = [np.flatnonzero(months == m)
              for m in np.unique(control["test_input_months"])]
    rng = np.random.default_rng(RANDOM_STATE)
    draws = rng.integers(0, len(groups), size=(replicates, len(groups)))
    results = {}
    for name, store in variants.items():
        keys = [f"{name}_s{s}" for s in seeds]
        p = np.mean([store[f"{k}_test_p"] for k in keys], axis=0)
        c = np.mean([store[f"{k}_test_cnt"] for k in keys], axis=0)
        point = np.asarray([
            roc_auc_score(y, p) - roc_auc_score(y, p0),
            average_precision_score(y, p) - average_precision_score(y, p0),
            np.mean(np.abs(c - yc)) - np.mean(np.abs(c0 - yc)),
            np.sqrt(np.mean((c - yc) ** 2))
            - np.sqrt(np.mean((c0 - yc) ** 2)),
        ])
        vals = []
        for b in draws:
            ix = np.concatenate([groups[j] for j in b])
            vals.append([
                roc_auc_score(y[ix], p[ix]) - roc_auc_score(y[ix], p0[ix]),
                average_precision_score(y[ix], p[ix])
                - average_precision_score(y[ix], p0[ix]),
                np.mean(np.abs(c[ix] - yc[ix]))
                - np.mean(np.abs(c0[ix] - yc[ix])),
                np.sqrt(np.mean((c[ix] - yc[ix]) ** 2))
                - np.sqrt(np.mean((c0[ix] - yc[ix]) ** 2)),
            ])
        vals = np.asarray(vals)
        results[name] = {
            "metrics": ["AUROC", "AUPRC", "count_MAE", "count_RMSE"],
            "graph_minus_no_graph": point.tolist(),
            "ci95": np.quantile(vals, [0.025, 0.975], axis=0).tolist(),
            "p_delta_gt0": np.mean(vals > 0, axis=0).tolist(),
            "replicates": int(replicates),
        }
        print(name, json.dumps(results[name]), flush=True)
    return results


def main():
    split = "S2"
    max_year = max(SPLITS[split][0])
    report = {
        "purpose": "strict prospective graph-construction sensitivity",
        "status": "exploratory on an already-inspected test period",
        "split": split,
        "selection": ("primary clean_euclid; secondary clean_haversine; "
                      "validation AUPRC early stopping and validation-only "
                      "thresholds; no test-based variant or seed selection"),
        "strict_inputs": [
            "coordinates and coordinate normalization from 2012 through training max year",
            "US envelope and rejection of zero coordinate components",
            "causal pre-target expanding county count mean",
            "matched no-graph retraining under identical strict inputs",
        ],
        "variants": {},
    }
    A0, cent_n, coord_diag = strict_adjacency("euclidean", max_year)
    control, control_store = train_strict(
        "control", split, A0, cent_n, use_graph=False)
    control["coordinate_diagnostics"] = coord_diag
    report["control"] = control
    stores = {}
    for variant, metric in (("clean_euclid", "euclidean"),
                            ("clean_haversine", "haversine")):
        A, cent_n, diag = strict_adjacency(metric, max_year)
        print(variant, diag, flush=True)
        out, store = train_strict(variant, split, A, cent_n, use_graph=True)
        out["graph_diagnostics"] = diag
        report["variants"][variant] = out
        stores[variant] = store
        (PROCESSED / "graph_strict_sensitivity.json").write_text(
            json.dumps(report, indent=2))
    archived = {}
    for prefix in ("no_graph", "full"):
        res, z = archived_ensemble(prefix)
        assert np.array_equal(z["val_y"], control_store["val_y"])
        assert np.array_equal(z["test_y"], control_store["test_y"])
        assert np.array_equal(z["test_ycount"], control_store["test_ycount"])
        archived[prefix] = res
    report["archived_ensemble_reference"] = archived
    report["paired_test_bootstrap"] = paired_bootstrap(
        control_store, stores, control_store["val_y"].size //
        len(control_store["val_input_months"]))
    (PROCESSED / "graph_strict_sensitivity.json").write_text(
        json.dumps(report, indent=2))
    print("wrote processed/graph_strict_sensitivity.json", flush=True)


if __name__ == "__main__":
    main()
