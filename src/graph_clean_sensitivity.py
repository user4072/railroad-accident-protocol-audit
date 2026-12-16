"""Validation-controlled sensitivity test for the county graph construction.

The archived graph averages all accident coordinates, retains numeric (0, 0)
records, and uses Euclidean distance in degrees. This script holds the neural
model, incident panel, split, seeds, and training procedure fixed and changes
only the adjacency matrix in two prespecified ways:

  clean_euclid:  screen invalid/zero coordinates, then use the original
                 Euclidean-degree kNN rule;
  clean_haversine: screen invalid/zero coordinates and use geodesic kNN.

No test quantity is used for training, early stopping, or threshold tuning.
The existing matched no-graph probability ensemble is reused as the control.
Outputs are written to processed/graph_clean_sensitivity.json and
processed/graph_clean_proba_{variant}.npz.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))

from src.config import PROCESSED, RANDOM_STATE
from src.hotspot_incident import MONTHS, SPLITS, score_model
from src.st_gnn import STGNN


def clean_adjacency(metric):
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    st = np.load(PROCESSED / "hotspot_static.npz")
    n_ct = len(g["ct_labels"])
    acc_ct = g["acc_ct"]
    geo = feats[["Latitude", "Longitud"]].apply(pd.to_numeric, errors="coerce").to_numpy()
    valid = (np.isfinite(geo).all(1)
             & (geo[:, 0] >= -90) & (geo[:, 0] <= 90)
             & (geo[:, 1] >= -180) & (geo[:, 1] <= 180)
             & ~((geo[:, 0] == 0) & (geo[:, 1] == 0)))
    cent = np.full((n_ct, 2), np.nan)
    for i in range(n_ct):
        m = (acc_ct == i) & valid
        if m.any():
            cent[i] = geo[m].mean(0)
    ok = np.isfinite(cent).all(1)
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
    old = st["A_raw"].astype(np.int64)
    old_nonself = old - np.eye(n_ct, dtype=np.int64)
    new_nonself = A - np.eye(n_ct, dtype=np.int64)
    changed = int(np.logical_xor(old_nonself, new_nonself).sum())
    diagnostics = {
        "valid_counties": int(ok.sum()),
        "invalid_counties": int((~ok).sum()),
        "directed_edges": int(new_nonself.sum()),
        "changed_directed_edges_vs_archived": changed,
        "counties_with_changed_degree": int(((old_nonself.sum(1) != new_nonself.sum(1))).sum()),
        "isolated_counties": int((new_nonself.sum(1) == 0).sum()),
    }
    return A.astype(np.float32), diagnostics


def train_variant(variant, A_raw, seeds=(42, 7, 123), epochs=60):
    d = np.load(PROCESSED / "hotspot_panel_incident.npz")
    st = np.load(PROCESSED / "hotspot_static.npz")
    cnt = d["cnt"].astype(np.float64)
    inj, dmg = st["inj"].astype(np.float64), st["dmg"].astype(np.float64)
    cent = st["cent"].astype(np.float64)
    n_ct, n_m = cnt.shape
    months_all = sorted(set(d["month"]))
    tr_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS["S2"][0]]
    va_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS["S2"][1]]
    te_m = [m for m in months_all if MONTHS[m + 1].year in SPLITS["S2"][2]]
    val_start = SPLITS["S2"][1][0]
    static_rate = cnt[:, [t for t in range(n_m) if MONTHS[t].year < val_start]].mean(1)
    cent_n = (cent - cent.mean(0)) / (cent.std(0) + 1e-9)
    static = np.column_stack([cent_n, static_rate,
                              (static_rate > 0).astype(float)]).astype(np.float32)
    A = A_raw / A_raw.sum(1, keepdims=True)
    A = torch.from_numpy(A).float()
    WIN = 12

    def batch(t_list):
        S = np.stack([np.stack([cnt[:, t - WIN:t], inj[:, t - WIN:t],
                                dmg[:, t - WIN:t]], -1) for t in t_list])
        M = len(t_list)
        seq = torch.from_numpy(S.reshape(M * n_ct, WIN, 3)).float()
        county = torch.from_numpy(np.tile(np.arange(n_ct), M)).long()
        mon = torch.from_numpy(np.repeat([MONTHS[t + 1].month for t in t_list],
                                         n_ct)).long()
        stt = torch.from_numpy(np.tile(static, (M, 1))).float()
        yc = torch.from_numpy(np.stack([cnt[:, t + 1] for t in t_list]).reshape(-1)).float()
        yh = (yc >= 2).float()
        return seq, county, mon, stt, yc, yh

    out = {"variant": variant, "split": "S2", "label": "incident", "seeds": {}}
    store = {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = STGNN(n_ct, use_graph=True)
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
                yp = (yh.numpy() == 1)
                yn = np.flatnonzero(yh.numpy() == 0)
                keep = np.concatenate([np.flatnonzero(yp),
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
        yv, _, pv, pvc = vals["val"]
        yt, ytc, pt, ptc = vals["test"]
        mres = score_model(yv, pv, yt, pt, f"neural_{variant}_seed{seed}",
                           yt_cnt=ytc, pt_cnt=ptc)
        mres["epochs_run"] = ep + 1
        mres["best_val_AUPRC_epoch_select"] = float(best)
        out["seeds"][str(seed)] = mres
        store[f"{variant}_s{seed}_val_p"] = pv
        store[f"{variant}_s{seed}_test_p"] = pt
        store[f"{variant}_s{seed}_val_cnt"] = pvc
        store[f"{variant}_s{seed}_test_cnt"] = ptc
        store["val_y"] = yv
        store["test_y"] = yt
        store["test_ycount"] = ytc
        (PROCESSED / f"graph_clean_{variant}.json").write_text(json.dumps(out, indent=2))
        np.savez_compressed(PROCESSED / f"graph_clean_proba_{variant}.npz", **store)
        print(f"{variant} s{seed}: test AUROC={mres['test']['AUROC']:.4f} "
              f"AUPRC={mres['test']['AUPRC']:.4f} "
              f"F1={mres['F1_test_at_thr']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    keys = [f"{variant}_s{s}" for s in seeds]
    pv = np.mean([store[f"{k}_val_p"] for k in keys], 0)
    pt = np.mean([store[f"{k}_test_p"] for k in keys], 0)
    pvc = np.mean([store[f"{k}_val_cnt"] for k in keys], 0)
    ptc = np.mean([store[f"{k}_test_cnt"] for k in keys], 0)
    ens = score_model(store["val_y"], pv, store["test_y"], pt,
                      f"neural_{variant}_mean3", yt_cnt=store["test_ycount"],
                      pt_cnt=ptc)
    out["ensemble"] = ens
    (PROCESSED / f"graph_clean_{variant}.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    report = {"purpose": "coordinate-screened graph construction sensitivity",
              "selection": "validation AUPRC for early stopping; test never used for fitting",
              "variants": {}}
    for variant, metric in (("clean_euclid", "euclidean"),
                            ("clean_haversine", "haversine")):
        A, diag = clean_adjacency(metric)
        print(variant, diag, flush=True)
        out = train_variant(variant, A)
        out["graph_diagnostics"] = diag
        report["variants"][variant] = out
        (PROCESSED / "graph_clean_sensitivity.json").write_text(
            json.dumps(report, indent=2))
    print("wrote processed/graph_clean_sensitivity.json", flush=True)


if __name__ == "__main__":
    main()
