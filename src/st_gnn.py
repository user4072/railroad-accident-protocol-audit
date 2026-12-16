"""ST stage 2: dynamic ST-GNN (GRU + graph diffusion) for hotspot forecasting.

Per-county GRU over trailing 12-month (count, injury, log-damage) windows +
static county features + month embedding -> 2-layer diffusion GCN over county kNN
-> heads: hotspot BCE (pos-weighted) + log1p-count MSE. Temporal splits by month.
Ablation: --no-graph (GRU+MLP only) proves the relational gain.
Operational metrics: hotspot AUROC/AUPRC/F1 + top-200 capture + Spearman.
Run: python src/st_gnn.py --variant full   (~5-10 min CPU)
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             roc_auc_score)
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, ".")
from src.config import PROCESSED, RANDOM_STATE

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def load_matrices():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    ct_labels = [str(x) for x in g["ct_labels"].tolist()]
    cmap = {c: i for i, c in enumerate(ct_labels)}
    n_ct = len(ct_labels)
    MONTHS = pd.period_range("2012-01", "2024-12", freq="M")
    n_m = len(MONTHS)
    st = feats["STCNTY"].fillna("MISSING").astype(str).to_numpy()
    yy = labels["YEAR"].to_numpy()
    mm = pd.to_numeric(feats["MONTH"], errors="coerce").fillna(1).astype(int).to_numpy().clip(1, 12)
    ci = np.array([cmap.get(s, -1) for s in st])
    mi = (yy - 2012) * 12 + (mm - 1)
    ok = (ci >= 0) & (mi >= 0) & (mi < n_m)
    cnt = np.zeros((n_ct, n_m))
    inj = np.zeros((n_ct, n_m))
    dmg = np.zeros((n_ct, n_m))
    np.add.at(cnt, (ci[ok], mi[ok]), 1)
    np.add.at(inj, (ci[ok], mi[ok]),
              pd.to_numeric(labels["TOTINJ"], errors="coerce").fillna(0).to_numpy()[ok])
    np.add.at(dmg, (ci[ok], mi[ok]), labels["LOG_DMG"].to_numpy()[ok])
    geo = feats[["Latitude", "Longitud"]].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    acc_ct = np.array([cmap.get(s, 0) for s in st])
    cent = np.array([geo[acc_ct == i].mean(0) if (acc_ct == i).sum() else [0, 0]
                     for i in range(n_ct)])
    ei = g["county_edge_index"]
    A = np.eye(n_ct)
    A[ei[:, 0], ei[:, 1]] = 1
    A = np.maximum(A, A.T)
    # neighbor-mean lag features (graph signal as explicit inputs, train-safe: past only)
    W = A - np.eye(n_ct)
    W = W / W.sum(1, keepdims=True).clip(min=1e-9)
    neigh_lag1 = W @ cnt
    neigh_roll = np.stack([W @ cnt[:, max(0, t - 12):t].mean(1) if t > 0
                           else W @ cnt[:, 0] for t in range(n_m)], 1)
    A = A / A.sum(1, keepdims=True)
    return cnt, inj, dmg, cent, torch.from_numpy(A).float(), MONTHS, neigh_lag1, neigh_roll


class STGNN(nn.Module):
    def __init__(self, n_ct, use_graph=True, d_h=32):
        super().__init__()
        self.use_graph = use_graph
        # linear window encoder (flattened 12x3): GRU collapses on 98%-negative panels;
        # convex-adjacent encoder learns ranking that RNN optimization misses
        self.win = nn.Sequential(nn.Linear(12 * 3, 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, d_h), nn.ReLU())
        d_h_in = d_h
        self.memb = nn.Embedding(13, 4)
        self.cemb = nn.Embedding(n_ct, 8)
        in_d = d_h_in + 4 + 8 + 4  # window + month + county + static(4)
        self.enc = nn.Sequential(nn.Linear(in_d, 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, d_h), nn.ReLU())
        self.gc1 = nn.Linear(d_h, d_h)
        self.gc2 = nn.Linear(d_h, d_h)
        self.head_hot = nn.Linear(d_h, 1)
        self.head_cnt = nn.Linear(d_h, 1)
        self.n_ct = n_ct

    def diffuse(self, x, A):
        # light single diffusion blend per month-block: heavy smoothing destroys spikes
        M = x.shape[0] // self.n_ct
        X = x.view(M, self.n_ct, -1)
        return (0.8 * X + 0.2 * torch.relu(self.gc1(A @ X))).view(M * self.n_ct, -1)

    def forward(self, seq, county, mon, static, A):
        h = self.win(seq.view(seq.shape[0], -1))
        x = torch.cat([h, self.memb(mon), self.cemb(county), static], 1)
        x = self.enc(x)
        if self.use_graph:
            x = self.diffuse(x, A)
        return self.head_hot(x).squeeze(-1), self.head_cnt(x).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=["full", "no_graph"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--cnt-w", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-proba", action="store_true")
    a = ap.parse_args()
    use_graph = a.variant == "full"
    cnt, inj, dmg, cent, A, MONTHS, neigh_lag1, neigh_roll = load_matrices()
    n_ct, n_m = cnt.shape
    WIN = 12
    months = list(range(WIN, n_m - 1))  # target = t+1
    years = np.array([MONTHS[t + 1].year for t in months])
    tr_m = [t for t, y in zip(months, years) if y < 2020]
    va_m = [t for t, y in zip(months, years) if y in (2020, 2021)]
    te_m = [t for t, y in zip(months, years) if y >= 2022]
    print(f"months train={len(tr_m)} val={len(va_m)} test={len(te_m)} counties={n_ct}")
    static_rate = cnt[:, [t for t in range(n_m) if MONTHS[t].year < 2020]].mean(1)
    cent_n = (cent - cent.mean(0)) / (cent.std(0) + 1e-9)
    static = np.column_stack([cent_n, static_rate, (static_rate > 0).astype(float)]).astype(np.float32)

    def batch(t_list):
        S = np.stack([np.stack([cnt[:, t - WIN:t], inj[:, t - WIN:t], dmg[:, t - WIN:t]], -1)
                      for t in t_list])          # M x C x W x 3
        M = len(t_list)
        seq = torch.from_numpy(S.reshape(M * n_ct, WIN, 3)).float()
        county = torch.from_numpy(np.tile(np.arange(n_ct), M)).long()
        mon = torch.from_numpy(np.repeat([MONTHS[t + 1].month for t in t_list], n_ct)).long()
        st = torch.from_numpy(np.tile(static, (M, 1))).float()
        yc = torch.from_numpy(np.stack([cnt[:, t + 1] for t in t_list]).reshape(-1)).float()
        yh = (yc >= 2).float()
        return seq, county, mon, st, yc, yh

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    model = STGNN(n_ct, use_graph=use_graph)
    # calibrated init: start at base rate so ranking (not bias shift) is learned
    with torch.no_grad():
        model.head_hot.bias.fill_(float(np.log(0.021 / 0.979)))
    base_w = float(a.pos_weight)
    print(f"pos_weight={base_w:.1f} (balanced in-batch subsampling 1:6)")
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(base_w))
    mse = nn.MSELoss()
    cnt_w = float(a.cnt_w)
    rng = np.random.default_rng(RANDOM_STATE)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.tensor(tr_m)), batch_size=4, shuffle=True)
    best, best_state, pat = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        tl = 0.0
        for (bt,) in loader:
            tm = bt.numpy().tolist()
            seq, county, mon, st, yc, yh = batch(tm)
            # balanced in-batch subsample: all positives + 6x random negatives
            yp = (yh.numpy() == 1)
            yn = np.flatnonzero(yh.numpy() == 0)
            keep = np.concatenate([np.flatnonzero(yp),
                                   rng.choice(yn, size=min(len(yn), 6 * max(yp.sum(), 1)),
                                              replace=False)])
            keep_t = torch.from_numpy(keep).long()
            opt.zero_grad()
            lh, lc = model(seq, county, mon, st, A)
            loss = bce(lh[keep_t], yh[keep_t]) + cnt_w * mse(lc[keep_t], torch.log1p(yc[keep_t]))
            loss.backward()
            opt.step()
            tl += float(loss.detach())
        model.eval()
        with torch.no_grad():
            seq, county, mon, st, yc, yh = batch(va_m)
            lh, lc = model(seq, county, mon, st, A)
            pv = torch.sigmoid(lh).numpy()
            auprc = average_precision_score(yh.numpy(), pv)
        if ep % 5 == 0:
            print(f"ep {ep}: loss={tl / len(loader):.3f} val_AUPRC={auprc:.3f} best={best:.3f}",
                  flush=True)
        if auprc > best + 1e-4:
            best, best_state, pat = auprc, {k: v.cpu().clone()
                                            for k, v in model.state_dict().items()}, 0
        else:
            pat += 1
        if pat >= 10:
            break
    model.load_state_dict(best_state)
    model.eval()
    res = {"variant": a.variant, "seed": a.seed}
    with torch.no_grad():
        store = {}
        for name, tm in [("val", va_m), ("test", te_m)]:
            seq, county, mon, st, yc, yh = batch(tm)
            lh, lc = model(seq, county, mon, st, A)
            pv = torch.sigmoid(lh).numpy()
            pc = torch.expm1(lc).numpy().clip(min=0)
            store[name] = (yh.numpy().astype(int), yc.numpy(), pv, pc)
        # threshold tuned on VAL F1, applied to test (honest: never tuned on test)
        yv, _, pvv, _ = store["val"]
        best_t, best_f = 0.5, -1.0
        for t_ in np.arange(0.05, 0.96, 0.05):
            f_ = f1_score(yv, (pvv >= t_).astype(int), zero_division=0)
            if f_ > best_f:
                best_f, best_t = f_, float(t_)
        res["tuned_threshold"] = best_t
        res["val_tuned_F1"] = float(best_f)
        for name in ["val", "test"]:
            yt, ytc, pv, pc = store[name]
            pr = (pv >= best_t).astype(int)
            K = 200
            top_pred = set(np.argsort(pv)[-K:])
            top_true = set(np.argsort(ytc)[-K:])
            d = {"hot_acc": float(accuracy_score(yt, pr)),
                 "hot_F1": float(f1_score(yt, pr, zero_division=0)),
                 "hot_AUROC": float(roc_auc_score(yt, pv)),
                 "hot_AUPRC": float(average_precision_score(yt, pv)),
                 "cnt_MAE": float(mean_absolute_error(ytc, pc)),
                 "cnt_RMSE": float(mean_squared_error(ytc, pc) ** 0.5),
                 "top200_overlap": float(len(top_pred & top_true) / K),
                 "spearman": float(spearmanr(ytc, pc).statistic)}
            res[name] = d
            print(name, {k: round(v, 4) for k, v in d.items()})
    if a.save_proba:
        yv, _, pvv, _ = store["val"]
        yt, _, pvt, _ = store["test"]
        np.savez_compressed(
            PROCESSED / f"st_proba_{a.variant}_s{a.seed}.npz",
            val_y=yv, val_p=pvv, test_y=yt, test_p=pvt, threshold=np.array(best_t))
        print(f"saved st_proba_{a.variant}_s{a.seed}.npz")
    (PROCESSED / f"st_gnn_{a.variant}.json").write_text(json.dumps(res, indent=2))
    print(f"Wrote processed/st_gnn_{a.variant}.json")


if __name__ == "__main__":
    main()
