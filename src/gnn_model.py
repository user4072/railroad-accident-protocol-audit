"""Hetero-graph attention network (pure torch, no torch_geometric).

Nodes: Accident (tabular MLP) + Railroad/County/TrackClass/Weather embeddings.
Relations per accident: operated_by, occurs_in, has_track, under_weather,
  + county-kNN context (mean of neighboring-county embeddings).
Semantic (relation-level) attention fuses the 5 relation vectors (HAN-style).
Multi-task: severity (primary) + cause-group (auxiliary, masked; NEVER an input,
  so Task-A inference is cause-blind). Causal DAG skeleton constrains nothing
  structurally here beyond the relation set + counterfactual eval spec.

Ablations: --variant full | no_graph | no_aux | no_ctx
Run: python src/gnn_model.py --variant full   (~2-5 min CPU)
Outputs: processed/gnn_results_<variant>.json
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (balanced_accuracy_score, f1_score, log_loss,
                             matthews_corrcoef)
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, ".")
from src.baselines import auprc_ovr, build_X
from src.config import PROCESSED, RANDOM_STATE

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

SEV_CLASSES = ["High", "Low", "Medium"]
CAUSE_CLASSES = ["E", "H", "M", "S", "T"]


class HeteroGNN(nn.Module):
    def __init__(self, d_tab, n_rr, n_ct, n_tk, n_wx, d_e=32, d_h=64,
                 use_graph=True, use_ctx=True, p_drop=0.2):
        super().__init__()
        self.use_graph = use_graph
        self.use_ctx = use_ctx
        self.tab = nn.Sequential(
            nn.Linear(d_tab, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(128, d_h), nn.LayerNorm(d_h), nn.ReLU(), nn.Dropout(p_drop),
        )
        self.emb_rr = nn.Embedding(n_rr, d_e)
        self.emb_ct = nn.Embedding(n_ct, d_e)
        self.emb_tk = nn.Embedding(n_tk, d_e)
        self.emb_wx = nn.Embedding(n_wx, d_e)
        self.proj = nn.Linear(d_e, d_h)
        self.attn = nn.Sequential(nn.Linear(d_h, d_h), nn.Tanh(), nn.Linear(d_h, 1, bias=False))
        self.fuse = nn.Sequential(
            nn.Linear(d_h * 2, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(p_drop))
        self.head_sev = nn.Linear(128, len(SEV_CLASSES))
        self.head_cause = nn.Linear(128, len(CAUSE_CLASSES))

    def forward(self, x, rr, ct, tk, wx, ctx):
        t = self.tab(x)
        if not self.use_graph:
            g = torch.zeros_like(t)
        else:
            vecs = [self.proj(self.emb_rr(rr)), self.proj(self.emb_ct(ct)),
                    self.proj(self.emb_tk(tk)), self.proj(self.emb_wx(wx))]
            if self.use_ctx:
                vecs.append(self.proj(ctx))
            H = torch.stack(vecs, dim=1)                      # B x R x H
            w = torch.softmax(self.attn(H).squeeze(-1), dim=1)  # B x R
            g = (w.unsqueeze(-1) * H).sum(dim=1)
            self._last_w = w.detach()
        h = self.fuse(torch.cat([t, g], dim=1))
        return self.head_sev(h), self.head_cause(h)


def county_context_matrix(g, n_ct, d_e_unused=None):
    """Per-county neighbor-mean lookup table rebuilt each forward from embeddings."""
    ei = g["county_edge_index"]  # E x 2
    max_deg = max(1, int(np.bincount(ei[:, 0], minlength=n_ct).max()))
    nbr = np.full((n_ct, max_deg), -1, dtype=np.int64)
    cnt = np.zeros(n_ct, dtype=np.int64)
    for a, b in ei:
        if cnt[a] < max_deg:
            nbr[a, cnt[a]] = b
            cnt[a] += 1
    return torch.from_numpy(nbr)  # n_ct x max_deg, -1 = pad


def add_ctx(emb_ct, acc_ct, nbr):
    """Mean neighbor-county embedding per accident (B x d_e)."""
    nb = nbr[acc_ct]                       # B x D (ids, -1 pad)
    mask = (nb >= 0).float()
    emb = emb_ct(torch.clamp(nb, min=0))   # B x D x d_e
    s = (emb * mask.unsqueeze(-1)).sum(dim=1)
    d = mask.sum(dim=1, keepdim=True).clamp(min=1)
    return s / d


def ece_score(proba, y, n_bins=15):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc_b = (pred == y)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            ece += m.mean() * abs(acc_b[m].mean() - conf[m].mean())
    return float(ece)


def fit_temp(proba_va, y_va):
    best_T, best_ll = 1.0, 1e18
    for T in np.concatenate([[1.0], np.arange(0.2, 5.01, 0.2)]):
        scaled = np.exp(np.log(np.clip(proba_va, 1e-12, 1)) / T)
        scaled /= scaled.sum(axis=1, keepdims=True)
        ll = log_loss(y_va, scaled, labels=list(range(scaled.shape[1])))
        if ll < best_ll:
            best_ll, best_T = ll, float(T)
    return best_T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=["full", "no_graph", "no_aux", "no_ctx"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--aux-w", type=float, default=0.3)
    a = ap.parse_args()
    use_graph = a.variant != "no_graph"
    use_ctx = a.variant not in ("no_ctx", "no_graph")
    aux_w = 0.0 if a.variant == "no_aux" else a.aux_w

    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)

    ysev = labels["SEVERITY"].map({c: i for i, c in enumerate(SEV_CLASSES)}).to_numpy()
    yc_raw = labels["CAUSE_GROUP"].astype(str)
    yc_known = yc_raw.isin(CAUSE_CLASSES).to_numpy()
    yc = yc_raw.map({c: i for i, c in enumerate(CAUSE_CLASSES)}).fillna(-1).astype(int).to_numpy()

    tids = {k: torch.from_numpy(g[k]).long() for k in ["acc_rr", "acc_ct", "acc_tk", "acc_wx"]}
    nbr = county_context_matrix(g, int(g["n_ct"]))

    # full-matrix tensors (32k rows fits RAM easily); entity ids align with feats rows
    X_all = torch.from_numpy(np.vstack([Xt, Xv, Xe])).float()
    order = np.concatenate([itr, iva, ite])
    e_all = {k: tids[k][torch.from_numpy(order).long()] for k in tids}
    n_tr, n_va = len(itr), len(iva)
    tr_s = np.arange(n_tr)
    va_s = np.arange(n_tr, n_tr + n_va)
    te_s = np.arange(n_tr + n_va, len(order))
    ysev_s = ysev[order]
    yc_s = yc[order]
    known_s = yc_known[order]

    model = HeteroGNN(Xt.shape[1], int(g["n_rr"]), int(g["n_ct"]),
                      int(g["n_tk"]), int(g["n_wx"]),
                      use_graph=use_graph, use_ctx=use_ctx)
    w_sev = torch.from_numpy((1.0 / np.bincount(ysev_s[tr_s], minlength=3)).astype(np.float32))
    w_sev = w_sev / w_sev.sum() * 3
    ce_sev = nn.CrossEntropyLoss(weight=w_sev)
    ce_cause = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def forward_idx(s):
        ctx = add_ctx(model.emb_ct, e_all["acc_ct"][s], nbr) if (use_graph and use_ctx) \
            else torch.zeros(len(s), 32)
        return model(X_all[s], e_all["acc_rr"][s], e_all["acc_ct"][s],
                     e_all["acc_tk"][s], e_all["acc_wx"][s], ctx)

    train_ds = TensorDataset(torch.from_numpy(tr_s))
    loader = DataLoader(train_ds, batch_size=1024, shuffle=True)
    best_f1, best_state, patience = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for (b,) in loader:
            opt.zero_grad()
            ls, lc = forward_idx(b.numpy())
            loss = ce_sev(ls, torch.from_numpy(ysev_s[b.numpy()]).long())
            km = torch.from_numpy(known_s[b.numpy()])
            if aux_w > 0 and km.sum() > 0:
                loss = loss + aux_w * ce_cause(lc[km], torch.from_numpy(yc_s[b.numpy()][km.numpy()]).long())
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv, _ = forward_idx(va_s)
            f1 = f1_score(ysev_s[va_s], pv.argmax(dim=1).numpy(), average="macro")
        if f1 > best_f1 + 1e-4:
            best_f1, best_state, patience = f1, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
        if patience >= 6:
            break
    model.load_state_dict(best_state)
    model.eval()
    res = {"variant": a.variant, "best_val_F1_train": float(best_f1), "epochs_run": ep + 1}
    with torch.no_grad():
        for name, s, ys in [("val", va_s, ysev_s[va_s]), ("test", te_s, ysev_s[te_s])]:
            ls, _ = forward_idx(s)
            pp = torch.softmax(ls, dim=1).numpy()
            pr = pp.argmax(axis=1)
            res[name] = {
                "macroF1": float(f1_score(ys, pr, average="macro", zero_division=0)),
                "balAcc": float(balanced_accuracy_score(ys, pr)),
                "mcc": float(matthews_corrcoef(ys, pr)),
                "logloss": float(log_loss(ys, pp, labels=[0, 1, 2])),
                "auprc_macro": auprc_ovr(ys, pp, SEV_CLASSES),
                "ece": ece_score(pp, ys),
            }
        # temperature scaling (fit on val)
        lsv, _ = forward_idx(va_s)
        pv = torch.softmax(lsv, dim=1).numpy()
        T = fit_temp(pv, ysev_s[va_s])
        lst, _ = forward_idx(te_s)
        pt = torch.softmax(lst / T, dim=1).numpy()
        res["temperature"] = T
        res["test_calibrated"] = {"logloss": float(log_loss(ysev_s[te_s], pt, labels=[0, 1, 2])),
                                  "ece": ece_score(pt, ysev_s[te_s])}
        # relation attention mass (explainability)
        model(X_all[te_s[:2048]], e_all["acc_rr"][te_s[:2048]], e_all["acc_ct"][te_s[:2048]],
              e_all["acc_tk"][te_s[:2048]], e_all["acc_wx"][te_s[:2048]],
              add_ctx(model.emb_ct, e_all["acc_ct"][te_s[:2048]], nbr) if (use_graph and use_ctx)
              else torch.zeros(2048, 32)) if use_graph else None
        n_rel = 5 if use_ctx else 4
        rel_names = ["operated_by_RR", "occurs_in_County", "has_track", "under_weather",
                     "county_kNN_ctx"][:n_rel]
        if use_graph:
            res["relation_attention_mean"] = {r: float(v) for r, v in
                                              zip(rel_names, model._last_w.mean(dim=0).tolist())}
        # counterfactual: track upgrade to class 4 for low-class test incidents
        tk_labels = [str(x) for x in g["tk_labels"].tolist()]
        if "4" in tk_labels:
            raw_tk = feats["TRKCLAS"].astype(str).str.strip().to_numpy()[ite]
            low_m = np.isin(raw_tk, ["1", "2", "3"])
            if low_m.sum() > 50:
                s_all = te_s[low_m]
                base_p = torch.softmax(forward_idx(s_all)[0], dim=1)[:, 0].numpy()
                e_mod = {k: v.clone() for k, v in e_all.items()}
                e_mod["acc_tk"] = e_mod["acc_tk"].clone()
                e_mod["acc_tk"][torch.from_numpy(s_all).long()] = tk_labels.index("4")
                ctx2 = add_ctx(model.emb_ct, e_mod["acc_ct"][s_all], nbr) if (use_graph and use_ctx) \
                    else torch.zeros(int(low_m.sum()), 32)
                mod_p = torch.softmax(model(X_all[s_all], e_mod["acc_rr"][s_all],
                                            e_mod["acc_ct"][s_all], e_mod["acc_tk"][s_all],
                                            e_mod["acc_wx"][s_all], ctx2)[0], dim=1)[:, 0].numpy()
                res["counterfactual_track_upgrade_to_4"] = {
                    "n": int(low_m.sum()),
                    "mean_P_High_before": float(base_p.mean()),
                    "mean_P_High_after": float(mod_p.mean()),
                    "mean_delta": float((mod_p - base_p).mean()),
                }
    (PROCESSED / f"gnn_results_{a.variant}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "relation_attention_mean"}, indent=2))
    print("relation_attention:", res.get("relation_attention_mean"))
    print(f"Wrote processed/gnn_results_{a.variant}.json")
    if a.variant == "full":
        with torch.no_grad():
            lsv, _ = forward_idx(va_s)
            lst, _ = forward_idx(te_s)
        np.savez_compressed(
            PROCESSED / "gnn_sev_proba.npz",
            val=torch.softmax(lsv, 1).numpy(), test=torch.softmax(lst, 1).numpy(),
            yval=ysev_s[va_s], ytest=ysev_s[te_s])


if __name__ == "__main__":
    main()
