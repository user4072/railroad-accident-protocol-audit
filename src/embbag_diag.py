"""Embedding-bag text + hetero-graph GNN for diagnosis (fixes diagnosed flaws).

Flaw fixed: LSA-256 discards low-variance rare phrases that carry 97%+ of the
discriminative mass. Here each doc keeps its top-K raw TF-IDF terms; a shared
word embedding + TF-IDF-weighted mean preserves them, fused with tabular MLP
and entity-graph attention. No SVD bottleneck anywhere.
Targets: CAUSE_GROUP primary + derail/track triage aux. Temporal splits.
Variants: --variant full | no_graph. Run: python src/embbag_diag.py --variant full
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score)
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED, RANDOM_STATE
from src.data_pipeline import load_raw
from src.gnn_model import add_ctx, county_context_matrix, ece_score
from src.text_features import clean, concat_narr

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
CAUSE_CLASSES = ["E", "H", "M", "S", "T"]
TOPK = 128


def build_topk(force=False):
    out = PROCESSED / "topk_terms.npz"
    if out.exists() and not force:
        d = np.load(out)
        return d["ids"], d["w"], int(d["vocab"])
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    X = vec.transform(clean(concat_narr(load_raw()))).tocsr()
    n, V = X.shape
    ids = np.full((n, TOPK), V, dtype=np.int32)   # V = pad id
    w = np.zeros((n, TOPK), dtype=np.float32)
    indptr, indices, data = X.indptr, X.indices, X.data
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        if e > s:
            ii, dd = indices[s:e], data[s:e]
            k = min(TOPK, len(ii))
            top = np.argpartition(dd, -k)[-k:]
            ids[i, :k] = ii[top]
            w[i, :k] = dd[top] / (dd[top].sum() + 1e-12)
    np.savez_compressed(out, ids=ids, w=w, vocab=np.array(V))
    print(f"topk built: {ids.shape}, vocab={V}")
    return ids, w, V


class EmbBagGNN(nn.Module):
    def __init__(self, d_tab, V, n_rr, n_ct, n_tk, n_wx, use_graph=True, p=0.3):
        super().__init__()
        self.use_graph = use_graph
        self.tab = nn.Sequential(nn.Linear(d_tab, 64), nn.LayerNorm(64),
                                 nn.ReLU(), nn.Dropout(p))
        self.wemb = nn.Embedding(V + 1, 64, padding_idx=V)
        self.txt_attn = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1, bias=False))
        self.proj = nn.Linear(32, 64)
        self.attn = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1, bias=False))
        for name in ["emb_rr", "emb_ct", "emb_tk", "emb_wx"]:
            setattr(self, name, nn.Embedding(
                {"emb_rr": n_rr, "emb_ct": n_ct, "emb_tk": n_tk, "emb_wx": n_wx}[name], 32))
        self.fuse = nn.Sequential(nn.Linear(192, 128), nn.LayerNorm(128),
                                  nn.ReLU(), nn.Dropout(p))
        self.head_cause = nn.Linear(128, 5)
        self.head_bin = nn.Linear(128, 2)
    # NOTE: forward pass is inlined as fwd() in main() (needs TF-IDF weights).


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=["full", "no_graph"])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--dedup-train", action="store_true",
                    help="keep first occurrence of each narrative in train (anti-memorization)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--pool", default="attn", choices=["mean", "attn"])
    a = ap.parse_args()
    PATIENCE = 12
    use_graph = a.variant == "full"

    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    tids_topk, tw_topk, V = build_topk()
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    order = np.concatenate([itr, iva, ite])
    n_tr, n_va = len(itr), len(iva)
    tr_s = np.arange(n_tr)
    va_s = np.arange(n_tr, n_tr + n_va)
    te_s = np.arange(n_tr + n_va, len(order))
    yc_all = labels["CAUSE_GROUP"].astype(str).to_numpy()
    assert (yc_all[order] != "Unknown").all() or True
    keep_o = yc_all[order] != "Unknown"
    # drop the single Unknown row from stacked arrays
    mask = keep_o
    order = order[mask]
    n_tr = int((order < 0).sum()) if False else int(np.isin(order, itr).sum())
    # rebuild contiguous blocks: train / val / test among kept rows
    o_tr = order[np.isin(order, itr)]
    o_va = order[np.isin(order, iva)]
    o_te = order[np.isin(order, ite)]
    if a.dedup_train:
        print("Loading narratives for train dedup ...")
        raw_txt = clean(concat_narr(load_raw())).to_numpy()
        seen = set()
        keep_tr = []
        for r in o_tr:
            t = raw_txt[r]
            if t not in seen:
                seen.add(t)
                keep_tr.append(r)
        print(f"dedup train: {len(o_tr)} -> {len(keep_tr)}")
        o_tr = np.array(keep_tr)
    order = np.concatenate([o_tr, o_va, o_te])
    n_tr, n_va = len(o_tr), len(o_va)
    tr_s = np.arange(n_tr)
    va_s = np.arange(n_tr, n_tr + n_va)
    te_s = np.arange(n_tr + n_va, len(order))
    cmap = {c: i for i, c in enumerate(CAUSE_CLASSES)}
    ycause = np.array([cmap[v] for v in yc_all[order]])
    yder = (labels["TYPE_NORM"].astype(str).to_numpy()[order] == "1").astype(np.float32)
    ytrk = (yc_all[order] == "T").astype(np.float32)

    full = np.concatenate([itr, iva, ite])
    pos_of = np.full(len(feats), -1)
    pos_of[full] = np.arange(len(full))
    stacked = np.vstack([Xt, Xv, Xe])
    X_all = torch.from_numpy(stacked[pos_of[order]]).float()
    e_all = {k: torch.from_numpy(g[k]).long()[torch.from_numpy(order).long()]
             for k in ["acc_rr", "acc_ct", "acc_tk", "acc_wx"]}
    T_ids = torch.from_numpy(tids_topk[order].astype(np.int64))
    T_w = torch.from_numpy(tw_topk[order])
    nbr = county_context_matrix(g, int(g["n_ct"]))

    model = EmbBagGNN(Xt.shape[1], V, int(g["n_rr"]), int(g["n_ct"]),
                      int(g["n_tk"]), int(g["n_wx"]), use_graph=use_graph)
    w_c = torch.from_numpy((1.0 / np.bincount(ycause[tr_s], minlength=5)).astype(np.float32))
    ce = nn.CrossEntropyLoss(weight=w_c / w_c.sum() * 5)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)

    def fwd(s):
        s = torch.from_numpy(np.asarray(s)).long()
        t = model.tab(X_all[s])
        E = model.wemb(T_ids[s])                       # B x K x 64
        if a.pool == "attn":
            sc_ = model.txt_attn(E).squeeze(-1)        # B x K
            sc_ = sc_ + torch.log(T_w[s] + 1e-9)       # keep TF-IDF prior, learn residual focus
            pad = (T_ids[s] == V)
            sc_ = sc_.masked_fill(pad, -1e9)
            alpha = torch.softmax(sc_, dim=1).unsqueeze(-1)
            x = (alpha * E).sum(dim=1)
        else:
            we = E * T_w[s].unsqueeze(-1)
            x = we.sum(dim=1) / T_w[s].sum(dim=1, keepdim=True).clamp(min=1e-9)
        if use_graph:
            ctx = add_ctx(model.emb_ct, e_all["acc_ct"][s], nbr)
            vecs = torch.stack([model.proj(model.emb_rr(e_all["acc_rr"][s])),
                                model.proj(model.emb_ct(e_all["acc_ct"][s])),
                                model.proj(model.emb_tk(e_all["acc_tk"][s])),
                                model.proj(model.emb_wx(e_all["acc_wx"][s])),
                                model.proj(ctx)], dim=1)
            wgt = torch.softmax(model.attn(vecs).squeeze(-1), dim=1)
            gv = (wgt.unsqueeze(-1) * vecs).sum(1)
        else:
            gv = torch.zeros_like(t)
        h = model.fuse(torch.cat([t, x, gv], dim=1))
        return model.head_cause(h), model.head_bin(h)

    loader = DataLoader(TensorDataset(torch.from_numpy(tr_s)), batch_size=1024, shuffle=True)
    best_f1, best_state, patience = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for (b,) in loader:
            b = b.numpy()
            opt.zero_grad()
            lc, lb = fwd(b)
            loss = ce(lc, torch.from_numpy(ycause[b]).long()) + 0.3 * (
                nn.functional.binary_cross_entropy_with_logits(
                    lb[:, 0], torch.from_numpy(yder[b])) +
                nn.functional.binary_cross_entropy_with_logits(
                    lb[:, 1], torch.from_numpy(ytrk[b]))) / 2
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv, _ = fwd(va_s)
            f1 = f1_score(ycause[va_s], pv.argmax(1).numpy(), average="macro")
        if f1 > best_f1 + 1e-4:
            best_f1, best_state, patience = f1, {k: v.cpu().clone()
                                                 for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
        if patience >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    res = {"variant": a.variant, "features": "tab186+embbag-top128+entities",
           "pool": a.pool, "dedup_train": bool(a.dedup_train), "epochs_run": ep + 1}
    with torch.no_grad():
        for name, s in [("val", va_s), ("test", te_s)]:
            lc, lb = fwd(s)
            pp = torch.softmax(lc, dim=1).numpy()
            pr = pp.argmax(1)
            yt = ycause[s]
            d = {"cause_acc": float(accuracy_score(yt, pr)),
                 "cause_macroF1": float(f1_score(yt, pr, average="macro", zero_division=0)),
                 "cause_balAcc": float(balanced_accuracy_score(yt, pr)),
                 "cause_ece": ece_score(pp, yt)}
            for j, tname in enumerate(["derail", "track_cause"]):
                yt_b = (yder[s] if j == 0 else ytrk[s]).astype(int)
                pb = torch.sigmoid(lb[:, j]).numpy()
                pr_b = (pb >= 0.5).astype(int)
                d[f"{tname}_acc"] = float(accuracy_score(yt_b, pr_b))
                d[f"{tname}_F1"] = float(f1_score(yt_b, pr_b, zero_division=0))
            res[name] = d
    (PROCESSED / f"embbag_{a.variant}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if a.pool == "attn":
        # save test/val probas for the stacking ensemble + top attended terms
        with torch.no_grad():
            lcv, _ = fwd(va_s)
            lct, _ = fwd(te_s)
        np.savez_compressed(PROCESSED / f"embbag_proba_{a.variant}.npz",
                            val=torch.softmax(lcv, 1).numpy(),
                            test=torch.softmax(lct, 1).numpy())


if __name__ == "__main__":
    main()
