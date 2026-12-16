"""Text-fused hetero-GNN for post-accident diagnosis (dense LSA + tabular + entities).

Primary: CAUSE_GROUP (5-class). Aux: derail-vs-rest + track-cause-vs-rest (binary).
Inputs: LSA-256 narratives + antecedent tabular + RR/county/track/weather embeddings
  + county-kNN context. Cause is a TARGET here, never an input.
Variants: --variant full | no_graph. Temporal splits. Saves gnn_diag_<variant>.json.
Run: python src/gnn_diagnosis.py --variant full
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, ".")
from src.baselines import auprc_ovr, build_X
from src.config import PROCESSED, RANDOM_STATE
from src.gnn_model import (HeteroGNN, add_ctx, county_context_matrix, ece_score,
                           fit_temp)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

CAUSE_CLASSES = ["E", "H", "M", "S", "T"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=["full", "no_graph"])
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    use_graph = a.variant == "full"

    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc = StandardScaler().fit(Z[itr])
    Zt, Zv, Ze = sc.transform(Z[itr]), sc.transform(Z[iva]), sc.transform(Z[ite])
    Xtr = np.hstack([Xt, Zt]).astype(np.float32)
    Xva = np.hstack([Xv, Zv]).astype(np.float32)
    Xte = np.hstack([Xe, Ze]).astype(np.float32)
    print("fused dim:", Xtr.shape[1])

    yc_all = labels["CAUSE_GROUP"].astype(str).to_numpy()
    keep = (yc_all != "Unknown")
    print(f"dropped {(~keep).sum()} Unknown rows")
    order = np.concatenate([itr[keep[itr]], iva[keep[iva]], ite[keep[ite]]])
    n_tr, n_va = int(keep[itr].sum()), int(keep[iva].sum())
    tr_s = np.arange(n_tr)
    va_s = np.arange(n_tr, n_tr + n_va)
    te_s = np.arange(n_tr + n_va, len(order))
    cmap = {c: i for i, c in enumerate(CAUSE_CLASSES)}
    ycause = np.array([cmap[v] for v in yc_all[order]])
    yder = (labels["TYPE_NORM"].astype(str).to_numpy()[order] == "1").astype(np.float32)
    ytrk = (yc_all[order] == "T").astype(np.float32)

    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    tids = {k: torch.from_numpy(g[k]).long()[order] for k in
            ["acc_rr", "acc_ct", "acc_tk", "acc_wx"]}
    e_all = {k: v for k, v in tids.items()}
    nbr = county_context_matrix(g, int(g["n_ct"]))
    X_all = torch.from_numpy(np.vstack([Xtr, Xva, Xte])).float()

    model = HeteroGNN(Xtr.shape[1], int(g["n_rr"]), int(g["n_ct"]),
                      int(g["n_tk"]), int(g["n_wx"]), use_graph=use_graph)
    # rewire heads: primary cause(5) + 2 binary aux -> reuse head_sev as cause head
    # (both 5-class? no: sev head is 3-class). Replace heads:
    model.head_sev = nn.Linear(128, 5)
    model.head_bin = nn.Linear(128, 2)  # derail logit, track logit
    w_c = torch.from_numpy((1.0 / np.bincount(ycause[tr_s], minlength=5)).astype(np.float32))
    ce = nn.CrossEntropyLoss(weight=w_c / w_c.sum() * 5)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def fwd(s):
        ctx = add_ctx(model.emb_ct, e_all["acc_ct"][s], nbr) if use_graph \
            else torch.zeros(len(s), 32)
        h = model.fuse(torch.cat([model.tab(X_all[s]),
                                  torch.zeros_like(model.tab(X_all[s])) if not use_graph
                                  else (lambda H, w: (w.unsqueeze(-1) * H).sum(1))(
                                      torch.stack([model.proj(model.emb_rr(e_all["acc_rr"][s])),
                                                   model.proj(model.emb_ct(e_all["acc_ct"][s])),
                                                   model.proj(model.emb_tk(e_all["acc_tk"][s])),
                                                   model.proj(model.emb_wx(e_all["acc_wx"][s])),
                                                   model.proj(ctx)], dim=1),
                                      torch.softmax(model.attn(torch.stack(
                                          [model.proj(model.emb_rr(e_all["acc_rr"][s])),
                                           model.proj(model.emb_ct(e_all["acc_ct"][s])),
                                           model.proj(model.emb_tk(e_all["acc_tk"][s])),
                                           model.proj(model.emb_wx(e_all["acc_wx"][s])),
                                           model.proj(ctx)], dim=1)).squeeze(-1), dim=1))], dim=1))
        return model.head_sev(h), model.head_bin(h)

    loader = DataLoader(TensorDataset(torch.from_numpy(tr_s)), batch_size=1024, shuffle=True)
    best_f1, best_state, patience = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for (b,) in loader:
            b = b.numpy()
            opt.zero_grad()
            lc, lb = fwd(b)
            loss = ce(lc, torch.from_numpy(ycause[b]).long()) + 0.3 * (
                bce(lb[:, 0], torch.from_numpy(yder[b])) +
                bce(lb[:, 1], torch.from_numpy(ytrk[b]))) / 2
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
        if patience >= 6:
            break
    model.load_state_dict(best_state)
    model.eval()
    res = {"variant": a.variant, "features": "tab186+lsa256+entities",
           "epochs_run": ep + 1}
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
    (PROCESSED / f"gnn_diag_{a.variant}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
