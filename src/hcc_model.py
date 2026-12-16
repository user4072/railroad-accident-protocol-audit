"""HCC stage 2: taxonomy-aware hierarchical model.

Trunk (proven): tab MLP + TF-IDF-top128 emb-bag with attention + entity-graph attention.
Heads: group softmax(5) + five group-conditional code softmaxes (head codes only,
>=5 train cases) + cosine-prototype tail scorer (LSA-256, temp-scaled, val-fit).
Loss: CE_group + CE_code|true-group + mu * consistency-hinge.
Eval: top-1/top-3 overall/head/tail/zero-shot, violation rate, abstention curve.
Run: python src/hcc_model.py  (needs hcc_labels.npz, topk_terms.npz, text_lsa.npz)
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED, RANDOM_STATE
from src.embbag_diag import EmbBagGNN, build_topk
from src.gnn_model import add_ctx, county_context_matrix

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
GROUPS = ["E", "H", "M", "S", "T"]
MU = 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--mu", type=float, default=0.2)
    ap.add_argument("--cond-w", type=float, default=0.2)
    ap.add_argument("--two-phase", action="store_true",
                    help="phase1: trunk+group only; phase2: frozen trunk, code heads only")
    ap.add_argument("--debug", action="store_true")
    A = ap.parse_args()
    lab = np.load(PROCESSED / "hcc_labels.npz", allow_pickle=True)
    codes = [str(c) for c in lab["codes"].tolist()]
    counts = lab["counts"]
    ytr, yva, yte = lab["ytr"], lab["yva"], lab["yte"]
    itrF, ivaF, iteF = lab["itrF"], lab["ivaF"], lab["iteF"]
    filt = lab["filt_rows"]
    code_group = json.loads((PROCESSED / "hcc_code_group.json").read_text())
    head = counts >= 5
    head_id = {c: i for i, c in enumerate([c for c in codes if counts[codes.index(c)] >= 5])}
    # per-group head-code global ids
    g_head = {gr: [codes.index(c) for c in codes if code_group[c] == gr and counts[codes.index(c)] >= 5]
              for gr in GROUPS}
    g_tail = {gr: [codes.index(c) for c in codes if code_group[c] == gr and counts[codes.index(c)] < 5]
              for gr in GROUPS}
    print("head codes/group:", {gr: len(v) for gr, v in g_head.items()},
          "tail codes/group:", {gr: len(v) for gr, v in g_tail.items()})

    feats = pd.read_parquet(PROCESSED / "features.parquet")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]), np.array(sp["test_idx"]))
    # filtered frame rows for splits:
    pos_of = np.full(len(feats), -1)
    pos_of[filt] = np.arange(len(filt))
    ftr = pos_of[itr]
    fva = pos_of[iva]
    fte = pos_of[ite]
    Xf, Xv_, Xe_ = build_X(feats.iloc[filt].reset_index(drop=True),
                           np.arange(len(ftr)), np.arange(len(ftr), len(ftr) + len(fva)),
                           np.arange(len(ftr) + len(fva), len(filt)))
    # reorder stacked to [train][val][test] blocks
    full = np.concatenate([ftr, fva, fte])
    order_in_filt = np.concatenate([np.flatnonzero(np.isin(np.arange(len(filt)), ftr)),
                                    np.flatnonzero(np.isin(np.arange(len(filt)), fva)),
                                    np.flatnonzero(np.isin(np.arange(len(filt)), fte))])
    n_tr, n_va = len(ftr), len(fva)
    tr_s = np.arange(n_tr)
    va_s = np.arange(n_tr, n_tr + n_va)
    te_s = np.arange(n_tr + n_va, len(filt))
    X_all = torch.from_numpy(np.vstack([Xf, Xv_, Xe_])[order_in_filt]).float()
    # ytr/yva/yte are ALREADY in [train][val][test] block order (itrF/ivaF/iteF ascending);
    # do NOT re-index (order_in_filt holds filt-frame positions for Zn/T_ids/e_all only).
    y_all = np.concatenate([ytr, yva, yte])
    g_all = np.array([code_group[codes[t]] if t >= 0 else "?" for t in y_all])
    gmap = {gr: i for i, gr in enumerate(GROUPS)}
    yg_all = np.array([gmap.get(x, -1) for x in g_all])

    tids_topk, tw_topk, V = build_topk()
    T_ids = torch.from_numpy(tids_topk[filt][order_in_filt].astype(np.int64))
    T_w = torch.from_numpy(tw_topk[filt][order_in_filt])
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    e_all = {k: torch.from_numpy(g[k]).long()[torch.from_numpy(filt[order_in_filt]).long()]
             for k in ["acc_rr", "acc_ct", "acc_tk", "acc_wx"]}
    nbr = county_context_matrix(g, int(g["n_ct"]))

    model = EmbBagGNN(X_all.shape[1], V, int(g["n_rr"]), int(g["n_ct"]),
                      int(g["n_tk"]), int(g["n_wx"]), use_graph=True)
    model.head_cause = nn.Linear(128, 5)          # group head
    model.head_bin = nn.Identity()
    # flat lexical anchor: 344-way sparse logreg (train-fit) scores -> 64-dim projection.
    # Gives conditional heads the full lexical signal flat models enjoy; hierarchy adds
    # group conditioning + tail prototypes + consistency on top.
    import joblib
    from sklearn.linear_model import LogisticRegression as LR
    from src.text_features import clean as _clean, concat_narr as _concat
    from src.data_pipeline import load_raw as _load_raw
    _vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    _raw = _load_raw()
    _Xsp = _vec.transform(_clean(_concat(_raw)))
    _Xsp_f = _Xsp[filt]
    _flat = LR(C=1.0, max_iter=1000)
    _flat.fit(_Xsp_f[ftr], y_all[tr_s])
    _logp = np.log(np.clip(_flat.predict_proba(_Xsp_f), 1e-12, 1))
    _mu, _sd = _logp[order_in_filt[tr_s]].mean(0), _logp[order_in_filt[tr_s]].std(0) + 1e-6
    _Zf = torch.from_numpy(((_logp - _mu) / _sd).astype(np.float32)[order_in_filt])
    model.proj_flat = nn.Linear(len(codes), 64)
    model.fuse = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128),
                               nn.ReLU(), nn.Dropout(0.3))
    code_heads = nn.ModuleDict({gr: nn.Sequential(
        nn.Linear(128 + len(g_head[gr]), 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, len(g_head[gr]))) for gr in GROUPS})
    # standardized flat group-slice log-proba, stacked-block ordered (residual input)
    _flat_grp = {}
    for _gr in GROUPS:
        _Lg = _logp[:, g_head[_gr]]
        _m = _Lg[order_in_filt[tr_s]].mean(0)
        _s = _Lg[order_in_filt[tr_s]].std(0) + 1e-6
        _flat_grp[_gr] = torch.from_numpy(((_Lg - _m) / _s).astype(np.float32)[order_in_filt])

    def cond_logits(gr, h, s):
        return code_heads[gr](torch.cat([h, _flat_grp[gr][s]], 1))
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(list(model.parameters()) + list(code_heads.parameters()),
                           lr=A.lr, weight_decay=1e-4)

    def trunk(s):
        s = torch.from_numpy(np.asarray(s)).long()
        t = model.tab(X_all[s])
        E = model.wemb(T_ids[s])
        sc_ = model.txt_attn(E).squeeze(-1) + torch.log(T_w[s] + 1e-9)
        sc_ = sc_.masked_fill(T_ids[s] == V, -1e9)
        x = (torch.softmax(sc_, 1).unsqueeze(-1) * E).sum(1)
        ctx = add_ctx(model.emb_ct, e_all["acc_ct"][s], nbr)
        vecs = torch.stack([model.proj(model.emb_rr(e_all["acc_rr"][s])),
                            model.proj(model.emb_ct(e_all["acc_ct"][s])),
                            model.proj(model.emb_tk(e_all["acc_tk"][s])),
                            model.proj(model.emb_wx(e_all["acc_wx"][s])),
                            model.proj(ctx)], 1)
        wgt = torch.softmax(model.attn(vecs).squeeze(-1), 1)
        gv = (wgt.unsqueeze(-1) * vecs).sum(1)
        fl = torch.relu(model.proj_flat(_Zf[s]))
        return model.fuse(torch.cat([t, x, gv, fl], 1))

    # map stacked rows -> head-local targets per group
    loc_of = np.full(len(codes), -1)
    for gr in GROUPS:
        for li, gid in enumerate(g_head[gr]):
            loc_of[gid] = li
    yloc = loc_of[np.clip(y_all, 0, len(codes) - 1)]
    is_head = head[np.clip(y_all, 0, len(codes) - 1)] & (y_all >= 0)

    loader = DataLoader(TensorDataset(torch.from_numpy(tr_s)), batch_size=1024, shuffle=True)

    def val_scores():
        model.eval()
        code_heads.eval()
        with torch.no_grad():
            _sv = va_s[y_all[va_s] >= 0]
            _hv = trunk(_sv)
            _lg = model.head_cause(_hv)
            gacc = float(accuracy_score(yg_all[_sv], _lg.argmax(1).numpy()))
            _Pg = torch.softmax(_lg, 1).numpy()
            _P = np.zeros((len(_sv), len(codes)))
            for _gi, _gr in enumerate(GROUPS):
                if len(g_head[_gr]):
                    _P[:, g_head[_gr]] = _Pg[:, _gi:_gi + 1] * torch.softmax(
                        cond_logits(_gr, _hv, torch.from_numpy(_sv).long()), 1).numpy()
            return gacc, float(accuracy_score(y_all[_sv], _P.argmax(1)))

    def train_loop(n_epochs, phase, patience):
        best, best_state, pat, ep = -1, None, 0, -1
        for ep in range(n_epochs):
            model.train()
            code_heads.train()
            if phase == 2:
                model.eval()  # frozen trunk: dropout/BN-free forward, heads train
            ep_loss, ep_n = 0.0, 0
            for (b,) in loader:
                b = b.numpy()
                kb = b[y_all[b] >= 0]
                if len(kb) == 0:
                    continue
                opt.zero_grad()
                h = trunk(kb)
                lg = model.head_cause(h)
                if phase == 1:
                    loss = ce(lg, torch.from_numpy(yg_all[kb]).long())
                else:
                    loss = ce(lg, torch.from_numpy(yg_all[kb]).long())
                    hb_mask = is_head[kb]
                    h_hb = h[torch.from_numpy(hb_mask)]
                    yg_hb = yg_all[kb][hb_mask]
                    yloc_hb = yloc[kb][hb_mask]
                    if h_hb.shape[0]:
                        hb_idx = torch.from_numpy(kb[hb_mask]).long()
                        for gr in GROUPS:
                            m = (yg_hb == gmap[gr])
                            if m.sum():
                                loss = loss + A.cond_w * ce(
                                    cond_logits(gr, h_hb[m], hb_idx[m]),
                                    torch.from_numpy(yloc_hb[m]).long()) / len(GROUPS)
                    if h_hb.shape[0] and A.mu > 0:
                        hg = h_hb
                        lgs = model.head_cause(hg)
                        logpg = torch.log_softmax(lgs, 1)
                        tg = torch.from_numpy(yg_hb).long()
                        hb_t = torch.from_numpy(kb[hb_mask]).long()
                        group_logits = {gr: cond_logits(gr, hg, hb_t) for gr in GROUPS}
                        logp_cond = {gr: torch.log_softmax(group_logits[gr], 1)
                                     for gr in GROUPS}
                        lp_true = logpg[torch.arange(hg.shape[0]), tg] + torch.stack([
                            logp_cond[GROUPS[int(tg[i])]][i, int(yloc_hb[i])]
                            for i in range(hg.shape[0])])
                        worst = torch.full((hg.shape[0],), -1e18)
                        for gi, gr in enumerate(GROUPS):
                            m = (tg == gi)
                            if m.sum():
                                other_best, _ = torch.stack(
                                    [logpg[:, gj] + logp_cond[go].max(1).values
                                     for gj, go in enumerate(GROUPS) if go != gr], 1).max(1)
                                worst[m] = other_best[m]
                        loss = loss + A.mu * torch.relu(worst - lp_true + 1.0).mean()
                loss.backward()
                opt.step()
                ep_loss += float(loss.detach())
                ep_n += 1
            gacc, htop1 = val_scores()
            met = gacc if phase == 1 else htop1
            if A.debug or ep % 5 == 0 or pat == 0:
                print(f"ph{phase} ep {ep}: loss={ep_loss / max(ep_n, 1):.3f} "
                      f"val_group={gacc:.3f} val_head={htop1:.3f} best={best:.3f}", flush=True)
            if met > best + 1e-4:
                best, best_state, pat = met, (
                    {k: v.cpu().clone() for k, v in model.state_dict().items()},
                    {k: v.cpu().clone() for k, v in code_heads.state_dict().items()}), 0
            else:
                pat += 1
            if pat >= patience:
                break
        model.load_state_dict(best_state[0])
        code_heads.load_state_dict(best_state[1])
        return best, ep

    if A.two_phase:
        print("== phase 1: trunk + group head ==")
        _, ep1 = train_loop(60, phase=1, patience=8)
        for p in model.parameters():
            p.requires_grad = False
        opt = torch.optim.Adam(code_heads.parameters(), lr=A.lr, weight_decay=1e-4)
        print("== phase 2: frozen trunk, code heads ==")
        _, ep2 = train_loop(A.epochs, phase=2, patience=12)
        last_ep = ep2
    else:
        _, last_ep = train_loop(A.epochs, phase=0, patience=12)
    _ = opt
    model.eval()
    code_heads.eval()
    _best_placeholder = None
    torch.save({"model": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                "heads": {k: v.cpu().clone() for k, v in code_heads.state_dict().items()}},
               PROCESSED / "hcc_weights.pt")

    # per-group head/tail mass priors from TRAIN (tail rows are ~1-2%: without this,
    # sharp prototype softmax steals argmax from diffuse head distributions)
    ytr_groups = np.array([code_group[codes[t]] for t in ytr])
    is_tail_code = (counts < 5)
    tail_prior = {}
    for gr in GROUPS:
        m = (ytr_groups == gr)
        tail_prior[gr] = float(is_tail_code[ytr[m]].mean()) if m.sum() else 0.0
    print("tail mass priors:", {gr: round(v, 4) for gr, v in tail_prior.items()})
    # prototypes (LSA, train head+tail rows)
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"][filt]
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    proto = {}
    for gid in range(len(codes)):
        m = (ytr == gid)
        if m.sum():
            v = Zn[itrF[m]].mean(0)
            proto[gid] = v / (np.linalg.norm(v) + 1e-12)
    # fit prototype temperature on val tail rows
    va_seen = va_s[y_all[va_s] >= 0]
    va_tail = va_seen[[t for t in range(len(va_seen))]]
    best_T, best_t1 = 1.0, -1
    Zn_te = Zn
    for T in [0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.0]:
        ok = 0
        tot = 0
        for idx_pos, s in enumerate(va_s):
            t = y_all[s]
            if t < 0 or not (counts[t] < 5):
                continue
            gr = code_group[codes[t]]
            cands = g_tail[gr]
            sims = np.array([Zn[order_in_filt[s]] @ proto[c] for c in cands]) / T
            tot += 1
            if cands[int(np.argmax(sims))] == t:
                ok += 1
        if tot and ok / tot > best_t1:
            best_t1, best_T = ok / tot, T
    print(f"proto temp={best_T} val-tail top1={best_t1:.3f}")

    def full_dist(s_list):
        """344-dim P(code) for stacked rows: group * conditional (head NN / tail proto)."""
        with torch.no_grad():
            h = trunk(np.asarray(s_list))
            Pg = torch.softmax(model.head_cause(h), 1).numpy()
            P = np.zeros((len(s_list), len(codes)))
            for gi, gr in enumerate(GROUPS):
                _s = torch.from_numpy(np.asarray(s_list)).long()
                if len(g_head[gr]):
                    Pc = torch.softmax(cond_logits(gr, h, _s), 1).numpy()
                    P[:, g_head[gr]] = Pg[:, gi:gi + 1] * Pc * (1.0 - tail_prior[gr])
                if len(g_tail[gr]):
                    S = np.array([[Zn[order_in_filt[s]] @ proto[c] for c in g_tail[gr]]
                                   for s in s_list]) / best_T
                    S = np.exp(S - S.max(1, keepdims=True))
                    S /= S.sum(1, keepdims=True)
                    P[:, g_tail[gr]] = Pg[:, gi:gi + 1] * S * tail_prior[gr]
            return P, Pg
    # flat anchor distribution (same train-fit logreg) for interpolation
    _Pflat_all = np.clip(_flat.predict_proba(_Xsp_f), 1e-12, 1)
    _Pflat_all = _Pflat_all / _Pflat_all.sum(1, keepdims=True)
    res = {"epochs_run": last_ep + 1, "two_phase": bool(A.two_phase),
           "proto_temp": best_T, "n_codes": len(codes)}
    # fit interpolation weight alpha on VAL (hierarchical <-> flat), apply to test
    _sv_all, _st_all = va_s[y_all[va_s] >= 0], te_s[y_all[te_s] >= 0]
    _Pv, _ = full_dist(_sv_all)
    _Pt, _ = full_dist(_st_all)
    _Fv = _Pflat_all[order_in_filt[np.asarray(_sv_all)]]
    _Ft = _Pflat_all[order_in_filt[np.asarray(_st_all)]]
    _yv, _yt = y_all[_sv_all], y_all[_st_all]
    best_a, best_a_acc = 0.0, -1.0
    for _a in [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]:
        _acc = float(np.mean((_a * _Pv + (1 - _a) * _Fv).argmax(1) == _yv))
        if _acc > best_a_acc:
            best_a_acc, best_a = _acc, _a
    res["interp_alpha_hier"] = best_a
    print(f"interp alpha={best_a} (val top1={best_a_acc:.3f})")
    for name, s, Pb, Fb, yb in [("val", _sv_all, _Pv, _Fv, _yv),
                                ("test", _st_all, _Pt, _Ft, _yt)]:
        P = best_a * Pb + (1 - best_a) * Fb
        yt_s = yb
        seen_m = np.ones(len(yt_s), dtype=bool)
        pred = P.argmax(1)
        gtrue = np.array([code_group[codes[t]] for t in yt_s])
        gpred = np.array([code_group[codes[t]] for t in pred])
        # violation: group-head argmax != group of top code
        with torch.no_grad():
            gh = model.head_cause(trunk(np.asarray(s))).argmax(1).numpy()
        viol = float(np.mean([GROUPS[gh[i]] != code_group[codes[p]]
                              for i, p in enumerate(pred)]))
        head_m = head[yt_s]
        tail_m = ~head_m
        top3 = np.argpartition(P, -3, axis=1)[:, -3:]
        t3 = float(np.mean([yt_s[i] in top3[i] for i in range(len(yt_s))]))
        # group-conditional tail recall: rank true tail code within TRUE group by P
        # (Pg constant within group -> equals conditional order); plus tail-only
        # ranking (among group-tail cands = prototype order) for the coder workflow
        tail_cond_r3, tail_only_r1, tail_only_r3 = None, None, None
        if tail_m.sum():
            rr, oo1, oo3 = [], [], []
            for i in np.flatnonzero(tail_m):
                gr = code_group[codes[yt_s[i]]]
                gcols = g_head[gr] + g_tail[gr]
                o = np.argsort(P[i, gcols])[::-1]
                r = int(np.where(np.array(gcols)[o] == yt_s[i])[0][0]) \
                    if yt_s[i] in gcols else 999
                rr.append(r)
                tc = g_tail[gr]
                o2 = np.argsort(P[i, tc])[::-1]
                r2 = int(np.where(np.array(tc)[o2] == yt_s[i])[0][0]) \
                    if yt_s[i] in tc else 999
                oo1.append(r2 == 0)
                oo3.append(r2 < 3)
            tail_cond_r3 = float(np.mean([r < 3 for r in rr]))
            tail_only_r1 = float(np.mean(oo1))
            tail_only_r3 = float(np.mean(oo3))
        d = {"n": int(len(yt_s)), "n_zeroshot": int((y_all[s] < 0).sum()),
             "top1": float(accuracy_score(yt_s, pred)), "top3": t3,
             "violation_rate": viol,
             "tail_cond_recall3": tail_cond_r3,
             "tail_only_recall1": tail_only_r1, "tail_only_recall3": tail_only_r3,
             "head_top1": float(accuracy_score(yt_s[head_m], pred[head_m])) if head_m.sum() else None,
             "tail_top1": float(accuracy_score(yt_s[tail_m], pred[tail_m])) if tail_m.sum() else None,
             "tail_top3": float(np.mean([yt_s[tail_m][i] in top3[tail_m][i]
                                         for i in range(tail_m.sum())])) if tail_m.sum() else None}
        # abstention curve on max prob
        conf = P.max(1)
        curve = []
        for tau in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8]:
            m_ = conf >= tau
            if m_.sum():
                cf = float(np.mean([code_group[codes[pred[i]]] == gtrue[i]
                                    for i in np.flatnonzero(~m_)])) if (~m_).sum() else None
                curve.append({"tau": tau, "coverage": float(m_.mean()),
                              "acc_covered": float(accuracy_score(yt_s[m_], pred[m_])),
                              "group_acc_abstained": cf})
        d["abstention"] = curve
        res[name] = d
        print(name, {k: v for k, v in d.items() if k != "abstention"})
    (PROCESSED / "hcc_model.json").write_text(json.dumps(res, indent=2, default=str))
    print("Wrote processed/hcc_model.json")


if __name__ == "__main__":
    main()
