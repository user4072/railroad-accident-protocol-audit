"""HCC-temp: maximally-regularized hierarchical assembly (no neural code heads).

P(group) from HGB-fusion group model; P(code|group) = temperature-scaled flat-logreg
slice (per-group T fit on val head rows); tail via LSA prototypes; abstention curve.
Everything convex or val-fit -> generalizes like flat, keeps hierarchy benefits:
coherence (violation), tail recall, abstention. Honest ceiling for this design.
Run: python src/hcc_temp.py
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean as _clean, concat_narr as _concat

GROUPS = ["E", "H", "M", "S", "T"]


def main():
    lab = np.load(PROCESSED / "hcc_labels.npz", allow_pickle=True)
    codes = [str(c) for c in lab["codes"].tolist()]
    counts = lab["counts"]
    ytr, yva, yte = lab["ytr"], lab["yva"], lab["yte"]
    itrF, ivaF, iteF = lab["itrF"], lab["ivaF"], lab["iteF"]
    filt = lab["filt_rows"]
    code_group = json.loads((PROCESSED / "hcc_code_group.json").read_text())
    head = counts >= 5
    g_head = {gr: [codes.index(c) for c in codes
                   if code_group[c] == gr and counts[codes.index(c)] >= 5] for gr in GROUPS}
    g_tail = {gr: [codes.index(c) for c in codes
                   if code_group[c] == gr and counts[codes.index(c)] < 5] for gr in GROUPS}
    gmap = {gr: i for i, gr in enumerate(GROUPS)}
    ytr_g = np.array([gmap[code_group[codes[t]]] for t in ytr])
    yva_g = np.array([gmap[code_group[codes[t]]] if t >= 0 else -1 for t in yva])
    yte_g = np.array([gmap[code_group[codes[t]]] if t >= 0 else -1 for t in yte])

    feats = pd.read_parquet(PROCESSED / "features.parquet")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc = StandardScaler().fit(Z[itr])
    Ftr = np.hstack([Xt, sc.transform(Z[itr])])
    Fv = np.hstack([Xv, sc.transform(Z[iva])])
    Fte = np.hstack([Xe, sc.transform(Z[ite])])

    print("HGB group model ...")
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42)
    yc_tr = pd.read_csv(PROCESSED / "labels.csv")["CAUSE_GROUP"].astype(str).to_numpy()[itr]
    yc_va = pd.read_csv(PROCESSED / "labels.csv")["CAUSE_GROUP"].astype(str).to_numpy()[iva]
    yc_te = pd.read_csv(PROCESSED / "labels.csv")["CAUSE_GROUP"].astype(str).to_numpy()[ite]
    gtr = np.array([gmap[v] for v in yc_tr])
    hgb.fit(Ftr, gtr)
    # align HGB class order to GROUPS
    Pg_v = np.zeros((len(Fv), 5))
    Pg_t = np.zeros((len(Fte), 5))
    for j, c in enumerate(hgb.classes_):
        Pg_v[:, int(c)] = hgb.predict_proba(Fv)[:, j]
        Pg_t[:, int(c)] = hgb.predict_proba(Fte)[:, j]
    # restrict to seen-code rows (drop zero-shot to match hcc eval: yva/yte -1)
    va_m = (yva >= 0)
    te_m = (yte >= 0)
    Pg_v, Pg_t = Pg_v[va_m], Pg_t[te_m]
    yva_s, yte_s = yva[va_m], yte[te_m]
    yva_g, yte_g = yva_g[va_m], yte_g[te_m]

    print("flat 344 logreg ...")
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    Xsp = vec.transform(_clean(_concat(load_raw())))[filt]
    flat = LR(C=1.0, max_iter=1000).fit(Xsp[itrF], ytr)
    Pf_v = flat.predict_proba(Xsp[ivaF][va_m])
    Pf_t = flat.predict_proba(Xsp[iteF][te_m])

    # per-group temperature on conditional slices, fit on val head rows
    T = {}
    for gr in GROUPS:
        cols = g_head[gr]
        if not cols:
            T[gr] = 1.0
            continue
        L = np.log(np.clip(Pf_v[:, cols], 1e-12, 1))
        loc = {gid: li for li, gid in enumerate(cols)}
        m = np.array([t in cols for t in yva_s])
        yt_loc = np.array([loc[t] for t in yva_s[m]])
        best_T, best_a = 1.0, -1
        for t_ in [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]:
            S = np.exp(L[m] / t_)
            S /= S.sum(1, keepdims=True)
            a_ = float(np.mean(S.argmax(1) == yt_loc))
            if a_ > best_a:
                best_a, best_T = a_, t_
        T[gr] = best_T
    print("temps:", T)

    # prototypes (train LSA) + tail priors
    Zn = Z[filt] / (np.linalg.norm(Z[filt], axis=1, keepdims=True) + 1e-12)
    proto = {}
    for gid in range(len(codes)):
        m = (ytr == gid)
        if m.sum():
            v = Zn[itrF[m]].mean(0)
            proto[gid] = v / (np.linalg.norm(v) + 1e-12)
    ytr_groups = np.array([code_group[codes[t]] for t in ytr])
    tail_prior = {gr: float((counts < 5)[ytr[ytr_groups == gr]].mean()) for gr in GROUPS}
    best_pT, best_pt1 = 1.0, -1
    for t_ in [0.05, 0.1, 0.2, 0.35, 0.5, 0.8]:
        ok = tot = 0
        for i, s in enumerate(np.flatnonzero(va_m)):
            t = yva[va_m][i]
            if counts[t] >= 5:
                continue
            gr = code_group[codes[t]]
            sims = np.array([Zn[ivaF[s]] @ proto[c] for c in g_tail[gr]]) / t_
            tot += 1
            ok += (g_tail[gr][int(np.argmax(sims))] == t)
        if tot and ok / tot > best_pt1:
            best_pt1, best_pT = ok / tot, t_
    print(f"proto temp={best_pT} val-tail={best_pt1:.3f}")

    def assemble(Pg, Pf, rows_filt):
        P = np.zeros((len(Pg), len(codes)))
        for gi, gr in enumerate(GROUPS):
            if g_head[gr]:
                L = np.log(np.clip(Pf[:, g_head[gr]], 1e-12, 1)) / T[gr]
                L = np.exp(L - L.max(1, keepdims=True))
                L /= L.sum(1, keepdims=True)
                P[:, g_head[gr]] = Pg[:, gi:gi + 1] * L * (1 - tail_prior[gr])
            if g_tail[gr]:
                S = np.array([[Zn[r] @ proto[c] for c in g_tail[gr]] for r in rows_filt]) / best_pT
                S = np.exp(S - S.max(1, keepdims=True))
                S /= S.sum(1, keepdims=True)
                P[:, g_tail[gr]] = Pg[:, gi:gi + 1] * S * tail_prior[gr]
        return P

    res = {}
    for name, Pg, yt, yt_g, rows in [
            ("val", Pg_v, yva_s, yva_g, ivaF[va_m]),
            ("test", Pg_t, yte_s, yte_g, iteF[te_m])]:
        Pf = Pf_v if name == "val" else Pf_t
        P = assemble(Pg, Pf, rows)
        pred = P.argmax(1)
        gh = Pg.argmax(1)
        viol = float(np.mean([GROUPS[gh[i]] != code_group[codes[p]] for i, p in enumerate(pred)]))
        top3 = np.argpartition(P, -3, axis=1)[:, -3:]
        hm = head[yt]
        tm = ~hm
        d = {"top1": float(accuracy_score(yt, pred)),
             "top3": float(np.mean([yt[i] in top3[i] for i in range(len(yt))])),
             "violation_rate": viol,
             "group_acc": float(accuracy_score(yt_g, gh)),
             "head_top1": float(accuracy_score(yt[hm], pred[hm])) if hm.sum() else None}
        if tm.sum():
            rr = []
            for i in np.flatnonzero(tm):
                gr = code_group[codes[yt[i]]]
                gc_ = g_head[gr] + g_tail[gr]
                o = np.argsort(P[i, gc_])[::-1]
                rr.append(int(np.where(np.array(gc_)[o] == yt[i])[0][0]))
            d["tail_cond_recall3"] = float(np.mean([r < 3 for r in rr]))
            tc_all = []
            for i in np.flatnonzero(tm):
                gr = code_group[codes[yt[i]]]
                tc_ = g_tail[gr]
                o = np.argsort(P[i, tc_])[::-1]
                tc_all.append(int(np.where(np.array(tc_)[o] == yt[i])[0][0]))
            d["tail_only_recall1"] = float(np.mean([r == 0 for r in tc_all]))
            d["tail_only_recall3"] = float(np.mean([r < 3 for r in tc_all]))
        res[name] = d
        print(name, d)
    (PROCESSED / "hcc_temp.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
