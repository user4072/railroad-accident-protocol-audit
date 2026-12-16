"""HCC metrics v2: shared-basis recomputation of the 344-code coding track (Table 6).

Reviewer issue M1. The archived Table 6 paired two quantities that are not the same
metric: the flat coder's 0.271 is 1 - (agreement between the predicted code's group and
the TRUE code's group) -- a ground-truth accuracy, `group_acc_via_code` in
src/hcc_flat.py -- while the assembly's 0.062 is INTERNAL consistency between the
emitted code's group and the HGB group head's argmax (src/hcc_temp.py). Likewise the
"tail recall@3 = 0.537" ranks candidates restricted to the true group's tail codes,
while the flat "0.000" is a full-344-code top-3 recall.

This script rebuilds both coders faithfully -- same train-fit TF-IDF vectorizer, same
sparse features, same temporal splits, same HGB group head, same per-group temperature
and prototype-temperature discipline (everything fit on VALIDATION only) -- and reports
every metric for BOTH coders on ONE basis:

  * top-1 / top-3 over the full 344-code ranking;
  * structural error vs ground truth (emitted code's group vs the true code's group);
  * internal consistency (emitted code's group vs the SAME shared HGB group head's
    argmax; the flat coder is given the identical head, which is the fix requested);
  * tail recall@1/@3 over the full ranking, plus the restricted variants, explicitly
    labelled restricted and computed for both coders;
  * precision of tail emissions;
  * zero-shot behaviour on rows whose code is unseen in train;
  * the missing flat controls (class_weight='balanced'; prior-corrected /
    logit-subtracted, with a validation-selected correction strength);
  * abstention curves for the DEPLOYED assembly and the flat coder, val and test;
  * paired bootstrap CIs (2,000 test-row resamples) for every between-coder difference;
  * a cheap multi-seed check on the group head.

Run: py -3.12 src/hcc_metrics_v2.py               full run (fits models, ~10 min)
     py -3.12 src/hcc_metrics_v2.py --cached       reuse processed/hcc_metrics_v2_cache.npz
     py -3.12 src/hcc_metrics_v2.py --no-stability skip the extra group-head seeds

Writes processed/hcc_metrics_v2.json incrementally, so a late failure keeps earlier
work. No existing src file is modified.
"""
import argparse
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean as _clean, concat_narr as _concat

GROUPS = ["E", "H", "M", "S", "T"]
GMAP = {gr: i for i, gr in enumerate(GROUPS)}
TAIL_MIN = 5                                   # tail = < 5 TRAIN cases (as archived)
TEMP_GRID = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]     # hcc_temp.py per-group grid
PROTO_GRID = [0.05, 0.1, 0.2, 0.35, 0.5, 0.8]      # hcc_temp.py prototype grid
TAU_GRID = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8]     # manuscript abstention grid
COV_TARGETS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
PRIOR_TAUS = [0.0, 0.25, 0.5, 0.75, 1.0]           # logit-subtraction sweep
N_BOOT = 2000
SEED = 42

OUT: dict = {}
OUT_PATH = PROCESSED / "hcc_metrics_v2.json"
CACHE_PATH = PROCESSED / "hcc_metrics_v2_cache.npz"
CACHE_KEYS = ("PfA_v", "PfA_t", "PfB_v", "PfB_t", "Pfb_v", "Pfb_t")


def dump():
    OUT_PATH.write_text(json.dumps(OUT, indent=2, default=str))


def fine_codes(raw: pd.DataFrame) -> pd.Series:
    """Identical to src/hcc_flat.py: ACCAUSE else CAUSE, stripped and upper-cased."""
    c = raw["ACCAUSE"].fillna("").astype(str).str.strip().str.upper()
    fb = raw["CAUSE"].fillna("").astype(str).str.strip().str.upper()
    return c.where(~c.isin(["", "NAN", "NONE"]), fb)


# ------------------------------------------------------------------ labels / text
def build_labels():
    """Re-derive the fine-code label space from scratch (mirror of hcc_flat.py)."""
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"])
    iva = np.array(sp["val_idx"])
    ite = np.array(sp["test_idx"])
    raw = load_raw()
    fc = fine_codes(raw)
    grp = labels["CAUSE_GROUP"].astype(str).to_numpy()
    ok = (grp != "Unknown") & (fc != "").to_numpy()
    fcF = fc[ok].reset_index(drop=True)
    grpF = grp[ok]
    pos = np.flatnonzero(ok)
    pos_of = np.full(len(labels), -1)
    pos_of[pos] = np.arange(len(pos))
    itrF, ivaF, iteF = pos_of[itr], pos_of[iva], pos_of[ite]

    tr_codes = sorted(fcF.iloc[itrF].unique())
    code2id = {c: i for i, c in enumerate(tr_codes)}
    first_grp = {}
    for c, g in zip(fcF.to_numpy(), grpF):
        first_grp.setdefault(c, str(g))
    grp_of = {c: first_grp[c] for c in tr_codes}
    # Map split rows to vocabulary ids. A row with no filtered position (the
    # single Unknown-group row, which falls in test) gets -2 so it is excluded
    # from both seen-code and zero-shot masks instead of silently indexing
    # fcF with -1 and duplicating the last test row.
    def _map_codes(pos):
        out = np.full(len(pos), -2, dtype=int)
        valid = pos >= 0
        mapped = fcF.iloc[pos[valid]].map(code2id).fillna(-1).astype(int)
        out[valid] = mapped.to_numpy()
        return out
    ytr = _map_codes(itrF)
    yva = _map_codes(ivaF)
    yte = _map_codes(iteF)
    counts = np.bincount(ytr, minlength=len(tr_codes))
    tail = counts < TAIL_MIN
    g_of_code = np.array([GMAP[grp_of[c]] for c in tr_codes])

    # group label per RAW row (needed for zero-shot rows, whose code is not in vocab)
    g_row = np.full(len(labels), -1)
    g_row[pos] = [GMAP[g] for g in grpF]

    lab = dict(codes=tr_codes, counts=counts, tail=tail, g_of_code=g_of_code,
               grp_of=grp_of, ytr=ytr, yva=yva, yte=yte, itrF=itrF, ivaF=ivaF,
               iteF=iteF, filt_rows=pos, itr=itr, iva=iva, ite=ite,
               gtrue_row={"val": g_row[iva], "test": g_row[ite]})

    arch = np.load(PROCESSED / "hcc_labels.npz", allow_pickle=True)
    checks = {
        "codes_equal": bool(list(arch["codes"].astype(str)) == tr_codes),
        "counts_equal": bool(np.array_equal(arch["counts"], counts)),
        "ytr_equal": bool(np.array_equal(arch["ytr"], ytr)),
        "yva_equal": bool(np.array_equal(arch["yva"], yva)),
        "yte_equal_valid_rows": bool(np.array_equal(
            arch["yte"][iteF >= 0], yte[iteF >= 0])),
        "dropped_unknown_row_excluded": bool(
            np.all(yte[iteF < 0] == -2) and (iteF < 0).sum() == 1),
        "itrF_equal": bool(np.array_equal(arch["itrF"], itrF)),
        "ivaF_equal": bool(np.array_equal(arch["ivaF"], ivaF)),
        "iteF_equal": bool(np.array_equal(arch["iteF"], iteF)),
        "filt_rows_equal": bool(np.array_equal(arch["filt_rows"], pos)),
    }
    arch_cg = json.loads((PROCESSED / "hcc_code_group.json").read_text())
    checks["code_group_equal"] = bool(arch_cg == grp_of)
    seen_te = yte[yte >= 0]
    seen_va = yva[yva >= 0]
    OUT["label_reconstruction"] = {
        "n_codes": len(tr_codes), "n_tail_codes": int(tail.sum()),
        "n_head_codes": int((~tail).sum()),
        "train_rows": int(len(ytr)), "val_rows": int(len(yva)), "test_rows": int(len(yte)),
        "test_valid_code_rows": int((yte != -2).sum()),
        "test_seen_code_rows": int((yte >= 0).sum()),
        "test_dropped_unknown_rows": int((yte == -2).sum()),
        "val_zero_shot_rows": int((yva == -1).sum()),
        "test_zero_shot_rows": int((yte == -1).sum()),
        "val_tail_rows": int(tail[seen_va].sum()),
        "test_tail_rows": int(tail[seen_te].sum()),
        "dropped_rows": int(len(labels) - len(pos)),
        "identical_to_archived_labels_npz": checks,
        "all_identical": bool(all(checks.values())),
    }
    dump()
    if not all(checks.values()):
        raise SystemExit(f"LABEL RECONSTRUCTION DIFFERS FROM ARCHIVE: {checks}")
    print(f"labels re-derived, identical to archived hcc_labels.npz: {len(tr_codes)} codes, "
          f"{int(tail.sum())} tail, zero-shot val={int((yva == -1).sum())} "
          f"test={int((yte == -1).sum())}")
    return lab


def text_matrix(lab):
    """Sparse TF-IDF over filtered rows using the archived TRAIN-FIT vectorizer."""
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    return vec.transform(_clean(_concat(load_raw())))[lab["filt_rows"]]


def lsa_unit(lab):
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    Zf = Z[lab["filt_rows"]]
    return Zf / (np.linalg.norm(Zf, axis=1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ model outputs
def fit_flat_models(Xsp, lab, use_cache):
    """Flat 344-way logregs: hcc_flat.py config (max_iter=2000), hcc_temp.py config
    (max_iter=1000) and the class-balanced control. Probabilities for ALL val/test
    rows (row-wise predictions, so subsetting later is identical to the archive)."""
    if use_cache and CACHE_PATH.exists():
        z = np.load(CACHE_PATH, allow_pickle=True)
        if all(k in z.files for k in CACHE_KEYS):
            print("reusing cached model outputs:", CACHE_PATH.name)
            return {k: z[k] for k in z.files}
    out = {}
    for tag, kw in [("A", dict(C=1.0, max_iter=2000)),
                    ("B", dict(C=1.0, max_iter=1000)),
                    ("b", dict(C=1.0, max_iter=2000, class_weight="balanced"))]:
        t0 = time.time()
        m = LogisticRegression(random_state=SEED, **kw).fit(Xsp[lab["itrF"]], lab["ytr"])
        out[f"Pf{tag}_v"] = m.predict_proba(Xsp[lab["ivaF"]])
        out[f"Pf{tag}_t"] = m.predict_proba(Xsp[lab["iteF"]])
        print(f"  flat[{tag}] C={kw['C']} max_iter={kw['max_iter']} "
              f"class_weight={kw.get('class_weight')} n_iter={int(m.n_iter_[0])} "
              f"({time.time() - t0:.0f}s)")
    return out


def group_head(lab, seed):
    """HGB group head exactly as hcc_temp.py: tabular features + standardised LSA-256."""
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    Xt, Xv, Xe = build_X(feats, lab["itr"], lab["iva"], lab["ite"])
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc = StandardScaler().fit(Z[lab["itr"]])
    F = {"v": np.hstack([Xv, sc.transform(Z[lab["iva"]])]),
         "t": np.hstack([Xe, sc.transform(Z[lab["ite"]])])}
    Ftr = np.hstack([Xt, sc.transform(Z[lab["itr"]])])
    ylab = pd.read_csv(PROCESSED / "labels.csv")["CAUSE_GROUP"].astype(str).to_numpy()
    gtr = np.array([GMAP[v] for v in ylab[lab["itr"]]])
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)
    hgb.fit(Ftr, gtr)
    out = {}
    for name, X in F.items():
        P = np.zeros((len(X), 5))
        pr = hgb.predict_proba(X)
        for j, c in enumerate(hgb.classes_):
            P[:, int(c)] = pr[:, j]
        out[name] = P
    return out


def get_group_head(lab, seed, fitted):
    """Cached-or-computed HGB group head (probabilities for all val and test rows)."""
    kv, kt = f"Pg{seed}_v", f"Pg{seed}_t"
    if kv in fitted and kt in fitted:
        return {"v": fitted[kv], "t": fitted[kt]}
    got = group_head(lab, seed)
    fitted[kv], fitted[kt] = got["v"], got["t"]
    return got


# ------------------------------------------------------------------ assembly parts
def group_columns(lab):
    codes_g, counts = lab["g_of_code"], lab["counts"]
    g_head = {gr: [i for i in range(len(codes_g))
                   if codes_g[i] == gi and counts[i] >= TAIL_MIN]
              for gi, gr in enumerate(GROUPS)}
    g_tail = {gr: [i for i in range(len(codes_g))
                   if codes_g[i] == gi and counts[i] < TAIL_MIN]
              for gi, gr in enumerate(GROUPS)}
    return g_head, g_tail


def fit_assembly_params(Pf_v, yva_s, lab, Zn, zn_v, g_head, g_tail):
    """Per-group slice temperatures, LSA prototypes, per-group tail priors and the
    prototype temperature. Every value is fit on TRAIN features / VALIDATION rows only
    (the hcc_temp.py discipline); test data is never touched here."""
    counts, g_of_code, ytr = lab["counts"], lab["g_of_code"], lab["ytr"]
    in_cols = {gr: set(v) for gr, v in g_head.items()}
    T = {}
    for gr in GROUPS:
        cols = g_head[gr]
        if not cols:
            T[gr] = 1.0
            continue
        L = np.log(np.clip(Pf_v[:, cols], 1e-12, 1))
        loc = {gid: li for li, gid in enumerate(cols)}
        m = np.array([t in in_cols[gr] for t in yva_s])
        yt_loc = np.array([loc[t] for t in yva_s[m]])
        best_T, best_a = 1.0, -1.0
        for t_ in TEMP_GRID:
            S = np.exp(L[m] / t_)
            S /= S.sum(1, keepdims=True)
            a_ = float(np.mean(S.argmax(1) == yt_loc))
            if a_ > best_a:
                best_a, best_T = a_, t_
        T[gr] = best_T
    proto = {}
    for gid in range(len(counts)):
        m = (ytr == gid)
        if m.any():
            v = Zn[lab["itrF"][m]].mean(0)
            proto[gid] = v / (np.linalg.norm(v) + 1e-12)
    ytr_groups = g_of_code[ytr]
    tail_prior = {GROUPS[gi]: float((counts < TAIL_MIN)[ytr[ytr_groups == gi]].mean())
                  for gi in range(5)}
    tail_idx = np.flatnonzero(counts[yva_s] < TAIL_MIN)
    # cosine similarities of each validation tail row against its own group's tail
    # prototypes (candidate sets differ in size per group, so kept as a list)
    sim_rows = [(GROUPS[g_of_code[yva_s[i]]],
                 np.array([zn_v[i] @ proto[c] for c in g_tail[GROUPS[g_of_code[yva_s[i]]]]]))
                for i in tail_idx]
    best_pT, best_pt1 = 1.0, -1.0
    grid = []
    for t_ in PROTO_GRID:
        if not len(tail_idx):
            break
        wins = sum(int(g_tail[gr][int(np.argmax(s / t_))] == yva_s[i])
                   for i, (gr, s) in zip(tail_idx, sim_rows))
        a = wins / len(tail_idx)
        grid.append({"proto_temp": t_, "val_tail_prototype_top1": a})
        if a > best_pt1:
            best_pt1, best_pT = a, t_
    return dict(T=T, proto=proto, tail_prior=tail_prior, proto_temp=best_pT,
                val_proto_tail_top1=best_pt1, n_val_tail_rows=int(len(tail_idx)),
                proto_grid=grid)


def assemble(Pg, Pf, zn_rows, prm, g_head, g_tail, n_codes):
    """Convex assembly of hcc_temp.py: P(code) = P(group) x within-group slice."""
    P = np.zeros((len(Pg), n_codes))
    for gi, gr in enumerate(GROUPS):
        if g_head[gr]:
            L = np.log(np.clip(Pf[:, g_head[gr]], 1e-12, 1)) / prm["T"][gr]
            L = np.exp(L - L.max(1, keepdims=True))
            L /= L.sum(1, keepdims=True)
            P[:, g_head[gr]] = Pg[:, gi:gi + 1] * L * (1 - prm["tail_prior"][gr])
        if g_tail[gr]:
            S = np.array([[zn_rows[r] @ prm["proto"][c] for c in g_tail[gr]]
                          for r in range(len(zn_rows))]) / prm["proto_temp"]
            S = np.exp(S - S.max(1, keepdims=True))
            S /= S.sum(1, keepdims=True)
            P[:, g_tail[gr]] = Pg[:, gi:gi + 1] * S * prm["tail_prior"][gr]
    return P


# ------------------------------------------------------------------ metric helpers
def rank_full(P, y):
    """0-based rank of the true code in the FULL code-space ranking (stable ties)."""
    order = np.argsort(-P, axis=1, kind="stable")
    pos = np.empty_like(order)
    pos[np.arange(len(y))[:, None], order] = np.arange(P.shape[1])[None, :]
    return pos[np.arange(len(y)), y]


def tail_restricted_ranks(P, y, lab, g_head, g_tail):
    """Ranks of the true tail code inside (a) its own group's head+tail codes and
    (b) its own group's tail codes only -- the two RESTRICTED candidate sets the
    archived script used. Returned only for the tail rows, in row order."""
    counts, g_of_code = lab["counts"], lab["g_of_code"]
    idx = np.flatnonzero(counts[y] < TAIL_MIN)
    rg, rt = [], []
    for i in idx:
        gr = GROUPS[g_of_code[y[i]]]
        cols_g = np.array(g_head[gr] + g_tail[gr])
        rg.append(int(np.where(cols_g[np.argsort(-P[i, cols_g], kind="stable")]
                               == y[i])[0][0]))
        cols_t = np.array(g_tail[gr])
        rt.append(int(np.where(cols_t[np.argsort(-P[i, cols_t], kind="stable")]
                               == y[i])[0][0]))
    return idx, np.array(rg), np.array(rt)


def coder_block(P, y, gh, lab, g_head, g_tail):
    """All shared-basis metrics for one coder on one split.

    P   (n, 344) scores/probabilities over the FULL code space
    y   (n,) true code ids (seen rows only)
    gh  (n,) the SHARED HGB group head's argmax for these same rows
    """
    counts, g_of_code = lab["counts"], lab["g_of_code"]
    pred = P.argmax(1)
    rf = rank_full(P, y)
    g_true, g_pred = g_of_code[y], g_of_code[pred]
    tail_m = counts[y] < TAIL_MIN
    emit_tail = counts[pred] < TAIL_MIN
    top3 = np.argsort(-P, axis=1, kind="stable")[:, :3]
    tail_slots = int((counts[top3] < TAIL_MIN).sum())
    hits = int(np.sum((counts[y] < TAIL_MIN) & (rf < 3)))
    idx, rg, rt = tail_restricted_ranks(P, y, lab, g_head, g_tail)
    sz_g = np.array([len(g_head[GROUPS[g_of_code[y[i]]]] + g_tail[GROUPS[g_of_code[y[i]]]])
                     for i in idx], dtype=float)
    sz_t = np.array([len(g_tail[GROUPS[g_of_code[y[i]]]]) for i in idx], dtype=float)
    chance_g = float(np.mean(np.minimum(3.0, sz_g) / sz_g)) if len(idx) else None
    chance_t = float(np.mean(np.minimum(3.0, sz_t) / sz_t)) if len(idx) else None
    d = {
        "n_rows": int(len(y)),
        # (1) full-taxonomy ranking
        "top1_full": float(np.mean(pred == y)),
        "top3_full": float(np.mean(rf < 3)),
        "head_top1_full": (float(np.mean(pred[~tail_m] == y[~tail_m]))
                           if (~tail_m).any() else None),
        # (2) structural error against GROUND TRUTH
        "group_agreement_gt": float(np.mean(g_pred == g_true)),
        "structural_error_gt": float(np.mean(g_pred != g_true)),
        # (3) INTERNAL consistency against the shared group head
        "group_agreement_internal": float(np.mean(g_pred == gh)),
        "violation_internal": float(np.mean(g_pred != gh)),
        # the shared group head's own accuracy against truth
        "group_head_acc_gt": float(np.mean(gh == g_true)),
        # (4) tail metrics on the FULL 344-code ranking
        "tail_rows": int(tail_m.sum()),
        "tail_full_recall1": float(np.mean(rf[tail_m] < 1)) if tail_m.any() else None,
        "tail_full_recall3": float(np.mean(rf[tail_m] < 3)) if tail_m.any() else None,
        "tail_full_median_rank": (float(np.median(rf[tail_m])) if tail_m.any() else None),
        # (4b) the archived RESTRICTED variants, computed for this coder too
        "tail_restricted_group_recall1": float(np.mean(rg < 1)) if len(rg) else None,
        "tail_restricted_group_recall3": float(np.mean(rg < 3)) if len(rg) else None,
        "tail_restricted_tailonly_recall1": float(np.mean(rt < 1)) if len(rt) else None,
        "tail_restricted_tailonly_recall3": float(np.mean(rt < 3)) if len(rt) else None,
        "n_candidates_group_mean": float(sz_g.mean()) if len(idx) else None,
        "n_candidates_tailonly_mean": float(sz_t.mean()) if len(idx) else None,
        # chance anchors: probability a random ordering puts the target in the top 3
        "tail_chance_full_recall3": 3.0 / P.shape[1],
        "tail_chance_restricted_group_recall3": chance_g,
        "tail_chance_restricted_tailonly_recall3": chance_t,
        "tail_chance_restricted_tailonly_recall1": (float(np.mean(1.0 / sz_t))
                                                    if len(idx) else None),
        "group_head_acc_gt_tail_rows": (float(np.mean(gh[tail_m] == g_true[tail_m]))
                                        if tail_m.any() else None),
        "tail_full_recall10": float(np.mean(rf[tail_m] < 10)) if tail_m.any() else None,
        # (5) precision of tail EMISSIONS
        "tail_emitted_rows": int(emit_tail.sum()),
        "tail_emission_rate": float(np.mean(emit_tail)),
        "tail_emission_precision_top1": (float(np.mean(pred[emit_tail] == y[emit_tail]))
                                         if emit_tail.any() else None),
        "tail_emission_correct_rows": int(np.sum(emit_tail & (pred == y))),
        "tail_codes_emitted_distinct": int(len(set(pred[emit_tail].tolist()))),
        "tail_top3_slot_precision": float(hits / tail_slots) if tail_slots else None,
        "rows_with_tail_code_in_top3": int(np.sum((counts[top3] < TAIL_MIN).any(1))),
    }
    return d


def zero_shot_block(P_all, y_all, Pg_all, lab, which):
    """Behaviour on rows whose true code is absent from the training vocabulary."""
    mask = y_all == -1
    n = int(mask.sum())
    if n == 0:
        return {"n_rows": 0}
    g_true = lab["gtrue_row"][which][mask]
    pred = P_all[mask].argmax(1)
    g_pred = lab["g_of_code"][pred]
    gh = Pg_all[mask].argmax(1)
    return {
        "n_rows": n,
        "exact_code_accuracy": 0.0,
        "exact_code_accuracy_note": ("definitionally zero: the true code is outside the "
                                     "training vocabulary, so no coder over the 344 "
                                     "training codes can emit it"),
        "group_head_acc_gt": float(np.mean(gh == g_true)),
        "emitted_code_group_agreement_gt": float(np.mean(g_pred == g_true)),
        "emitted_code_group_internal_consistency": float(np.mean(g_pred == gh)),
        "mean_top_probability": float(P_all[mask].max(1).mean()),
        "note_unseen_code_status": ("the unseen codes have zero training cases, so they are "
                                    "outside the 84-code tail set (tail = 1-4 train cases); "
                                    "the prototype path has no vector for them"),
    }


def abstention(P, y):
    conf = P.max(1)
    ok = (P.argmax(1) == y).astype(float)
    tau_grid = [{"tau": t, "coverage": float(np.mean(conf >= t)),
                 "acc_covered": (float(ok[conf >= t].mean()) if np.any(conf >= t) else None)}
                for t in TAU_GRID]
    cov_grid = []
    for cov in COV_TARGETS:
        thr = float(np.quantile(conf, 1.0 - cov))
        m = conf >= thr
        cov_grid.append({"target_coverage": cov, "threshold": thr,
                         "coverage": float(np.mean(m)),
                         "acc_covered": float(ok[m].mean()) if m.any() else None})
    return {"tau_grid": tau_grid, "coverage_grid": cov_grid,
            "confidence_quantiles": {f"p{p}": float(np.quantile(conf, p / 100))
                                     for p in (1, 10, 50, 90, 99)},
            "max_possible_confidence": float(conf.max())}


def paired_boot(a, b, mask=None, n_boot=N_BOOT, seed=SEED, label=""):
    """Paired row-bootstrap for (b - a). a = reference coder, b = candidate coder."""
    A = np.asarray(a, float)
    B = np.asarray(b, float)
    if mask is not None:
        A, B = A[mask], B[mask]
    n = len(A)
    rng = np.random.default_rng(seed)
    ds, as_, bs = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        a_, b_ = A[idx].mean(), B[idx].mean()
        ds[i], as_[i], bs[i] = b_ - a_, a_, b_
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"label": label, "n_rows": n,
            "reference_mean": float(A.mean()), "reference_ci95": q(as_),
            "candidate_mean": float(B.mean()), "candidate_ci95": q(bs),
            "diff_candidate_minus_reference": float(B.mean() - A.mean()),
            "diff_ci95": q(ds),
            "p_two_sided": float(min(1.0, 2 * min(np.mean(ds <= 0), np.mean(ds >= 0))
                                     + 1.0 / n_boot)),
            "n_boot": n_boot,
            "note": "reference is the flat coder and candidate the assembly unless the "
                    "label says otherwise; a positive diff favours the candidate"}


def paired_cluster_boot(a, b, clusters, n_boot=N_BOOT, seed=SEED, label=""):
    """Paired incident-cluster bootstrap for (b - a): resample incidents and
    keep all test filings belonging to each sampled incident."""
    A = np.asarray(a, float)
    B = np.asarray(b, float)
    uniq = np.unique(clusters)
    rows_of = [np.where(clusters == c)[0] for c in uniq]
    n_cl = len(uniq)
    rng = np.random.default_rng(seed)
    ds = np.empty(n_boot)
    for i in range(n_boot):
        draw = rng.integers(0, n_cl, n_cl)
        idx = np.concatenate([rows_of[d] for d in draw])
        ds[i] = B[idx].mean() - A[idx].mean()
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"label": label, "n_rows": int(len(A)),
            "n_incident_clusters": int(n_cl),
            "diff_candidate_minus_reference": float(B.mean() - A.mean()),
            "diff_cluster_ci95": q(ds),
            "p_two_sided": float(min(1.0, 2 * min(np.mean(ds <= 0),
                                                  np.mean(ds >= 0)) + 1.0 / n_boot)),
            "n_boot": n_boot,
            "note": "incident-cluster bootstrap (all filings of a sampled incident retained)"}


def ratio_boot(a, b, mask=None, n_boot=N_BOOT, seed=SEED, label=""):
    """Bootstrap CI for the fold-change a / b (row-indicator arrays)."""
    A = np.asarray(a, float)
    B = np.asarray(b, float)
    if mask is not None:
        A, B = A[mask], B[mask]
    n = len(A)
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        den = B[idx].mean()
        if den > 0:
            rs.append(A[idx].mean() / den)
    rs = np.array(rs)
    point = float(A.mean() / B.mean()) if B.mean() > 0 else None
    return {"label": label, "flat_over_assembly": point,
            "ci95": ([float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]
                     if len(rs) else None), "n_boot": n_boot,
            "note": "values > 1 mean the flat coder errs MORE than the assembly"}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true", help="reuse the model cache")
    ap.add_argument("--no-stability", action="store_true", help="skip extra group-head seeds")
    A = ap.parse_args()
    t0 = time.time()
    OUT["meta"] = {"script": "src/hcc_metrics_v2.py", "python": sys.version.split()[0],
                   "seed": SEED, "n_boot": N_BOOT,
                   "tail_definition": f"fewer than {TAIL_MIN} training cases",
                   "metric_basis": ("all coder metrics computed on the identical row set: "
                                    "temporal-split rows whose fine code is present in the "
                                    "training vocabulary; zero-shot rows reported separately"),
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    dump()

    lab = build_labels()
    Xsp = text_matrix(lab)
    OUT["meta"]["tfidf_shape"] = list(Xsp.shape)
    fitted = fit_flat_models(Xsp, lab, use_cache=A.cached)
    if not (A.cached and CACHE_PATH.exists()):
        np.savez_compressed(CACHE_PATH, **fitted)
    dump()

    # identical-model check between the two archived flat configurations
    same = (bool(np.array_equal(fitted["PfA_v"].argmax(1), fitted["PfB_v"].argmax(1))) and
            bool(np.array_equal(fitted["PfA_t"].argmax(1), fitted["PfB_t"].argmax(1))))
    OUT["flat_config_check"] = {
        "max_iter_2000_vs_1000_argmax_identical": same,
        "max_abs_proba_diff_val": float(np.abs(fitted["PfA_v"] - fitted["PfB_v"]).max()),
        "max_abs_proba_diff_test": float(np.abs(fitted["PfA_t"] - fitted["PfB_t"]).max()),
        "note": ("hcc_flat.py fits C=1.0/max_iter=2000 and hcc_temp.py fits C=1.0/max_iter=1000 "
                 "for the same model; LBFGS converges far below both, so the flat coder and the "
                 "assembly's slice are the identical fitted model. max_iter=2000 output used."),
    }
    dump()

    gh_main = get_group_head(lab, SEED, fitted)
    Pg_v_all, Pg_t_all = gh_main["v"], gh_main["t"]
    np.savez_compressed(CACHE_PATH, **fitted)
    Zn = lsa_unit(lab)
    n_codes = len(lab["codes"])
    g_head, g_tail = group_columns(lab)
    OUT["code_space"] = {"n_head_per_group": {gr: len(v) for gr, v in g_head.items()},
                         "n_tail_per_group": {gr: len(v) for gr, v in g_tail.items()}}
    dump()

    # shared evaluation rows: seen codes only (as both archived scripts evaluated)
    va_m, te_m = lab["yva"] >= 0, lab["yte"] >= 0
    yva_s, yte_s = lab["yva"][va_m], lab["yte"][te_m]
    Pf = {"val": fitted["PfA_v"][va_m], "test": fitted["PfA_t"][te_m]}
    Pfb = {"val": fitted["Pfb_v"][va_m], "test": fitted["Pfb_t"][te_m]}
    Pgt = {"val": Pg_v_all[va_m], "test": Pg_t_all[te_m]}
    zn = {"val": Zn[lab["ivaF"][va_m]], "test": Zn[lab["iteF"][te_m]]}
    yseen = {"val": yva_s, "test": yte_s}
    g_argmax = {"val": Pg_v_all[va_m].argmax(1), "test": Pg_t_all[te_m].argmax(1)}

    # ---- assembly --------------------------------------------------------------
    prm = fit_assembly_params(Pf["val"], yva_s, lab, Zn, zn["val"], g_head, g_tail)
    OUT["assembly_fit"] = {"per_group_temperature": prm["T"],
                           "proto_temp": prm["proto_temp"],
                           "proto_temp_grid_val_tail_top1": prm["proto_grid"],
                           "proto_temp_note": ("the prototype temperature is selected by "
                                               "argmax accuracy, which is invariant to the "
                                               "positive scale factor, so every grid value "
                                               "scores identically and the first grid point "
                                               "(0.05) is chosen -- as in the archived run; it "
                                               "still rescales the tail slice against the head "
                                               "slice in the assembled ranking"),
                           "val_tail_prototype_top1_at_chosen_temp": prm["val_proto_tail_top1"],
                           "n_val_tail_rows": prm["n_val_tail_rows"],
                           "tail_prior_per_group": prm["tail_prior"],
                           "fit_discipline": ("temperatures, priors and prototype temperature "
                                              "fit on train features + validation rows only")}
    Pasm = {"val": assemble(Pgt["val"], Pf["val"], zn["val"], prm, g_head, g_tail, n_codes),
            "test": assemble(Pgt["test"], Pf["test"], zn["test"], prm, g_head, g_tail, n_codes)}
    Pasm_all = {"val": assemble(Pg_v_all, fitted["PfA_v"], Zn[lab["ivaF"]], prm,
                                g_head, g_tail, n_codes),
                "test": assemble(Pg_t_all, fitted["PfA_t"], Zn[lab["iteF"]], prm,
                                 g_head, g_tail, n_codes)}
    dump()

    res = {"flat": {}, "assembly": {}}
    for s in ("val", "test"):
        res["assembly"][s] = coder_block(Pasm[s], yseen[s], g_argmax[s], lab, g_head, g_tail)
        res["flat"][s] = coder_block(Pf[s], yseen[s], g_argmax[s], lab, g_head, g_tail)
        res["assembly"][f"abstention_{s}"] = abstention(Pasm[s], yseen[s])
        res["flat"][f"abstention_{s}"] = abstention(Pf[s], yseen[s])
    for s in ("val", "test"):
        res["assembly"][f"zero_shot_{s}"] = zero_shot_block(Pasm_all[s], lab[f"y{'va' if s == 'val' else 'te'}"],
                                                            Pg_v_all if s == "val" else Pg_t_all,
                                                            lab, s)
        res["flat"][f"zero_shot_{s}"] = zero_shot_block(fitted["PfA_v" if s == "val" else "PfA_t"],
                                                        lab[f"y{'va' if s == 'val' else 'te'}"],
                                                        Pg_v_all if s == "val" else Pg_t_all, lab, s)
    OUT["coders"] = res
    dump()
    print("reproduction of archived numbers:")
    reproduce(res)

    # ---- flat controls ---------------------------------------------------------
    prior = (lab["counts"] + 1.0) / (lab["counts"].sum() + n_codes)
    lp = np.log(prior)
    ctrl = {}
    sweep, best_tau, best_val, best_tau_tail, best_val_tail = [], None, -1.0, None, -1.0
    tm_t = lab["counts"][yte_s] < TAIL_MIN
    tm_v = lab["counts"][yva_s] < TAIL_MIN
    for tau in PRIOR_TAUS:
        pv = np.log(np.clip(Pf["val"], 1e-12, 1)) - tau * lp[None, :]
        pt = np.log(np.clip(Pf["test"], 1e-12, 1)) - tau * lp[None, :]
        v1 = float(np.mean(pv.argmax(1) == yva_s))
        v3 = float(np.mean(rank_full(pv, yva_s)[tm_v] < 3))
        if v1 > best_val:
            best_val, best_tau = v1, tau
        if v3 > best_val_tail:
            best_val_tail, best_tau_tail = v3, tau
        it = pt.argmax(1)
        rf = rank_full(pt, yte_s)
        et = lab["counts"][it] < TAIL_MIN
        sweep.append({"tau": tau, "val_top1": v1, "val_tail_full_recall3": v3,
                      "test_top1": float(np.mean(it == yte_s)),
                      "test_tail_full_recall3": float(np.mean(rf[tm_t] < 3)),
                      "test_tail_emitted_rows": int(et.sum()),
                      "test_tail_emission_precision_top1":
                          (float(np.mean(it[et] == yte_s[et])) if et.any() else None)})
    ctrl["prior_correction_sweep"] = {
        "definition": ("score(code) = log p_flat(code|x) - tau * log prior_hat(code), with "
                       "prior_hat = (train count + 1) / (n_train + n_codes). tau=0 is the plain "
                       "flat coder; tau=1 removes the training prior entirely"),
        "selection_rule_top1": "tau chosen to maximise VALIDATION top-1 (test never used)",
        "chosen_tau": best_tau, "chosen_tau_val_top1": best_val,
        "selection_rule_tail": ("tau chosen to maximise VALIDATION full-ranking tail "
                                "recall@3 (giving the flat control its best shot on the "
                                "tail axis; the top-1 cost is reported)"),
        "chosen_tau_tail": best_tau_tail,
        "chosen_tau_tail_val_tail_recall3": best_val_tail,
        "sweep": sweep}
    variants = [("class_balanced", {"val": Pfb["val"], "test": Pfb["test"]}),
                ("prior_corrected_tau1.0",
                 {"val": np.log(np.clip(Pf["val"], 1e-12, 1)) - 1.0 * lp[None, :],
                  "test": np.log(np.clip(Pf["test"], 1e-12, 1)) - 1.0 * lp[None, :]}),
                (f"prior_corrected_valtop1_tau{best_tau}",
                 {"val": np.log(np.clip(Pf["val"], 1e-12, 1)) - best_tau * lp[None, :],
                  "test": np.log(np.clip(Pf["test"], 1e-12, 1)) - best_tau * lp[None, :]}),
                (f"prior_corrected_valtail_tau{best_tau_tail}",
                 {"val": np.log(np.clip(Pf["val"], 1e-12, 1)) - best_tau_tail * lp[None, :],
                  "test": np.log(np.clip(Pf["test"], 1e-12, 1))
                          - best_tau_tail * lp[None, :]})]
    for name, Ps in variants:
        ctrl[name] = {s: coder_block(Ps[s], yseen[s], g_argmax[s], lab, g_head, g_tail)
                      for s in ("val", "test")}
        ctrl[name]["abstention_test"] = abstention(Ps["test"], yte_s)
        ctrl[name]["abstention_val"] = abstention(Ps["val"], yva_s)
    variant_P = {name: Ps for name, Ps in variants}
    OUT["flat_controls"] = ctrl
    dump()

    # ---- paired bootstrap on the shared test rows ------------------------------
    rf = rank_full(Pf["test"], yte_s)
    ra = rank_full(Pasm["test"], yte_s)
    pf, pa = Pf["test"].argmax(1), Pasm["test"].argmax(1)
    g_true = lab["g_of_code"][yte_s]
    tail_m = lab["counts"][yte_s] < TAIL_MIN
    e_f = (lab["g_of_code"][pf] != g_true).astype(float)
    e_a = (lab["g_of_code"][pa] != g_true).astype(float)
    v_f = (lab["g_of_code"][pf] != g_argmax["test"]).astype(float)
    v_a = (lab["g_of_code"][pa] != g_argmax["test"]).astype(float)
    idx_f, rg_f, rt_f = tail_restricted_ranks(Pf["test"], yte_s, lab, g_head, g_tail)
    idx_a, rg_a, rt_a = tail_restricted_ranks(Pasm["test"], yte_s, lab, g_head, g_tail)
    boot = {
        "top1_full": paired_boot((pf == yte_s).astype(float), (pa == yte_s).astype(float),
                                 label="flat vs assembly"),
        "top3_full": paired_boot((rf < 3).astype(float), (ra < 3).astype(float),
                                 label="flat vs assembly"),
        "structural_error_gt": paired_boot(e_f, e_a, label="flat vs assembly"),
        "violation_internal": paired_boot(v_f, v_a, label="flat vs assembly"),
        "group_head_acc_gt_reference": float(np.mean(g_argmax["test"] == g_true)),
        "tail_full_recall3": paired_boot((rf[tail_m] < 3).astype(float),
                                         (ra[tail_m] < 3).astype(float),
                                         label="flat vs assembly, tail rows"),
        "tail_full_recall1": paired_boot((rf[tail_m] < 1).astype(float),
                                         (ra[tail_m] < 1).astype(float),
                                         label="flat vs assembly, tail rows"),
        "tail_restricted_group_recall3": paired_boot((rg_f < 3).astype(float),
                                                     (rg_a < 3).astype(float),
                                                     label="restricted, tail rows"),
        "tail_restricted_tailonly_recall3": paired_boot((rt_f < 3).astype(float),
                                                        (rt_a < 3).astype(float),
                                                     label="restricted, tail rows"),
        "tail_restricted_tailonly_recall1": paired_boot((rt_f < 1).astype(float),
                                                        (rt_a < 1).astype(float),
                                                     label="restricted, tail rows"),
        "foldchange_structural_error_gt": ratio_boot(e_f, e_a,
                                                    label="flat error / assembly error"),
        "foldchange_violation_internal": ratio_boot(v_f, v_a,
                                                    label="flat violation / assembly violation"),
    }
    OUT["bootstrap_test_paired"] = boot

    # Incident-cluster version of the headline fine-code contrasts. The test
    # rows share incidents (joint filings): 3,905 of 9,485 rows are in
    # multi-row incidents, so row bootstrap understates uncertainty.
    clusters_test = np.load(PROCESSED / "incident_ids.npy")[lab["ite"][te_m]]
    OUT["bootstrap_test_paired_cluster"] = {
        "meta": {
            "resampling_unit": "incident cluster (all filings kept together)",
            "n_rows": int(len(yte_s)),
            "n_clusters": int(len(np.unique(clusters_test))),
            "n_rows_in_multi_row_incidents": int(
                (np.bincount(clusters_test)[clusters_test] > 1).sum()),
            "n_boot": N_BOOT,
        },
        "flat_vs_assembly": {
            "top1_full": paired_cluster_boot((pf == yte_s).astype(float),
                                             (pa == yte_s).astype(float),
                                             clusters_test, label="flat vs assembly"),
            "top3_full": paired_cluster_boot((rf < 3).astype(float),
                                             (ra < 3).astype(float),
                                             clusters_test, label="flat vs assembly"),
            "structural_error_gt": paired_cluster_boot(e_f, e_a, clusters_test,
                                                      label="flat vs assembly"),
            "violation_internal": paired_cluster_boot(v_f, v_a, clusters_test,
                                                     label="flat vs assembly"),
        },
        "prior_corrected_flat_vs_untuned_flat": {
            "top1_full": paired_cluster_boot(
                (variant_P[f"prior_corrected_valtop1_tau{best_tau}"]["test"].argmax(1) == yte_s).astype(float),
                (pf == yte_s).astype(float), clusters_test,
                label="prior-corrected flat vs untuned flat"),
            "top3_full": paired_cluster_boot(
                (rank_full(variant_P[f"prior_corrected_valtop1_tau{best_tau}"]["test"], yte_s) < 3).astype(float),
                (rf < 3).astype(float), clusters_test,
                label="prior-corrected flat vs untuned flat"),
        },
    }

    # same yardsticks for the controls, so the corrected table carries uncertainty too
    def pair_metrics(Pr, Pc, label):
        gcode = lab["g_of_code"]
        pr, pc = np.asarray(Pr).argmax(1), np.asarray(Pc).argmax(1)
        rr, rc = rank_full(np.asarray(Pr), yte_s), rank_full(np.asarray(Pc), yte_s)
        return {
            "top1_full": paired_boot((pr == yte_s).astype(float),
                                     (pc == yte_s).astype(float), label=label),
            "top3_full": paired_boot((rr < 3).astype(float), (rc < 3).astype(float),
                                     label=label),
            "structural_error_gt": paired_boot(
                (gcode[pr] != g_true).astype(float),
                (gcode[pc] != g_true).astype(float), label=label),
            "violation_internal": paired_boot(
                (gcode[pr] != g_argmax["test"]).astype(float),
                (gcode[pc] != g_argmax["test"]).astype(float), label=label),
            "tail_full_recall3": paired_boot((rr[tail_m] < 3).astype(float),
                                             (rc[tail_m] < 3).astype(float),
                                             label=label + " (tail rows only)"),
        }

    pn = f"prior_corrected_valtop1_tau{best_tau}"
    OUT["bootstrap_control_pairs"] = {
        "convention": ("reference = first coder, candidate = second; a positive diff and a "
                       "CI above zero favour the candidate"),
        "prior_corrected_flat_vs_assembly": pair_metrics(
            variant_P[pn]["test"], Pasm["test"],
            f"reference=prior-corrected flat (tau={best_tau}, val-selected), candidate=assembly"),
        "class_balanced_flat_vs_assembly": pair_metrics(
            Pfb["test"], Pasm["test"], "reference=class-balanced flat, candidate=assembly"),
        "prior_corrected_flat_vs_untuned_flat": pair_metrics(
            variant_P[pn]["test"], Pf["test"],
            f"reference=prior-corrected flat (tau={best_tau}), candidate=untuned flat"),
    }
    dump()

    # ---- cheap multi-seed stability (group head reseeding) ---------------------
    if not A.no_stability:
        stab = {"flat_logreg_note": ("the flat coder is deterministic: LBFGS on a fixed "
                                     "sparse TF-IDF matrix with a fixed label ordering, so "
                                     "there is no seed variance to report"),
                "assembly_note": ("reseeding the HGB group head changes the slice "
                                  "temperatures too, since they are refit on validation")}
        for seed in (0, 7):
            try:
                p = get_group_head(lab, seed, fitted)
                pgv, pgt = p["v"][va_m], p["t"][te_m]
                # slice/prototype temperatures depend only on the flat probabilities and
                # the validation labels, so they are unchanged when the head is reseeded
                Pa = {"val": assemble(pgv, Pf["val"], zn["val"], prm, g_head, g_tail, n_codes),
                      "test": assemble(pgt, Pf["test"], zn["test"], prm, g_head, g_tail, n_codes)}
                stab[f"assembly_hgb_seed_{seed}"] = {
                    "test": coder_block(Pa["test"], yte_s, pgt.argmax(1), lab, g_head, g_tail),
                    "val": coder_block(Pa["val"], yva_s, pgv.argmax(1), lab, g_head, g_tail)}
                print(f"  stability hgb seed {seed}: test top1="
                      f"{stab[f'assembly_hgb_seed_{seed}']['test']['top1_full']:.4f} "
                      f"internal violation={stab[f'assembly_hgb_seed_{seed}']['test']['violation_internal']:.4f}")
            except Exception as e:
                stab[f"assembly_hgb_seed_{seed}"] = {"error": repr(e)}
                print("  stability seed", seed, "failed:", repr(e))
        np.savez_compressed(CACHE_PATH, **fitted)
        OUT["stability"] = stab
        dump()

    # ---- corrected Table 6 in one compact view ---------------------------------
    def row(c, s):
        d = (res[c][s] if c in res else ctrl[c][s])
        return {"top1": d["top1_full"], "top3": d["top3_full"],
                "structural_error_vs_ground_truth": d["structural_error_gt"],
                "violation_internal_vs_shared_group_head": d["violation_internal"],
                "tail_recall3_full_ranking": d["tail_full_recall3"],
                "tail_recall1_full_ranking": d["tail_full_recall1"],
                "tail_recall3_restricted_to_group": d["tail_restricted_group_recall3"],
                "tail_recall3_restricted_to_group_tail_only": d["tail_restricted_tailonly_recall3"],
                "tail_recall1_restricted_to_group_tail_only": d["tail_restricted_tailonly_recall1"],
                "tail_chance_restricted_tail_only_recall1":
                    d["tail_chance_restricted_tailonly_recall1"],
                "tail_emitted_rows": d["tail_emitted_rows"],
                "tail_emission_precision_top1": d["tail_emission_precision_top1"],
                "group_head_acc_gt": d["group_head_acc_gt"],
                "group_head_acc_gt_on_tail_rows": d["group_head_acc_gt_tail_rows"],
                "tail_chance_full_recall3": d["tail_chance_full_recall3"],
                "tail_chance_restricted_tail_only_recall3":
                    d["tail_chance_restricted_tailonly_recall3"]}
    models = {"flat": "flat", "assembly": "assembly",
              "flat_class_balanced": "class_balanced",
              "flat_prior_corrected_tau1.0": "prior_corrected_tau1.0",
              f"flat_prior_corrected_valtop1_tau{best_tau}": f"prior_corrected_valtop1_tau{best_tau}",
              f"flat_prior_corrected_valtail_tau{best_tau_tail}": f"prior_corrected_valtail_tau{best_tau_tail}"}
    OUT["table6_corrected"] = {
        "test": {label: (row(key, "test")) for label, key in models.items()},
        "val": {label: (row(key, "val")) for label, key in models.items()},
        "column_definitions": {
            "top1": "full 344-code ranking, argmax == true code",
            "top3": "full 344-code ranking, true code within top 3",
            "structural_error_vs_ground_truth":
                "1 - mean(group(emitted code) == group(TRUE code))",
            "violation_internal_vs_shared_group_head":
                "1 - mean(group(emitted code) == argmax group of the SAME HGB head)",
            "tail_recall*_full_ranking":
                "recall@k of the true tail code within the full 344-code ranking",
            "tail_recall3_restricted_to_group":
                "recall@3 within the true group's head+tail candidates (RESTRICTED)",
            "tail_recall3_restricted_to_group_tail_only":
                "recall@3 within the true group's tail candidates only (RESTRICTED; "
                "this is the archived tail_only_recall3)",
            "tail_recall1_restricted_to_group_tail_only":
                "recall@1 in the same RESTRICTED tail-only candidate set",
            "tail_chance_restricted_tail_only_recall1":
                "chance level of the restricted recall@1 (mean of 1/candidate-set size)",
            "tail_chance_full_recall3": "chance level of full-ranking recall@3 (3/344)",
            "group_head_acc_gt": "accuracy of the shared HGB group head against truth",
            "group_head_acc_gt_on_tail_rows":
                "the same head accuracy restricted to the tail rows: the restricted tail "
                "metrics condition on the TRUE group, which the coder itself gets wrong on "
                "the majority of tail rows",
            "tail_emission_precision_top1":
                "among rows where the coder emits a tail code, share emitted correctly"},
        "row_set": {"val": int(len(yva_s)), "test": int(len(yte_s)),
                    "test_tail_rows": int(tail_m.sum())}}
    OUT["matched_coverage"] = matched_coverage(res)
    dump()
    OUT["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    OUT["meta"]["completed"] = True
    dump()
    print(f"\nwrote {OUT_PATH} in {time.time() - t0:.0f}s")
    print("\n=== corrected Table 6, TEST ===")
    for k, d in OUT["table6_corrected"]["test"].items():
        print(" ", k, json.dumps({a: (round(b, 4) if isinstance(b, float) else b)
                                  for a, b in d.items()}))
    print("\nreproduction failures:", OUT["reproduction_check"]["n_failed"])


def matched_coverage(res):
    """Accuracy of each coder at matched COVERAGE: each coder gets its own confidence
    threshold that achieves the requested coverage, so the comparison is at equal
    workload for the coding office (the operational reading of the abstention curve)."""
    out = {}
    for split in ("val", "test"):
        rows = {}
        for cov in COV_TARGETS:
            entry = {"target_coverage": cov}
            for m in ("flat", "assembly"):
                cg = res[m][f"abstention_{split}"]["coverage_grid"]
                got = next((c for c in cg if abs(c["target_coverage"] - cov) < 1e-9), None)
                if got:
                    entry[m] = {"coverage": got["coverage"],
                                "threshold": got["threshold"],
                                "acc_covered": got["acc_covered"]}
            rows[str(cov)] = entry
        out[split] = rows
    return out


def reproduce(res):
    """Compare the rebuilt coders with the archived artefacts, loudly on failure."""
    arch_flat = json.loads((PROCESSED / "hcc_flat.json").read_text())
    arch_asm = json.loads((PROCESSED / "hcc_temp.json").read_text())
    rep = []

    def chk(coder, split, key, arch_name, av, tol=0.002):
        got = res[coder][split][key]
        if got is None or av is None:
            return
        d = abs(got - av)
        rep.append({"coder": coder, "split": split, "mine": round(float(got), 5),
                    "archived_key": arch_name, "archived": float(av),
                    "abs_diff": round(float(d), 5), "within_0.002": bool(d <= tol)})

    for s in ("val", "test"):
        chk("flat", s, "top1_full", "hcc_flat.top1", arch_flat[s]["top1"])
        chk("flat", s, "top3_full", "hcc_flat.top3", arch_flat[s]["top3"])
        chk("flat", s, "structural_error_gt", "hcc_flat.1-group_acc_via_code",
            1 - arch_flat[s]["group_acc_via_code"])
        chk("flat", s, "head_top1_full", "hcc_flat.head_top1", arch_flat[s]["head_top1"])
        chk("assembly", s, "top1_full", "hcc_temp.top1", arch_asm[s]["top1"])
        chk("assembly", s, "top3_full", "hcc_temp.top3", arch_asm[s]["top3"])
        chk("assembly", s, "violation_internal", "hcc_temp.violation_rate",
            arch_asm[s]["violation_rate"])
        chk("assembly", s, "group_head_acc_gt", "hcc_temp.group_acc", arch_asm[s]["group_acc"])
        chk("assembly", s, "tail_restricted_group_recall3", "hcc_temp.tail_cond_recall3",
            arch_asm[s]["tail_cond_recall3"])
        chk("assembly", s, "tail_restricted_tailonly_recall1", "hcc_temp.tail_only_recall1",
            arch_asm[s]["tail_only_recall1"])
        chk("assembly", s, "tail_restricted_tailonly_recall3", "hcc_temp.tail_only_recall3",
            arch_asm[s]["tail_only_recall3"])
    bad = [r for r in rep if not r["within_0.002"]]
    OUT["reproduction_check"] = {"checks": rep, "n_checked": len(rep),
                                 "n_failed": len(bad), "all_within_0.002": len(bad) == 0,
                                 "failures": bad}
    dump()
    for r in rep:
        flag = "ok " if r["within_0.002"] else "FAIL"
        print(f"  [{flag}] {r['coder']:9s} {r['split']:4s} {r['archived_key']:32s} "
              f"mine={r['mine']:.5f} archived={r['archived']:.5f} diff={r['abs_diff']:.5f}")
    if bad:
        print("\n" + "!" * 78)
        print("!!! REPRODUCTION FAILED for", len(bad),
              "cells -- the reimplementation differs from the archived scripts.")
        print("!" * 78)


if __name__ == "__main__":
    main()
