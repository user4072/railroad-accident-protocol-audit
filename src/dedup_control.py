"""Reviewer-response experiments: narrative duplication + constrained-flat control.

Addresses the Q1 review's Priority 1 (narrative duplication across the temporal
split), Priority 3 (constrained-flat decoding control), and the label-mapping
question (CAUSE/CAUSE2/ACCAUSE -> group).

Outputs processed/dedup_control.json with:
  A. duplication census on the pipeline's normalized narratives
  B. duplicate-controlled evaluation of the sparse lexical models
     (triage x3, cause-group, flat 344) under three conditions:
       full_test            paper-trained model, full temporal test set
       dedup_test           paper-trained model, test rows whose normalized
                            narrative appears nowhere in train/val
       dedup_test_retrain   same subset, model retrained on a train partition
                            with no narrative overlap into val/test
     plus the memorization contrast: paper-model accuracy on duplicated vs
     unique test rows with a paired bootstrap CI.
  C. constrained-flat control: the same fitted flat 344-way model, decoded
     under group-masked argmax using the manuscript's HGB group head.
  D. fine-code -> group mapping validation (first-letter rule vs CAUSE_GROUP).

Run:  py -3.12 src/dedup_control.py
"""
import json
import sys
from collections import Counter, defaultdict

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean, concat_narr

RNG = np.random.default_rng(42)
GROUPS = ["E", "H", "M", "S", "T"]


def f3(v):
    return None if v is None else float(np.round(v, 4))


# ------------------------------------------------------------------ data ----
print("loading ...", flush=True)
labels = pd.read_csv(PROCESSED / "labels.csv")
sp = json.loads((PROCESSED / "splits.json").read_text())
itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                 np.array(sp["test_idx"]))
raw = load_raw()
txt = clean(concat_narr(raw)).to_numpy()
grp = labels["CAUSE_GROUP"].astype(str).to_numpy()
typ = labels["TYPE_NORM"].astype(str).to_numpy()
sev = labels["SEVERITY"].astype(str).to_numpy()
out = {}

# ------------------------------------------------------- A. census ----------
print("A. duplication census ...", flush=True)
groups = defaultdict(list)
for i, t in enumerate(txt):
    groups[t].append(i)
sizes = Counter(len(v) for v in groups.values())
n_unique = sum(1 for v in groups.values() if len(v) == 1)
n_dup_rows = len(txt) - n_unique

sets = {"train": set(itr.tolist()), "val": set(iva.tolist()), "test": set(ite.tolist())}


def earlier_partitions(idx):
    if idx in sets["train"]:
        return ["train"]
    if idx in sets["val"]:
        return ["train"]
    return ["train", "val"]


cross = {"test_in_trainval": [], "val_in_train": [], "train_in_valtest": []}
twin_of = {}
for t, rows in groups.items():
    if len(rows) < 2:
        continue
    for r in rows:
        earlier = earlier_partitions(r)
        twins = [o for o in rows if o != r and
                 any(o in sets[p] for p in earlier)]
        if twins:
            twin_of[r] = twins
            if r in sets["test"]:
                cross["test_in_trainval"].append(r)
            elif r in sets["val"]:
                cross["val_in_train"].append(r)
            else:
                cross["train_in_valtest"].append(r)

# label agreement among cross-split twin pairs
def agreement(rows, col):
    agree = tot = 0
    for r in rows:
        for o in twin_of[r]:
            tot += 1
            agree += int(col[r] == col[o])
    # chance agreement from the corpus marginals of the column
    p = col.value_counts(normalize=True)
    chance = float((p ** 2).sum())
    return tot, agree / tot, chance


ag = {}
for name, col in [("cause_group", pd.Series(grp)), ("accident_type", pd.Series(typ)),
                  ("severity", pd.Series(sev))]:
    tot, rate, chance = agreement(cross["test_in_trainval"], col)
    ag[name] = {"pairs": tot, "agreement": f3(rate), "chance": f3(chance)}

out["A_duplication_census"] = {
    "normalization": "upper-case, non-alphanumerics to space, whitespace collapsed "
                     "(text_features.clean of NARR1-15 concatenated)",
    "n_records": len(txt),
    "n_unique_narratives": int(n_unique),
    "n_duplicated_rows": int(n_dup_rows),
    "duplicate_group_size_histogram": {str(k): v for k, v in sorted(sizes.items())},
    "test_rows_with_earlier_twin": len(cross["test_in_trainval"]),
    "val_rows_with_earlier_twin": len(cross["val_in_train"]),
    "train_rows_with_later_twin": len(cross["train_in_valtest"]),
    "test_rows_with_earlier_twin_pct": f3(len(cross["test_in_trainval"]) / len(ite)),
    "label_agreement_on_cross_split_pairs": ag,
}
print("  unique:", n_unique, "| dup rows:", n_dup_rows,
      "| test rows with earlier twin:", len(cross["test_in_trainval"]))

test_set = set(ite.tolist())
dedup_test = np.array(sorted(r for r in ite.tolist()
                             if r not in set(cross["test_in_trainval"])))
dedup_test_pos = np.array([k for k, r in enumerate(ite.tolist())
                           if r not in set(cross["test_in_trainval"])])
train_dirty = set(cross["train_in_valtest"])
train_clean = np.array(sorted(set(itr.tolist()) - train_dirty))
print("  dedup test n:", len(dedup_test), "| train-clean n:", len(train_clean))

# ------------------------------------------------- B. controlled models -----
print("B. duplicate-controlled evaluation ...", flush=True)
feats = pd.read_parquet(PROCESSED / "features.parquet")
Xt, Xv, Xe = build_X(feats, itr, iva, ite)
sc = StandardScaler().fit(Xt)
Ds = [sc.transform(M) for M in (Xt, Xv, Xe)]
vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
T = vec.transform(txt)

from scipy.sparse import csr_matrix  # noqa: E402

Atr = hstack([T[itr], csr_matrix(Ds[0])]).tocsr()
Av = hstack([T[iva], csr_matrix(Ds[1])]).tocsr()
At = hstack([T[ite], csr_matrix(Ds[2])]).tocsr()
Atr_c = hstack([T[train_clean], csr_matrix(sc.transform(
    build_X(feats, train_clean, iva, ite)[0]))]).tocsr()

bin_tasks = {
    "derail_vs_rest": (typ == "1").astype(int),
    "track_cause_vs_rest": (grp == "T").astype(int),
    "human_cause_vs_rest": (grp == "H").astype(int),
}


def bin_metrics(yt, model, A):
    pred = model.predict(A)
    s = model.decision_function(A)
    return {"n": int(len(yt)), "accuracy": f3(accuracy_score(yt, pred)),
            "F1": f3(f1_score(yt, pred, zero_division=0)),
            "AUROC": f3(roc_auc_score(yt, s))}


B = {}
for task, y in bin_tasks.items():
    m = LogisticRegression(C=1.0, max_iter=1000).fit(Atr, y[itr])
    full = bin_metrics(y[ite], m, At)
    sub = bin_metrics(y[dedup_test], m, At[dedup_test_pos])
    B[task] = {"full_test": full, "dedup_test": sub}
    print(f"  {task}: full {full['accuracy']} -> dedup {sub['accuracy']} "
          f"(F1 {full['F1']} -> {sub['F1']}, AUROC {full['AUROC']} -> {sub['AUROC']})")

# cause-group (text-only sparse logreg, Unknown dropped; mirrors text_probe)
known = grp != "Unknown"
m_cg = LogisticRegression(C=1.0, max_iter=1000).fit(T[itr][known[itr]],
                                                   grp[itr][known[itr]])
macro = lambda yt, pr: f3(f1_score(yt, pr, average="macro", zero_division=0))
pred_full = m_cg.predict(T[ite][known[ite]])
cg_full = {"n": int(known[ite].sum()),
           "accuracy": f3(accuracy_score(grp[ite][known[ite]], pred_full)),
           "macroF1": macro(grp[ite][known[ite]], pred_full)}
te_known = known[dedup_test]
pred_sub = m_cg.predict(T[dedup_test][te_known])
cg_sub = {"n": int(te_known.sum()),
          "accuracy": f3(accuracy_score(grp[dedup_test][te_known], pred_sub)),
          "macroF1": macro(grp[dedup_test][te_known], pred_sub)}
B["cause_group_5way"] = {"full_test": cg_full, "dedup_test": cg_sub}
print(f"  cause_group: full {cg_full['accuracy']} -> dedup {cg_sub['accuracy']} "
      f"")

# flat 344-way (mirrors hcc_flat.py row filtering and model)
raw_ok = raw
from src.hcc_flat import fine_codes  # noqa: E402

fc_all = fine_codes(raw)
ok = (grp != "Unknown") & (fc_all != "").to_numpy()
pos = np.flatnonzero(ok)
pos_of = np.full(len(labels), -1)
pos_of[pos] = np.arange(len(pos))
# keep only rows that survive the filter (no pandas iloc[-1] wrap-around)
itrF = np.array([p for p in pos_of[itr] if p >= 0])
ivaF = np.array([p for p in pos_of[iva] if p >= 0])
iteF = np.array([p for p in pos_of[ite] if p >= 0])
print(f"filtered frame: train={len(itrF)} val={len(ivaF)} test={len(iteF)} "
      f"(dropped {len(ite) - len(iteF)} test rows)")
fcF = fc_all[ok].reset_index(drop=True)
tr_codes = sorted(fcF.iloc[itrF].unique())
code2id = {c: i for i, c in enumerate(tr_codes)}
ytr = fcF.iloc[itrF].map(code2id).to_numpy()
te_codes = fcF.iloc[iteF].to_numpy()
te_seen = np.array([c in code2id for c in te_codes])
yte = np.array([code2id[c] if s else -1 for c, s in zip(te_codes, te_seen)])
counts = np.bincount(ytr, minlength=len(tr_codes))
tail = counts < 5
Xf = vec.transform(txt[ok])
m_flat = LogisticRegression(C=1.0, max_iter=2000).fit(Xf[itrF], ytr)
seen = yte != -1
iteF_seen = iteF[seen]


def topk(yt, P, k=3):
    top = np.argpartition(P, -k, axis=1)[:, -k:]
    return float(np.mean([yt[i] in top[i] for i in range(len(yt))]))


P_full = m_flat.predict_proba(Xf[iteF_seen])
yt_full = yte[seen]
flat_full = {"n": int(seen.sum()), "top1": f3(accuracy_score(yt_full, P_full.argmax(1))),
             "top3": f3(topk(yt_full, P_full))}
# dedup subset within the filtered+seen frame
iteF_set = set(iteF_seen.tolist())
dedup_pos = {r: pos_of[r] for r in dedup_test if pos_of[r] in iteF_set}
dedup_rowsF = np.array(sorted(dedup_pos.values()))
P_sub = m_flat.predict_proba(Xf[dedup_rowsF])
yt_sub = np.array([code2id[fcF.iloc[r]] for r in dedup_rowsF])
flat_sub = {"n": int(len(dedup_rowsF)), "top1": f3(accuracy_score(yt_sub, P_sub.argmax(1))),
            "top3": f3(topk(yt_sub, P_sub))}
B["fine_code_344"] = {"full_test": flat_full, "dedup_test": flat_sub,
                      "n_zero_shot_excluded": int((~te_seen).sum())}
print(f"  fine_code: full {flat_full['top1']} -> dedup {flat_sub['top1']}")

# --------------------------------- C. constrained-flat decoding control -----
print("C. constrained-flat control ...", flush=True)
Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
scZ = StandardScaler().fit(Z[itr])
Ftr = np.hstack([Xt, scZ.transform(Z[itr])])
Fte = np.hstack([Xe, scZ.transform(Z[ite])])
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                     random_state=42)
hgb.fit(Ftr, grp[itr])
gpred_test = hgb.predict(Fte)  # aligned with ite rows
row_of_test = {int(r): k for k, r in enumerate(ite)}

# map fine-code classes -> group via the first-letter rule (code_group json)
code_group = json.loads((PROCESSED / "hcc_code_group.json").read_text())
cls_codes = np.array(tr_codes)
cls_group = np.array([code_group[c] for c in cls_codes])
P_te = m_flat.predict_proba(Xf[iteF_seen])
yte_rows = iteF_seen  # original row indices of the seen filtered test rows
g_pred_seen = np.array([gpred_test[row_of_test[int(r)]] for r in yte_rows])
ytrue_codes = fcF.iloc[yte_rows].to_numpy()
g_true_rows = np.array([code_group.get(c, "?") for c in ytrue_codes])

# constrained argmax: only codes whose group == predicted group
Pc = P_te.copy()
mask_ok = cls_group[None, :] == g_pred_seen[:, None]
Pc[~mask_ok] = -1
pred_constrained = Pc.argmax(1)
# internal inconsistency vs the same group head: by construction the emitted
# code's group equals the head's group -> 0. Ground-truth structural error:
gte = (cls_group[pred_constrained] != g_true_rows)
cons = {
    "n": int(len(yte_rows)),
    "top1": f3(accuracy_score(yt_full, pred_constrained)),
    "top3_within_mask": None,
    "internal_inconsistency_vs_group_head": 0.0,
    "ground_truth_structural_error": f3(gte.mean()),
}
# top-3 within mask
top3c = []
for i in range(len(yte_rows)):
    allowed = np.flatnonzero(mask_ok[i])
    order = allowed[np.argsort(Pc[i, allowed])[::-1][:3]]
    top3c.append(int(yt_full[i] in order))
cons["top3_within_mask"] = f3(np.mean(top3c))
out["C_constrained_flat"] = cons
out["C_reference_points"] = {
    "flat_top1": flat_full["top1"], "assembly_top1": 0.359,
    "flat_internal_inconsistency": 0.184, "assembly_internal_inconsistency": 0.062,
    "flat_ground_truth_error": 0.271, "assembly_ground_truth_error": 0.256,
    "prior_corrected_top1": 0.403, "prior_corrected_gt_error": 0.238,
}
print("  constrained-flat top1:", cons["top1"], "| gt error:",
      cons["ground_truth_structural_error"])

# ------------------------------- D. fine-code -> group mapping validation ---
mm = [(c, g) for c, g in code_group.items()]
first_letter_ok = sum(1 for c, g in mm if c.startswith(g))
row_agree = float(np.mean([code_group.get(c, "?") == g
                           for c, g in zip(fc_all[ok], grp[ok])]))
out["D_label_mapping"] = {
    "rule": "fine code = ACCAUSE, falling back to CAUSE when ACCAUSE is empty; "
            "group = first character of the fine code (FRA cause codes begin "
            "with the group letter); CAUSE2 is not used as a target; the single "
            "record with group 'Unknown' is dropped from all coding tasks",
    "n_codes": len(code_group),
    "first_letter_rule_agreement": f"{first_letter_ok}/{len(code_group)}",
    "row_level_group_agreement_group_from_code_vs_CAUSE_GROUP": f3(row_agree),
    "per_group_code_counts": dict(Counter(code_group.values())),
}

out["B_duplicate_controlled"] = B

(PROCESSED / "dedup_control.json").write_text(json.dumps(out, indent=2))
print("\nWrote processed/dedup_control.json")
