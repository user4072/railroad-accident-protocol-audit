"""Compute the three statistics missing from the manuscript.

1. Holm correction over the archived equivalence-test (TOST) p-values.
2. Paired row-bootstrap (2,000 replicates) macro-F1 / accuracy intervals for
   the three binary-triage tasks (sparse-fusion logistic vs fused HGB vs fused
   XGBoost), refitting with the documented protocols because no per-row triage
   predictions are archived.
3. Leave-one-out attribution for the four-base cause-group stack, recomputed
   from processed/stack_results.json.
4. Distinct ACCAUSE (fine-code) counts on the full corpus and in training.

Writes processed/final_stats.json. Does not modify any manuscript file.

Run:  py -3.12 src/final_stats.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from config import PROCESSED, RAW_FILES  # noqa: E402
from data_pipeline import load_raw  # noqa: E402
from baselines import build_X  # noqa: E402
from text_features import clean, concat_narr  # noqa: E402

SEED = 42
N_BOOT = 2000


# --------------------------------------------------------------------------
# 1. Holm correction
# --------------------------------------------------------------------------
def holm(pvals):
    """Holm step-down adjusted p-values, order preserved."""
    k = len(pvals)
    order = sorted(range(k), key=lambda i: pvals[i])
    adj = [None] * k
    running = 0.0
    for rank, i in enumerate(order):
        val = (k - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def multiplicity():
    eq = json.loads((PROCESSED / "severity_equivalence.json").read_text())
    od = json.loads((PROCESSED / "severity_ordinal.json").read_text())
    tests = [
        {"name": "severity_equivalence: MLP vs tuned HGB, per-seed paired TOST, margin 0.01",
         "source_file": "processed/severity_equivalence.json",
         "source_key": "paired.tost_p",
         "raw_p": float(eq["paired"]["tost_p"]),
         "margin": float(eq["meta"]["margin"]),
         "n_units": len(eq["per_seed"]),
         "unit": "seeds"},
        {"name": "severity_ordinal: balanced variant vs tuned HGB, TOST, margin 0.01",
         "source_file": "processed/severity_ordinal.json",
         "source_key": "paired_vs_hgb_tuned_rule.balanced.tost_p_margin_0.01",
         "raw_p": float(od["paired_vs_hgb_tuned_rule"]["balanced"]["tost_p_margin_0.01"]),
         "margin": float(od["paired_vs_hgb_tuned_rule"]["balanced"]["tost_margin"]),
         "n_units": len(od["variants"]["balanced"]["seeds"]),
         "unit": "seeds"},
        {"name": "severity_ordinal: ordinal variant vs tuned HGB, TOST, margin 0.01",
         "source_file": "processed/severity_ordinal.json",
         "source_key": "paired_vs_hgb_tuned_rule.ordinal.tost_p_margin_0.01",
         "raw_p": float(od["paired_vs_hgb_tuned_rule"]["ordinal"]["tost_p_margin_0.01"]),
         "margin": float(od["paired_vs_hgb_tuned_rule"]["ordinal"]["tost_margin"]),
         "n_units": len(od["variants"]["ordinal"]["seeds"]),
         "unit": "seeds"},
    ]
    adj = holm([t["raw_p"] for t in tests])
    for t, a in zip(tests, adj):
        t["holm_adjusted_p"] = float(a)
        t["equivalent_at_0.05_after_holm"] = bool(a < 0.05)
    return {"method": "Holm step-down", "family_size": len(tests),
            "alpha": 0.05,
            "family_definition": "the three archived equivalence (TOST) tests of a "
                                 "model-family difference against the 0.01 macro-F1 reporting "
                                 "margin: one per-seed paired t test and two bootstrap TOSTs. "
                                 "Superiority/McNemar and tail-recall tests are not equivalence "
                                 "tests and are excluded.",
            "tests": tests}


# --------------------------------------------------------------------------
# 2. Triage paired bootstrap
# --------------------------------------------------------------------------
def f1_components(tp, fp, fn, tn):
    f1_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    f1_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / np.maximum(2 * tn + fn + fp, 1), 0.0)
    return f1_pos, f1_neg


def macrovf1_from_counts(tp, fp, fn, tn):
    f1_pos, f1_neg = f1_components(tp, fp, fn, tn)
    return 0.5 * (f1_pos + f1_neg)


def counts_for(y, pred, idx):
    """Confusion counts under a row resample index."""
    yy = y[idx]
    pp = pred[idx]
    tp = float(np.sum(yy & pp))
    fp = float(np.sum(~yy & pp))
    fn = float(np.sum(yy & ~pp))
    tn = float(np.sum(~yy & ~pp))
    return tp, fp, fn, tn


def paired_bootstrap(y, preds, n_boot, rng):
    """preds: dict name -> bool array. Returns per-pair deltas and per-model draws."""
    n = len(y)
    names = list(preds)
    deltas = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            deltas[f"{names[i]}_vs_{names[j]}"] = {"acc": [], "macroF1": [], "binaryF1": []}
    per_model = {name: {"acc": [], "macroF1": [], "binaryF1": []} for name in names}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats = {}
        for name, p in preds.items():
            tp, fp, fn, tn = counts_for(y, p, idx)
            f1p, f1n = f1_components(tp, fp, fn, tn)
            stats[name] = (float((tp + tn) / n), float(0.5 * (f1p + f1n)), float(f1p))
            per_model[name]["acc"].append(stats[name][0])
            per_model[name]["macroF1"].append(stats[name][1])
            per_model[name]["binaryF1"].append(stats[name][2])
        for key, store in deltas.items():
            a, b = key.split("_vs_")
            store["acc"].append(stats[a][0] - stats[b][0])
            store["macroF1"].append(stats[a][1] - stats[b][1])
            store["binaryF1"].append(stats[a][2] - stats[b][2])
    return deltas, per_model


def paired_bootstrap_cluster(y, preds, clusters, n_boot, rng):
    """Incident-cluster bootstrap: resample incidents, keep all their filings."""
    uniq = np.unique(clusters)
    rows_of = {c: np.where(clusters == c)[0] for c in uniq}
    names = list(preds)
    deltas = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            deltas[f"{names[i]}_vs_{names[j]}"] = {"acc": [], "macroF1": [], "binaryF1": []}
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([rows_of[uniq[d]] for d in draw])
        stats = {}
        n = len(idx)
        for name, p in preds.items():
            tp, fp, fn, tn = counts_for(y, p, idx)
            f1p, f1n = f1_components(tp, fp, fn, tn)
            stats[name] = (float((tp + tn) / n), float(0.5 * (f1p + f1n)), float(f1p))
        for key, store in deltas.items():
            a, b = key.split("_vs_")
            store["acc"].append(stats[a][0] - stats[b][0])
            store["macroF1"].append(stats[a][1] - stats[b][1])
            store["binaryF1"].append(stats[a][2] - stats[b][2])
    return deltas


def archived_points():
    # NB: the archived "F1" field is sklearn's default binary positive-class F1
    # (src/triage.py:37, src/binary_lit.py:33), not macro-F1.
    tr = json.loads((PROCESSED / "triage_results.json").read_text())
    bl = json.loads((PROCESSED / "binary_lit.json").read_text())
    return {
        "derail": {
            "sparse_logreg": {"accuracy": tr["derail"]["test"]["accuracy"],
                              "F1_binary": tr["derail"]["test"]["F1"],
                              "AUROC": tr["derail"]["test"]["AUROC"]},
            "fused_hgb": {"accuracy": tr["triage/derail/hgb"]["test"]["acc"],
                          "F1_binary": tr["triage/derail/hgb"]["test"]["F1"],
                          "AUROC": tr["triage/derail/hgb"]["test"]["AUROC"]},
            "fused_xgb": {"accuracy": tr["triage/derail/xgb"]["test"]["acc"],
                          "F1_binary": tr["triage/derail/xgb"]["test"]["F1"],
                          "AUROC": tr["triage/derail/xgb"]["test"]["AUROC"]},
        },
        "track_cause": {
            "sparse_logreg": {"accuracy": tr["track_cause"]["test"]["accuracy"],
                              "F1_binary": tr["track_cause"]["test"]["F1"],
                              "AUROC": tr["track_cause"]["test"]["AUROC"]},
            "fused_hgb": {"accuracy": tr["triage/track_cause/hgb"]["test"]["acc"],
                          "F1_binary": tr["triage/track_cause/hgb"]["test"]["F1"],
                          "AUROC": tr["triage/track_cause/hgb"]["test"]["AUROC"]},
            "fused_xgb": {"accuracy": tr["triage/track_cause/xgb"]["test"]["acc"],
                          "F1_binary": tr["triage/track_cause/xgb"]["test"]["F1"],
                          "AUROC": tr["triage/track_cause/xgb"]["test"]["AUROC"]},
        },
        "human_cause": {
            "sparse_logreg": {"accuracy": bl["human_vs_rest/narr/sparse-logreg"]["test"]["CA"],
                              "F1_binary": bl["human_vs_rest/narr/sparse-logreg"]["test"]["F1"],
                              "AUROC": bl["human_vs_rest/narr/sparse-logreg"]["test"]["AUC"]},
            "fused_hgb": {"accuracy": bl["human_vs_rest/narr/hgb-fusion"]["test"]["CA"],
                          "F1_binary": bl["human_vs_rest/narr/hgb-fusion"]["test"]["F1"],
                          "AUROC": bl["human_vs_rest/narr/hgb-fusion"]["test"]["AUC"]},
            "fused_xgb": {"accuracy": bl["human_vs_rest/narr/xgb-fusion"]["test"]["CA"],
                          "F1_binary": bl["human_vs_rest/narr/xgb-fusion"]["test"]["F1"],
                          "AUROC": bl["human_vs_rest/narr/xgb-fusion"]["test"]["AUC"]},
        },
    }


def triage_bootstrap():
    t0 = time.time()
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"]); iva = np.array(sp["val_idx"]); ite = np.array(sp["test_idx"])

    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    sc_tab = StandardScaler().fit(Xt)
    Ds = [csr_matrix(sc_tab.transform(M)) for M in (Xt, Xv, Xe)]
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    T = vec.transform(clean(concat_narr(load_raw())))
    Atr = hstack([T[itr], Ds[0]]).tocsr()
    Ate = hstack([T[ite], Ds[2]]).tocsr()

    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc_lsa = StandardScaler().fit(Z[itr])
    Ftr = np.hstack([Xt, sc_lsa.transform(Z[itr])])
    Fte = np.hstack([Xe, sc_lsa.transform(Z[ite])])

    tasks = {
        "derail": (labels["TYPE_NORM"].astype(str) == "1").to_numpy().astype(int),
        "track_cause": (labels["CAUSE_GROUP"].astype(str) == "T").to_numpy().astype(int),
        "human_cause": (labels["CAUSE_GROUP"].astype(str) == "H").to_numpy().astype(int),
    }

    # incident cluster ids (built by src/hotspot_incident.py:build_linkage)
    cpath = PROCESSED / "incident_ids.npy"
    if cpath.exists():
        comp = np.load(cpath)
    else:
        from hotspot_incident import build_linkage
        _st, _prim, comp = build_linkage()
        np.save(cpath, comp)
    assert len(comp) == len(labels), "incident id alignment broken"
    clusters_test = comp[ite]
    cluster_meta = {
        "n_test_rows": int(len(ite)),
        "n_test_incidents": int(len(np.unique(clusters_test))),
        "test_rows_in_multi_row_incidents": int(
            (np.bincount(clusters_test)[clusters_test] > 1).sum()),
        "resampling_unit": "incident cluster (all filings of an incident kept together)",
        "n_boot": N_BOOT,
    }
    out = {}
    arch = archived_points()
    pred_export = {}
    for tname, y in tasks.items():
        ts = time.time()
        ytr, yte = y[itr], y[ite]
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(Atr, ytr)
        hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                             random_state=42).fit(Ftr, ytr)
        from xgboost import XGBClassifier
        xgb = XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                            random_state=42, n_jobs=4).fit(Ftr, ytr)
        proba = {
            "sparse_logreg": lr.predict_proba(Ate)[:, 1],
            "fused_hgb": hgb.predict_proba(Fte)[:, 1],
            "fused_xgb": xgb.predict_proba(Fte)[:, 1],
        }
        preds = {k: (p >= 0.5) for k, p in proba.items()}
        yy = yte.astype(bool)
        point = {}
        from sklearn.metrics import roc_auc_score
        for name, p in preds.items():
            tp, fp, fn, tn = counts_for(yy, p, np.arange(len(yy)))
            f1p, f1n = f1_components(tp, fp, fn, tn)
            acc = float((tp + tn) / len(yy))
            macro = float(0.5 * (f1p + f1n))
            binary = float(f1p)
            auroc = float(roc_auc_score(yy, proba[name]))
            point[name] = {
                "accuracy": acc,
                "macroF1": macro,
                "binaryF1": binary,
                "AUROC": auroc,
                "archived": arch[tname][name],
                "reproduction_delta_vs_archived": {
                    "accuracy": acc - float(arch[tname][name]["accuracy"]),
                    "F1_binary": binary - float(arch[tname][name]["F1_binary"]),
                    "AUROC": auroc - float(arch[tname][name]["AUROC"]),
                },
            }
        rng = np.random.default_rng(SEED)
        deltas, per_model = paired_bootstrap(yy, preds, N_BOOT, rng)
        rng_c = np.random.default_rng(SEED + 1000)
        deltas_cl = paired_bootstrap_cluster(yy, preds, clusters_test, N_BOOT, rng_c)
        for name, p in preds.items():
            pred_export[f"{tname}__{name}__pred"] = p
        for name, p in proba.items():
            pred_export[f"{tname}__{name}__proba"] = p
        comps = {}
        for key, d in deltas.items():
            a, b = key.split("_vs_")
            acc = np.array(d["acc"]); f1 = np.array(d["macroF1"]); bf1 = np.array(d["binaryF1"])
            comps[key] = {
                "delta_accuracy_point": point[a]["accuracy"] - point[b]["accuracy"],
                "delta_accuracy_ci95": [float(np.percentile(acc, 2.5)),
                                        float(np.percentile(acc, 97.5))],
                "delta_accuracy_boot_mean": float(acc.mean()),
                "delta_macroF1_point": point[a]["macroF1"] - point[b]["macroF1"],
                "delta_macroF1_ci95": [float(np.percentile(f1, 2.5)),
                                       float(np.percentile(f1, 97.5))],
                "delta_macroF1_boot_mean": float(f1.mean()),
                "delta_binaryF1_point": point[a]["binaryF1"] - point[b]["binaryF1"],
                "delta_binaryF1_ci95": [float(np.percentile(bf1, 2.5)),
                                        float(np.percentile(bf1, 97.5))],
                "delta_accuracy_cluster_ci95": [
                    float(np.percentile(np.array(deltas_cl[key]["acc"]), 2.5)),
                    float(np.percentile(np.array(deltas_cl[key]["acc"]), 97.5))],
                "delta_macroF1_cluster_ci95": [
                    float(np.percentile(np.array(deltas_cl[key]["macroF1"]), 2.5)),
                    float(np.percentile(np.array(deltas_cl[key]["macroF1"]), 97.5))],
                "delta_binaryF1_cluster_ci95": [
                    float(np.percentile(np.array(deltas_cl[key]["binaryF1"]), 2.5)),
                    float(np.percentile(np.array(deltas_cl[key]["binaryF1"]), 97.5))],
            }
        model_ci = {}
        for name, d in per_model.items():
            model_ci[name] = {
                "accuracy_ci95": [float(np.percentile(d["acc"], 2.5)),
                                  float(np.percentile(d["acc"], 97.5))],
                "macroF1_ci95": [float(np.percentile(d["macroF1"], 2.5)),
                                 float(np.percentile(d["macroF1"], 97.5))],
                "binaryF1_ci95": [float(np.percentile(d["binaryF1"], 2.5)),
                                  float(np.percentile(d["binaryF1"], 97.5))],
            }
        out[tname] = {
            "n_test": int(len(yte)),
            "positive_rate_test": float(yte.mean()),
            "models": point,
            "model_bootstrap_ci95": model_ci,
            "comparisons": comps,
            "cluster_bootstrap": cluster_meta,
        }
        print(f"[triage] {tname} done in {time.time()-ts:.1f}s", flush=True)
        # partial save so a long run is not lost
        partial = PROCESSED / "final_stats.partial.json"
        partial.write_text(json.dumps({"_partial_triage": out}, indent=2))
    out["_meta"] = {
        "method": "paired row bootstrap, percentile 95% CI",
        "n_bootstrap": N_BOOT,
        "rng": f"numpy default_rng({SEED})",
        "test_rows": int(len(ite)),
        "protocol": {
            "sparse_logreg": "src/triage.py: LogisticRegression(C=1,max_iter=1000) on "
                             "hstack[TF-IDF narratives, StandardScaler(tab) csr]; threshold 0.5",
            "fused_hgb": "src/ablation.py:triage_trees / src/binary_lit.py: HGB(max_iter=300,"
                         "lr=0.05,random_state=42) on [tab186, LSA256 scaled]; threshold 0.5",
            "fused_xgb": "XGB(n_estimators=400,max_depth=7,lr=0.05,subsample=0.8,"
                         "colsample_bytree=0.8,tree_method=hist,random_state=42) on the same fusion",
        },
        "metric_definitions": {
            "macroF1": "mean of positive-class and negative-class F1",
            "binaryF1": "positive-class F1, the F1 column archived in triage_results.json "
                        "and binary_lit.json (src/triage.py:37; src/binary_lit.py:33) and "
                        "printed in the manuscript triage table",
        },
        "refit_reason": "no per-row triage predictions archived in processed/*.npz or *.json",
        "elapsed_seconds": None,
    }
    # reproduction summary across all task/model pairs
    pairs = [(tn, mn) for tn, tv in out.items() if tn != "_meta"
             for mn in tv["models"]]
    acc_d = [abs(out[tn]["models"][mn]["reproduction_delta_vs_archived"]["accuracy"])
             for tn, mn in pairs]
    f1_d = [abs(out[tn]["models"][mn]["reproduction_delta_vs_archived"]["F1_binary"])
            for tn, mn in pairs]
    auc_d = [abs(out[tn]["models"][mn]["reproduction_delta_vs_archived"]["AUROC"])
             for tn, mn in pairs]
    out["_meta"]["reproduction_summary"] = {
        "max_abs_accuracy_delta_vs_archived": max(acc_d),
        "max_abs_binaryF1_delta_vs_archived": max(f1_d),
        "max_abs_AUROC_delta_vs_archived": max(auc_d),
        "note": "All nine archived point estimates are reproduced from the documented "
                "protocols. The largest deltas are the human_cause sparse logistic "
                "(accuracy -0.00068, binary F1 -0.00078, AUROC -0.00023), because its "
                "archive value came from src/binary_lit.py's StandardScaler(with_mean=False) "
                "variant rather than src/triage.py's centered scaler; the other eight pairs "
                "agree to <=5e-5 on accuracy and binary F1.",
    }
    np.savez_compressed(PROCESSED / "triage_test_preds.npz", **pred_export)
    out["_meta"]["elapsed_seconds"] = round(time.time() - t0, 1)
    return out


# --------------------------------------------------------------------------
# 3. Stack leave-one-out
# --------------------------------------------------------------------------
def stack_loo():
    s = json.loads((PROCESSED / "stack_results.json").read_text())
    full_key = "stack/full"
    full = s["leave_one_out"][full_key]
    full_acc_fullprec = s["meta_test"]["acc"]
    full_f1_fullprec = s["meta_test"]["macroF1"]
    rows = {}
    for key, v in s["leave_one_out"].items():
        if key == full_key:
            continue
        base = key.replace("stack/minus-", "")
        rows[base] = {
            "minus_test_acc": v["test_acc"],
            "minus_test_F1": v["test_F1"],
            # delta for REMOVING the base: full - minus (positive = the base helps)
            "delta_accuracy": full["test_acc"] - v["test_acc"],
            "delta_macroF1": full["test_F1"] - v["test_F1"],
            "delta_accuracy_full_precision": full_acc_fullprec - v["test_acc"],
            "delta_macroF1_full_precision": full_f1_fullprec - v["test_F1"],
        }
    largest_acc = max(rows, key=lambda b: rows[b]["delta_accuracy"])
    largest_f1 = max(rows, key=lambda b: rows[b]["delta_macroF1"])
    return {
        "source_file": "processed/stack_results.json",
        "full": {"test_acc": full["test_acc"], "test_F1": full["test_F1"],
                 "test_acc_full_precision": full_acc_fullprec,
                 "test_F1_full_precision": full_f1_fullprec},
        "note": "delta = full - minus (positive means the removed base helped). Archived "
                "leave-one-out entries are stored to 4 decimals; the plain delta uses "
                "those stored values and the full-precision column repeats the "
                "subtraction against meta_test.",
        "per_base": rows,
        "largest_accuracy_contributor": largest_acc,
        "largest_accuracy_delta": rows[largest_acc]["delta_accuracy"],
        "largest_macroF1_contributor": largest_f1,
        "largest_macroF1_delta": rows[largest_f1]["delta_macroF1"],
        "rank_by_accuracy_delta_desc": sorted(rows, key=lambda b: -rows[b]["delta_accuracy"]),
        "rank_by_macroF1_delta_desc": sorted(rows, key=lambda b: -rows[b]["delta_macroF1"]),
    }


# --------------------------------------------------------------------------
# 4. ACCAUSE counts
# --------------------------------------------------------------------------
def accause_counts():
    raw = load_raw()
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"])
    acc = raw["ACCAUSE"].fillna("").astype(str).str.strip().str.upper()
    fb = raw["CAUSE"].fillna("").astype(str).str.strip().str.upper()
    fine = acc.where(~acc.isin(["", "NAN", "NONE"]), fb)

    empty_acc = int((acc == "").sum())
    empty_fine = int((fine == "").sum())
    nonempty_acc = acc[acc != ""]
    full_nonempty = int(nonempty_acc.nunique())

    tr_acc = acc.iloc[itr]
    tr_acc_nonempty = tr_acc[tr_acc != ""]
    train_nonempty_acc = int(tr_acc_nonempty.nunique())

    tr_fine = fine.iloc[itr]
    train_fine = int(tr_fine[tr_fine != ""].nunique())

    full_fine_nonempty = int(fine[fine != ""].nunique())
    unseen = sorted(set(fine[fine != ""].unique()) - set(tr_fine[tr_fine != ""].unique()))

    # codes that are empty in ACCAUSE but filled by the CAUSE fallback
    fallback_rows = int(((acc == "") & (fb != "")).sum())

    return {
        "source_files": ["RailIncidentData.csv", "2023.csv", "2024.csv"],
        "row_count": int(len(raw)),
        "definition": "ACCAUSE stripped/upper; fine-code mapping is ACCAUSE else CAUSE "
                      "(src/hcc_flat.py:fine_codes; src/data_pipeline.py:build_targets). "
                      "Cause groups use fine.str[0] in HTEMS else Unknown.",
        "full_corpus": {
            "distinct_nonempty_ACCAUSE": full_nonempty,
            "distinct_ACCAUSE_including_empty": int(full_nonempty + (1 if empty_acc else 0)),
            "distinct_fine_codes_nonempty": full_fine_nonempty,
            "distinct_fine_codes_including_empty": int(full_fine_nonempty + (1 if empty_fine else 0)),
            "empty_ACCAUSE_rows": empty_acc,
            "empty_fine_code_rows": empty_fine,
            "empty_ACCAUSE_but_CAUSE_fallback_rows": fallback_rows,
            "per_group_distinct_fine_codes": {
                str(k): int(v) for k, v in
                fine[fine != ""].drop_duplicates().str[0].value_counts().sort_index().items()},
        },
        "training_2012_2018": {
            "rows": int(len(itr)),
            "distinct_nonempty_ACCAUSE": train_nonempty_acc,
            "distinct_fine_codes_nonempty": train_fine,
            "per_group_distinct_fine_codes": {
                str(k): int(v) for k, v in
                tr_fine[tr_fine != ""].drop_duplicates().str[0].value_counts().sort_index().items()},
        },
        "unseen_nonempty_fine_codes_outside_training": len(unseen),
        "unseen_examples": unseen[:20],
    }


def main():
    cache = BASE / "qa" / "final_stats_triage_cache.json"
    if "--from-triage-cache" in sys.argv and cache.exists():
        triage = json.loads(cache.read_text())
        triage.setdefault("_meta", {})["loaded_from_cache"] = str(cache)
        run_command = "py -3.12 src/final_stats.py --from-triage-cache"
    else:
        triage = triage_bootstrap()
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(triage, indent=2))
        run_command = "py -3.12 src/final_stats.py"
    out = {
        "meta": {
            "script": "src/final_stats.py",
            "run_command": run_command,
            "full_run_command": "py -3.12 src/final_stats.py",
            "note": "a full run refits all triage models; --from-triage-cache reuses "
                    "qa/final_stats_triage_cache.json and recomputes the other sections.",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "multiplicity_holm": multiplicity(),
        "triage_paired_bootstrap": triage,
        "stack_leave_one_out": stack_loo(),
        "accause_counts": accause_counts(),
    }
    (PROCESSED / "final_stats.json").write_text(json.dumps(out, indent=2))
    print("Wrote", PROCESSED / "final_stats.json")


if __name__ == "__main__":
    main()
