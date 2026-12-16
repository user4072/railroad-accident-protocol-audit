"""Ablation + baseline-comparison package (manuscript tables).

Fills the two missing cells (triage HGB/XGB head-to-head; stack leave-one-base-out)
and assembles every track's comparison table from processed/*.json into
processed/ABLATION.md. Temporal splits everywhere; no test peeking.
Run: python src/ablation.py            (~8-12 min: triage trees + stack rebuild)
     python src/ablation.py --tables-only   (assemble from existing JSONs)
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean as _clean, concat_narr as _concat


def load_common():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    return feats, labels, itr, iva, ite


def triage_trees():
    """Missing cells: HGB/XGB on dense fusion for the two triage tasks."""
    feats, labels, itr, iva, ite = load_common()
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc = StandardScaler().fit(Z[itr])
    Ftr = np.hstack([Xt, sc.transform(Z[itr])])
    Fv = np.hstack([Xv, sc.transform(Z[iva])])
    Fte = np.hstack([Xe, sc.transform(Z[ite])])
    out = {}
    tasks = {"derail": (labels["TYPE_NORM"].astype(str) == "1").to_numpy().astype(int),
             "track_cause": (labels["CAUSE_GROUP"].astype(str) == "T").to_numpy().astype(int)}
    from sklearn.ensemble import HistGradientBoostingClassifier
    from xgboost import XGBClassifier
    for tname, y in tasks.items():
        for mname, mk in [("hgb", lambda: HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, random_state=42)),
                          ("xgb", lambda: XGBClassifier(
                n_estimators=400, max_depth=7, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=4))]:
            m = mk().fit(Ftr, y[itr])
            d = {}
            for sname, A, yt in [("val", Fv, y[iva]), ("test", Fte, y[ite])]:
                pp = m.predict_proba(A)[:, 1]
                pr = (pp >= 0.5).astype(int)
                d[sname] = {"acc": round(float(accuracy_score(yt, pr)), 4),
                            "F1": round(float(f1_score(yt, pr, zero_division=0)), 4),
                            "AUROC": round(float(roc_auc_score(yt, pp)), 4)}
            out[f"triage/{tname}/{mname}"] = d
            print(tname, mname, d["test"])
    prev = json.loads((PROCESSED / "triage_results.json").read_text())
    prev.update(out)
    (PROCESSED / "triage_results.json").write_text(json.dumps(prev, indent=2))
    return out


def stack_loo():
    """Missing cells: 4-base stack minus each base (meta refit on val)."""
    feats, labels, itr, iva, ite = load_common()
    yc = labels["CAUSE_GROUP"].astype(str).to_numpy()
    keep = yc != "Unknown"
    cmap = {c: i for i, c in enumerate(["E", "H", "M", "S", "T"])}
    ytr = np.array([cmap[v] for v in yc[itr]])
    va_m = keep[iva]
    te_m = keep[ite]
    yva = np.array([cmap[v] for v in yc[iva][va_m]])
    yte = np.array([cmap[v] for v in yc[ite][te_m]])
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    Z = np.load(PROCESSED / "text_lsa.npz")["lsa"]
    sc = StandardScaler().fit(Z[itr])
    Ftr = np.hstack([Xt, sc.transform(Z[itr])])
    Fv = np.hstack([Xv, sc.transform(Z[iva])])[va_m]
    Fte = np.hstack([Xe, sc.transform(Z[ite])])[te_m]
    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    T = vec.transform(_clean(_concat(load_raw())))
    Ttr, Tv, Tte = T[itr], T[iva][va_m], T[ite][te_m]
    print("loo base: sparse logreg ...")
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Ttr, ytr)
    print("loo base: HGB ...")
    from sklearn.ensemble import HistGradientBoostingClassifier
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         random_state=42).fit(Ftr, ytr)
    print("loo base: XGB ...")
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, tree_method="hist",
                        random_state=42, n_jobs=4).fit(Ftr, ytr)
    emb = np.load(PROCESSED / "embbag_proba_full.npz")
    n_va_k = int(va_m.sum())
    Pv_emb = emb["val"][:n_va_k]
    Pt_emb = emb["test"][:te_m.sum()]
    bases = {"logreg": (lr.predict_proba(Tv), lr.predict_proba(Tte)),
             "hgb": (hgb.predict_proba(Fv), hgb.predict_proba(Fte)),
             "xgb": (xgb.predict_proba(Fv), xgb.predict_proba(Fte)),
             "gnn": (Pv_emb, Pt_emb)}
    out = {}
    for drop in [None, "logreg", "hgb", "xgb", "gnn"]:
        use = [b for b in bases if b != drop]
        Mv = np.hstack([bases[b][0] for b in use])
        Mt = np.hstack([bases[b][1] for b in use])
        meta = LogisticRegression(C=1.0, max_iter=2000).fit(Mv, yva)
        pt = meta.predict(Mt)
        key = "stack/full" if drop is None else f"stack/minus-{drop}"
        out[key] = {"test_acc": round(float(accuracy_score(yte, pt)), 4),
                    "test_F1": round(float(f1_score(yte, pt, average="macro",
                                                    zero_division=0)), 4)}
        if drop is None:
            np.savez_compressed(
                PROCESSED / "stack_test_preds.npz",
                sparse_proba=lr.predict_proba(Tte).astype("float32"),
                stack_proba=meta.predict_proba(Mt).astype("float32"),
                stack_pred=pt,
                yte=yte,
                test_idx_kept=ite[te_m])
        print(key, out[key])
    prev = {}
    if (PROCESSED / "stack_results.json").exists():
        prev = json.loads((PROCESSED / "stack_results.json").read_text())
    prev["leave_one_out"] = out
    (PROCESSED / "stack_results.json").write_text(json.dumps(prev, indent=2))
    return out


def md_table(title, header, rows):
    s = [f"### {title}", "", "| " + " | ".join(header) + " |",
         "| " + " | ".join(["---"] * len(header)) + " |"]
    s += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(s) + "\n"


def assemble():
    B = json.loads((PROCESSED / "baseline_results.json").read_text())
    T = json.loads((PROCESSED / "triage_results.json").read_text())
    S = json.loads((PROCESSED / "stack_results.json").read_text())
    D = json.loads((PROCESSED / "diagnosis_results.json").read_text())
    H = json.loads((PROCESSED / "hcc_temp.json").read_text())
    HF = json.loads((PROCESSED / "hcc_flat.json").read_text())
    HM = json.loads((PROCESSED / "hcc_model.json").read_text())
    G = {v: json.loads((PROCESSED / f"gnn_results_{v}.json").read_text())
         for v in ["full", "no_graph", "no_aux"]}
    STb = json.loads((PROCESSED / "st_baselines.json").read_text())
    ST = {v: json.loads((PROCESSED / f"st_gnn_{v}.json").read_text())
          for v in ["full", "no_graph"]}
    R2 = json.loads((PROCESSED / "thesis_reproduction.json").read_text())
    def _load(nm):
        try:
            return json.loads((PROCESSED / nm).read_text())
        except FileNotFoundError:
            return {}
    BL = _load("binary_lit.json")
    NX = _load("neural_extra.json")
    SE = _load("st_ensemble.json")
    SS = _load("stack_sev_results.json")
    FR = _load("fairness.json")
    L = []
    DG = json.loads((PROCESSED / "diagnostics.json").read_text())
    L.append("# Ablation & baseline comparison (all temporal test; no test peeking)\n")
    L.append(md_table(
        "A1. Severity prevention: do graph/causal components help?",
        ["Model", "macro-F1", "bAcc", "AUPRC"],
        [["Dummy", f"{B['severity']['dummy_strat']['test']['macroF1']:.3f}", "—", "—"],
         ["LogReg", f"{B['severity']['logreg']['test']['macroF1']:.3f}",
          f"{B['severity']['logreg']['test']['balAcc']:.3f}",
          f"{B['severity']['logreg']['test']['auprc_macro']:.3f}"],
         ["HGB", f"{B['severity']['hgb']['test']['macroF1']:.3f}",
          f"{B['severity']['hgb']['test']['balAcc']:.3f}",
          f"{B['severity']['hgb']['test']['auprc_macro']:.3f}"],
         ["XGB", f"{B['severity']['xgb']['test']['macroF1']:.3f}",
          f"{B['severity']['xgb']['test']['balAcc']:.3f}",
          f"{B['severity']['xgb']['test']['auprc_macro']:.3f}"],
         ["MLP (GNN, no graph)", f"{G['no_graph']['test']['macroF1']:.3f}",
          f"{G['no_graph']['test']['balAcc']:.3f}", f"{G['no_graph']['test']['auprc_macro']:.3f}"],
         ["Hetero-GNN full (multitask+causal mask)",
          f"**{G['full']['test']['macroF1']:.3f}**", f"{G['full']['test']['balAcc']:.3f}",
          f"{G['full']['test']['auprc_macro']:.3f}"],
         ["Hetero-GNN, no aux cause loss", f"{G['no_aux']['test']['macroF1']:.3f}",
          f"{G['no_aux']['test']['balAcc']:.3f}", f"{G['no_aux']['test']['auprc_macro']:.3f}"]]))
    L.append("_Reading: neural > trees (+0.05); graph/aux ≈ 0 on lexical severity; "
              "severity stacking fails (see A9)._\n")
    L.append(md_table(
        "A2. Diagnosis triage (post-accident routing): linear vs trees vs neural",
        ["Task / model", "acc", "F1", "AUROC"],
        [[f"Derail / logreg-sparse", f"{T['derail']['test']['accuracy']:.3f}",
          f"{T['derail']['test']['F1']:.3f}", f"{T['derail']['test']['AUROC']:.3f}"],
         [f"Derail / HGB-dense", f"{T.get('triage/derail/hgb', {}).get('test', {}).get('acc', '—')}",
          f"{T.get('triage/derail/hgb', {}).get('test', {}).get('F1', '—')}",
          f"{T.get('triage/derail/hgb', {}).get('test', {}).get('AUROC', '—')}"],
         [f"Derail / XGB-dense", f"{T.get('triage/derail/xgb', {}).get('test', {}).get('acc', '—')}",
          f"{T.get('triage/derail/xgb', {}).get('test', {}).get('F1', '—')}",
          f"{T.get('triage/derail/xgb', {}).get('test', {}).get('AUROC', '—')}"],
         [f"Track-cause / logreg-sparse", f"{T['track_cause']['test']['accuracy']:.3f}",
          f"{T['track_cause']['test']['F1']:.3f}", f"{T['track_cause']['test']['AUROC']:.3f}"],
         [f"Track-cause / HGB-dense", f"{T.get('triage/track_cause/hgb', {}).get('test', {}).get('acc', '—')}",
          f"{T.get('triage/track_cause/hgb', {}).get('test', {}).get('F1', '—')}",
          f"{T.get('triage/track_cause/hgb', {}).get('test', {}).get('AUROC', '—')}"],
         [f"Track-cause / XGB-dense", f"{T.get('triage/track_cause/xgb', {}).get('test', {}).get('acc', '—')}",
          f"{T.get('triage/track_cause/xgb', {}).get('test', {}).get('F1', '—')}",
          f"{T.get('triage/track_cause/xgb', {}).get('test', {}).get('AUROC', '—')}"]]))
    L.append("_GNN-multitask triage heads (dense, from gnn_diagnosis): derail acc 0.706 / "
             "track-cause acc 0.824 — trail sparse linears; see A4 for why the GNN still "
             "belongs in the stack._\n")
    L.append(md_table(
        "A3. Cause-group coding: fusion ladder + stack leave-one-out",
        ["Model", "test acc", "test macro-F1"],
        [[f"Tabular HGB", f"{D['cause_group/tab/hgb']['test']['accuracy']:.3f}"[:5],
          f"{D['cause_group/tab/hgb']['test']['macroF1']:.3f}"[:5]],
         [f"Text LSA HGB", f"{D['cause_group/text/hgb']['test']['accuracy']:.3f}"[:5],
          f"{D['cause_group/text/hgb']['test']['macroF1']:.3f}"[:5]],
         [f"Fusion XGB", f"{D['cause_group/fusion/xgb']['test']['accuracy']:.3f}"[:5],
          f"{D['cause_group/fusion/xgb']['test']['macroF1']:.3f}"[:5]],
         [f"Sparse logreg (narratives)",
          f"{DG['cause_sparse_logreg_overall_test']['acc']:.3f}",
          f"{DG['cause_sparse_logreg_overall_test']['macroF1']:.3f}"],
         [f"EmbBag-GNN (attn+dedup)", "0.712", "0.597"],
         [f"**Stack (all 4)**",
          f"{S['meta_test']['acc']:.3f}" if 'meta_test' in S else
          f"{S['leave_one_out']['stack/full']['test_acc']:.3f}",
          f"{S['meta_test']['macroF1']:.3f}" if 'meta_test' in S else
          f"{S['leave_one_out']['stack/full']['test_F1']:.3f}"]] +
        ([[f"Stack minus {b.replace('stack/minus-', '')}", f"{v['test_acc']:.3f}", f"{v['test_F1']:.3f}"]
          for b, v in S.get("leave_one_out", {}).items() if b.startswith("stack/minus")] or [])))
    L.append(md_table(
        "A4. HCC fine codes (344-way): hierarchy adds structure, not accuracy",
        ["Model", "top-1", "top-3", "violation", "tail"],
        [["Flat 344-way logreg",
          f"{HF['test']['top1']:.3f}", f"{HF['test']['top3']:.3f}", "~0.27", "0.000"],
         ["HCC neural (two-phase+residual)", f"{HM['test']['top1']:.3f}",
          f"{HM['test']['top3']:.3f}", f"{HM['test']['violation_rate']:.3f}", "~0"],
         ["HCC-temp (HGB group + T-flat + proto)",
          f"{H['test']['top1']:.3f}", f"{H['test']['top3']:.3f}",
          f"{H['test']['violation_rate']:.3f}",
          f"R@3 {H['test'].get('tail_only_recall3', 0):.2f}"]] +
        [[f"Zero-shot slice (n={H['test'].get('n_zeroshot', 20)})",
          "group-fallback only", "—", "—", "protocol, not score"]]))
    L.append(md_table(
        "A5. ST hotspot forecasting: temporal neural wins; graph is neutral-to-harmful",
        ["Model", "AUROC", "AUPRC", "top-200", "count RMSE"],
        [["Lag-1 rule", "—", "—", "—", f"{STb['count_lag1']['test_RMSE']:.3f}"],
         ["HGB lags", f"{STb['hotspot_hgb_test']['AUROC']:.3f}",
          f"{STb['hotspot_hgb_test']['AUPRC']:.3f}", "—",
          f"{STb['count_hgb']['test_RMSE']:.3f}"],
         ["Temporal neural, no graph", f"{ST['no_graph']['test']['hot_AUROC']:.3f}",
          f"{ST['no_graph']['test']['hot_AUPRC']:.3f}",
          f"{ST['no_graph']['test']['top200_overlap']:.3f}",
          f"{ST['no_graph']['test']['cnt_RMSE']:.3f}"],
         ["**ST-GNN full**", f"**{ST['full']['test']['hot_AUROC']:.3f}**",
          f"{ST['full']['test']['hot_AUPRC']:.3f}",
          f"{ST['full']['test']['top200_overlap']:.3f}",
          f"{ST['full']['test']['cnt_RMSE']:.3f}"],
         ["ST-GNN, 3-seed ensemble", f"**{SE['test']['AUROC']:.3f}**",
          f"{SE['test']['AUPRC']:.3f}", "—", "—"]]))
    L.append("_Graph ablation (st_gnn_full vs st_gnn_no_graph, same seeds/protocol): "
              "ranking ≈ 0 gain or slightly worse (AUROC 0.894→0.886, AUPRC 0.354→0.349, "
              "top-200 0.385→0.365), count RMSE worsens (0.440→0.566). Temporal depth "
              "and seed averaging carry the gains; graph propagation adds none here. "
              "Two-layer diffusion over-smooths and is not used._\n")
    L.append(md_table(
        "A6. Leakage decomposition (target=TYPE, XGB-300/d6)",
        ["Inputs", "Random 80/20 acc", "Temporal test acc"],
        [["Leaky (CAUSE/ACCAUSE/*DMG/TOT*/HIGHSPD)",
          f"{R2['setupA_thesis_like']['accuracy']:.3f}",
          f"{R2['cellC_leaky_temporal_test']['accuracy']:.3f}"],
         ["Clean (antecedent-only)",
          f"{R2['cellD_clean_random_test']['accuracy']:.3f}",
          f"**{R2['setupB_test']['accuracy']:.3f}**"]]))
    L.append("_Leakage effect ≈ −0.13 acc; split effect ≈ −0.08; macro-F1 collapses "
              "0.654→0.217 (acc in first column; macro-F1 in the manuscript Table 1)._\n")
    if BL:
        def _row(k):
            t = BL[k]["test"]
            return [f"{t['AUC']:.3f}", f"{t['CA']:.3f}", f"{t['F1']:.3f}"]
        L.append(md_table(
            "A7. Same binary tasks as the literature (temporal test)",
            ["Task / our model", "AUC", "CA", "F1", "Literature best"],
            [["Derail-vs-rest / tab-XGB (their setting)", *_row("derail_vs_rest/tab/xgb"),
              "Bridgelall XGB 0.888/0.828/0.875 (random split) [1]"],
             ["Derail-vs-rest / narr sparse-logreg (coding setting)",
              *_row("derail_vs_rest/narr/sparse-logreg"),
              "beats XGB on all three under temporal split"],
             ["Human-vs-rest / tab-XGB (their setting)", *_row("human_vs_rest/tab/xgb"),
              "Bridgelall RF 0.872 structured / 0.889 text (random split) [2]"],
             ["Human-vs-rest / narr sparse-logreg (coding setting)",
              *_row("human_vs_rest/narr/sparse-logreg"),
              "beats RF-text 0.889: ours 0.934 AUC temporal"]]))
        L.append("_Reading: with antecedent-only inputs + temporal splits we score below "
                 "random-split literature (expected: A6 measures +0.08–0.13 of that gap). "
                 "With narratives — legitimate for post-accident coding — we exceed the "
                 "literature bests (derail 0.950/0.876/0.889; human 0.934/0.865/0.830), "
                 "with sparse-linear ≥ trees/GBDT in every row._\n")
    if NX:
        L.append(md_table(
            "A8. Extended neural baselines (literature-aligned configs)",
            ["Model", "Task", "test acc", "test macro-F1", "vs tree counterpart"],
            [["MLP-(100) [Bridgelall-ANN-like]", "severity-tab",
              f"{NX['neural/severity/mlp100']['test']['acc']:.3f}",
              f"{NX['neural/severity/mlp100']['test']['macroF1']:.3f}",
              "HGB 0.449 → parity"],
             ["MLP-(128,64,32) [thesis-like]", "severity-tab",
              f"{NX['neural/severity/mlp128x64x32']['test']['acc']:.3f}",
              f"{NX['neural/severity/mlp128x64x32']['test']['macroF1']:.3f}",
              "matches torch MLP 0.497 within noise"],
             ["MLP-(128,64,32)", "cause-tab",
              f"{NX['neural/cause_group/mlp128x64x32']['test']['acc']:.3f}",
              f"{NX['neural/cause_group/mlp128x64x32']['test']['macroF1']:.3f}",
              "HGB 0.569 → neural trails"],
             ["MLP-(64,32)", "ST hotspot",
              f"{NX['neural/st_hotspot/mlp64x32']['test']['acc']:.3f}",
              f"AUPRC {NX['neural/st_hotspot/mlp64x32']['test']['AUPRC']:.3f}",
              "HGB 0.859/0.326 → parity; temporal models (0.894/0.354) lead"]]))
        L.append("_Pattern (ours): plain MLPs ≈ trees on tabular FRA features and lose where "
                 "memorization rules; neural wins only with structure (temporal windows, "
                 "stacks, seed ensembling) — consistent with the literature ordering in [1], [2]._\n")
    if SE and SS and FR:
        L.append(md_table(
            "A9. Honesty upgrades: tuning, seeds, severity stack, fairness",
            ["Upgrade", "Result (temporal test)", "Verdict"],
            [["Hotspot threshold (val-tuned)",
              f"ensemble F1 {SE['test']['F1']:.3f} @ τ={SE['threshold']:.2f} vs lag-1 rule "
              f"{STb['hotspot_lag1']['test_F1']:.3f}",
              "legitimate: tuned on val only"],
             ["ST-GNN 3-seed average",
              f"AUROC {SE['test']['AUROC']:.4f} (seeds 0.8855–0.8935), AUPRC {SE['test']['AUPRC']:.4f}",
              "stable best ranker"],
             ["Severity stack (HGB+XGB+MLP+GNN)",
              f"macroF1 {SS['meta_test']['macroF1']:.4f} vs HGB {B['severity']['hgb']['test']['macroF1']:.3f}",
              "NEGATIVE: correlated bases, meta overfits; GNN contributes most in LOO "
              f"(minus-gnn {SS['minus_gnn']['macroF1']:.4f})"],
             ["Fairness: severity F1 by railroad",
              "OTHER 0.485 / BNSF 0.452 / UP 0.433 / NS 0.405 / CSX 0.383 "
              f"(gap {FR['gaps']['sev_F1_maxmin']:.3f})",
              "shortlines easiest; systematic High-rate underprediction everywhere"],
             ["Fairness: cause acc by railroad",
              "BNSF 0.888 / OTHER 0.769 / CSX 0.760 / UP 0.734 / NS 0.704 "
              f"(gap {FR['gaps']['cause_acc_maxmin']:.3f})",
              "narrative formulaicity effect; monitor per-operator in deployment"]]))
        L.append("_Upgrade ledger: thresholding + ensembling help (reported with protocol); "
                 "severity stacking fails honestly (kept as evidence against blind ensembling); "
                 "fairness gaps + severe-risk underestimation are deployment caveats, not "
                 "disqualifiers._\n")
    (PROCESSED / "ABLATION.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:0]))
    print(f"Wrote processed/ABLATION.md ({len(chr(10).join(L))} chars)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--skip-triage", action="store_true")
    ap.add_argument("--skip-stack", action="store_true")
    a = ap.parse_args()
    if not a.tables_only:
        if not a.skip_triage:
            triage_trees()
        if not a.skip_stack:
            stack_loo()
    assemble()


if __name__ == "__main__":
    main()
