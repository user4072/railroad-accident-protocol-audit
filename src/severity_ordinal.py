"""severity_ordinal: can the removed neural severity methods be made to work
under the honest protocol?

Two variants the previous version never tested, both suggested by the referee
(M9): (a) balanced-softmax / logit-adjusted training (Menon et al. 2021), the
natural comparator for the prior-correction work, and (b) an ordinal
cumulative-link head, since the severity tiers are ordered (Low < Medium <
High) and macro-F1 ignores that ordering. Quadratic-weighted kappa is reported
for every model, as requested.

Protocol is identical to severity_v2: antecedent-only features from
baselines.build_X, the fixed temporal split, early stopping and threshold
offsets tuned on validation only, test scored once, five seeds.

Run:  py -3.12 src/severity_ordinal.py
Writes processed/severity_ordinal.json. Touches no other artifact.
"""
import json
import sys
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (cohen_kappa_score, f1_score,
                             average_precision_score)
from sklearn.preprocessing import label_binarize

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, str(Path(ROOT) / "src"))

from config import PROCESSED
from severity_v2 import (BATCH, CLASS_NAMES, EPOCHS_MLP, PATIENCE, SEEDS,
                         basic_metrics, ece_score, load_data, tune_thresholds)

N_BOOT = 2000
# severity_v2 class-index order is [High, Low, Medium]; ordinal rank is
# Low=0 < Medium=1 < High=2.
ORD_OF_IDX = {0: 2, 1: 0, 2: 1}


def macro_auprc(y, proba):
    Y = label_binarize(y, classes=[0, 1, 2])
    per = [average_precision_score(Y[:, i], proba[:, i]) for i in range(3)]
    return float(np.mean(per))


def qwk(y_idx, pred_idx):
    yo = np.array([ORD_OF_IDX[v] for v in y_idx])
    po = np.array([ORD_OF_IDX[v] for v in pred_idx])
    return float(cohen_kappa_score(yo, po, weights="quadratic"))


def class_weights(y, n=3):
    w = 1.0 / np.bincount(y, minlength=n).astype(np.float32)
    return w / w.sum() * n


class MLP(nn.Module):
    """128-64-128 body (same as severity_v2's deep MLP) with a pluggable head."""

    def __init__(self, d_in, head="softmax", p_drop=0.2):
        super().__init__()
        blocks, prev = [], d_in
        for u in (128, 64, 128):
            blocks += [nn.Linear(prev, u), nn.LayerNorm(u), nn.ReLU(),
                       nn.Dropout(p_drop)]
            prev = u
        self.body = nn.Sequential(*blocks)
        self.head = head
        self.out = nn.Linear(prev, 3 if head == "balanced" else 2)

    def forward(self, x):
        return self.out(self.body(x))


def train_variant(variant, seed, Xt, yt_idx, Xv, yv_idx, Xe):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    XtT = torch.from_numpy(Xt).float().to(dev)
    XvT = torch.from_numpy(Xv).float().to(dev)
    XeT = torch.from_numpy(Xe).float().to(dev)
    model = MLP(Xt.shape[1], variant).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)

    if variant == "balanced":
        yt_ord = np.array([ORD_OF_IDX[v] for v in yt_idx])
        yv_ord = np.array([ORD_OF_IDX[v] for v in yv_idx])
        ytT = torch.from_numpy(yt_ord).long().to(dev)
        yvT = torch.from_numpy(yv_ord).long().to(dev)
        pi = torch.from_numpy(np.bincount(yt_ord, minlength=3) / len(yt_ord))
        log_pi = torch.log(pi).float().to(dev)
        loss_fn = nn.CrossEntropyLoss()
    else:  # ordinal cumulative link
        yt_ord = np.array([ORD_OF_IDX[v] for v in yt_idx])
        yv_ord = np.array([ORD_OF_IDX[v] for v in yv_idx])
        yt_ge = torch.from_numpy(np.stack([(yt_ord >= 1), (yt_ord >= 2)],
                                          1).astype(np.float32)).to(dev)
        yv_ge = np.stack([(yv_ord >= 1), (yv_ord >= 2)], 1).astype(np.float32)
        loss_fn = nn.BCEWithLogitsLoss()

    def forward_loss(b):
        out = model(XtT[b])
        if variant == "balanced":
            return loss_fn(out + log_pi, ytT[b])
        return loss_fn(out, yt_ge[b])

    def predict(XT, n):
        with torch.no_grad():
            out = model(XT)
        if variant == "balanced":
            # trained on ordinal targets, so probabilities are [Low, Medium, High]
            pr = torch.softmax(out + log_pi, 1).cpu().numpy()
            return pr[:, [2, 0, 1]]  # ordinal [L,M,H] -> class-index [H,L,M]
        s = torch.sigmoid(out).cpu().numpy()
        p_low = 1 - s[:, 0]
        p_med = np.clip(s[:, 0] - s[:, 1], 1e-9, None)
        p_high = s[:, 1]
        pr_ord = np.stack([p_low, p_med, p_high], 1)
        pr_ord = pr_ord / pr_ord.sum(1, keepdims=True)
        return pr_ord[:, [2, 0, 1]]  # ordinal [L,M,H] -> class-index [H,L,M]

    best_f1, best_state, patience = -1.0, None, 0
    n = len(yt_idx)
    for ep in range(EPOCHS_MLP):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = forward_loss(b)
            loss.backward()
            opt.step()
        model.eval()
        pv = predict(XvT, len(yv_idx))
        f1 = f1_score(yv_idx, pv.argmax(1), average="macro")
        if f1 > best_f1 + 1e-4:
            best_f1 = f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return predict(XeT, len(Xe)), predict(XvT, len(yv_idx)), ep + 1


def boot_ci(a, lo=2.5, hi=97.5):
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def paired_macro_f1(y, pA, pB, n_boot=N_BOOT, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        d[b] = (f1_score(yb, pA[idx], average="macro")
                - f1_score(yb, pB[idx], average="macro"))
    return {"point": float(f1_score(y, pA, average="macro")
                           - f1_score(y, pB, average="macro")),
            "ci95": boot_ci(d),
            "boot_sd": float(np.std(d, ddof=1)),
            "tost_p_margin_0.01": float(max((d >= 0.01).mean(),
                                            (d <= -0.01).mean())),
            "tost_margin": 0.01}


def main():
    t0 = time.time()
    _feats, _labels, (itr, iva, ite), (Xt, Xv, Xe), ysev, _yc, _yck = load_data()
    yt_idx, yv_idx, ye_idx = ysev[itr], ysev[iva], ysev[ite]
    Xt, Xv, Xe = np.asarray(Xt, np.float32), np.asarray(Xv, np.float32), np.asarray(Xe, np.float32)
    out = {"meta": {"script": "src/severity_ordinal.py", "seeds": SEEDS,
                    "run_command": "py -3.12 src/severity_ordinal.py",
                    "note": ("same antecedent-only inputs and temporal split as "
                             "severity_v2; early stopping and offsets on "
                             "validation only")},
           "variants": {}, "baselines": {}}

    # ---------------- baselines: HGB (headline config) / logreg -----------
    for name, factory in [
            ("hgb", None),
            ("logreg_l2", lambda: LogisticRegression(max_iter=2000, C=1.0))]:
        if name == "hgb":
            pvs, pes = [], []
            for s in SEEDS:
                m = HistGradientBoostingClassifier(
                    max_iter=400, learning_rate=0.05, random_state=s).fit(Xt, yt_idx)
                pvs.append(m.predict_proba(Xv)); pes.append(m.predict_proba(Xe))
            pv, pe = np.mean(pvs, axis=0), np.mean(pes, axis=0)
        else:
            m = factory().fit(Xt, yt_idx)
            pv, pe = m.predict_proba(Xv), m.predict_proba(Xe)
        off, _ = tune_thresholds(pv, yv_idx)
        pt = (np.log(np.clip(pe, 1e-12, 1)) + off).argmax(1)
        out["baselines"][name] = {
            "macroF1_argmax": float(f1_score(ye_idx, pe.argmax(1), average="macro")),
            "macroF1_tuned": float(f1_score(ye_idx, pt, average="macro")),
            "macroAUPRC": macro_auprc(ye_idx, pe),
            "QWK_argmax": qwk(ye_idx, pe.argmax(1)),
            "QWK_tuned": qwk(ye_idx, pt),
            "ECE10": float(ece_score(pe, ye_idx))}

    # ---------------- neural variants over seeds --------------------------
    avg_test, avg_val = {}, {}
    for variant in ("balanced", "ordinal"):
        seeds = []
        test_probas, val_probas = [], []
        for s in SEEDS:
            t1 = time.time()
            pte, pva, eps = train_variant(variant, s, Xt, yt_idx, Xv, yv_idx, Xe)
            off, _ = tune_thresholds(pva, yv_idx)
            pt = (np.log(np.clip(pte, 1e-12, 1)) + off).argmax(1)
            seeds.append({
                "seed": s, "epochs": eps,
                "macroF1_argmax": float(f1_score(ye_idx, pte.argmax(1), average="macro")),
                "macroF1_tuned": float(f1_score(ye_idx, pt, average="macro")),
                "macroAUPRC": macro_auprc(ye_idx, pte),
                "QWK_argmax": qwk(ye_idx, pte.argmax(1)),
                "QWK_tuned": qwk(ye_idx, pt),
                "ECE10": float(ece_score(pte, ye_idx))})
            test_probas.append(pte)
            val_probas.append(pva)
            print(f"[ordinal] {variant} seed {s}: argmax {seeds[-1]['macroF1_argmax']:.4f} "
                  f"tuned {seeds[-1]['macroF1_tuned']:.4f} "
                  f"({time.time()-t1:.0f}s)", flush=True)
        pte_avg = np.mean(test_probas, 0)
        pva_avg = np.mean(val_probas, 0)
        avg_test[variant], avg_val[variant] = pte_avg, pva_avg
        off, _ = tune_thresholds(pva_avg, yv_idx)
        pt = (np.log(np.clip(pte_avg, 1e-12, 1)) + off).argmax(1)
        out["variants"][variant] = {
            "seeds": seeds,
            "seed_mean_macroF1_argmax": float(np.mean([r["macroF1_argmax"] for r in seeds])),
            "seed_sd_macroF1_argmax": float(np.std([r["macroF1_argmax"] for r in seeds], ddof=1)),
            "seed_mean_macroF1_tuned": float(np.mean([r["macroF1_tuned"] for r in seeds])),
            "seed_mean_QWK_argmax": float(np.mean([r["QWK_argmax"] for r in seeds])),
            "seed_mean_QWK_tuned": float(np.mean([r["QWK_tuned"] for r in seeds])),
            "avg_prob_macroF1_argmax": float(f1_score(ye_idx, pte_avg.argmax(1), average="macro")),
            "avg_prob_macroF1_tuned": float(f1_score(ye_idx, pt, average="macro")),
            "avg_prob_macroAUPRC": macro_auprc(ye_idx, pte_avg),
            "avg_prob_QWK_tuned": qwk(ye_idx, pt),
            "avg_prob_ECE10": float(ece_score(pte_avg, ye_idx))}

    # ---------------- paired comparisons vs HGB ---------------------------
    # seed-averaged probabilities vs the HGB probabilities fitted above
    pvs_h, pes_h = [], []
    for s in SEEDS:
        mh = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                            random_state=s).fit(Xt, yt_idx)
        pvs_h.append(mh.predict_proba(Xv)); pes_h.append(mh.predict_proba(Xe))
    pv_hgb, phgb = np.mean(pvs_h, axis=0), np.mean(pes_h, axis=0)
    offh, _ = tune_thresholds(pv_hgb, yv_idx)
    pt_hgb = (np.log(np.clip(phgb, 1e-12, 1)) + offh).argmax(1)
    out["paired_vs_hgb_tuned_rule"] = {
        v: paired_macro_f1(
            ye_idx,
            (np.log(np.clip(avg_test[v], 1e-12, 1))
             + tune_thresholds(avg_val[v], yv_idx)[0]).argmax(1),
            pt_hgb) for v in avg_test}
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    (PROCESSED / "severity_ordinal.json").write_text(json.dumps(out, indent=1))
    print(f"[ordinal] wrote processed/severity_ordinal.json "
          f"({out['meta']['runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
