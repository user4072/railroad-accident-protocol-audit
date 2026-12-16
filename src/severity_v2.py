"""Severity-track verification (v2): does the +0.048 macro-F1 gain of the
'deeper 128-64-128 multitask MLP' over the best tree replicate, and if so is it
discrimination or decision rule?

Runs, on antecedent-only features built exactly by src/baselines.py::build_X
(nothing in config.FORBIDDEN is an input) with the fixed temporal split:
  1. Seed replication {42, 7, 123, 2024, 31} (graphs: {42, 7, 123}) over dummy /
     logreg / HGB / XGB / MLP-100 / MLP-128-64-32 / MLP-128-64-128(+aux) /
     MLP-128-64-128(no aux) and GNN variants full | no_graph | no_aux.
     Early stopping and model selection use the VALIDATION split only.
  2. Paired inference on 2021-2024 test rows: 2,000-replicate paired bootstrap
     95% CIs (macro-F1 and macro-AUPRC) + modified paired t-test and sign-flip
     permutation test on per-row paired macro-F1 contributions (Boullion-style
     decomposition; mean of contributions equals macro-F1 exactly).
  3. Discrimination vs decision rule: per-class/macro AUPRC, argmax macro-F1,
     macro-F1 after per-class threshold offsets tuned on VAL only, MCC.
  4. Class-wise calibration: 10-bin reliability tables, calibration-in-the-large,
     Brier, per-class ECE, aggregate ECE, temperature scaling fit on VAL
     (archived T=1.2 made test ECE WORSE -- recorded here), predicted-vs-observed
     High-tier rate.
  5. Label context: tier distribution per split; High-tier test rows split by
     casualty-only vs damage>=250k route.

Run (from repo root):  py -3.12 src/severity_v2.py
Writes: processed/severity_v2.json   (no other file is modified)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score, log_loss,
                             matthews_corrcoef, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from baselines import build_X                     # noqa: E402
from config import PROCESSED, RANDOM_STATE        # noqa: E402
from gnn_model import (HeteroGNN, SEV_CLASSES, CAUSE_CLASSES,    # noqa: E402
                       county_context_matrix, add_ctx, fit_temp)

SEEDS = [42, 7, 123, 2024, 31]
SEEDS_GNN = [42, 7, 123]
AUX_W = 0.3
EPOCHS_MLP = 60
EPOCHS_GNN = 40
PATIENCE = 6
BATCH = 1024
N_BOOT = 2000
N_PERM = 10000
CLS = [0, 1, 2]                    # 0=High 1=Low 2=Medium (SEV_CLASSES order)
CLASS_NAMES = SEV_CLASSES          # ["High", "Low", "Medium"]
R42 = RANDOM_STATE                 # 42

np.random.seed(R42)
torch.manual_seed(R42)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_data():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"]); iva = np.array(sp["val_idx"])
    ite = np.array(sp["test_idx"])
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    ysev = labels["SEVERITY"].map({c: i for i, c in enumerate(SEV_CLASSES)}).to_numpy()
    yc_raw = labels["CAUSE_GROUP"].astype(str)
    yc_known = yc_raw.isin(CAUSE_CLASSES).to_numpy()
    yc = yc_raw.map({c: i for i, c in enumerate(CAUSE_CLASSES)}).fillna(-1).astype(int).to_numpy()
    return feats, labels, (itr, iva, ite), (Xt, Xv, Xe), ysev, yc, yc_known


# --------------------------------------------------------------------------- #
# metrics helpers
# --------------------------------------------------------------------------- #
def auprc_ovr_local(y_true, proba):
    from sklearn.preprocessing import label_binarize
    Y = label_binarize(y_true, classes=CLS)
    per = []
    for i in CLS:
        if Y[:, i].sum() == 0:  # degenerate bootstrap resample: class absent
            per.append(float("nan"))
        else:
            per.append(float(average_precision_score(Y[:, i], proba[:, i])))
    return float(np.nanmean(per)), {CLASS_NAMES[i]: round(per[i], 4) for i in CLS}


def basic_metrics(y, p):
    pr = p.argmax(1)
    macro, per = auprc_ovr_local(y, p)
    return {
        "macroF1": round(float(f1_score(y, pr, average="macro", zero_division=0)), 4),
        "balAcc": round(float(balanced_accuracy_score(y, pr)), 4),
        "acc": round(float(accuracy_score(y, pr)), 4),
        "mcc": round(float(matthews_corrcoef(y, pr)), 4),
        "auprc_macro": round(macro, 4),
        "auprc_per_class": per,
        "logloss": round(float(log_loss(y, p, labels=CLS)), 4),
    }


def ece_score(proba, y, n_bins=10):
    conf = proba.max(1); pred = proba.argmax(1); corr = (pred == y)
    edges = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf <= edges[i + 1])
        if m.sum():
            ece += float(m.mean()) * abs(float(corr[m].mean()) - float(conf[m].mean()))
    return float(ece)


def ece_15(proba, y):
    return ece_score(proba, y, n_bins=15)


def brier_score(y, p):
    Y = np.zeros_like(p); Y[np.arange(len(y)), y] = 1.0
    return float(np.mean((p - Y) ** 2))


def class_calibration(y, p):
    """Reliability table (10 bins), C-in-large, class ECE for each tier."""
    out = {}
    for k, nm in enumerate(CLASS_NAMES):
        pk = p[:, k]; obs = (y == k).astype(float)
        edges = np.linspace(0, 1, 11); table = []
        ece = 0.0
        for i in range(10):
            m = (pk > edges[i]) & (pk <= edges[i + 1]) if i else (pk <= edges[i + 1])
            if m.sum():
                mean_p = float(pk[m].mean()); obs_r = float(obs[m].mean())
                table.append({"bin": f"({edges[i]:.1f},{edges[i+1]:.1f}]",
                              "n": int(m.sum()),
                              "mean_pred": round(mean_p, 4),
                              "observed": round(obs_r, 4)})
                ece += float(m.mean()) * abs(obs_r - mean_p)
        out[nm] = {
            "reliability_10bin": table,
            "mean_predicted": round(float(pk.mean()), 4),
            "observed_rate": round(float(obs.mean()), 4),
            "gap": round(float(pk.mean() - obs.mean()), 4),
            "ece_classwise": round(ece, 4),
        }
    return out


# --------------------------------------------------------------------------- #
# torch MLP (shared protocol; early stopping on the VALIDATION split only)
# --------------------------------------------------------------------------- #
class TabMLP(nn.Module):
    def __init__(self, d_in, units, n_aux_classes=None, p_drop=0.2):
        super().__init__()
        blocks = []
        prev = d_in
        for u in units:
            blocks += [nn.Linear(prev, u), nn.LayerNorm(u), nn.ReLU(), nn.Dropout(p_drop)]
            prev = u
        self.body = nn.Sequential(*blocks)
        self.head_sev = nn.Linear(prev, len(SEV_CLASSES))
        self.n_aux_classes = n_aux_classes
        if n_aux_classes:
            self.head_aux = nn.Linear(prev, n_aux_classes)

    def forward(self, x):
        h = self.body(x)
        s = self.head_sev(h)
        a = self.head_aux(h) if self.n_aux_classes else None
        return s, a


def _class_weights(ytr, n_cls):
    w = 1.0 / np.bincount(ytr, minlength=n_cls).astype(np.float32)
    return w / w.sum() * n_cls


def train_torch_mlp(units, use_aux, seed, Xt, yt, Xv, yv, yc_tr, yk_tr):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cpu")
    XtT = torch.from_numpy(Xt).float(); XvT = torch.from_numpy(Xv).float()
    ytrT = torch.from_numpy(yt).long(); yvaT = torch.from_numpy(yv).long()
    auxT = torch.from_numpy(yc_tr).long(); kmaskT = torch.from_numpy(yk_tr)
    model = TabMLP(Xt.shape[1], units,
                   n_aux_classes=len(CAUSE_CLASSES) if use_aux else None).to(dev)
    ce = nn.CrossEntropyLoss(weight=torch.from_numpy(_class_weights(yt, 3)))
    ce_aux = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    n = len(yt)
    best_f1, best_state, patience = -1.0, None, 0
    for ep in range(EPOCHS_MLP):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            s, a = model(XtT[b])
            loss = ce(s, ytrT[b])
            if use_aux:
                km = kmaskT[b]
                if km.sum() > 0:
                    loss = loss + AUX_W * ce_aux(a[km], auxT[b][km])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            sv, _ = model(XvT)
            f1 = float(f1_score(yvaT.numpy(), sv.argmax(1).numpy(), average="macro"))
        if f1 > best_f1 + 1e-4:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= PATIENCE:
            break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pv, _ = model(XvT); pte_dummy = None
    return model, torch.softmax(pv, 1).numpy(), best_f1, ep + 1


def predict_mlp(model, X):
    model.eval()
    with torch.no_grad():
        s, _ = model(torch.from_numpy(X).float())
    return torch.softmax(s, 1).numpy()


# --------------------------------------------------------------------------- #
# GNN variants (faithful re-implementation of src/gnn_model.py training loop,
# with a configurable seed; early stopping on the val split only, as archived)
# --------------------------------------------------------------------------- #
class GnnRunner:
    def __init__(self, feats, splits, Xs, ysev, yc, yc_known):
        itr, iva, ite = splits
        g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
        self.g = g
        self.tids = {k: torch.from_numpy(g[k]).long()
                     for k in ["acc_rr", "acc_ct", "acc_tk", "acc_wx"]}
        self.nbr = county_context_matrix(g, int(g["n_ct"]))
        Xt, Xv, Xe = Xs
        self.X_all = torch.from_numpy(np.vstack([Xt, Xv, Xe])).float()
        self.order = np.concatenate([itr, iva, ite])
        self.e_all = {k: t[torch.from_numpy(self.order).long()]
                      for k, t in self.tids.items()}
        n_tr, n_va = len(itr), len(iva)
        self.tr_s = np.arange(n_tr)
        self.va_s = np.arange(n_tr, n_tr + n_va)
        self.te_s = np.arange(n_tr + n_va, len(self.order))
        self.ysev_s = ysev[self.order]
        self.yc_s = yc[self.order]
        self.known_s = yc_known[self.order]
        self.d_tab = Xt.shape[1]

    def train(self, variant, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        use_graph = variant != "no_graph"
        use_ctx = variant not in ("no_ctx", "no_graph")
        aux_w = 0.0 if variant == "no_aux" else AUX_W
        g = self.g
        model = HeteroGNN(self.d_tab, int(g["n_rr"]), int(g["n_ct"]),
                          int(g["n_tk"]), int(g["n_wx"]),
                          use_graph=use_graph, use_ctx=use_ctx)
        ce = nn.CrossEntropyLoss(weight=torch.from_numpy(
            _class_weights(self.ysev_s[self.tr_s], 3)))
        ce_aux = nn.CrossEntropyLoss()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)

        def fwd(s):
            ctx = (add_ctx(model.emb_ct, self.e_all["acc_ct"][s], self.nbr)
                   if (use_graph and use_ctx) else torch.zeros(len(s), 32))
            return model(self.X_all[s], self.e_all["acc_rr"][s], self.e_all["acc_ct"][s],
                         self.e_all["acc_tk"][s], self.e_all["acc_wx"][s], ctx)

        gshuf = torch.Generator().manual_seed(seed)
        best_f1, best_state, patience, ep = -1.0, None, 0, 0
        for ep in range(EPOCHS_GNN):
            model.train()
            perm = torch.randperm(len(self.tr_s), generator=gshuf)
            for i in range(0, len(self.tr_s), BATCH):
                b = self.tr_s[perm[i:i + BATCH].numpy()]
                opt.zero_grad()
                ls, lc = fwd(b)
                loss = ce(ls, torch.from_numpy(self.ysev_s[b]).long())
                km = torch.from_numpy(self.known_s[b])
                if aux_w > 0 and km.sum() > 0:
                    loss = loss + aux_w * ce_aux(
                        lc[km], torch.from_numpy(self.yc_s[b])[km].long())
                loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pv, _ = fwd(self.va_s)
                f1 = float(f1_score(self.ysev_s[self.va_s],
                                    pv.argmax(1).numpy(), average="macro"))
            if f1 > best_f1 + 1e-4:
                best_f1 = f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if patience >= PATIENCE:
                break
        model.load_state_dict(best_state); model.eval()
        with torch.no_grad():
            pv, _ = fwd(self.va_s); pt, _ = fwd(self.te_s)
        return (torch.softmax(pv, 1).numpy(), torch.softmax(pt, 1).numpy(),
                best_f1, ep + 1)


# --------------------------------------------------------------------------- #
# threshold tuning on VALIDATION only (per-class logit offsets, argmax rule)
# --------------------------------------------------------------------------- #
def tune_thresholds(pva, yva, grid=np.linspace(-1.5, 1.5, 31), sweeps=4):
    lo = np.log(np.clip(pva, 1e-12, 1.0))
    off = np.zeros(3)

    def f1_for(o):
        return float(f1_score(yva, (lo + o).argmax(1), average="macro", zero_division=0))

    best = f1_for(off)
    for _ in range(sweeps):
        improved = False
        for k in range(3):
            cur = off[k]; cb = best
            for d in grid:
                off[k] = d
                f = f1_for(off)
                if f > cb + 1e-6:
                    cb, nb = f, d
            off[k] = nb if cb > best else cur
            if cb > best:
                best, improved = cb, True
        if not improved:
            break
    return off, best


# --------------------------------------------------------------------------- #
# paired inference
# --------------------------------------------------------------------------- #
def macro_f1_linearized(y, p):
    """Per-row additive contributions to macro-F1: for class k,
    r_i(k) = 2*tp_i(k) / mean_j(2*tp_j+fp_j+fn_j), so mean_i r_i(k) == F1_k
    EXACTLY (Boullion et al. 2020 'modified paired t-test' decomposition).
    Differences of two models' r_i are paired per-row metric contributions."""
    pred = p.argmax(1); n = len(y)
    R = np.zeros(n)
    for k in CLS:
        tp = ((y == k) & (pred == k)).astype(float)
        fp = ((y != k) & (pred == k)).astype(float)
        fn = ((y == k) & (pred != k)).astype(float)
        den_mean = (2 * tp + fp + fn).mean()
        if den_mean == 0:
            continue
        R += (2 * tp) / den_mean / len(CLS)
    return R


def modified_paired_ttest(d, n_perm=N_PERM, rng=None):
    """t-test + sign-flip permutation on per-row paired linearised diffs."""
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    t = m / se if se > 0 else 0.0
    rng = rng or np.random.default_rng(20260129)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * d).mean(1)
    p_two = float(np.mean(np.abs(null) >= abs(m)))
    return {"mean_diff": float(m), "se": float(se), "t": float(t),
            "df": n - 1, "p_perm_two_sided": p_two,
            "perm_ci95": [float(np.percentile(null, 2.5)),
                          float(np.percentile(null, 97.5))]}


def paired_bootstrap(y, pA, pB, n_rep=N_BOOT, seed=20260129):
    """2000-rep paired bootstrap CI of (A-B) in macro-F1 and macro-AUPRC."""
    rng = np.random.default_rng(seed)
    n = len(y)
    dF, dP = np.empty(n_rep), np.empty(n_rep)
    for b in range(n_rep):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        prA, prB = pA[idx].argmax(1), pB[idx].argmax(1)
        dF[b] = (f1_score(yb, prA, average="macro", zero_division=0)
                 - f1_score(yb, prB, average="macro", zero_division=0))
        aA, _ = auprc_ovr_local(yb, pA[idx])
        aB, _ = auprc_ovr_local(yb, pB[idx])
        dP[b] = aA - aB
    def blk(dv):
        return {"point": None, "ci_lo": round(float(np.percentile(dv, 2.5)), 4),
                "ci_hi": round(float(np.percentile(dv, 97.5)), 4),
                "boot_mean": round(float(dv.mean()), 4),
                "boot_sd": round(float(dv.std(ddof=1)), 4),
                "p_boot_two_sided": round(float(2 * min((dv > 0).mean(), (dv < 0).mean())), 4)}
    return {"macroF1_diff": blk(dF), "macroAUPRC_diff": blk(dP)}


# --------------------------------------------------------------------------- #
# calibration incl. temperature scaling (fit on VAL)
# --------------------------------------------------------------------------- #
def calibrate_block(yva, pva, yte, pte):
    T = fit_temp(pva, yva)
    def scale(p):
        s = np.exp(np.log(np.clip(p, 1e-12, 1)) / T)
        return s / s.sum(1, keepdims=True)
    pts = scale(pte)
    return {
        "temperature_val_fit": T,
        "ece10_raw": round(ece_score(pte, yte, 10), 4),
        "ece15_raw": round(ece_15(pte, yte), 4),
        "ece10_temp": round(ece_score(pts, yte, 10), 4),
        "ece15_temp": round(ece_15(pts, yte), 4),
        "ece_made_worse_by_temping": bool(ece_score(pts, yte, 10) > ece_score(pte, yte, 10)),
        "logloss_raw": round(float(log_loss(yte, pte, labels=CLS)), 4),
        "logloss_temp": round(float(log_loss(yte, pts, labels=CLS)), 4),
        "brier": round(brier_score(yte, pte), 4),
        "class_calibration": class_calibration(yte, pte),
        "ece10_val_raw": round(ece_score(pva, yva, 10), 4),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    feats, labels, splits, Xs, ysev, yc, yc_known = load_data()
    itr, iva, ite = splits
    Xt, Xv, Xe = Xs
    ytr, yva, yte = ysev[itr], ysev[iva], ysev[ite]
    yc_tr, yk_tr = yc[itr], yc_known[itr]
    out = {"meta": {
        "seeds_tabular": SEEDS, "seeds_graph": SEEDS_GNN,
        "protocol": ("torch MLP/GNN: Adam 1e-3, batch 1024, dropout 0.2, "
                     "LayerNorm, weighted CE (severity), aux weight 0.3, "
                     f"max {EPOCHS_MLP} (MLP)/{EPOCHS_GNN} (GNN) epochs, "
                     "early stop + checkpoint on VAL macro-F1, patience 6. "
                     "No test information used for fitting, stopping, "
                     "threshold tuning or temperature."),
        "note_mlp100": ("MLP-100 is re-trained under this torch protocol "
                        "(val-split early stopping); archived sklearn run used "
                        "an internal 15% train-frac validation set, so small "
                        "differences vs neural_extra.json are expected."),
        "note_logreg": ("lbfgs logistic regression is seed-invariant; its SD "
                        "across seeds is 0 by construction (fit reused)."),
        "x": list(Xs[0].shape), "n_val": int(len(yva)), "n_test": int(len(yte)),
    }}

    # ---- 5. label context -------------------------------------------------
    dist = {}
    for nm, idx in [("train", itr), ("val", iva), ("test", ite)]:
        vc = labels["SEVERITY"].iloc[idx].value_counts()
        dist[nm] = {c: {"n": int(vc[c]), "frac": round(float(vc[c] / len(idx)), 4)}
                    for c in CLASS_NAMES}
    te_lab = labels.iloc[ite]
    dmg = (te_lab["ACCDMG"].fillna(0) >= 250_000).to_numpy()
    cas = ((te_lab["TOTINJ"].fillna(0) > 0) | (te_lab["TOTKLD"].fillna(0) > 0)).to_numpy()
    high = yte == 0
    out["label_context"] = {
        "severity_distribution": dist,
        "high_tier_test_qualification": {
            "n_high": int(high.sum()),
            "casualty_only": int((high & cas & ~dmg).sum()),
            "damage_only": int((high & dmg & ~cas).sum()),
            "both": int((high & dmg & cas).sum()),
            "frac_casualty_only": round(float((high & cas & ~dmg).sum() / high.sum()), 4),
            "frac_damage_route_incl_both": round(float((high & dmg).sum() / high.sum()), 4),
        },
    }

    # ---- model registry ---------------------------------------------------
    runners = {}
    gnn = GnnRunner(feats, splits, Xs, ysev, yc, yc_known)
    per_seed = {}          # name -> list of {seed, val_metrics, test_metrics}
    proba_store = {}       # name -> dict seed -> (pva, pte)

    def add_proba(name, seed, pva, pte):
        proba_store.setdefault(name, {})[seed] = (pva.astype(np.float32),
                                                  pte.astype(np.float32))

    # sklearn models
    def sk_fit_predict(make, name, seeds, deterministic=False):
        recs = []
        cache = None
        for s in seeds:
            if deterministic and cache is not None:
                # lbfgs logistic regression is deterministic in the seed:
                # reuse the single fitted probas, flagging zero SD as exact.
                cpva, cpte, rv, rt = cache
                add_proba(name, s, cpva.copy(), cpte.copy())
                recs.append({"seed": s, "val": rv, "test": rt,
                             "note": "deterministic fit reused across seeds"})
                continue
            m = make(s)
            m.fit(Xt, ytr)
            pva, pte = aligned(m, Xv), aligned(m, Xe)
            add_proba(name, s, pva, pte)
            rv, rt = basic_metrics(yva, pva), basic_metrics(yte, pte)
            cache = (pva, pte, rv, rt)
            recs.append({"seed": s, "val": rv, "test": rt})
        per_seed[name] = recs
        print(f"[{name}] done {time.time()-t0:.0f}s", flush=True)

    def aligned(model, X):
        pp = model.predict_proba(X)
        cls = np.asarray(model.classes_)
        if (cls == np.arange(3)).all():
            return pp
        full = np.zeros((X.shape[0], 3))
        idx = np.array([int(c) for c in cls])
        full[:, idx] = pp
        rs = full.sum(1, keepdims=True)
        return np.where(rs > 0, full / np.maximum(rs, 1e-12), 1.0 / 3)

    sk_fit_predict(lambda s: DummyClassifier(strategy="stratified", random_state=s),
                   "dummy_stratified", SEEDS)
    sk_fit_predict(lambda s: LogisticRegression(max_iter=2000, C=0.5, random_state=s),
                   "logreg_l2", SEEDS, deterministic=True)
    sk_fit_predict(lambda s: HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, random_state=s), "hgb", SEEDS)
    from xgboost import XGBClassifier
    sk_fit_predict(lambda s: XGBClassifier(
        n_estimators=600, max_depth=7, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", random_state=s, n_jobs=4),
        "xgboost", SEEDS)

    # torch MLPs
    mlp_configs = {
        "mlp_100_lit":        ((100,),            False),
        "mlp_128_64_32":      ((128, 64, 32),     False),
        "mlp_128_64_128_aux": ((128, 64, 128),    True),
        "mlp_128_64_128_noaux": ((128, 64, 128),  False),
    }
    for name, (units, use_aux) in mlp_configs.items():
        recs = []
        for s in SEEDS:
            model, pva, bf1, eps = train_torch_mlp(
                units, use_aux, s, Xt, ytr, Xv, yva, yc_tr, yk_tr)
            pte = predict_mlp(model, Xe)
            add_proba(name, s, pva, pte)
            recs.append({"seed": s, "epochs_run": eps, "best_val_F1": round(bf1, 4),
                         "val": basic_metrics(yva, pva),
                         "test": basic_metrics(yte, pte)})
        per_seed[name] = recs
        print(f"[{name}] done {time.time()-t0:.0f}s", flush=True)

    # GNN variants
    for vname in ["full", "no_graph", "no_aux"]:
        name = f"gnn_{vname}"
        recs = []
        for s in SEEDS_GNN:
            pva, pte, bf1, eps = gnn.train(vname, s)
            add_proba(name, s, pva, pte)
            recs.append({"seed": s, "epochs_run": eps, "best_val_F1": round(bf1, 4),
                         "val": basic_metrics(yva, pva),
                         "test": basic_metrics(yte, pte)})
        per_seed[name] = recs
        print(f"[{name}] done {time.time()-t0:.0f}s", flush=True)

    out["per_seed"] = per_seed

    # ---- 1b. summary mean +- SD across seeds ------------------------------
    summ = {}
    for name, recs in per_seed.items():
        for metric in ["macroF1", "balAcc", "auprc_macro", "acc"]:
            vals = [r["test"][metric] for r in recs]
            summ.setdefault(name, {})[metric] = {
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "n_seeds": len(vals)}
        v = [r["val"]["macroF1"] for r in recs]
        summ[name]["val_macroF1"] = {"mean": round(float(np.mean(v)), 4),
                                     "sd": round(float(np.std(v, ddof=1)), 4)}
    out["seed_summary_test"] = summ

    # ---- seed-averaged probas (primary eval object) ------------------------
    avg = {k: (np.mean([p[s][0] for s in sorted(p)], axis=0),
               np.mean([p[s][1] for s in sorted(p)], axis=0))
           for k, p in proba_store.items()}

    # ---- 3. discrimination vs decision rule -------------------------------
    disc = {}
    for name in proba_store:
        pva, pte = avg[name]
        off, f1_va_tuned = tune_thresholds(pva, yva)
        pte_tuned = (np.log(np.clip(pte, 1e-12, 1)) + off).argmax(1)
        m_arg = basic_metrics(yte, pte)
        disc[name] = {
            "auprc_macro_argmax_probas": m_arg["auprc_macro"],
            "auprc_per_class": m_arg["auprc_per_class"],
            "macroF1_at_argmax": m_arg["macroF1"],
            "macroF1_val_at_argmax": round(float(f1_score(yva, pva.argmax(1),
                                                            average="macro")), 4),
            "val_threshold_offsets": [round(float(x), 3) for x in off],
            "macroF1_val_tuned": round(f1_va_tuned, 4),
            "macroF1_test_tuned": round(float(f1_score(
                yte, pte_tuned, average="macro", zero_division=0)), 4),
            "balAcc_test_tuned": round(float(balanced_accuracy_score(yte, pte_tuned)), 4),
            "mcc": m_arg["mcc"],
            "auproc_macro_ovr": round(float(roc_auc_score(
                np.eye(3)[yte], pte, multi_class="ovr")), 4),
        }
    out["discrimination_vs_decision"] = disc

    # ---- 2. paired inference ----------------------------------------------
    def pair(nameA, nameB, label):
        pA, pB = avg[nameA], avg[nameB]
        boot = paired_bootstrap(yte, pA[1], pB[1])
        dA = macro_f1_linearized(yte, pA[1])
        dB = macro_f1_linearized(yte, pB[1])
        tt = modified_paired_ttest(dA - dB)  # per-row F1-contribution diffs
        tt = {k: (round(v, 5) if isinstance(v, float) else
                  [round(x, 5) for x in v] if isinstance(v, list) else v)
              for k, v in tt.items()}
        # per-seed paired diffs (seed-matched runs)
        seeds_common = sorted(set(proba_store[nameA]) & set(proba_store[nameB]))
        pd_rows = []
        for s in seeds_common:
            a = proba_store[nameA][s][1]; b = proba_store[nameB][s][1]
            pd_rows.append({
                "seed": s,
                "d_macroF1": round(float(f1_score(yte, a.argmax(1), average="macro")
                                         - f1_score(yte, b.argmax(1), average="macro")), 4),
                "d_macroAUPRC": round(float(auprc_ovr_local(yte, a)[0]
                                            - auprc_ovr_local(yte, b)[0]), 4)})
        point_f1 = round(float(f1_score(yte, pA[1].argmax(1), average="macro")
                               - f1_score(yte, pB[1].argmax(1), average="macro")), 4)
        point_ap = round(float(auprc_ovr_local(yte, pA[1])[0]
                               - auprc_ovr_local(yte, pB[1])[0]), 4)
        boot["macroF1_diff"]["point"] = point_f1
        boot["macroAUPRC_diff"]["point"] = point_ap
        return {"pair": label, "A": nameA, "B": nameB,
                "point_diff_seed_avg_proba": {"macroF1": point_f1,
                                              "macroAUPRC": point_ap},
                "paired_bootstrap_2000": boot,
                "linearized_modified_paired_ttest_macroF1": tt,
                "per_seed_paired_diffs": pd_rows,
                "n_seeds_diff_f1_positive": int(sum(r["d_macroF1"] > 0 for r in pd_rows))}

    out["paired_inference"] = {
        "deep_multitask_vs_hgb": pair("mlp_128_64_128_aux", "hgb",
                                      "MLP-128-64-128(+aux) minus HGB"),
        "deep_multitask_vs_deep_noaux": pair("mlp_128_64_128_aux", "mlp_128_64_32",
                                             "MLP-128-64-128(+aux) minus MLP-128-64-32"),
        "deep_multitask_vs_same_arch_noaux": pair(
            "mlp_128_64_128_aux", "mlp_128_64_128_noaux",
            "MLP-128-64-128(+aux) minus MLP-128-64-128(no aux) [isolates aux head]"),
        "gnn_full_vs_hgb": pair("gnn_full", "hgb", "GNN-full minus HGB"),
    }

    # ---- 4. calibration ----------------------------------------------------
    cal = {}
    for name in proba_store:
        pva, pte = avg[name]
        blk = calibrate_block(yva, pva, yte, pte)
        blk["pred_high_rate_mean_proba"] = round(float(pte[:, 0].mean()), 4)
        blk["pred_high_rate_argmax"] = round(float((pte.argmax(1) == 0).mean()), 4)
        blk["observed_high_rate"] = round(float((yte == 0).mean()), 4)
        cal[name] = blk
    out["calibration"] = cal

    # ---- save raw probas for downstream inspection (npz, not json) --------
    np.savez_compressed(
        PROCESSED / "severity_v2_proba.npz",
        yval=yva, ytest=yte,
        **{f"{k}__val__seedavg": v[0] for k, v in avg.items()},
        **{f"{k}__test__seedavg": v[1] for k, v in avg.items()})

    (PROCESSED / "severity_v2.json").write_text(json.dumps(out, indent=2))
    print(f"Wrote processed/severity_v2.json in {time.time()-t0:.0f}s")

    # ---- console headline summary -----------------------------------------
    print("\n=== SEED SUMMARY (test) ===")
    for name, s in summ.items():
        print(f"{name:22s} F1 {s['macroF1']['mean']:.3f}+-{s['macroF1']['sd']:.3f} "
              f"AUPRC {s['auprc_macro']['mean']:.3f}+-{s['auprc_macro']['sd']:.3f}")
    print("\n=== ARGMAX vs VAL-TUNED THRESHOLD macro-F1 (test) ===")
    for name, d in disc.items():
        print(f"{name:22s} argmax {d['macroF1_at_argmax']:.3f} -> "
              f"tuned {d['macroF1_test_tuned']:.3f} (val {d['macroF1_val_at_argmax']:.3f}"
              f" -> {d['macroF1_val_tuned']:.3f}) AUPRC {d['auprc_macro_argmax_probas']:.3f}")
    print("\n=== PAIRED INFERENCE ===")
    for k, v in out["paired_inference"].items():
        b = v["paired_bootstrap_2000"]
        print(f"{k:35s} dF1 {b['macroF1_diff']['point']:+.4f} "
              f"[{b['macroF1_diff']['ci_lo']:+.4f},{b['macroF1_diff']['ci_hi']:+.4f}] "
              f"p={b['macroF1_diff']['p_boot_two_sided']:.3f} | "
              f"dAP {b['macroAUPRC_diff']['point']:+.4f} "
              f"[{b['macroAUPRC_diff']['ci_lo']:+.4f},{b['macroAUPRC_diff']['ci_hi']:+.4f}] "
              f"p={b['macroAUPRC_diff']['p_boot_two_sided']:.3f}")
    print("\n=== HIGH-TIER RATES ===")
    for name, c in cal.items():
        print(f"{name:22s} pred-argmax {c['pred_high_rate_argmax']:.3f} "
              f"pred-mean {c['pred_high_rate_mean_proba']:.3f} "
              f"obs {c['observed_high_rate']:.3f} "
              f"ECE10 raw {c['ece10_raw']:.3f} temp {c['ece10_temp']:.3f} "
              f"(T={c['temperature_val_fit']:.1f}, worse={c['ece_made_worse_by_temping']})")


if __name__ == "__main__":
    main()
