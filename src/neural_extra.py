"""Extended neural baselines (literature-aligned): sklearn MLPClassifier.

Configs mirror published FRA work: (100,) ~ Bridgelall ANN / Zhang MLP-100;
(128,64,32) ~ thesis MLP. Tasks: severity 3-class + cause-group 5-class (tabular,
temporal splits) + ST hotspot binary (panel lags). Early stopping on val fraction.
Run: python src/neural_extra.py   (~6-10 min CPU)
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, ".")
from src.baselines import auprc_ovr, build_X
from src.config import PROCESSED, RANDOM_STATE


def clf_metrics(yt, pp, n_cls):
    pr = pp.argmax(1)
    return {"acc": round(float(accuracy_score(yt, pr)), 4),
            "macroF1": round(float(f1_score(yt, pr, average="macro", zero_division=0)), 4),
            "auprc": round(auprc_ovr(yt, pp, list(range(n_cls))), 4)}


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    out = {}
    archs = {"mlp100": (100,), "mlp128x64x32": (128, 64, 32)}
    # severity (all archs) + cause-group (deep arch) on tabular features
    tasks = {}
    ysev = labels["SEVERITY"].astype(str)
    sev_cls = np.array(sorted(ysev.iloc[itr].unique()))
    tasks["severity"] = (ysev.map({c: i for i, c in enumerate(sev_cls)}).to_numpy(), len(sev_cls))
    yc = labels["CAUSE_GROUP"].astype(str)
    keep = (yc != "Unknown").to_numpy()
    cmap = {c: i for i, c in enumerate(["E", "H", "M", "S", "T"])}
    ycf = np.array([cmap[v] for v in yc[keep]])
    # rebuild tabular matrices on kept rows for cause task
    mask_tr = np.zeros(len(feats), bool)
    mask_tr[itr] = True
    mask_va = np.zeros(len(feats), bool)
    mask_va[iva] = True
    mask_te = np.zeros(len(feats), bool)
    mask_te[ite] = True
    order = np.concatenate([np.flatnonzero(keep & mask_tr), np.flatnonzero(keep & mask_va),
                            np.flatnonzero(keep & mask_te)])
    n_tr, n_va = int((keep & mask_tr).sum()), int((keep & mask_va).sum())
    feats_c = feats.iloc[order].reset_index(drop=True)
    Xc_tr, Xc_va, Xc_te = build_X(
        feats_c, np.arange(n_tr), np.arange(n_tr, n_tr + n_va),
        np.arange(n_tr + n_va, len(feats_c)))
    ycf_o = np.array([cmap[v] for v in yc.iloc[order]])
    tasks["cause_group"] = ((Xc_tr, Xc_va, Xc_te,
                             ycf_o[:n_tr], ycf_o[n_tr:n_tr + n_va], ycf_o[n_tr + n_va:], 5),)
    for tname, payload in tasks.items():
        if tname == "severity":
            y = payload[0]
            n_cls = payload[1]
            ytr, yva, yte = y[itr], y[iva], y[ite]
            Xm = (Xt, Xv, Xe)
        else:
            Xc_tr_, Xc_va_, Xc_te_, ytr, yva, yte, n_cls = payload[0]
            Xm = (Xc_tr_, Xc_va_, Xc_te_)
        arch_list = archs if tname == "severity" else {"mlp128x64x32": (128, 64, 32)}
        for aname, arch in arch_list.items():
            m = MLPClassifier(hidden_layer_sizes=arch, activation="relu", solver="adam",
                              alpha=1e-4, learning_rate_init=1e-3, max_iter=500,
                              early_stopping=True, validation_fraction=0.15, n_iter_no_change=10,
                              random_state=RANDOM_STATE)
            m.fit(Xm[0], ytr)
            out[f"neural/{tname}/{aname}"] = {
                "val": clf_metrics(yva, m.predict_proba(Xm[1]), n_cls),
                "test": clf_metrics(yte, m.predict_proba(Xm[2]), n_cls),
                "n_iter": int(m.n_iter_)}
            print(tname, aname, "test:", out[f"neural/{tname}/{aname}"]["test"])
    # ST hotspot binary on panel lags
    st = np.load(PROCESSED / "st_panel.npz")
    Xp, yp = st["X"].astype(float), (st["yh"] > 0).astype(int)
    yr = st["year"]
    tr, va, te = yr < 2020, ((yr == 2020) | (yr == 2021)), yr >= 2022
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xp[tr])
    Ztr, Zva, Zte = sc.transform(Xp[tr]), sc.transform(Xp[va]), sc.transform(Xp[te])
    m = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                      alpha=1e-4, max_iter=300, early_stopping=True,
                      validation_fraction=0.15, n_iter_no_change=10, random_state=RANDOM_STATE)
    m.fit(Ztr, yp[tr])
    d = {}
    for sname, A, yt in [("val", Zva, yp[va]), ("test", Zte, yp[te])]:
        pp = m.predict_proba(A)[:, 1]
        pr = (pp >= 0.5).astype(int)
        d[sname] = {"acc": round(float(accuracy_score(yt, pr)), 4),
                    "F1": round(float(f1_score(yt, pr, zero_division=0)), 4),
                    "AUROC": round(float(roc_auc_score(yt, pp)), 4),
                    "AUPRC": round(float(average_precision_score(yt, pp)), 4)}
    out["neural/st_hotspot/mlp64x32"] = d
    print("st_hotspot", d["test"])
    (PROCESSED / "neural_extra.json").write_text(json.dumps(out, indent=2))
    print("Wrote processed/neural_extra.json")


if __name__ == "__main__":
    main()
