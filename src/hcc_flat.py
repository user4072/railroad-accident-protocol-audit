"""HCC stage 1: fine-code labels + flat baselines + slice report.

Labels: fine = ACCAUSE else CAUSE (mirrors cause_group derivation). Vocab from
TRAIN ONLY; test codes unseen in train -> zero-shot slice. Tail = <5 train cases.
Flat baseline: 344-way sparse TF-IDF logreg (train-fit vectorizer) -> top-1/top-3,
per-slice, group-fallback numbers. Saves processed/hcc_labels.npz + hcc_flat.json.
Run: python src/hcc_flat.py
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sys.path.insert(0, ".")
from src.config import PROCESSED
from src.data_pipeline import load_raw
from src.text_features import clean, concat_narr


def fine_codes(raw: pd.DataFrame) -> pd.Series:
    c = raw["ACCAUSE"].fillna("").astype(str).str.strip().str.upper()
    fb = raw["CAUSE"].fillna("").astype(str).str.strip().str.upper()
    return c.where(~c.isin(["", "NAN", "NONE"]), fb)


def topk_acc(y_true, proba, classes_idx, k=3):
    top = np.argpartition(proba, -k, axis=1)[:, -k:]
    return float(np.mean([y_true[i] in top[i] for i in range(len(y_true))]))


def main():
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, iva, ite = (np.array(sp["train_idx"]), np.array(sp["val_idx"]),
                     np.array(sp["test_idx"]))
    raw = load_raw()
    fc = fine_codes(raw)
    grp = labels["CAUSE_GROUP"].astype(str).to_numpy()
    ok = grp != "Unknown"
    print(f"rows={len(fc)} unknown-group dropped={int((~ok).sum())} "
          f"empty-code={int((fc[ok] == '').sum())}")
    ok = ok & (fc != "").to_numpy()
    fc, grp = fc[ok].reset_index(drop=True), grp[ok]
    # remap split indices to filtered frame
    pos = np.flatnonzero(ok)
    pos_of = np.full(len(labels), -1)
    pos_of[pos] = np.arange(len(pos))
    itrF = pos_of[itr]
    ivaF = pos_of[iva]
    iteF = pos_of[ite]

    tr_codes = sorted(fc.iloc[itrF].unique())
    code2id = {c: i for i, c in enumerate(tr_codes)}
    grp_of = {c: labels["CAUSE_GROUP"].astype(str)[ok].iloc[
        np.flatnonzero((fc == c).to_numpy())[0]] for c in tr_codes}
    ytr = fc.iloc[itrF].map(code2id).to_numpy()
    te_codes = fc.iloc[iteF].to_numpy()
    te_seen = np.array([c in code2id for c in te_codes])
    yte = np.array([code2id[c] if s else -1 for c, s in zip(te_codes, te_seen)])
    va_codes = fc.iloc[ivaF].to_numpy()
    va_seen = np.array([c in code2id for c in va_codes])
    yva = np.array([code2id[c] if s else -1 for c, s in zip(va_codes, va_seen)])
    counts = np.bincount(ytr, minlength=len(tr_codes))
    tail = counts < 5
    print(f"train codes={len(tr_codes)} tail(<5)={int(tail.sum())} "
          f"test rows zero-shot={int((~te_seen).sum())}/{len(yte)} "
          f"val zero-shot={int((~va_seen).sum())}/{len(yva)}")
    np.savez_compressed(PROCESSED / "hcc_labels.npz",
                        codes=np.array(tr_codes), counts=counts,
                        ytr=ytr, yva=yva, yte=yte,
                        itrF=itrF, ivaF=ivaF, iteF=iteF,
                        filt_rows=pos)
    with open(PROCESSED / "hcc_code_group.json", "w") as f:
        json.dump({c: str(grp_of[c]) for c in tr_codes}, f)

    vec = joblib.load(PROCESSED / "tfidf_vectorizer.joblib")
    X = vec.transform(clean(concat_narr(raw))[ok])
    print("fitting flat 344-way logreg ...")
    m = LogisticRegression(C=1.0, max_iter=2000)
    m.fit(X[itrF], ytr)
    out = {"n_codes": len(tr_codes)}
    for name, idx, y in [("val", ivaF, yva), ("test", iteF, yte)]:
        seen = (y != -1)
        P = m.predict_proba(X[idx][seen])
        yt = y[seen]
        pred = P.argmax(1)
        # group fallback: group of predicted code vs group of true code
        gtrue = np.array([grp_of[tr_codes[t]] for t in yt])
        gpred = np.array([grp_of[tr_codes[t]] for t in pred])
        is_tail = tail[yt]
        out[name] = {
            "n_seen": int(seen.sum()), "n_zeroshot": int((~seen).sum()),
            "top1": float(accuracy_score(yt, pred)),
            "top3": topk_acc(yt, P, None, 3),
            "group_acc_via_code": float(accuracy_score(gtrue, gpred)),
            "head_top1": float(accuracy_score(yt[~is_tail], pred[~is_tail])) if (~is_tail).sum() else None,
            "tail_top1": float(accuracy_score(yt[is_tail], pred[is_tail])) if is_tail.sum() else None,
            "tail_top3": topk_acc(yt[is_tail], P[is_tail], None, 3) if is_tail.sum() else None,
            "n_tail_rows": int(is_tail.sum()),
        }
        print(name, {k: v for k, v in out[name].items()})
    (PROCESSED / "hcc_flat.json").write_text(json.dumps(out, indent=2, default=str))
    print("Wrote processed/hcc_labels.npz + hcc_flat.json")


if __name__ == "__main__":
    main()
