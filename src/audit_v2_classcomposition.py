"""Composition of the out-of-sample shared subset used by audit_v2_holdout.py.

The paired split effect reported on all shared evaluation rows is contaminated
because the random-split model was trained on 79.8% of them. The clean estimate
scores only the remaining rows. Whether that restriction is *fair* -- i.e.
whether it changes which rows and which classes are scored, or only how many --
depends on how the random split was drawn. This script answers that question
from the archived splits and labels: it reports the per-class and per-year
composition of the held-out subset against the full shared set, and the
two-sample check on the class mix.

Run: py -3.12 src/audit_v2_classcomposition.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_v2 import PROCESSED, random_split  # noqa: E402


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, ite = np.array(sp["train_idx"]), np.array(sp["test_idx"])
    ytype = labels["TYPE_NORM"].astype(str)
    classes_all = np.array(sorted(ytype.unique()))
    cmap = {c: i for i, c in enumerate(classes_all)}
    y = ytype.map(cmap).to_numpy()

    tr_class_ids = np.array(sorted(set(y[itr])))
    remap = {gid: i for i, gid in enumerate(tr_class_ids.tolist())}
    tr_classes = classes_all[tr_class_ids]
    te_m = np.isin(y[ite], tr_class_ids)
    shared_idx = ite[te_m]
    yshared = np.array([remap[v] for v in y[shared_idx]])

    trA, teA = random_split(feats, y)
    in_rand_train = np.isin(shared_idx, trA)
    held_out = shared_idx[~in_rand_train]

    # year of each row, if available
    year = None
    for col in ("YEAR", "year", "ACC_YEAR"):
        if col in labels.columns:
            year = labels[col].astype(int).to_numpy()
            break
    if year is None:
        for col in labels.columns:
            if "YEAR" in col.upper():
                year = pd.to_numeric(labels[col], errors="coerce").astype("Int64").to_numpy()
                break

    out = {
        "meta": {
            "script": "src/audit_v2_classcomposition.py",
            "definition": ("held-out subset = shared evaluation rows not in the "
                           "pooled random-split training set"),
            "run_command": "py -3.12 src/audit_v2_classcomposition.py",
        },
        "counts": {
            "shared_eval_n": int(len(shared_idx)),
            "in_sample_n": int(in_rand_train.sum()),
            "held_out_n": int(len(held_out)),
            "frac_in_sample": float(in_rand_train.mean()),
        },
        "per_class": {},
        "year": {},
    }

    # class mix comparison, with a chi-square-free summary: max absolute
    # difference in class share between the two subsets.
    shared_share, ho_share = {}, {}
    for i, cname in enumerate(tr_classes):
        s_all = int((yshared == i).sum())
        s_ho = int((np.array([remap[v] for v in y[held_out]]) == i).sum())
        s_in = s_all - s_ho
        shared_share[cname] = s_all
        ho_share[cname] = s_ho
        out["per_class"][cname] = {
            "shared_rows": s_all,
            "in_sample_rows": s_in,
            "held_out_rows": s_ho,
            "share_of_shared": round(s_all / len(shared_idx), 4),
            "share_of_held_out": round(s_ho / len(held_out), 4),
            "frac_held_out": round(s_ho / s_all, 4) if s_all else None,
        }
    share_diff = {c: round(ho_share[c] / len(held_out) - shared_share[c] / len(shared_idx), 4)
                  for c in tr_classes}
    out["class_mix"] = {
        "max_abs_share_difference": round(max(abs(v) for v in share_diff.values()), 4),
        "per_class_share_difference": share_diff,
        "note": ("the random split is StratifiedShuffleSplit on the full label "
                 "vector, so held-out membership is independent of class by "
                 "construction; the shares differ only through sampling noise"),
    }

    # chi-square on the 2 x K table of held-out vs in-sample by class
    from scipy.stats import chi2_contingency
    obs = np.array([[ho_share[c] for c in tr_classes],
                    [shared_share[c] - ho_share[c] for c in tr_classes]])
    chi2, p, dof, _ = chi2_contingency(obs)
    out["class_mix"]["chi2_heldout_vs_insample"] = {"chi2": round(chi2, 3),
                                                   "p": float(p), "dof": int(dof)}

    if year is not None:
        yshared_year = pd.Series(year[shared_idx]).astype("Int64")
        ho_year = pd.Series(year[held_out]).astype("Int64")
        out["year"] = {
            "shared_min": int(yshared_year.min()), "shared_max": int(yshared_year.max()),
            "held_out_min": int(ho_year.min()), "held_out_max": int(ho_year.max()),
            "shared_by_year": {int(k): int(v) for k, v in yshared_year.value_counts().sort_index().items()},
            "held_out_by_year": {int(k): int(v) for k, v in ho_year.value_counts().sort_index().items()},
        }
        out["year"]["frac_held_out_by_year"] = {
            str(k): round(out["year"]["held_out_by_year"].get(k, 0) / v, 4)
            for k, v in out["year"]["shared_by_year"].items()}

    dest = PROCESSED / "audit_v2_classcomposition.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["counts"], indent=1))
    print("class mix:", json.dumps({k: v for k, v in out["class_mix"].items()
                                   if k != "per_class_share_difference"}, indent=1))
    print("year:", json.dumps({k: v for k, v in out["year"].items()
                               if k in ("shared_min", "shared_max", "frac_held_out_by_year")}, indent=1))
    print("held-out rows by class:",
          {c: out["per_class"][c]["held_out_rows"] for c in tr_classes})
    print("wrote", dest)


if __name__ == "__main__":
    main()
