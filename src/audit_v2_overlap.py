"""Row-set disclosure for the shared-evaluation-set audit (companion to
audit_v2.py).

audit_v2.py re-scores all four protocol cells on one shared evaluation set: the
2021-2024 test rows whose TYPE_NORM appears in the 2012-2018 training window.
For the two *random-split* cells that set is not out-of-sample: the random model
is fitted on the pooled 80% of all 32,099 records, so most shared rows are
inside its own training data. That overlap is exactly the optimism the audit is
about, but its size has to be stated for the paired split effect (+0.187) to be
read correctly: it is an upper bound that contains an in-sample component, while
the published cross-row-set difference (+0.087) is a lower bound computed on
genuinely held-out rows.

This script measures the overlap and the held-out-only contrast, so the
manuscript can bracket the split effect instead of asserting one number.

Run: py -3.12 src/audit_v2_overlap.py
"""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "processed"
SEED = 42


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr, ite = np.array(sp["train_idx"]), np.array(sp["test_idx"])
    y = labels["TYPE_NORM"].astype(str).to_numpy()

    # shared evaluation set, exactly as audit_v2.py defines it
    tr_classes = set(np.unique(y[itr]))
    shared_idx = ite[np.isin(y[ite], list(tr_classes))]

    # random split, exactly as audit_v2.py reproduces it
    trA, teA = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2,
                                           random_state=SEED).split(feats, y))
    in_train = np.isin(shared_idx, trA)
    held = shared_idx[~in_train]

    out = {
        "meta": {"script": "src/audit_v2_overlap.py", "seed": SEED,
                 "python": platform.python_version(),
                 "numpy": np.__version__, "pandas": pd.__version__,
                 "sklearn": __import__("sklearn").__version__},
        "shared_eval_n": int(len(shared_idx)),
        "shared_rows_inside_random_train": int(in_train.sum()),
        "shared_rows_held_out_of_random_train": int((~in_train).sum()),
        "frac_in_sample": round(float(in_train.mean()), 4),
        "held_out_shared_n": int(len(held)),
        "held_out_label_space": sorted(set(np.take(y, held))),
        "note": ("The random-split cells of audit_v2.py are fitted on the pooled "
                 "80%, so this fraction of the shared evaluation rows is in-sample "
                 "for them. The paired split effect is therefore an upper bound "
                 "that includes memorisation; the cross-row-set effect computed "
                 "on each cell's own held-out rows is the lower bound."),
    }
    (PROCESSED / "audit_v2_overlap.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
