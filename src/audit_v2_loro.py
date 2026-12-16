"""audit_v2_loro: leave-one-railroad-out external validation of the input effect.

For each of the four largest railroads, train on 2012-2018 rows from the other
railroads and test on that railroad's 2021-2024 rows, under post-investigation
and antecedent inputs. This holds the temporal boundary fixed and removes the
held-out operator from training, giving an operator-level external check that
the input effect is not an artifact of one railroad's reporting.

Run:  py -3.12 src/audit_v2_loro.py
Writes processed/audit_v2_loro.json. Touches no other artifact.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "src")

import audit_v2 as A  # noqa: E402
from config import PROCESSED  # noqa: E402
from data_pipeline import load_raw  # noqa: E402
from reproduce_thesis import leaky_frame  # noqa: E402

OUT = PROCESSED / "audit_v2_loro.json"
SEED = 42
RAILROADS = ["UP", "BNSF", "CSX", "NS"]


def main():
    t0 = time.time()
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"], dtype=np.int64)
    ite = np.array(sp["test_idx"], dtype=np.int64)
    ytype = labels["TYPE_NORM"].astype(str)
    classes_all = np.array(sorted(ytype.unique()))
    cmap = {c: i for i, c in enumerate(classes_all)}
    y = ytype.map(cmap).to_numpy()
    rr = feats["RAILROAD"].astype(str).to_numpy()
    raw = load_raw()
    lk = leaky_frame(raw)
    del raw

    out = {"meta": {"script": "src/audit_v2_loro.py", "seed": SEED,
                    "run_command": "py -3.12 src/audit_v2_loro.py",
                    "definition": (
                        "For each held-out railroad: train on 2012-2018 rows of "
                        "the other railroads, test on the held-out railroad's "
                        "2021-2024 rows, and compare post-investigation with "
                        "antecedent inputs. No row of the held-out railroad is "
                        "used in fitting.")},
           "railroads": {}}

    for held in RAILROADS:
        train_mask = itr[rr[itr] != held]
        hold_mask = ite[rr[ite] == held]
        tr_class_ids = np.array(sorted(set(y[train_mask])))
        keep = np.isin(y[hold_mask], tr_class_ids)
        hold_idx = hold_mask[keep]
        yhold = np.array([{g: i for i, g in enumerate(tr_class_ids)}[v]
                          for v in y[hold_idx]])
        print(f"{held}: train={len(train_mask)} hold={len(hold_idx)} "
              f"classes={len(tr_class_ids)}", flush=True)
        cells = {}
        for name, post in [("post", True), ("ant", False)]:
            Xf, Xh, Xs = A.build_cell_X(feats, lk, train_mask, hold_idx,
                                        hold_idx, post)
            ytr = np.array([{g: i for i, g in enumerate(tr_class_ids)}[v]
                            for v in y[train_mask]])
            m = A.xgb_thesis()
            m.fit(Xf, ytr)
            pp = m.predict_proba(Xs)
            # model classes are 0..K-1 in tr_class_ids order
            ps = pp.argmax(1)
            cells[name] = {"metrics": A.metrics4(yhold, ps),
                           "n_features": int(Xs.shape[1]),
                           "n_eval": int(len(yhold))}
            print(f"  {name}: acc={cells[name]['metrics']['accuracy']:.4f} "
                  f"mF1={cells[name]['metrics']['macroF1']:.4f}", flush=True)
            del Xf, Xh, Xs, m
        out["railroads"][held] = {
            "n_train": int(len(train_mask)), "n_eval": int(len(hold_idx)),
            "n_classes": int(len(tr_class_ids)),
            "post": cells["post"]["metrics"], "ant": cells["ant"]["metrics"],
            "input_effect": {
                m: cells["post"]["metrics"][m] - cells["ant"]["metrics"][m]
                for m in A.METRICS},
        }

    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT} ({out['meta']['runtime_seconds']}s)", flush=True)
    for k, v in out["railroads"].items():
        print(k, "input acc", round(v["input_effect"]["accuracy"], 4),
              "mF1", round(v["input_effect"]["macroF1"], 4), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
