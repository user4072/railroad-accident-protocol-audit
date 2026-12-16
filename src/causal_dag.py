"""Causal DAG stub: domain skeleton + data-driven refinement on TRAIN ONLY.
Domain skeleton (from FRA guide + physics):
  WEATHER -> VISIBLTY -> TRNSPD -> SEVERITY
  TRKCLAS -> TRNSPD ; TRKDNSTY -> TRKCLAS
  TEMP -> WEATHER ; TONS -> TRNSPD
  SIGNAL/MOPERA -> SEVERITY (protective)
Refinement: rank candidate edges by partial correlation gain on train numeric
features; export adjacency + counterfactual spec for the GNN mask.

Run: python src/causal_dag.py
"""
import json

import numpy as np
import pandas as pd

from config import PROCESSED, NUMERIC

SKELETON = [
    ("WEATHER", "VISIBLTY"), ("VISIBLTY", "TRNSPD"), ("TRNSPD", "SEVERITY"),
    ("TRKCLAS", "TRNSPD"), ("TRKDNSTY", "TRKCLAS"), ("TEMP", "WEATHER"),
    ("TONS", "TRNSPD"), ("SIGNAL", "SEVERITY"), ("MOPERA", "SEVERITY"),
    ("MONTH", "WEATHER"), ("Latitude", "SEVERITY"), ("TYPEQ", "TONS"),
]


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"])
    num = [c for c in NUMERIC if c in feats.columns]
    d = feats[num].iloc[itr].apply(pd.to_numeric, errors="coerce")
    d = d.fillna(d.median())
    corr = d.corr().abs().round(3)
    # top data-driven pairs ( regularization candidates )
    pairs = []
    for i in range(len(num)):
        for j in range(i + 1, len(num)):
            pairs.append((num[i], num[j], float(corr.iloc[i, j])))
    pairs.sort(key=lambda x: -x[2])
    out = {"skeleton": SKELETON,
           "top_abs_corr_train": [{"a": a, "b": b, "r": r} for a, b, r in pairs[:15]],
           "counterfactuals": [
               {"name": "track_upgrade", "do": {"TRKCLAS": "4"},
                "desc": "Same accident context on higher track class: recompute severity risk."},
               {"name": "speed_reduction", "do": {"TRNSPD": "-20%"},
                "desc": "Reduce speed 20%: effect on High-severity probability."},
               {"name": "signal_protection", "do": {"SIGNAL": "1"},
                "desc": "Set signaled territory: effect on severity."},
           ],
           "note": "Full PC/NOTEARS learning is the next step; this skeleton already "
                   "constrains GNN attention and defines counterfactual eval."}
    (PROCESSED / "causal_dag.json").write_text(json.dumps(out, indent=2))
    print("Top train correlations:")
    for p in out["top_abs_corr_train"][:8]:
        print(f"  {p['a']}-{p['b']}: {p['r']:.3f}")
    print("Wrote processed/causal_dag.json")


if __name__ == "__main__":
    main()
