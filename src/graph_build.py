"""Hetero-graph construction (no torch_geometric required).
Nodes: Accident, Railroad, County(STCNTY), TrackClass, WeatherState.
Edges exported as NPZ for the GNN stage + a graph-augmented tabular feature
(county/railroad severity priors from TRAIN ONLY) to quantify relational gain.

Run: python src/graph_build.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from config import PROCESSED


def main():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"])

    # entity ids (fit on all — ids are not labels; priors below use train only)
    def ids(s):
        u = sorted(s.fillna("MISSING").astype(str).unique())
        return {v: i for i, v in enumerate(u)}, u
    rr_map, rr_labels = ids(feats["RAILROAD"])
    ct_map, ct_labels = ids(feats["STCNTY"])
    tk_map, tk_labels = ids(feats["TRKCLAS"])
    wx_map, wx_labels = ids(feats["WEATHER"].astype(str) + "_" + feats["VISIBLTY"].astype(str))

    n = len(feats)
    acc_rr = feats["RAILROAD"].map(rr_map).to_numpy()
    acc_ct = feats["STCNTY"].map(ct_map).to_numpy()
    acc_tk = feats["TRKCLAS"].map(tk_map).to_numpy()
    acc_wx = (feats["WEATHER"].astype(str) + "_" + feats["VISIBLTY"].astype(str)).map(wx_map).to_numpy()

    # geo kNN among counties (centroid lat/lon)
    geo = feats[["Latitude", "Longitud"]].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    county_centroid = {}
    for c, i in ct_map.items():
        m = (acc_ct == i)
        if m.sum():
            county_centroid[c] = geo[m].mean(axis=0)
    cnames = list(county_centroid.keys())
    C = np.array([county_centroid[c] for c in cnames])
    k = min(6, len(cnames))
    nn = NearestNeighbors(n_neighbors=k).fit(C)
    _, ind = nn.kneighbors(C)
    county_edges = [(cnames[i], cnames[j]) for i in range(len(cnames)) for j in ind[i] if j != i]
    # integer edge index over county ids (for neighbor-context aggregation in the GNN)
    cname_to_id = {c: ct_map[c] for c in cnames}
    edge_index = np.array([(cname_to_id[a], cname_to_id[b]) for a, b in county_edges],
                          dtype=np.int64).reshape(-1, 2)

    # TRAIN-ONLY priors -> graph-augmented features (leakage-safe: test never in prior)
    sev_tr = labels["SEVERITY"].iloc[itr]
    high_tr = (sev_tr == "High").astype(int)
    df_tr = pd.DataFrame({"ct": acc_ct[itr], "rr": acc_rr[itr], "high": high_tr.values})
    ct_prior = df_tr.groupby("ct")["high"].mean()
    rr_prior = df_tr.groupby("rr")["high"].mean()
    global_prior = float(high_tr.mean())
    ct_feat = pd.Series(acc_ct).map(ct_prior).fillna(global_prior).to_numpy()
    rr_feat = pd.Series(acc_rr).map(rr_prior).fillna(global_prior).to_numpy()

    np.savez_compressed(
        PROCESSED / "hetero_graph.npz",
        acc_rr=acc_rr, acc_ct=acc_ct, acc_tk=acc_tk, acc_wx=acc_wx,
        ct_prior=ct_feat, rr_prior=rr_feat, global_prior=np.array(global_prior),
        county_edge_index=edge_index,
        rr_labels=np.array(rr_labels), ct_labels=np.array(ct_labels),
        tk_labels=np.array(tk_labels), wx_labels=np.array(wx_labels),
        n_accident=n, n_rr=len(rr_map), n_ct=len(ct_map),
        n_tk=len(tk_map), n_wx=len(wx_map),
    )
    (PROCESSED / "graph_report.json").write_text(json.dumps({
        "n_accident": n, "n_railroad": len(rr_map), "n_county": len(ct_map),
        "n_trackclass": len(tk_map), "n_weather": len(wx_map),
        "county_knn_edges": len(county_edges),
        "train_high_rate": global_prior,
    }, indent=2))
    print(f"graph: {n} accidents, {len(rr_map)} RR, {len(ct_map)} counties, "
          f"{len(county_edges)} county edges, train High-rate={global_prior:.3f}")


if __name__ == "__main__":
    main()
