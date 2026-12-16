"""County-boundary graph sensitivity under the strict S2 input policy.

The public Plotly county GeoJSON is derived from US Census county boundaries:
https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json
County polygons are reduced to area-weighted centroids and linked with the same
six-point, self-inclusive haversine kNN rule. All other strict inputs and the
training procedure match graph_strict_sensitivity.py. Five malformed, obsolete,
or aggregate county labels remain self-looped because they have no unique
current county FIPS match. The already-inspected test period remains exploratory.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))

from src.config import PROCESSED
from src.graph_strict_sensitivity import (
    paired_bootstrap, strict_adjacency, train_strict)


def ring_centroid(ring):
    coords = np.asarray(ring, dtype=float)
    if len(coords) < 3:
        return None
    lon = coords[:, 0].copy()
    for i in range(1, len(lon)):
        lon[i] = lon[i - 1] + ((lon[i] - lon[i - 1] + 180) % 360 - 180)
    lat = coords[:, 1]
    scale = np.cos(np.deg2rad(np.mean(lat)))
    x, y = lon * scale, lat
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2
    if abs(area) < 1e-12:
        return np.array([np.mean(lat), ((np.mean(lon) + 180) % 360 - 180)]), 0.0
    cx = ((x + xn) * cross).sum() / (6 * area)
    cy = ((y + yn) * cross).sum() / (6 * area)
    lon_c = (cx / np.cos(np.deg2rad(cy)) + 180) % 360 - 180
    return np.array([cy, lon_c]), abs(area)


def geometry_centroid(geometry):
    kind = geometry["type"]
    if kind == "Polygon":
        parts = [geometry["coordinates"]]
    elif kind == "MultiPolygon":
        parts = geometry["coordinates"]
    else:
        return None
    centroids, areas = [], []
    for part in parts:
        if not part:
            continue
        item = ring_centroid(part[0])
        if item is None:
            continue
        cent, area = item
        if area > 0:
            centroids.append(cent)
            areas.append(area)
    if not areas:
        return None
    areas = np.asarray(areas)
    centroids = np.asarray(centroids)
    return np.average(centroids, axis=0, weights=areas)


def county_boundary_adjacency():
    gj = json.loads((BASE / "assets" / "us_counties_fips.geojson").read_text())
    by_fips = {}
    for feature in gj["features"]:
        cent = geometry_centroid(feature["geometry"])
        if cent is not None:
            by_fips[str(feature["id"])] = cent
    g = np.load(PROCESSED / "hetero_graph.npz", allow_pickle=True)
    labels = [str(x) for x in g["ct_labels"]]
    n_ct = len(labels)
    cent = np.full((n_ct, 2), np.nan)
    fips = []
    for i, label in enumerate(labels):
        code = label[:2] + label[-3:] if len(label) == 6 and label[2] == "C" else None
        fips.append(code)
        if code in by_fips:
            cent[i] = by_fips[code]
    ok = np.isfinite(cent).all(1)
    ids = np.flatnonzero(ok)
    coords = np.radians(cent[ok])
    nn = NearestNeighbors(n_neighbors=min(6, len(ids)), metric="haversine").fit(coords)
    _, ind = nn.kneighbors(coords)
    edges = []
    for row, i in enumerate(ids):
        for j in ind[row]:
            if j != row:
                edges.append((i, ids[j]))
    A = np.eye(n_ct)
    if edges:
        ei = np.asarray(edges, dtype=np.int64)
        A[ei[:, 0], ei[:, 1]] = 1
    A = np.maximum(A, A.T)
    old = np.load(PROCESSED / "hotspot_static.npz")["A_raw"].astype(np.int64)
    old_nonself = old - np.eye(n_ct, dtype=np.int64)
    new_nonself = A - np.eye(n_ct, dtype=np.int64)
    diagnostics = {
        "source": "Plotly public US Census county GeoJSON",
        "mapped_counties": int(ok.sum()),
        "unmapped_counties": int((~ok).sum()),
        "unmapped_labels": [labels[i] for i in np.flatnonzero(~ok)],
        "directed_edges": int(new_nonself.sum()),
        "changed_directed_edges_vs_archived": int(
            np.logical_xor(old_nonself, new_nonself).sum()),
        "counties_with_changed_degree": int(
            (old_nonself.sum(1) != new_nonself.sum(1)).sum()),
        "isolated_counties": int((new_nonself.sum(1) == 0).sum()),
    }
    np.savez_compressed(PROCESSED / "county_boundary_graph.npz",
                        A=A.astype(np.float32), cent=cent, fips=np.asarray(fips))
    return A.astype(np.float32), diagnostics


def main():
    A_boundary, diagnostics = county_boundary_adjacency()
    print("county_boundary", diagnostics, flush=True)
    _, cent_n, _ = strict_adjacency("euclidean", 2018)
    out, store = train_strict("county_boundary", "S2", A_boundary, cent_n,
                              use_graph=True)
    out["graph_diagnostics"] = diagnostics
    control_store = np.load(PROCESSED / "graph_strict_proba_control.npz")
    control = json.loads((PROCESSED / "graph_strict_control.json").read_text())
    report = {
        "purpose": "county-boundary centroid graph sensitivity",
        "status": "exploratory on an already-inspected test period",
        "split": "S2",
        "selection": ("validation AUPRC early stopping and validation-only "
                      "thresholds; no test-based variant or seed selection"),
        "control": control,
        "county_boundary": out,
        "paired_test_bootstrap": paired_bootstrap(
            control_store, {"county_boundary": store}, 2097),
    }
    (PROCESSED / "graph_boundary_sensitivity.json").write_text(
        json.dumps(report, indent=2))
    print("wrote processed/graph_boundary_sensitivity.json", flush=True)


if __name__ == "__main__":
    main()
