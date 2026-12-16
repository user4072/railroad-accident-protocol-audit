"""Narrative text features for the post-accident diagnosis track.

Task framing (honest): automated report coding — predict CAUSE_GROUP / TYPE from
the investigator narrative (NARR1-15) + antecedent report fields, as written at
coding time. Narratives are legitimate inputs HERE (they exist before coding);
they would be leakage for pre-accident prevention (a different task).

Pipeline: concat NARR1-15 -> clean -> TF-IDF (1-2grams, train-fit) -> SVD 256.
Saves processed/text_lsa.npz (dense float32) + text_report.json.
Run: python src/text_features.py
"""
import json
import re
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, ".")
from src.config import PROCESSED
from src.data_pipeline import load_raw

NARR_COLS = [f"NARR{i}" for i in range(1, 16)]


def concat_narr(raw: pd.DataFrame) -> pd.Series:
    parts = [raw[c].fillna("").astype(str) for c in NARR_COLS if c in raw.columns]
    return pd.Series([" ".join(row).strip() for row in zip(*[p.tolist() for p in parts])],
                     index=raw.index)


def clean(s: pd.Series) -> pd.Series:
    s = s.str.upper().str.replace(r"[^A-Z0-9\s]", " ", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def main():
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"])
    print("Loading raw narratives ...")
    raw = load_raw()
    assert len(raw) == len(labels), (len(raw), len(labels))
    text = clean(concat_narr(raw))
    empty = (text == "").sum()
    print(f"docs={len(text)} empty={empty} ({empty / len(text) * 100:.2f}%) "
          f"median_len={text.str.len().median():.0f}")
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5,
                          sublinear_tf=True, stop_words="english")
    Xtr = vec.fit_transform(text.iloc[itr])
    print(f"tfidf train matrix: {Xtr.shape}")
    svd = TruncatedSVD(n_components=256, random_state=42)
    Ztr = svd.fit_transform(Xtr)
    print(f"explained variance: {svd.explained_variance_ratio_.sum():.3f}")
    Xall = vec.transform(text)
    Zall = svd.transform(Xall).astype(np.float32)
    np.savez_compressed(PROCESSED / "text_lsa.npz", lsa=Zall,
                        explained=float(svd.explained_variance_ratio_.sum()))
    joblib.dump(vec, PROCESSED / "tfidf_vectorizer.joblib")
    joblib.dump(svd, PROCESSED / "svd_model.joblib")
    # top terms per cause-group (train): face-validity check for the paper
    yc = labels["CAUSE_GROUP"].astype(str).iloc[itr]
    terms = np.array(vec.get_feature_names_out())
    top = {}
    for grp in ["H", "T", "E", "M", "S"]:
        m = (yc == grp).to_numpy()
        if m.sum() > 100:
            mean = np.asarray(Xtr[m].mean(axis=0)).ravel()
            top[grp] = terms[np.argsort(mean)[-15:][::-1]].tolist()
    (PROCESSED / "text_report.json").write_text(json.dumps({
        "n_docs": int(len(text)), "n_empty": int(empty),
        "vocab": int(len(terms)),
        "explained_variance_256": float(svd.explained_variance_ratio_.sum()),
        "top_terms_per_cause": top,
    }, indent=2))
    print("top H:", top.get("H", [])[:8])
    print("top T:", top.get("T", [])[:8])
    print("Wrote processed/text_lsa.npz + vectorizer/svd + text_report.json")


if __name__ == "__main__":
    main()
