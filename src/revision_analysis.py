"""Revision analyses for reviewer points M4 (label drift + fairness) and M6 (missing baselines).

Outputs processed/revision_analysis.json with:
  A. CPI-U deflation of the severity thresholds, label-change counts, drift by era,
     and an HGB re-fit under real-dollar labels (does the task get easier?).
  B. Fairness reinterpretation: pooled prior shift vs operator-specific residue, with
     bootstrap CIs, slice-level calibration, and the same analysis for the model the
     paper actually recommends (archived neural probabilities) alongside HGB.
  C. Base rates and trivial-rule references for the binary triage / cause tasks.

Run: py -3.12 src/revision_analysis.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             log_loss, roc_auc_score)

sys.path.insert(0, ".")
from src.baselines import build_X
from src.config import BASE, PROCESSED, RANDOM_STATE

RNG = np.random.default_rng(20261101)
NBOOT = 2000


# ----------------------------------------------------------------- utilities
def cpi_annual(path: Path) -> dict:
    """Annual mean CPI-U (NSA, 1982-84=100) from the FRED download."""
    acc = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            v = row["CPIAUCSL"].strip()
            if not v or v == ".":
                continue
            acc[int(row["observation_date"][:4])].append(float(v))
    return {y: float(np.mean(v)) for y, v in acc.items()}


def tiers(dmg: np.ndarray, inj: np.ndarray, kld: np.ndarray, low_cut: float,
          high_cut: float) -> np.ndarray:
    sev = np.full(len(dmg), "Medium", dtype=object)
    sev[(dmg < low_cut) & (inj == 0) & (kld == 0)] = "Low"
    sev[(dmg >= high_cut) | (inj > 0) | (kld > 0)] = "High"
    return sev


def reliability(y_true: np.ndarray, p: np.ndarray, cls: int, bins=10):
    """Per-class calibration-in-the-large + binned reliability summary."""
    obs = (y_true == cls).astype(float)
    pred = p[:, cls]
    out = {"obs_rate": float(obs.mean()), "mean_pred": float(pred.mean()),
           "gap": float(pred.mean() - obs.mean())}
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(pred, edges) - 1, 0, bins - 1)
    bin_err = []
    for b in range(bins):
        m = idx == b
        if m.sum() >= 20:
            bin_err.append((float(pred[m].mean()), float(obs[m].mean()), int(m.sum())))
    out["ece_weighted"] = float(np.sum([n * abs(pp - oo) for pp, oo, n in bin_err])
                                / len(pred)) if bin_err else None
    out["bins"] = [{"bin_mean_pred": pp, "bin_obs": oo, "n": n} for pp, oo, n in bin_err]
    return out


def boot_rows(fn, idx: np.ndarray, n_boot=NBOOT):
    """Bootstrap a scalar statistic by resampling row indices."""
    vals = []
    for _ in range(n_boot):
        s = RNG.choice(idx, size=len(idx), replace=True)
        try:
            vals.append(fn(s))
        except Exception:
            continue
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "lo": float(np.percentile(a, 2.5)),
            "hi": float(np.percentile(a, 97.5)), "n_boot": int(len(a))}


# ------------------------------------------------------------------- loading
def load():
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    sp = json.loads((PROCESSED / "splits.json").read_text())
    itr = np.array(sp["train_idx"]); iva = np.array(sp["val_idx"]); ite = np.array(sp["test_idx"])
    return feats, labels, itr, iva, ite


# ----------------------------------------------------------- A. label drift
def part_a(feats, labels, itr, iva, ite, out):
    cpi = cpi_annual(PROCESSED / "cpi_aucsl_raw.csv")
    years = labels["YEAR"].to_numpy()
    c2012, c2024 = cpi[2012], cpi[2024]
    scale = np.array([c2024 / cpi[int(y)] if int(y) in cpi else np.nan for y in years])
    assert not np.isnan(scale).any(), "missing CPI year"

    dmg = labels["ACCDMG"].to_numpy(float)
    inj = labels["TOTINJ"].to_numpy(float)
    kld = labels["TOTKLD"].to_numpy(float)

    nom = tiers(dmg, inj, kld, 50_000, 250_000)
    real = tiers(dmg * scale, inj, kld, 50_000, 250_000)   # constant 2024 dollars
    order = ["High", "Low", "Medium"]
    res = {"cpi_annual_mean": {str(k): round(v, 3) for k, v in sorted(cpi.items())},
           "cpi_2012": c2012, "cpi_2024": c2024,
           "cumulative_inflation_2012_to_2024": round(c2024 / c2012 - 1.0, 4),
           "threshold_equivalence_note": ("Anchoring the cuts in constant 2012 or constant 2024 "
                                          "dollars yields the identical partition; both amount to "
                                          "scaling each record's damage by CPI relative to a fixed cut."),
           "nominal_counts": {c: int((nom == c).sum()) for c in order},
           "real_counts": {c: int((real == c).sum()) for c in order},
           "tier_changed": int((nom != real).sum()),
           "tier_changed_share": float((nom != real).mean()),
           "crosstab_nominal_by_real": {f"{a}->{b}": int(((nom == a) & (real == b)).sum())
                                        for a in order for b in order if a != b}}

    # drift of the High share by era, under each labelling
    def share(mask, lab, cls):
        return float((lab[mask] == cls).mean())
    eras = {"train_2012_2018": itr, "val_2019_2020": iva, "test_2021_2024": ite}
    res["high_share_by_split"] = {k: {"nominal": round(share(v, nom, "High"), 4),
                                      "real_dollars": round(share(v, real, "High"), 4)}
                                  for k, v in eras.items()}
    res["high_share_by_year"] = {str(int(yr)): {
        "nominal": round(float((nom[years == yr] == "High").mean()), 4),
        "real_dollars": round(float((real[years == yr] == "High").mean()), 4),
        "n": int((years == yr).sum())} for yr in sorted(set(years.tolist()))}

    # agreement between the two label sets
    po = float((nom == real).mean())
    pe = sum(float((nom == c).mean()) * float((real == c).mean()) for c in order)
    res["cohens_kappa_nominal_vs_real"] = round((po - pe) / (1 - pe), 4)

    # does the task get easier under real-dollar labels? refit HGB (fast, deterministic)
    y_nom = np.array([order.index(v) for v in nom])
    y_real = np.array([order.index(v) for v in real])
    Xt, Xv, Xe = build_X(feats, itr, iva, ite)
    lab = {}
    for name, yy in [("nominal_dollar_cuts", y_nom), ("constant_2024_dollar_cuts", y_real)]:
        hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                             random_state=RANDOM_STATE).fit(Xt, yy[itr])
        ps = hgb.predict(Xe)
        pr = hgb.predict_proba(Xe)
        lab[name] = {
            "test_macroF1": round(float(f1_score(yy[ite], ps, average="macro",
                                                 zero_division=0)), 4),
            "test_balAcc": round(float(np.mean([ (yy[ite][ps == c] == c).mean()
                                   for c in range(3) if (yy[ite] == c).sum() ])), 4),
            "train_high_share": round(float((yy[itr] == 0).mean()), 4),
            "test_high_share": round(float((yy[ite] == 0).mean()), 4),
            "pred_high_rate_argmax": round(float((ps == 0).mean()), 4),
            "mean_p_high": round(float(pr[:, 0].mean()), 4),
        }
    res["hgb_under_each_label_set"] = lab
    out["A_label_drift"] = res
    print("[A] done:", res["tier_changed"], "rows relabelled;",
          "kappa", res["cohens_kappa_nominal_vs_real"])


# ----------------------------------------------------------------- B. fairness
def part_b(feats, labels, itr, iva, ite, out):
    order = ["High", "Low", "Medium"]
    cmap = {c: i for i, c in enumerate(order)}
    y = labels["SEVERITY"].astype(str).to_numpy()
    yi = np.array([cmap[v] for v in y])
    rr = feats["RAILROAD"].astype(str).to_numpy()
    top4 = pd.Series(rr[itr]).value_counts().head(4).index.tolist()
    grp = np.array([r if r in top4 else "OTHER" for r in rr])

    # Use the exact Section 4.2 headline models: seed-averaged HGB and
    # 128-64-128 multitask MLP probabilities, both with validation-tuned
    # per-class offsets (stored in severity_v2.json). This replaces the earlier
    # archived full-GNN and default-argmax HGB rescoring.
    z = np.load(PROCESSED / "severity_v2_proba.npz")
    sv = json.loads((PROCESSED / "severity_v2.json").read_text())
    y_nn = z["ytest"]
    ok_labels = bool((y_nn == yi[ite]).all())
    assert ok_labels, "severity_v2 test labels must align with severity order"
    model_specs = [
        ("HGB", "hgb", z["hgb__test__seedavg"].astype(float),
         z["hgb__val__seedavg"].astype(float)),
        ("MLP multitask", "mlp_128_64_128_aux",
         z["mlp_128_64_128_aux__test__seedavg"].astype(float),
         z["mlp_128_64_128_aux__val__seedavg"].astype(float)),
    ]
    models = {}
    for mname, key, probs, val_probs in model_specs:
        offs = np.array(sv["discrimination_vs_decision"][key]["val_threshold_offsets"])
        preds = (np.log(np.clip(probs, 1e-12, 1)) + offs).argmax(1)
        models[mname] = (probs, preds, val_probs, y_nn)
    res = {"top_railroads_by_train_volume": top4,
           "models_are_section_4_2_headline": True,
           "model_note": ("seed-averaged HGB (max_iter=400, five seeds) and "
                          "128-64-128 multitask MLP with validation-tuned "
                          "per-class offsets from severity_v2.json; test rows "
                          "are ordered as in severity_v2_proba.npz"),
           "models": {}}
    gi_map = {g: np.flatnonzero(grp[ite] == g) for g in top4 + ["OTHER"]}
    y_val = z["yval"]
    for mname, probs, preds, val_probs, _ytest in [
            (nm, *models[nm]) for nm, _, _, _ in model_specs]:
        # Fit one global intercept on validation logits only, then freeze it for test.
        obs_hi = float((yi[ite] == 0).mean())
        obs_hi_val = float((y_val == 0).mean())
        p_hi_val = val_probs[:, 0]
        a_val = np.clip(p_hi_val, 1e-6, 1 - 1e-6)
        lo_val = np.log(a_val / (1 - a_val))
        # True prevalence matching: solve mean sigmoid(logit(p)+delta) = obs_hi_val
        def _mean_at(delta):
            return float((1.0 / (1.0 + np.exp(-(lo_val + delta)))).mean())
        shift = float(brentq(lambda d: _mean_at(d) - obs_hi_val, -20.0, 20.0))
        p_hi = probs[:, 0]
        a = np.clip(p_hi, 1e-6, 1 - 1e-6)
        lo = np.log(a / (1 - a))
        p_hi_corr = 1.0 / (1.0 + np.exp(-(lo + shift)))

        rows = {}
        for g in top4 + ["OTHER"]:
            m = grp[ite] == g
            yy = yi[ite][m]
            rows[g] = {
                "n": int(m.sum()),
                "macroF1": round(float(f1_score(yy, preds[m], average="macro",
                                                zero_division=0)), 4),
                "obs_high": round(float((yy == 0).mean()), 4),
                "pred_high_argmax": round(float((preds[m] == 0).mean()), 4),
                "mean_p_high": round(float(p_hi[m].mean()), 4),
                "mean_p_high_after_global_prior_fix": round(float(p_hi_corr[m].mean()), 4),
            }
            rows[g]["ratio_pred_over_obs"] = round(rows[g]["pred_high_argmax"]
                                                   / max(rows[g]["obs_high"], 1e-9), 4)
            rows[g]["gap_after_prior_fix"] = round(rows[g]["mean_p_high_after_global_prior_fix"]
                                                   - rows[g]["obs_high"], 4)
            rows[g]["relreliability_High"] = reliability(
                yy, np.column_stack([p_hi[m], 1 - p_hi[m]]), 0)
            rows[g]["relreliability_High_after_global_prior_fix"] = reliability(
                yy, np.column_stack([p_hi_corr[m], 1 - p_hi_corr[m]]), 0)
        gap_raw = max(v["macroF1"] for v in rows.values()) - min(v["macroF1"] for v in rows.values())
        gap_prior = max(abs(v["gap_after_prior_fix"]) for v in rows.values()) - \
                    min(abs(v["gap_after_prior_fix"]) for v in rows.values())
        ysrc = yi[ite]
        res["models"][mname] = {
            "global_prior_shift_logit_offset": round(shift, 4),
            "global_prior_shift_fit_split": "validation_2019_2020",
            "validation_obs_high": round(obs_hi_val, 4),
            "validation_mean_p_high": round(float(p_hi_val.mean()), 4),
            "validation_mean_p_high_after_fix": round(_mean_at(shift), 4),
            "pooled_obs_high": round(obs_hi, 4),
            "pooled_pred_high_argmax": round(float((preds == 0).mean()), 4),
            "pooled_mean_p_high": round(float(p_hi.mean()), 4),
            "pooled_mean_p_high_after_fix": round(float(p_hi_corr.mean()), 4),
            "pooled_bias_after_fix": round(float(p_hi_corr.mean() - obs_hi), 4),
            "slices": rows,
            "slice_macroF1_gap": round(gap_raw, 4),
            "abs_gap_after_prior_fix_spread": round(gap_prior, 4),
            "bootstrap_macroF1_within_slice": {
                g: boot_rows(lambda s, g=g, ysrc=ysrc, preds=preds: float(f1_score(
                    ysrc[gi_map[g][s]], preds[gi_map[g][s]], average="macro",
                    zero_division=0)), np.arange(int((grp[ite] == g).sum())))
                for g in top4 + ["OTHER"]},
        }
    # paired bootstrap of the best-worst macroF1 gap (headline HGB)
    ps_hgb = models["HGB"][1]

    def gap_stat(s):
        f1s = []
        for g in top4 + ["OTHER"]:
            gi = np.flatnonzero(grp[ite] == g)
            pick = np.intersect1d(gi, s)
            if len(pick) < 50:
                return np.nan
            f1s.append(f1_score(yi[ite][pick], ps_hgb[pick], average="macro", zero_division=0))
        return max(f1s) - min(f1s)
    allidx = np.arange(len(yi[ite]))
    res["HGB_gap_paired_bootstrap"] = boot_rows(gap_stat, allidx, n_boot=NBOOT)
    out["B_fairness"] = res
    print("[B] done; HGB gap CI", res["HGB_gap_paired_bootstrap"])


yi_cache = None


# ------------------------------------------------------------- C. base rates
def part_c(labels, itr, iva, ite, out):
    y = labels["SEVERITY"].astype(str).to_numpy()
    t = labels["TYPE_NORM"].astype(str).to_numpy()
    cg = labels["CAUSE_GROUP"].astype(str).to_numpy()
    te = ite
    tasks = {
        "derailment_vs_rest": (t[te] == "1").astype(int),
        "track_cause_vs_rest": (cg[te] == "T").astype(int),
        "human_cause_vs_rest": (cg[te] == "H").astype(int),
    }
    res = {}
    for name, v in tasks.items():
        pos = float(v.mean())
        # majority rule
        maj_pred = np.ones_like(v) if pos >= 0.5 else np.zeros_like(v)
        acc_maj = float((maj_pred == v).mean())
        f1_pos = float(f1_score(v, np.ones_like(v), zero_division=0))
        res[name] = {"n_test": int(len(v)), "base_rate": round(pos, 4),
                     "majority_accuracy": round(acc_maj, 4),
                     "f1_all_positive": round(f1_pos, 4),
                     "auroc_of_random_scorer": 0.5}
    # severity base rates for context
    res["severity_tiers_test"] = {c: round(float((y[te] == c).mean()), 4)
                                  for c in ["High", "Low", "Medium"]}
    res["note"] = ("Report as the no-information reference for the binary triage table; the "
                   "manuscript currently gives no base rate or trivial-rule row for these tasks.")
    out["C_base_rates"] = res
    print("[C] done", {k: v.get("base_rate") for k, v in res.items() if isinstance(v, dict)})


def main():
    feats, labels, itr, iva, ite = load()
    out = {}
    part_a(feats, labels, itr, iva, ite, out)
    part_b(feats, labels, itr, iva, ite, out)
    part_c(labels, itr, iva, ite, out)
    (PROCESSED / "revision_analysis.json").write_text(json.dumps(out, indent=2, default=float))
    print("wrote processed/revision_analysis.json")


if __name__ == "__main__":
    main()
