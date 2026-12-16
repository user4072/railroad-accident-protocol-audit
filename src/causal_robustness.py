"""Pre-registered causal-robustness analysis (out/causal_plan.md, Design v1.0).

Implements the scoped, pre-registered core of the plan:
  E1  adjusted odds ratio per +1 track class (TRKCLAS, 1-6), fitted by
      unpenalized ML on the 2012-2018 primary training rows;
  E2  model-based g-computation probe on 2019-2020 validation rows with
      TRKCLAS in {1,...,5}: mean[ p(A+1,X) - p(A,X) ];
  E3  200 permutations of TRKCLAS across the training rows, identical refit
      and probe, giving the placebo null distribution and its 2.5-97.5%
      interval;
  E4  E-value for the adjusted OR (common-outcome sqrt conversion primary,
      direct-OR conversion secondary).

The design is observational.  Nothing here identifies a causal effect; the
numbers are an adjusted association, a model-based standardized contrast, a
permutation diagnostic, and a sensitivity bound.

Outputs:
  processed/causal_robustness.json   (artifact; coefficients, probe, placebo,
                                      permutation count, E-values, environment)
  out/causal_placebo.npy             (the 200 placebo probe values)

Run from the project root:  py src/causal_robustness.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ---------------------------------------------------------------------------
# Paths and pre-registered constants
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1]
if str(BASE / "src") not in sys.path:
    sys.path.insert(0, str(BASE / "src"))

from config import (  # noqa: E402  (path set up above)
    CATEGORICAL_HIGH,
    CATEGORICAL_LOW,
    FORBIDDEN,
    NUMERIC,
    PROCESSED,
    TEST_YEARS,
    TRAIN_YEARS,
    VAL_YEARS,
)

OUT = BASE / "out"
PLAN = OUT / "causal_plan.md"
ARTIFACT = PROCESSED / "causal_robustness.json"
PLACEBO_NPY = OUT / "causal_placebo.npy"

SEED = 42                    # plan Section 10: placebo and bootstrap seed
N_PERMUTATIONS = 200         # plan E3 / Section 5.1
ALPHA = 0.05
N_TOTAL_EXPECTED = 32099
N_TRAIN_PRIMARY_EXPECTED = 16567   # plan Section 1 / Appendix A.5
N_VAL_PROBE_EXPECTED = 4786        # plan Section 1 / Appendix A.5

# Primary model covariates (plan Sections 3.1-3.2).
PRIMARY_CATEGORICAL = ["TYPTRK", "SIGNAL", "WEATHER", "REGION"]
PRIMARY_NUMERIC = ["TRNSPD", "TONS"]
PRIMARY_HIGH_CARD = ["RAILROAD"]
REFERENCE_LEVEL = "1"
EXPOSURE = "TRKCLAS"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def package_versions() -> dict:
    """Versions of the packages the plan's environment section names."""
    import importlib

    out = {}
    for name in ["numpy", "pandas", "scipy", "sklearn", "statsmodels", "patsy", "pyarrow"]:
        try:
            mod = importlib.import_module(name)
            out[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception as exc:  # pragma: no cover - environment probe
            out[name] = f"MISSING ({type(exc).__name__})"
    return out


def environment_block() -> dict:
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": package_versions(),
        "seed": SEED,
        "rng": "numpy.random.default_rng(42)",
        "command": " ".join([sys.executable] + sys.argv),
        "cwd": str(Path.cwd()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def restricted_cubic_spline(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Harrell-style restricted cubic spline basis.

    Returns columns [x, nl_1, ..., nl_{K-2}] for K distinct knots.  This is
    the '4 df' basis of the plan (linear term + 3 nonlinear terms) when
    K = 5.  Linear beyond the boundary knots by construction.
    """
    x = np.asarray(x, dtype=float)
    knots = np.asarray(knots, dtype=float)
    k = len(knots)
    if k < 3:
        raise ValueError("restricted cubic spline needs at least 3 knots")
    scale = (knots[-1] - knots[0]) ** 2
    cols = [x]
    for j in range(k - 2):
        t = knots[j]
        c1 = np.clip(x - t, 0.0, None) ** 3
        c2 = np.clip(x - knots[k - 2], 0.0, None) ** 3
        c3 = np.clip(x - knots[k - 1], 0.0, None) ** 3
        term = (
            c1
            - c2 * (knots[-1] - t) / (knots[-1] - knots[-2])
            + c3 * (knots[-2] - t) / (knots[-1] - knots[-2])
        ) / scale
        cols.append(term)
    return np.column_stack(cols)


def evalue_from_rr(rr: float) -> float:
    """E-value from a risk ratio (VanderWeele & Ding 2017), plan Section 7."""
    rr = float(rr)
    if not np.isfinite(rr) or rr <= 0:
        raise ValueError(f"E-value requires a positive finite RR, got {rr!r}")
    if rr < 1.0:
        rr = 1.0 / rr
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def probe_delta(res, x_base_val: np.ndarray, a_val: np.ndarray):
    """E2 probe: p(A+1, X) - p(A, X) with everything else held observed."""
    n = len(a_val)
    x0 = np.column_stack([np.ones(n), a_val, x_base_val])
    x1 = np.column_stack([np.ones(n), a_val + 1.0, x_base_val])
    p0 = np.asarray(res.predict(x0), dtype=float)
    p1 = np.asarray(res.predict(x1), dtype=float)
    return p1 - p0, p0, p1


def fmt_interval(lo: float, hi: float, digits: int = 6) -> str:
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def run_analysis() -> dict:
    t_start = time.time()
    checks = {}

    # -- 1. Load and verify the pre-registered data contract -----------------
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    splits = json.loads((PROCESSED / "splits.json").read_text())

    assert len(feats) == N_TOTAL_EXPECTED, f"features rows {len(feats)} != {N_TOTAL_EXPECTED}"
    assert len(labels) == N_TOTAL_EXPECTED, f"label rows {len(labels)} != {N_TOTAL_EXPECTED}"
    checks["n_features"] = int(len(feats))
    checks["n_labels"] = int(len(labels))

    train_idx = np.asarray(splits["train_idx"], dtype=int)
    val_idx = np.asarray(splits["val_idx"], dtype=int)
    test_idx = np.asarray(splits["test_idx"], dtype=int)
    assert len(train_idx) == 17545, f"train split {len(train_idx)} != 17545"
    assert len(val_idx) == 5069, f"val split {len(val_idx)} != 5069"
    assert len(test_idx) == 9485, f"test split {len(test_idx)} != 9485"
    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(np.intersect1d(train_idx, test_idx)) == 0
    assert len(np.intersect1d(val_idx, test_idx)) == 0
    checks["split_sizes"] = {"train": int(len(train_idx)),
                             "val": int(len(val_idx)),
                             "test": int(len(test_idx))}
    checks["split_overlaps"] = 0

    # Feature allow-list: every column is an antecedent config column.
    allowed = set(NUMERIC) | set(CATEGORICAL_LOW) | set(CATEGORICAL_HIGH)
    unknown_cols = sorted(set(feats.columns) - allowed)
    assert not unknown_cols, f"non-config columns present: {unknown_cols}"
    used_cols = set(PRIMARY_NUMERIC) | set(PRIMARY_CATEGORICAL) | set(PRIMARY_HIGH_CARD) | {EXPOSURE}
    forbidden_used = sorted(used_cols & set(FORBIDDEN))
    assert not forbidden_used, f"FORBIDDEN columns used: {forbidden_used}"
    checks["feature_allowlist"] = "ok"
    checks["forbidden_columns_used"] = []

    # Exposure and outcome.
    a_all = pd.to_numeric(feats[EXPOSURE].astype(str).str.strip(), errors="coerce").to_numpy(float)
    y_all = (labels["SEVERITY"].astype(str).str.strip() == "High").to_numpy().astype(int)

    train_split_mask = np.zeros(len(feats), dtype=bool)
    train_split_mask[train_idx] = True
    val_split_mask = np.zeros(len(feats), dtype=bool)
    val_split_mask[val_idx] = True
    test_split_mask = np.zeros(len(feats), dtype=bool)
    test_split_mask[test_idx] = True

    train_rows = train_split_mask & np.isfinite(a_all) & (a_all >= 1) & (a_all <= 6)
    val_rows = val_split_mask & np.isfinite(a_all) & (a_all >= 1) & (a_all <= 5)
    assert int(train_rows.sum()) == N_TRAIN_PRIMARY_EXPECTED, \
        f"primary train n {int(train_rows.sum())} != {N_TRAIN_PRIMARY_EXPECTED}"
    assert int(val_rows.sum()) == N_VAL_PROBE_EXPECTED, \
        f"primary probe n {int(val_rows.sum())} != {N_VAL_PROBE_EXPECTED}"
    # No test row can enter any fitting/probing sample.
    assert not np.any(train_rows & test_split_mask)
    assert not np.any(val_rows & test_split_mask)
    checks["test_rows_used"] = 0

    dtr = feats.loc[train_rows]
    dva = feats.loc[val_rows]
    a_train = a_all[train_rows]
    a_val = a_all[val_rows]
    y_train = y_all[train_rows]

    n_val_split = int(val_split_mask.sum())
    n_val_class6 = int((val_split_mask & np.isfinite(a_all) & (a_all == 6)).sum())
    assert n_val_class6 == 26, f"validation class-6 n {n_val_class6} != 26"

    # Exposure support recorded for provenance.
    def support_counts(a, mask):
        vals = a[mask]
        return {str(int(v)): int((vals == v).sum()) for v in sorted(set(vals)) if np.isfinite(v)}

    checks["exposure_support_train"] = support_counts(a_all, train_split_mask & np.isfinite(a_all))
    checks["exposure_support_val"] = support_counts(a_all, val_split_mask & np.isfinite(a_all))

    # -- 2. Primary model design -------------------------------------------
    # Restricted cubic spline for TRNSPD: boundary knots at primary-train
    # min/max, interior at the 10th/50th/90th percentiles (plan Section 3.1).
    x_train = dtr["TRNSPD"].to_numpy(float)
    x_val = dva["TRNSPD"].to_numpy(float)
    q10, q50, q90 = np.quantile(x_train, [0.10, 0.50, 0.90])
    requested_knots = [float(x_train.min()), float(q10), float(q50), float(q90),
                       float(x_train.max())]

    # Forced repair, disclosed: in this extract the 10th percentile of
    # TRNSPD equals the train minimum (both 0.0), because >10% of reported
    # speeds are zero.  A five-knot restricted cubic spline then has two
    # identical knots and a rank-deficient basis.  To keep the pre-registered
    # 4-df basis we replace the duplicated lower interior knot with the 10th
    # percentile of the strictly positive train speeds.  No outcome data are
    # used for this repair.
    spline_repair = None
    if len(np.unique(requested_knots)) < 5:
        lower = float(x_train.min())
        positive = x_train[x_train > lower]
        k_lo = float(np.quantile(positive, 0.10))
        used_knots = [lower, k_lo, float(q50), float(q90), float(x_train.max())]
        spline_repair = {
            "requested_knots": requested_knots,
            "reason": ("10th percentile of train TRNSPD equals the train minimum "
                       "(0.0), so the requested 5-knot basis is rank-deficient"),
            "replacement": ("lower interior knot set to the 10th percentile of "
                            "strictly positive train TRNSPD"),
            "replacement_value": k_lo,
        }
    else:
        used_knots = requested_knots
    assert len(np.unique(used_knots)) == 5, f"non-distinct spline knots: {used_knots}"
    assert used_knots[0] == float(x_train.min()) and used_knots[-1] == float(x_train.max())

    # Categorical levels learned on the primary training rows only.
    levels = {}
    for col in PRIMARY_CATEGORICAL:
        vals = sorted(set(dtr[col].astype(str)))
        levels[col] = [v for v in vals if v != REFERENCE_LEVEL]
    # Train-fitted frequency encoding of RAILROAD (plan Section 3.1).
    freq_map = dtr["RAILROAD"].astype(str).value_counts(normalize=True).to_dict()

    def covariate_base(df: pd.DataFrame) -> np.ndarray:
        blocks = [restricted_cubic_spline(df["TRNSPD"].to_numpy(float), np.asarray(used_knots))]
        blocks.append(np.log1p(df["TONS"].to_numpy(float))[:, None])
        blocks.append((df["TONS"].to_numpy(float) == 0).astype(float)[:, None])
        for col in PRIMARY_CATEGORICAL:
            vals = df[col].astype(str).to_numpy()
            for lev in levels[col]:
                blocks.append((vals == lev).astype(float)[:, None])
        rr = df["RAILROAD"].astype(str).to_numpy()
        blocks.append(np.asarray([freq_map.get(v, 0.0) for v in rr], dtype=float)[:, None])
        return np.column_stack(blocks)

    x_base_train = covariate_base(dtr)
    x_base_val = covariate_base(dva)
    assert np.isfinite(x_base_train).all(), "non-finite train covariates"
    assert np.isfinite(x_base_val).all(), "non-finite validation covariates"

    n_train = len(dtr)
    n_val = len(dva)
    x_train_mat = np.column_stack([np.ones(n_train), a_train, x_base_train])
    coef_names = (["Intercept", EXPOSURE]
                  + [f"TRNSPD_rcs_{i + 1}" for i in range(4)]
                  + ["log1p_TONS", "TONS_zero"]
                  + [f"TYPTRK_{v}" for v in levels["TYPTRK"]]
                  + [f"SIGNAL_{v}" for v in levels["SIGNAL"]]
                  + [f"WEATHER_{v}" for v in levels["WEATHER"]]
                  + [f"REGION_{v}" for v in levels["REGION"]]
                  + ["RAILROAD_freq_train"])
    assert len(coef_names) == x_train_mat.shape[1], \
        f"name count {len(coef_names)} != design columns {x_train_mat.shape[1]}"
    assert np.linalg.matrix_rank(x_train_mat) == x_train_mat.shape[1], \
        "primary design matrix is rank-deficient"

    # -- 3. Primary fit (E1) ------------------------------------------------
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sm.Logit(y_train, x_train_mat).fit(disp=0, maxiter=200)
    fit_warnings = [f"{w.category.__name__}: {str(w.message)}" for w in caught]

    converged = bool(res.mle_retvals.get("converged", False))
    iterations = int(res.mle_retvals.get("iterations", -1))
    if not converged:
        raise RuntimeError(
            f"primary Logit did not converge (iterations={iterations}, "
            f"warnings={fit_warnings})"
        )

    # Cluster-robust inference by RAILROAD (plan Section 3.4).
    railway = dtr["RAILROAD"].astype(str).to_numpy()
    groups = pd.Categorical(railway).codes.astype(int)
    n_clusters = int(len(np.unique(groups)))
    res_cl = sm.Logit(y_train, x_train_mat).fit(
        disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups}
    )
    max_param_diff = float(np.max(np.abs(np.asarray(res_cl.params) - np.asarray(res.params))))
    assert max_param_diff < 1e-6, f"cluster refit changed parameters by {max_param_diff}"

    beta_a = float(res.params[1])
    or_a = float(np.exp(beta_a))
    ci_model_all = np.asarray(res.conf_int(alpha=ALPHA))
    ci_cluster_all = np.asarray(res_cl.conf_int(alpha=ALPHA))
    ci_model = ci_model_all[1]
    ci_cluster = ci_cluster_all[1]
    or_ci_model = (float(np.exp(ci_model[0])), float(np.exp(ci_model[1])))
    or_ci_cluster = (float(np.exp(ci_cluster[0])), float(np.exp(ci_cluster[1])))

    coef_table = {}
    for i, name in enumerate(coef_names):
        coef_table[name] = {
            "coef": float(res.params[i]),
            "se_model": float(res.bse[i]),
            "se_cluster": float(res_cl.bse[i]),
            "z_model": float(res.params[i] / res.bse[i]),
            "p_model": float(res.pvalues[i]),
            "p_cluster": float(res_cl.pvalues[i]),
            "ci_model": [float(ci_model_all[i][0]), float(ci_model_all[i][1])],
            "ci_cluster": [float(ci_cluster_all[i][0]), float(ci_cluster_all[i][1])],
            "odds_ratio": float(np.exp(res.params[i])),
        }

    n_events = int(y_train.sum())
    model_block = {
        "family": "binomial / logit",
        "estimator": "statsmodels.api.Logit (unpenalized maximum likelihood, Newton)",
        "n_obs": int(n_train),
        "n_events": n_events,
        "n_params": int(x_train_mat.shape[1]),
        "events_per_parameter": float(n_events / x_train_mat.shape[1]),
        "converged": converged,
        "iterations": iterations,
        "log_likelihood": float(res.llf),
        "aic": float(res.aic),
        "fit_warnings": fit_warnings,
        "cluster_variable": "RAILROAD",
        "n_clusters": n_clusters,
        "max_param_diff_cluster_refit": max_param_diff,
        "spline": {
            "type": "restricted cubic spline (Harrell), 4 df",
            "requested_knots": requested_knots,
            "used_knots": [float(k) for k in used_knots],
            "repair": spline_repair,
            "train_min_max": [float(x_train.min()), float(x_train.max())],
            "note": ("basis fitted on the 16,567 primary training rows and applied "
                     "unchanged to validation rows"),
        },
        "categorical_levels_train": levels,
        "reference_levels": {col: REFERENCE_LEVEL for col in PRIMARY_CATEGORICAL},
        "frequency_encoding": "train share of RAILROAD; unseen validation railroad -> 0",
        "coefficients": coef_table,
        "adjusted_or_per_class": or_a,
        "adjusted_or_ci_model_95": [or_ci_model[0], or_ci_model[1]],
        "adjusted_or_ci_cluster_95": [or_ci_cluster[0], or_ci_cluster[1]],
    }

    # -- 4. G-computation probe on validation rows (E2) ---------------------
    delta_i, p_obs, p_cf = probe_delta(res, x_base_val, a_val)
    delta = float(np.mean(delta_i))
    delta_pct = np.percentile(delta_i, [2.5, 50, 97.5])

    by_class = {}
    for cls in [1, 2, 3, 4, 5]:
        mask = a_val == cls
        by_class[str(cls)] = {
            "n": int(mask.sum()),
            "delta": float(np.mean(delta_i[mask])),
            "mean_p_observed_class": float(np.mean(p_obs[mask])),
            "mean_p_counterfactual_class": float(np.mean(p_cf[mask])),
        }

    # Support diagnostic: probe rows whose observed speed is outside the
    # train 5th-95th percentile range of the target class (plan Section 4.1).
    qtab = (pd.DataFrame({"a": a_train, "s": x_train})
            .groupby("a")["s"].quantile([0.05, 0.95]).unstack())
    qtab.columns = ["p05", "p95"]
    target_class = (a_val + 1).astype(int)
    p05 = qtab["p05"].reindex(target_class.astype(float)).to_numpy()
    p95 = qtab["p95"].reindex(target_class.astype(float)).to_numpy()
    outside = (x_val > p95) | (x_val < p05)
    transitions = {}
    for a0, t in zip(a_val[outside].astype(int), target_class[outside]):
        key = f"{a0}->{t}"
        transitions[key] = transitions.get(key, 0) + 1

    probe_block = {
        "definition": ("mean over validation rows with A in {1..5} of "
                       "p_hat(High | A+1, X) - p_hat(High | A, X), covariates "
                       "held at observed validation values (plan E2)"),
        "n": int(n_val),
        "delta": delta,
        "delta_percentage_points": float(delta * 100.0),
        "delta_percentiles": [float(delta_pct[0]), float(delta_pct[1]), float(delta_pct[2])],
        "mean_p_observed_class": float(np.mean(p_obs)),
        "mean_p_counterfactual_class": float(np.mean(p_cf)),
        "by_baseline_class": by_class,
        "coverage": {
            "probe_rows": int(n_val),
            "validation_rows": int(n_val_split),
            "share": float(n_val / n_val_split),
            "excluded_class_6_rows": int(n_val_class6),
            "reason_class_6_excluded": "class 7 is outside the primary exposure support 1-6",
        },
        "support_diagnostic": {
            "n_outside_train_target_class_p05_p95": int(outside.sum()),
            "share_outside": float(outside.mean()),
            "by_transition": transitions,
            "note": "these rows are retained in the primary probe (plan Section 4.1)",
        },
        "bootstrap_ci": None,
        "bootstrap_note": ("the pre-registered 2,000-replicate paired bootstrap "
                           "was not part of this scoped run"),
    }

    # -- 5. Permutation placebo (E3) ---------------------------------------
    rng = np.random.default_rng(SEED)
    placebo_values = []
    n_failed_fits = 0
    attempts = 0
    max_attempts = 1000
    t_perm = time.time()
    while len(placebo_values) < N_PERMUTATIONS and attempts < max_attempts:
        attempts += 1
        a_perm = rng.permutation(a_train)
        x_perm = np.column_stack([np.ones(n_train), a_perm, x_base_train])
        try:
            res_perm = sm.Logit(y_train, x_perm).fit(disp=0, maxiter=200)
            if not res_perm.mle_retvals.get("converged", False):
                n_failed_fits += 1
                continue
            d_perm, _, _ = probe_delta(res_perm, x_base_val, a_val)
            placebo_values.append(float(np.mean(d_perm)))
        except Exception:
            n_failed_fits += 1
            continue
        if len(placebo_values) % 25 == 0:
            print(f"  placebo: {len(placebo_values)}/{N_PERMUTATIONS} "
                  f"({time.time() - t_perm:.01f}s)", flush=True)

    if len(placebo_values) < N_PERMUTATIONS:
        raise RuntimeError(
            f"only {len(placebo_values)} of {N_PERMUTATIONS} placebo fits succeeded "
            f"after {attempts} attempts ({n_failed_fits} failed fits)"
        )

    placebo = np.asarray(placebo_values, dtype=float)
    null_mean = float(placebo.mean())
    null_sd = float(placebo.std(ddof=1))
    null_pct = np.percentile(placebo, [2.5, 50, 97.5])
    n_abs_ge = int(np.sum(np.abs(placebo) >= abs(delta)))
    p_monte_carlo = float((1 + n_abs_ge) / (N_PERMUTATIONS + 1))
    z_score = float((delta - null_mean) / null_sd)
    placebo_interval = fmt_interval(float(null_pct[0]), float(null_pct[2]))

    placebo_block = {
        "scheme": ("permute TRKCLAS across the 16,567 primary training rows "
                   "(covariates and outcomes fixed), refit the identical primary "
                   "model, and probe the unchanged validation rows with A in "
                   "{1..5} using each row's actual A (plan Section 5.1)"),
        "n_permutations": N_PERMUTATIONS,
        "n_attempts": attempts,
        "n_failed_fits": n_failed_fits,
        "seed": SEED,
        "rng": "numpy.random.default_rng(42)",
        "observed_delta": delta,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "percentiles": {
            "2.5": float(null_pct[0]),
            "50": float(null_pct[1]),
            "97.5": float(null_pct[2]),
        },
        "interval_2.5_97.5": placebo_interval,
        "n_abs_ge_observed": n_abs_ge,
        "p_monte_carlo": p_monte_carlo,
        "p_denominator": N_PERMUTATIONS + 1,
        "z": z_score,
        "values": [float(v) for v in placebo],
        "values_npy": str(PLACEBO_NPY),
        "note": ("the placebo tests association beyond random reassignment; it "
                 "does not test confounding and cannot validate the DAG"),
    }

    # -- 6. E-values (E4, plan Section 7) ----------------------------------
    rr_primary = float(np.sqrt(or_a))          # common-outcome conversion
    e_point_primary = evalue_from_rr(rr_primary)
    e_point_direct = evalue_from_rr(or_a)      # secondary direct-OR conversion

    ci_low, ci_high = or_ci_cluster
    ci_includes_null = bool(ci_low <= 1.0 <= ci_high)
    if ci_includes_null:
        ci_bound_or = 1.0
        ci_bound_which = "interval includes the null; bound nearest the null = 1.0"
        e_ci_bound = 1.0
    else:
        ci_bound_or = ci_low if or_a > 1.0 else ci_high
        ci_bound_which = "lower" if or_a > 1.0 else "upper"
        e_ci_bound = evalue_from_rr(np.sqrt(ci_bound_or))

    # Both interval endpoints, for audit only (see ci_bound_used).
    e_lower_endpoint = evalue_from_rr(np.sqrt(ci_low))
    e_upper_endpoint = evalue_from_rr(np.sqrt(ci_high))

    evalue_block = {
        "point_estimate_or": or_a,
        "primary_conversion": "RR ~= sqrt(OR) (common outcome, plan E4)",
        "point_rr_sqrt": rr_primary,
        "evalue_primary_sqrt": e_point_primary,
        "evalue_secondary_direct_or": e_point_direct,
        "ci_95_cluster_or": [float(ci_low), float(ci_high)],
        "ci_includes_null": ci_includes_null,
        "ci_bound_used": ci_bound_which,
        "ci_bound_or": float(ci_bound_or),
        "evalue_ci_bound_sqrt": float(e_ci_bound),
        "evalue_lower_endpoint_sqrt_audit_only": float(e_lower_endpoint),
        "evalue_upper_endpoint_sqrt_audit_only": float(e_upper_endpoint),
        "assumptions": ("single unmeasured confounder (or a set acting as one) with "
                        "no exposure-confounder interaction; risk-ratio scale after "
                        "an approximation; not a probability and not an effect"),
    }

    # -- 7. Environment and artifact ---------------------------------------
    env = environment_block()
    plan_sha256 = hashlib.sha256(PLAN.read_bytes()).hexdigest()

    artifact = {
        "analysis": "causal_robustness",
        "plan": {"path": str(PLAN), "sha256": plan_sha256, "design": "v1.0"},
        "ran": True,
        "design_stance": ("observational; adjusted association with a sensitivity "
                          "bound, not a causal effect"),
        "sample": {
            "n_total": N_TOTAL_EXPECTED,
            "train_years": TRAIN_YEARS,
            "val_years": VAL_YEARS,
            "test_years": TEST_YEARS,
            "n_train_primary": int(n_train),
            "n_val_probe": int(n_val),
            "n_val_split": int(n_val_split),
            "n_val_class6_excluded": int(n_val_class6),
            "train_split_high_prevalence": float(
                (labels.loc[train_split_mask, "SEVERITY"].astype(str).str.strip() == "High").mean()
            ),
            "val_split_high_prevalence": float(
                (labels.loc[val_split_mask, "SEVERITY"].astype(str).str.strip() == "High").mean()
            ),
            "train_primary_high_prevalence": float(y_train.mean()),
            "val_probe_high_prevalence": float(
                (labels.loc[val_rows, "SEVERITY"].astype(str).str.strip() == "High").mean()
            ),
            "test_rows_used": 0,
        },
        "checks": checks,
        "model": model_block,
        "probe": probe_block,
        "placebo": placebo_block,
        "evalue": evalue_block,
        "not_run": [
            "2,000-replicate paired bootstrap CI for the probe (plan Section 4.2)",
            "model-form sensitivities S1-S10 (plan Section 3.3)",
            "probe sensitivities S1p-S7p (plan Section 4.3)",
            "conditional permutation placebo (plan Section 5.2)",
            "placebo histogram figure C1 (plan Section 9)",
            "secondary inference clustering by incident key (plan Section 1)",
        ],
        "environment": env,
        "runtime_seconds": float(time.time() - t_start),
    }
    return artifact


def write_artifact(artifact: dict) -> None:
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(json.dumps(artifact, indent=2), encoding="utf-8")


def main() -> int:
    print("Pre-registered causal-robustness analysis (out/causal_plan.md v1.0)")
    try:
        artifact = run_analysis()
        write_artifact(artifact)
        # Persist the placebo values as the plan's pre-registered npy output.
        # This is ancillary: the same 200 values are in the JSON artifact.
        try:
            np.save(PLACEBO_NPY, np.asarray(artifact["placebo"]["values"], dtype=float))
        except Exception as npy_exc:  # pragma: no cover - disk-level failure
            print(f"WARNING: could not write {PLACEBO_NPY}: {npy_exc}", file=sys.stderr)

        m = artifact["model"]
        pr = artifact["probe"]
        pl = artifact["placebo"]
        ev = artifact["evalue"]
        print("\n== Primary adjusted association ==")
        print(f"  n train={m['n_obs']}  events={m['n_events']}  params={m['n_params']}")
        print(f"  beta_TRKCLAS={m['coefficients'][EXPOSURE]['coef']:+.5f}")
        print(f"  adjusted OR={m['adjusted_or_per_class']:.4f}  "
              f"cluster 95% CI={m['adjusted_or_ci_cluster_95']}")
        print("\n== G-computation probe (validation) ==")
        print(f"  n={pr['n']}  delta={pr['delta']:+.6f} "
              f"({pr['delta_percentage_points']:+.4f} pp)")
        print("\n== Placebo ==")
        print(f"  {pl['n_permutations']} permutations, interval {pl['interval_2.5_97.5']}, "
              f"p={pl['p_monte_carlo']:.4f}, z={pl['z']:.2f}")
        print("\n== E-value ==")
        print(f"  primary (sqrt OR): {ev['evalue_primary_sqrt']:.4f}")
        print(f"  direct OR:         {ev['evalue_secondary_direct_or']:.4f}")
        print(f"\nWrote {ARTIFACT}")
        print(f"Wrote {PLACEBO_NPY}")
        return 0
    except Exception as exc:
        err = {
            "analysis": "causal_robustness",
            "plan": {"path": str(PLAN)},
            "ran": False,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            "environment": environment_block(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            write_artifact(err)
            print(f"\nFAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            print(f"Failure artifact written to {ARTIFACT}", file=sys.stderr)
        except Exception:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
