"""Check the numbers quoted in the revised draft against the archived artifacts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "processed" if (ROOT / "processed" / "audit_v2.json").exists() else ROOT / "artifacts"
AV2 = json.loads((P / "audit_v2.json").read_text(encoding="utf-8"))
AHO = json.loads((P / "audit_v2_holdout.json").read_text(encoding="utf-8"))
CC = json.loads((P / "audit_v2_classcomposition.json").read_text(encoding="utf-8"))
SV2 = json.loads((P / "severity_v2.json").read_text(encoding="utf-8"))
RA = json.loads((P / "revision_analysis.json").read_text(encoding="utf-8"))
HM2 = json.loads((P / "hcc_metrics_v2.json").read_text(encoding="utf-8"))
HI = json.loads((P / "hotspot_incident.json").read_text(encoding="utf-8"))
HREB = json.loads((P / "hotspot_rolling_eb.json").read_text(encoding="utf-8"))
RO = json.loads((P / "rolling_origin.json").read_text(encoding="utf-8"))
SO = json.loads((P / "severity_ordinal.json").read_text(encoding="utf-8"))
SEQE = json.loads((P / "severity_equivalence.json").read_text(encoding="utf-8"))
TRB = json.loads((P / "transformer_baseline.json").read_text(encoding="utf-8"))
MSG = json.loads((P / "encoder_multiseed.json").read_text(encoding="utf-8"))["aggregates"]
SENS = json.loads((P / "hotspot_reporting_sensitivity.json").read_text(encoding="utf-8"))
AINC = json.loads((P / "audit_v2_incident.json").read_text(encoding="utf-8"))
ERA = json.loads((P / "audit_v2_era_control.json").read_text(encoding="utf-8"))
HSA = json.loads((P / "audit_v2_highspd.json").read_text(encoding="utf-8"))
LORO = json.loads((P / "audit_v2_loro.json").read_text(encoding="utf-8"))

SE = AV2["task2_3_4_shared_eval"]
checks = []


def chk(name, got, want, tol=5e-4):
    ok = abs(got - want) <= tol
    checks.append((ok, name, got, want))


# ---- row sets -------------------------------------------------------------
chk("shared_eval_n", SE["xgb"]["shared_eval_n"], 9481, 0)
chk("held_out_n", AHO["row_sets"]["held_out_n"], 1917, 0)
chk("in_sample_n", AHO["row_sets"]["in_sample_n"], 7564, 0)
chk("frac_in_sample", 100 * AHO["row_sets"]["frac_in_sample"], 79.8, 0.05)

# ---- XGBoost paired effects on all shared rows ----------------------------
chk("xgb input acc (shared)", SE["xgb"]["effects_point"]["input_mean"]["accuracy"], 0.126)
chk("xgb split acc (shared)", SE["xgb"]["effects_point"]["split_mean"]["accuracy"], 0.187)
chk("xgb sum of levers", SE["xgb"]["effects_point"]["input_mean"]["accuracy"]
    + SE["xgb"]["effects_point"]["split_mean"]["accuracy"], 0.312)
chk("xgb interaction acc (shared)",
    SE["xgb"]["effects_point"]["interaction"]["accuracy"], -0.002)
chk("xgb interaction macroF1 (shared)",
    SE["xgb"]["effects_point"]["interaction"]["macroF1"], -0.030)
chk("xgb input macroF1 at random",
    SE["xgb"]["effects_point"]["input_at_random"]["macroF1"], 0.138)
chk("xgb input macroF1 at temporal",
    SE["xgb"]["effects_point"]["input_at_temporal"]["macroF1"], 0.168)
chk("xgb split macroF1 at post",
    SE["xgb"]["effects_point"]["split_at_post"]["macroF1"], 0.520)
chk("xgb split macroF1 at ant",
    SE["xgb"]["effects_point"]["split_at_ant"]["macroF1"], 0.550)

# ---- cells ----------------------------------------------------------------
chk("xgb A acc (shared)", SE["xgb"]["cells"]["A_post_random"]["accuracy"], 0.938)
chk("xgb A macroF1 (shared)", SE["xgb"]["cells"]["A_post_random"]["macroF1"], 0.904)
chk("xgb B macroF1 (shared)", SE["xgb"]["cells"]["B_ant_temporal"]["macroF1"], 0.217)
chk("xgb A acc held-out", AHO["xgb"]["cells_held_out"]["A_post_random"]["accuracy"], 0.838)
chk("xgb A macroF1 held-out", AHO["xgb"]["cells_held_out"]["A_post_random"]["macroF1"], 0.563)
chk("xgb A macroF1 in-sample", AHO["xgb"]["cells_in_sample"]["A_post_random"]["macroF1"], 0.974)
chk("xgb B macroF1 held-out", AHO["xgb"]["cells_held_out"]["B_ant_temporal"]["macroF1"], 0.213)
chk("xgb split_at_post macroF1 held-out",
    AHO["xgb"]["effects_held_out"]["split_at_post"]["macroF1"], 0.170)
chk("xgb split_at_ant macroF1 held-out",
    AHO["xgb"]["effects_held_out"]["split_at_ant"]["macroF1"], 0.163)

# ---- held-out effects, all families ---------------------------------------
for mk, want_in, want_sp in (("xgb", 0.127, 0.081), ("hgb", 0.105, 0.046),
                             ("logreg_l2", 0.056, 0.025)):
    chk("%s input acc (held-out)" % mk,
        AHO[mk]["effects_held_out"]["input_mean"]["accuracy"], want_in)
    chk("%s split acc (held-out)" % mk,
        AHO[mk]["effects_held_out"]["split_mean"]["accuracy"], want_sp)
fam_in_ho = sum(AHO[m]["effects_held_out"]["input_mean"]["accuracy"]
                for m in ("xgb", "hgb", "logreg_l2")) / 3
fam_sp_ho = sum(AHO[m]["effects_held_out"]["split_mean"]["accuracy"]
                for m in ("xgb", "hgb", "logreg_l2")) / 3
fam_in_sh = sum(SE[m]["effects_point"]["input_mean"]["accuracy"]
                for m in ("xgb", "hgb", "logreg_l2")) / 3
fam_sp_sh = sum(SE[m]["effects_point"]["split_mean"]["accuracy"]
                for m in ("xgb", "hgb", "logreg_l2")) / 3
chk("family mean input (held-out)", fam_in_ho, 0.096)
chk("family mean split (held-out)", fam_sp_ho, 0.051)
chk("family mean input (shared)", fam_in_sh, 0.093)
chk("family mean split (shared)", fam_sp_sh, 0.095)

# ---- McNemar --------------------------------------------------------------
for mk, want, want_p in (("xgb", (204, 38), 1e-27), ("hgb", (138, 47), 1e-10),
                         ("logreg_l2", (106, 48), 3.4e-06)):
    row = AHO[mk]["mcnemar_split_held_out"]["post_investigation"]
    chk("%s mcnemar b (held-out)" % mk, row["b_random_only_correct"], want[0], 0)
    chk("%s mcnemar c (held-out)" % mk, row["c_temporal_only_correct"], want[1], 0)
    checks.append((row["exact_binom_p_two_sided"] <= want_p * 1.05,
                   "%s mcnemar p (held-out)" % mk,
                   row["exact_binom_p_two_sided"], want_p))
for mk, want in (("xgb", (219, 73)), ("hgb", (144, 56)), ("logreg_l2", (68, 31))):
    row = AHO[mk]["mcnemar_split_held_out"]["antecedent"]
    chk("%s mcnemar b ant" % mk, row["b_random_only_correct"], want[0], 0)
    chk("%s mcnemar c ant" % mk, row["c_temporal_only_correct"], want[1], 0)

# ---- composition ----------------------------------------------------------
chk("chi2 held-out vs in-sample",
    CC["class_mix"]["chi2_heldout_vs_insample"]["chi2"], 10.07, 0.01)
chk("chi2 dof", CC["class_mix"]["chi2_heldout_vs_insample"]["dof"], 11, 0)
chk("chi2 p", CC["class_mix"]["chi2_heldout_vs_insample"]["p"], 0.52, 0.01)
chk("max class-share difference",
    CC["class_mix"]["max_abs_share_difference"], 0.014, 6e-4)
for yr, want in (("2021", 0.206), ("2022", 0.199), ("2023", 0.201), ("2024", 0.203)):
    chk("held-out fraction %s" % yr, CC["year"]["frac_held_out_by_year"][yr], want, 6e-4)

# ---- severity -------------------------------------------------------------
ss = SV2["seed_summary_test"]
chk("hgb macroF1", ss["hgb"]["macroF1"]["mean"], 0.444)
chk("xgb macroF1", ss["xgboost"]["macroF1"]["mean"], 0.4445, 6e-4)
chk("deep multitask macroF1", ss["mlp_128_64_128_aux"]["macroF1"]["mean"], 0.496)
chk("graph net macroF1", ss["gnn_full"]["macroF1"]["mean"], 0.494)
dv = SV2["discrimination_vs_decision"]
chk("hgb tuned macroF1", dv["hgb"]["macroF1_test_tuned"], 0.505)
chk("xgb tuned macroF1", dv["xgboost"]["macroF1_test_tuned"], 0.497)
chk("tree-mlp gap raw", ss["mlp_128_64_128_aux"]["macroF1"]["mean"]
    - ss["hgb"]["macroF1"]["mean"], 0.056, 6e-3)
chk("tree-mlp gap tuned", dv["mlp_128_64_128_aux"]["macroF1_test_tuned"]
    - dv["hgb"]["macroF1_test_tuned"], 0.002, 6e-3)
ca = SV2["calibration"]
chk("deep multitask ECE", ca["mlp_128_64_128_aux"]["ece10_raw"], 0.042)
chk("hgb ECE", ca["hgb"]["ece10_raw"], 0.069)
chk("deep multitask High gap",
    ca["mlp_128_64_128_aux"]["class_calibration"]["High"]["gap"], 0.0825, 6e-4)
chk("deep multitask Low gap",
    ca["mlp_128_64_128_aux"]["class_calibration"]["Low"]["gap"], -0.147)

# ---- fine codes -----------------------------------------------------------
t6 = HM2["table6_corrected"]["test"]
chk("assembly internal inconsistency",
    t6["assembly"]["violation_internal_vs_shared_group_head"], 0.062)
chk("flat internal inconsistency",
    t6["flat"]["violation_internal_vs_shared_group_head"], 0.184)
chk("prior-corrected top1", t6["flat_prior_corrected_valtop1_tau0.75"]["top1"], 0.403)
chk("assembly top1", t6["assembly"]["top1"], 0.359)
chk("tail recall full (assembly)",
    t6["assembly"]["tail_recall3_full_ranking"], 0.0)
chk("tail chance full", t6["flat"]["tail_chance_full_recall3"], 0.009)

# ---- hotspot --------------------------------------------------------------
hs = HI["results"]["incident"]["S2"]
chk("shrunk rate AUROC", hs["poisson_eb_shrunk_rate"]["test"]["AUROC"], 0.956)
_rb = HREB["rolling_eb"]["W60"]["test"]
chk("rolling EB AUROC", _rb["AUROC"], 0.961)
chk("rolling EB AUPRC", _rb["AUPRC"], 0.401)
chk("rolling EB P@200", _rb["precision@200"], 0.755)
chk("rolling EB P@500", _rb["precision@500"], 0.564)
_bs = SO["variants"]["balanced"]
_od = SO["variants"]["ordinal"]
chk("balanced argmax macroF1", _bs["seed_mean_macroF1_argmax"], 0.471)
chk("balanced tuned macroF1", _bs["avg_prob_macroF1_tuned"], 0.504)
chk("ordinal argmax macroF1", _od["seed_mean_macroF1_argmax"], 0.469)
chk("ordinal tuned macroF1", _od["avg_prob_macroF1_tuned"], 0.502)
chk("hgb QWK tuned", SO["baselines"]["hgb"]["QWK_tuned"], 0.3478, tol=1e-3)

# ---- rolling-origin stability --------------------------------------------
for org, vals in (("O1_declared", (0.187, 0.126, 0.064, 0.033)),
                  ("O2", (0.202, 0.125, 0.079, 0.039)),
                  ("O3", (0.210, 0.125, 0.087, 0.044))):
    e = RO["audit"][org]["effects"]
    chk(f"{org} xgb split_mean", e["xgb"]["point"]["split_mean"]["accuracy"], vals[0], tol=1e-3)
    chk(f"{org} xgb input_mean", e["xgb"]["point"]["input_mean"]["accuracy"], vals[1], tol=1e-3)
    chk(f"{org} hgb split_mean", e["hgb"]["point"]["split_mean"]["accuracy"], vals[2], tol=1e-3)
    chk(f"{org} logreg split_mean", e["logreg_l2"]["point"]["split_mean"]["accuracy"], vals[3], tol=1e-3)
chk("O2 hotspot static AUROC", RO["hotspot"]["O2"]["static_eb"]["test"]["AUROC"], 0.955, tol=1e-3)
chk("O2 hotspot rolling AUROC", RO["hotspot"]["O2"]["rolling_eb"]["test"]["AUROC"], 0.956, tol=1e-3)
chk("O3 hotspot static AUROC", RO["hotspot"]["O3"]["static_eb"]["test"]["AUROC"], 0.949, tol=1e-3)
chk("O3 hotspot rolling AUROC", RO["hotspot"]["O3"]["rolling_eb"]["test"]["AUROC"], 0.954, tol=1e-3)
chk("O2 severity hgb tuned", RO["severity"]["O2"]["models"]["hgb"]["macroF1_tuned"], 0.497, tol=1e-3)
chk("O3 severity hgb tuned", RO["severity"]["O3"]["models"]["hgb"]["macroF1_tuned"], 0.498, tol=1e-3)
chk("TOST ordinal p", SO["paired_vs_hgb_tuned_rule"]["ordinal"]["tost_p_margin_0.01"], 0.053, tol=2e-3)
chk("TOST balanced p", SO["paired_vs_hgb_tuned_rule"]["balanced"]["tost_p_margin_0.01"], 0.017, tol=2e-3)
chk("per-seed tuned diff", SEQE["paired"]["mean_diff"], 0.00458, tol=1e-3)
chk("per-seed tuned TOST p", SEQE["paired"]["tost_p"], 0.06845, tol=1.5e-3)
chk("per-seed tuned equiv", 1.0 if SEQE["paired"]["equivalent_at_margin_0.01"] else 0.0, 0.0)
chk("hgb seedavg tuned matches severity_v2", SEQE["hgb_tuned_macroF1"],
    SV2["discrimination_vs_decision"]["hgb"]["macroF1_test_tuned"], 5e-4)
chk("transformer accuracy", TRB["metrics"]["accuracy"], 0.786, tol=5e-4)
chk("transformer macroF1", TRB["metrics"]["macroF1"], 0.6755, tol=5e-4)
chk("transformer gain vs sparse", TRB["paired_bootstrap"]["observed_diff"], 0.064, tol=5e-4)
chk("transformer CI low", TRB["paired_bootstrap"]["ci95"][0], 0.0467, tol=5e-4)
chk("transformer CI high", TRB["paired_bootstrap"]["ci95"][1], 0.0816, tol=5e-4)
chk("transformer beats sparse", 1.0 if TRB["paired_bootstrap"]["beats_sparse"] else 0.0, 1.0)
for _t, _a, _f, _u in (("derail", 0.8912, 0.8905, 0.9574),
                       ("track_cause", 0.9121, 0.8587, 0.9594),
                       ("human_cause", 0.8790, 0.8742, 0.9474)):
    chk("seed-mean acc " + _t, MSG[_t + ":accuracy"]["mean"], _a, tol=6e-4)
    chk("seed-mean mF1 " + _t, MSG[_t + ":macroF1"]["mean"], _f, tol=6e-4)
    chk("seed-mean AUROC " + _t, MSG[_t + ":auroc"]["mean"], _u, tol=6e-4)
    chk("n seeds " + _t, MSG[_t + ":accuracy"]["n_seeds"], 3)
chk("case-group seed-mean acc", MSG["cause_groups:accuracy"]["mean"], 0.7889, tol=6e-4)
chk("case-group seed-mean mF1", MSG["cause_groups:macroF1"]["mean"], 0.6782, tol=6e-4)
chk("case-group seed sd", MSG["cause_groups:macroF1"]["sd"], 0.0061, tol=6e-4)
chk("fine top1 seed-mean", MSG["fine_code_344:top1_seen"]["mean"], 0.0833, tol=6e-4)
chk("fine top3 seed-mean", MSG["fine_code_344:top3_seen"]["mean"], 0.2109, tol=6e-4)
chk("fine top1 sd", MSG["fine_code_344:top1_seen"]["sd"], 0.047, tol=1e-3)
chk("neural no-graph AUROC", hs["neural_no_graph_mean3"]["test"]["AUROC"], 0.947)
chk("hgb AUROC", hs["hgb_classifier"]["test"]["AUROC"], 0.929)
chk("hist mean AUROC", hs["hist_mean_3m"]["test"]["AUROC"], 0.864)

# ---- fairness / drift -----------------------------------------------------
fb = RA["B_fairness"]
chk("fairness gap bootstrap mean", fb["HGB_gap_paired_bootstrap"]["mean"], 0.07109, 1e-4)
dr = RA["A_label_drift"]["hgb_under_each_label_set"]
chk("severity macroF1, nominal-dollar labels",
    dr["nominal_dollar_cuts"]["test_macroF1"], 0.4491)
chk("severity macroF1, 2024-constant-dollar labels",
    dr["constant_2024_dollar_cuts"]["test_macroF1"], 0.472)
chk("label agreement (Cohen kappa)",
    RA["A_label_drift"]["cohens_kappa_nominal_vs_real"], 0.8783)
chk("fairness slice gap point",
    fb["models"]["HGB"]["slice_macroF1_gap"], 0.0661, 6e-4)
for name, want_offset, want_spread in [
        ("HGB", 0.2686, 0.0255),
        ("MLP multitask", -0.6428, 0.0250)]:
    model = fb["models"][name]
    chk(name + " prior offset", model["global_prior_shift_logit_offset"], want_offset)
    chk(name + " residual spread", model["abs_gap_after_prior_fix_spread"], want_spread)
    chk(name + " validation prevalence", model["validation_obs_high"], 0.1791)
    checks.append((model["global_prior_shift_fit_split"] == "validation_2019_2020",
                   name + " offset fit split", model["global_prior_shift_fit_split"],
                   "validation_2019_2020"))
chk("class-balanced full-ranking tail recall",
    t6["flat_class_balanced"]["tail_recall3_full_ranking"], 0.0185)
chk("fine-code seen rows", HM2["label_reconstruction"]["test_seen_code_rows"], 9464, 0)
chk("fine-code valid rows", HM2["label_reconstruction"]["test_valid_code_rows"], 9484, 0)
chk("fine-code dropped unknown", HM2["label_reconstruction"]["test_dropped_unknown_rows"], 1, 0)
chk("incident count from linkage",
    json.loads((P / "hotspot_linkage.json").read_text(encoding="utf-8"))["n_incidents"],
    25790, 0)
chk("multi-filing cells that are one incident (%)",
    json.loads((P / "hotspot_linkage.json").read_text(encoding="utf-8"))
    ["pct_cells_ge2_that_are_single_incident"], 49.3, 0.05)

# ---- reporting-level feature sensitivity (three-seed neural means) --------
for _mode, _au, _ap, _p2 in (("record_inputs", 0.9482, 0.3775, 0.780),
                             ("incident_dedup", 0.9475, 0.3748, 0.755),
                             ("count_only", 0.9488, 0.3757, 0.775)):
    _t = SENS["results"][_mode]["neural_mean3"]["test"]
    chk("sensitivity AUROC " + _mode, _t["AUROC"], _au)
    chk("sensitivity AUPRC " + _mode, _t["AUPRC"], _ap)
    chk("sensitivity P@200 " + _mode, _t["precision@200"], _p2)
chk("injury double-count inflation (%)",
    SENS["duplication"]["injury_inflation_pct"], 2.447, 0.01)
chk("log-damage double-count inflation (%)",
    SENS["duplication"]["damage_inflation_pct"], 24.507, 0.01)
chk("incident split effect",
    AINC["models"]["xgb"]["effects_g"]["split_at_grandom"]["accuracy"], 0.1885)
chk("row split on incident-eval rows",
    AINC["models"]["xgb"]["effects_g"]["split_row_random_on_same_rows"]["accuracy"],
    0.3262)
chk("incident-eval rows", AINC["models"]["xgb"]["shared_g_n"], 1867, 0)

# ---- era-controlled split and HIGHSPD ablation ----------------------------
for _mk, _acc, _lo, _hi in [("xgb", 0.0043, -0.0005, 0.0091),
                            ("hgb", 0.0021, -0.0034, 0.0075),
                            ("logreg_l2", -0.0021, -0.0049, 0.0007)]:
    _e = ERA["models"][_mk]["effects"]
    chk("era split " + _mk, _e["split_at_post_era_controlled"]["accuracy"], _acc, 6e-4)
    chk("era split CI lo " + _mk,
        _e["split_at_post_era_controlled_ci95"]["accuracy"][0], _lo, 6e-4)
    chk("era split CI hi " + _mk,
        _e["split_at_post_era_controlled_ci95"]["accuracy"][1], _hi, 6e-4)
for _mk, _acc, _lo, _hi in [("xgb", 0.0052, 0.0016, 0.0088),
                            ("hgb", 0.0015, -0.0025, 0.0053),
                            ("logreg_l2", -0.0018, -0.0040, 0.0002)]:
    _e = ERA["models"][_mk]["effects"]
    chk("era split_mean " + _mk, _e["split_mean_era_controlled"]["accuracy"], _acc, 6e-4)
    chk("era split_mean CI lo " + _mk,
        _e["split_mean_era_controlled_ci95"]["accuracy"][0], _lo, 6e-4)
    chk("era split_mean CI hi " + _mk,
        _e["split_mean_era_controlled_ci95"]["accuracy"][1], _hi, 6e-4)
chk("era matched xgb", ERA["models"]["xgb"]["effects"]
    ["split_mean_era_controlled_matched"]["accuracy"], 0.0051, 6e-4)
chk("HIGHSPD-with input OOS", HSA["modes"]["with_highspd"]["effects_holdout"]["input_mean"]["accuracy"], 0.1273, 6e-4)
chk("HIGHSPD-without input OOS", HSA["modes"]["without_highspd"]["effects_holdout"]["input_mean"]["accuracy"], 0.1244, 6e-4)
_hg = json.loads((P / "hotspot_rolling_eb.json").read_text(encoding="utf-8"))["paired_global"]["intervals"]["rolling"]["eb_static"]
chk("rolling-frozen dAUROC", _hg["AUROC"]["point"], 0.0047, 6e-4)
chk("rolling-frozen dAUROC lo", _hg["AUROC"]["ci95"][0], 0.0006, 6e-4)
chk("rolling-frozen dAUPRC", _hg["AUPRC"]["point"], 0.0253, 6e-4)
_hb = json.loads((P / "hotspot_rolling_eb.json").read_text(encoding="utf-8"))["paired_block_global"]["intervals"]["rolling"]["eb_static"]
chk("rolling-frozen block dAUROC lo", _hb["AUROC"]["ci95"][0], 0.00007, 6e-5)
chk("rolling-frozen block dAUPRC", _hb["AUPRC"]["point"], 0.0253, 6e-4)
_sel = json.loads((P / "hotspot_rolling_eb.json").read_text(encoding="utf-8"))["selection"]
chk("hotspot selected window", _sel["selected_window"] == "W60" and True, True, 0)
_hot_src_path = ROOT / "src" / "hotspot_rolling_eb.py"
if _hot_src_path.exists():
    _hot_src = _hot_src_path.read_text(encoding="utf-8")
    checks.append(("hotspot window selected on validation AUROC",
                   'best_w = max(out["rolling_eb"], key=lambda w:' in _hot_src
                   and 'out["rolling_eb"][w]["val"]["AUROC"]' in _hot_src
                   and 'out["rolling_eb"][w]["test"]["AUROC"])' not in _hot_src,
                   "source", "validation-only selection"))
chk("hotspot val AUROC W60", _sel["candidates"]["W60"]["val_AUROC"], 0.9526, 6e-4)
_hn = json.loads((P / "hotspot_rolling_eb.json").read_text(encoding="utf-8"))["paired_block_global"]["intervals"]["rolling"]["neural_mean3"]
chk("rolling-neural block dAUROC", _hn["AUROC"]["point"], 0.0139, 6e-4)
chk("rolling-neural block dAUPRC", _hn["AUPRC"]["point"], 0.0234, 6e-4)
_CS = json.loads((P / "cluster_sensitivity.json").read_text(encoding="utf-8"))
chk("cluster severity diff", _CS["severity_tuned"]["mlp_minus_hgb"]["point"], 0.00186, 6e-4)
chk("cluster operator gap", _CS["operator_gap"]["hgb"]["gap_point"], 0.0662, 6e-4)
chk("cluster stack diff", _CS["cause_group_stack"]["stack_minus_sparse"]["point"], 0.0338, 6e-4)
chk("triage cluster CI derail lo",
    json.loads((P / "final_stats.json").read_text(encoding="utf-8"))
    ["triage_paired_bootstrap"]["derail"]["comparisons"]["sparse_logreg_vs_fused_hgb"]
    ["delta_macroF1_cluster_ci95"][0], 0.0076, 6e-4)
for _rr, _acc, _f1 in [("UP", 0.087, 0.143), ("BNSF", 0.062, 0.140),
                       ("CSX", 0.170, 0.283), ("NS", 0.076, 0.069)]:
    chk("LORO input acc " + _rr,
        LORO["railroads"][_rr]["input_effect"]["accuracy"], _acc, 6e-4)
    chk("LORO input mF1 " + _rr,
        LORO["railroads"][_rr]["input_effect"]["macroF1"], _f1, 6e-4)

bad = [c for c in checks if not c[0]]
print("%d checks, %d failed" % (len(checks), len(bad)))
for ok, name, got, want in bad:
    print("  FAIL %-40s got %.6f want %.6f" % (name, got, want))
raise SystemExit(1 if bad else 0)
