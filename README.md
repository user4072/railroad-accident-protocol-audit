# Railroad Accident Analytics: Evaluation-Protocol Audit and Temporal Benchmark

Analysis code and derived results for a study of evaluation validity in U.S.
railroad accident analytics using FRA Form 6180.54 equipment-accident records.

This repository intentionally contains **analysis code and result artifacts only**.
It does not contain a manuscript, graphical abstract, document-generation
scripts, or manuscript prose.

## Repository layout

- `src/` — data pipeline, audit experiments, task models, statistical analyses,
  and result verification.
- `artifacts/` — derived result JSONs, evaluation splits (`splits.json`,
  `labels.csv`), and incident identifiers (`incident_ids.npy`). Every reported
  result is traceable to these files.
- `figures/` — result figures.
- `assets/us_counties_fips.geojson` — county geometry used by graph controls.
- `requirements.txt`, `LICENSE`.

Raw FRA extracts and the CPI series are not committed. Their public sources,
row counts, and SHA-256 checksums are listed below.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Verify archived result numbers (210 checks against artifacts/):
py -3.12 src/verify_claims.py
```

`verify_claims.py` checks the numeric claims in the analysis results against the
committed `artifacts/` files; it does not require raw data or `processed/`.

### Full pipeline from the public raw extracts

Place `RailIncidentData.csv`, `2023.csv`, and `2024.csv` at the repository root
and `processed/cpi_aucsl_raw.csv` in `processed/`. Then run, in order:

```bash
py -3.12 src/data_pipeline.py
py -3.12 src/baselines.py
py -3.12 src/text_features.py

# protocol audit
py -3.12 src/audit_v2.py
py -3.12 src/audit_v2_holdout.py
py -3.12 src/audit_v2_incident.py
py -3.12 src/audit_v2_classcomposition.py
py -3.12 src/audit_v2_era_control.py
py -3.12 src/audit_v2_highspd.py
py -3.12 src/audit_v2_loro.py
py -3.12 src/rolling_origin.py

# severity, triage, cause groups, fine codes
py -3.12 src/severity_v2.py
py -3.12 src/severity_equivalence.py
py -3.12 src/severity_ordinal.py
py -3.12 src/triage.py
py -3.12 src/binary_lit.py
py -3.12 src/ablation.py
py -3.12 src/hcc_flat.py
py -3.12 src/hcc_temp.py
py -3.12 src/hcc_metrics_v2.py

# hotspot panel and supporting analyses
py -3.12 src/hotspot_incident.py link
py -3.12 src/hotspot_incident.py cheap
py -3.12 src/hotspot_incident.py neural --label incident --split S2 --variant no_graph --seeds 42,7,123
py -3.12 src/hotspot_incident.py neural --label incident --split S2 --variant full --seeds 42,7,123
py -3.12 src/hotspot_incident.py finalize
py -3.12 src/hotspot_rolling_eb.py
py -3.12 src/hotspot_reporting_sensitivity.py
py -3.12 src/revision_analysis.py
py -3.12 src/final_stats.py
py -3.12 src/cluster_sensitivity.py

# optional encoder baselines (GPU)
py -3.12 src/encoder_extended.py
py -3.12 src/encoder_multiseed.py
py -3.12 src/transformer_baseline.py
```

Additional sensitivity/analysis scripts in `src/` document further checks
(`causal_robustness.py`, `dedup_control.py`, `graph_*_sensitivity.py`,
`stack_sev.py`, `fairness.py`, `diagnosis_baselines.py`, etc.).

## Data

The study uses 32,099 FRA Rail Equipment Accident records (Form F 6180.54),
2012–2024. Union-find over the primary filing key and the two joint-filing slots
collapses them into 25,790 distinct incidents.

| File | Rows | SHA-256 |
|---|---|---|
| `RailIncidentData.csv` (2012–2022) | 27,384 | `70bd56b9b39b8e5c0da900dfd4c430f660b48940a44a3dedc02e52a12510d977` |
| `2023.csv` | 2,754 | `d60f3b327507a5b63e9b3a3e47af33305d31cc14fbe41b59ae3ffb7ceeb103b7` |
| `2024.csv` | 1,961 | `78f467b7ca163f15e746f27ecc89c970098b05f9257b591e5cbbdfc9c8161523` |
| `processed/cpi_aucsl_raw.csv` (FRED CPIAUCSL) | — | `0d07ed9d6700daeb30e3e2c8cfaf5a26046443ecf5a18dc941885436caac5186` |

Sources: FRA Safety Data Portal
(`https://data.transportation.gov/Railroads/Railroad-Equipment-Accident-Incident-Source-Data-F/aqxq-n5hy`)
and FRED (`https://fred.stlouisfed.org/series/CPIAUCSL`).

**Parser warning.** The 2023 and 2024 extracts carry a trailing extra field
(146 vs 145 columns). `src/data_pipeline.py` uses the `csv` module and truncates
each row to the header width; do not replace it with `pd.read_csv` without
re-validating `TYPE`, `CAUSE`, and `YEAR4`.

## Method notes

- **Antecedent inputs** are whitelisted in `src/config.py`; 29 blocked columns are
  the 14 structured outcomes and 15 narrative slots. HIGHSPD is excluded from the
  antecedent matrix and enters only the audit's expanded input set.
- **Temporal split:** train 2012–2018 (17,545), validation 2019–2020 (5,069),
  test 2021–2024 (9,485).
- **Audit:** input availability crossed with split protocol on one 9,481-row shared
  evaluation set, plus a 1,917-row out-of-sample control, an incident-disjoint
  check, era-controlled and matched-size controls, and leave-one-railroad-out
  validation.
- **Hotspot panel:** county-month incident counts; rolling two-parameter
  Gamma–Poisson empirical-Bayes rate with W=60 selected on 2019–2020 validation
  AUROC (W=24/36/60 evaluated).
- **Record-level inference:** paired row bootstraps plus an incident-cluster
  bootstrap over 7,469 test incidents.

## License

Code is released under the MIT License; figures and result artifacts are released
under CC BY 4.0. See `LICENSE`.
