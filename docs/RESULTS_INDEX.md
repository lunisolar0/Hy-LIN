# Results index

`round2_main_numeric.csv` contains 21 method/dataset rows, eight metrics and population SD over seeds 42/43/44. It matches the accepted manuscript's ranking table to four decimals. `rq1_big.csv` is its rounded presentation. The final TriagerX MRR means are GC .3801, MC .2715 and MF .2104.

| Supplementary table | Numerical source |
|---|---|
| S1 recorded-assignee rank distribution | Released seed-42 score matrices; `scripts/analysis/chapter_figures_extra.py::figure_rank_distribution` |
| S2 quantile cohorts | `tables/rq1_sparsity.csv`; quantiles of seed-42 training counts |
| S3 LightGCN transfer | `tables/rq2_transfer.csv`; `artifacts/accepted/duty/transfer/` |
| S4 one-factor sweeps | `tables/rq3_sensitivity.csv`; `artifacts/accepted/sensitivity_grid/` |
| S5 encoder pipelines | `tables/round2_encoder_aggregate.csv`, `round2_encoder_runs.csv` |
| S6 original costs | `tables/rq4_cost.csv`; scope/missing values retained |
| S7 tail recovery/exposure | `tables/rq4_tail_exposure.csv` |
| S8 cumulative-quota simulation | `tables/rq4_operational.csv`; operational analysis |
| S9 full/low/neighbor HR@10 | `tables/rq4_beyond.csv`, `rq1_bands_by_method.csv`, `round2_per_seed_bands.csv` |
| S10 auxiliary-text sensitivity | `artifacts/accepted/auxiliary_sensitivity/final.json` and masks |
| S11 query-paired inference | `artifacts/accepted/query_statistics/final.csv` and 21 per-query RR arrays |
| S12 common hard-negative pools | `tables/rq2_hardneg.csv`, `rq2_hardneg_collab.csv` |
| S13 candidate-pool audit | `tables/round2_hardnegative_pool_audit.csv` |
| S14 run-level gradients | `tables/round2_gradient_runs.csv`; 9 complete traces |
| S15 parameter-level gradients | `tables/round2_gradient_parameters.csv` |
| S16 full-30 TriagerX runs | `tables/round2_triagerx_runs.csv`; 9 histories/selection records |
| S17 eligibility windows | `artifacts/accepted/recency_proxy/results.json` / `.csv` |

Other supporting sources include `round2_seed_tests.csv` (three seed pairs per dataset, df=2), `round2_temporal.csv` (matched zero/one/two decay), `rq2_ablation.csv`, `rq2_guide.csv`, `rq2_method_corroboration.csv`, and the immutable timing request records under `artifacts/accepted/timing/`. `artifacts/accepted/final_audit/summary.json` contains per-matrix audits and frequency-band summaries.

The `artifacts/accepted/` tree stores archived run records under their experiment-relative paths. Historical machine prefixes in JSON provenance were replaced with relative/historical paths for publication; numerical values were retained. The nine current node2vec runs and matched encoder diagnostics are authoritative where older exploration records also exist. Quantile cohorts used for the sparsity figure differ from the fixed frequency bands (<5, 5–19, >=20); their definitions are retained separately.

Use `scripts/verify_artifacts.py` for source/checksum/table/selection verification; `summarize_results.py` writes reconstructed tables to a separate output directory. `verify_scores.py` checks all raw matrices against labels and published per-query RR. Raw score assets preserve original float32 values, with per-archive SHA-256 in `artifacts/release_assets.json`. Full-precision recorded device metrics and CPU tie-controlled recomputation can differ slightly; both scopes are explicit in the archived audits.
