# Accepted-version reproduction protocol

## Environment and inputs

Use Linux and Python 3.10. The recorded scientific stack is pinned in `requirements.txt`; `artifacts/accepted/environment.json` records the training environment and pretrained revisions. The training validation uses PyTorch 2.8.0+cu128 on an RTX 4090. For a CUDA wheel, PyTorch's explicit installation command is:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

CPU artifact checks can run without CUDA. Some training/baseline utilities use Linux `fcntl` or `resource`; the supported training environment is Linux rather than native Windows. GPU choice follows `CUDA_VISIBLE_DEVICES`; launch cells serially on the selected device.

`prepare_data.py` decompresses the three repository inputs and checks their uncompressed SHA-256. It does not overwrite differing JSON files. `fetch_models.py` downloads the exact revisions from `configs/model_revisions.json` into `.hf_cache`, then pins the offline `main` reference to those snapshots. Set `HF_HOME` to that directory for all later commands. An existing cache is also usable if it contains the recorded revisions and weights. `HF_ENDPOINT` can select an accessible Hugging Face endpoint before downloading; training itself uses offline loading.

Budget at least 32 GiB host RAM for main training and more for large baseline feature extraction (96 GiB is a practical target for GC/MC). The reference GPU has 24 GiB VRAM. The three score assets expand to approximately 4.8 GB; checkpoints add 0.12 GB. TriagerX's frozen fp16 features have shape `(records,64,4608)`: approximately 13 GiB for MF, 65 GiB for GC and 68 GiB for MC. Extraction also uses a split-sized CPU buffer. Features remain on disk for reuse; select datasets separately when storage is limited. All comparisons, grids, and diagnostic training together require substantially more time/storage than a single main cell. Per-run histories and measured costs are available in the archived records; fresh timings depend on hardware and sharing.

## Main model and matched diagnostics

The main configuration is loaded from the locked JSON: MiniLM, hidden 384, text-neighbor candidates 20, developer neighbors 15, two explicit and two implicit layers, dropout .1, AdamW lr .001 / weight decay .0001, batch 2048, up to 40 epochs, patience 10, and seeds 42/43/44. Checkpoint selection uses validation MRR plus .35 times low-band validation MRR, as implemented in `train.py`; test scores do not select checkpoints. The main frequency decay is zero.

```bash
python scripts/run_experiments.py --kind main
python scripts/run_experiments.py --kind gradient node2vec temporal encoders
```

The second command creates 54 diagnostic cells: 9 gradient controls, 9 node2vec controls, 18 nonzero-decay runs (kappa 1 and 2), and 18 BERT/RoBERTa runs. The nine gradient runs supply the matched MiniLM/zero-decay controls. They are distinct from the frozen main ranking runs. Gradient logging is optional (`HXL_GRAD_TRACE`) and records four valve parameter groups before/after the unchanged global norm clip of five.

For BERT/RoBERTa, the mean and leading component are fitted on training rows using float64 covariance eigendecomposition; all rows are transformed with those fitted statistics and normalized. Hidden size remains 384. Graph/embedding cache version 4 separates these results from historical all-record preprocessing. MiniLM retains its original preprocessing/cache version. The functional tests check held-out perturbation invariance and reject historical encoder embedding caches.

Node2vec uses one Word2Vec worker, deterministic CRC32 hashing, and exact blocked similarity search. Query structural vectors are means over text-retrieved training neighbors. This hybrid query construction is part of the control.

## Final baselines and ablations

```bash
python scripts/fetch_artifacts.py --assets auxiliary-text
python scripts/run_experiments.py --kind baselines
python scripts/run_experiments.py --kind ablations transfer
```

The baseline launcher selects the strict DeepTriage, CBT-MF and SCL-BT implementations, the existing TF-IDF+SVM and LightGCN implementations, and the final TriagerX entry. DeepTriage additionally consumes the exact auxiliary cleaned text in `results/d1_paper_{gc,mc,mf}.json`, supplied by the auxiliary asset. Its five-epoch auxiliary pretraining budget and the overlap audit are reported explicitly. Word2Vec workers in some historical baselines and GPU reductions can cause retraining variation; the released matrices preserve the measured comparison.

TriagerX completes **all 30 epochs**, with batch 16, AdamW lr 2e-5 / weight decay .001, linear schedule over 30 epochs and 10% warmup. Frozen DeBERTa/RoBERTa eval features concatenate the last three layers from both encoders and retain the first 64 positions. Three CNN heads and their learned mixture weights train on these shared features. The best checkpoint is selected by validation MRR (strict improvement >1e-8); every prediction explicitly uses eval mode. An epoch-three checkpoint within this long schedule is diagnostic. It is not the historical three-epoch result. The original helpers and legacy training function remain labeled in `run_triagerx_strict.py`; running that file as a command invokes the final protocol.

The nine ablations modify one component at a time. `run_lightgcn_transfer.py` provides text initialization and learned-valve transfer onto the LightGCN backbone. Fresh deterministic node2vec records supersede the historical node2vec rows in the accepted summaries. Historical exploration via `hy_lin.study` includes configuration search and lock writing; use the accepted launcher above for the frozen protocol.

Optional grid cells can be run without an external queue:

```bash
python scripts/analysis/run_layer_grid.py one mf 2 2 42
python scripts/analysis/run_sensitivity_grid.py one k_bug 20 mf 42
python scripts/analysis/run_factor_design.py one 20 15 .001 42
```

## Recovering tables and statistical analyses

```bash
python scripts/summarize_results.py
python scripts/secondre/query_statistics.py --rr-dir artifacts/accepted/query_statistics
python scripts/fetch_artifacts.py --assets scores-gc scores-mc scores-mf
python scripts/verify_scores.py
python scripts/restore_records.py
python scripts/secondre/query_statistics.py --results results
python scripts/secondre/auxiliary_sensitivity.py
python scripts/secondre/recency_proxy.py
python scripts/analysis/reviewer_extras.py
```

Summary tables default to `results/recomputed_tables/`; they do not overwrite published tables. The other analysis scripts write fresh outputs in `results/` or `tables/` as their module headers state. Run them in a separate working copy when retaining an unchanged release checkout. `reviewer_extras.py` also needs prepared MiniLM graph caches; main training or `evaluate_checkpoints.py` builds these. `operational_analysis.py --dataset mf --seed 42` runs the quota simulation; `rq4_operational_table.py` and `rq4_tail_exposure.py` summarize stored rankings. Older exploratory summaries read their original directory layouts; the archived records retain those layouts.

Queries are paired after reciprocal rank is averaged within each query across the three seeds. Ties use the metric module's fixed torch CPU RNG 12345. The analysis uses 10,000 paired query resamples, a sensitivity bootstrap over 100 contiguous retained-test-order blocks, two-sided Wilcoxon and Holm adjustment over six baselines within each dataset. Bootstrap seeds are 20261202/3/4; block seeds are 20271202/3/4. Stored per-query RR permits this computation without the large score assets.

Both hard-negative pools contain the gold owner once plus exactly 5 or 20 **non-gold** candidates. Stable candidate-ID ordering resolves candidate-construction ties. Owner-count pools include zero-count padding when needed. Eligibility windows use the last 10/25/50/100% of training record order; all original closed-set test queries stay in the denominator and an excluded gold owner receives zero credit. These windows are not calendar recency or measured churn. Quota simulations use cumulative capacities without releases and report completion separately from successful-assignment rank.

## Checkpoints and timing

```bash
python scripts/fetch_artifacts.py --assets checkpoints scores-gc scores-mc scores-mf
python scripts/evaluate_checkpoints.py
python scripts/secondre/end_to_end_timing.py --datasets mf --include-preprocessing
```

Checkpoint verification uses the original stored embeddings as model inputs, seed-specific graphs and the complete test batch, matching `train.evaluate`. It requires exact top-one agreement and checks all eight metric deltas against an explicit default absolute tolerance of 1e-4. Logit drift is reported separately. The validation run observed a maximum metric delta of about 8.54e-5 (one MC query at HR@3); maximum MRR drift was about 7.05e-6. Released matrices, rather than restored floating-point logits, are the exact source of the accepted numerical analyses.

Warm-service timing includes raw query encoding, exact neighbor search, full model propagation, sorting and CPU return with encoder and training graph resident. Cold preprocessing uses a newly absent application-cache directory, includes encoding/graph construction/serialization, excludes optimization and does not flush the OS page cache. The script checks GPU sharing; `--allow-shared-gpu` is intended for smoke tests and is recorded in the environment output. CPU host sharing is not excluded. A fresh training-only lexical comparator is fitted separately from the scientific score matrices. Historical published timings used separate GC/MF timing fits and an archived MC seed-42 classifier; `--mc-lexical-checkpoint` can supply that classifier when available. New timings are environment-specific measurements.

## Validation performed for this release

`artifacts/validation.json` records the completed checks and their limits. Verification includes dataset byte hashes, numeric table reconstruction, full-30 TriagerX histories, all gradient traces, 63 archived score matrices, per-query RR and paired-interval recomputation, functional invariants, a real MF/seed-42 40-epoch main run with archived frozen text/graph inputs, full-test restoration of all nine archived main checkpoints, and a synthetic-feature run through the real TriagerX CNN/optimizer/scheduler/selection/export code for 30 epochs.

The validation environment was a new venv/editable checkout using the already installed recorded scientific packages (`--system-site-packages`), rather than a new download/install of every wheel. A cold-cache MF-prefix test also exercised actual MiniLM encoding and graph construction. A seven-request MF timing smoke check verified both raw-text pipelines under explicitly allowed shared GPU conditions. The historical experiments were not all retrained. Archive records are distinguished from the release validation results; the latter do not replace paper values.
