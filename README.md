# Hy-LIN

Implementation and reproduction artifacts for **Hy-LIN: Reconstructing Latent Collaborations for Bug Triage with Dual-Path Graph Learning**, accepted by the *Journal of Systems and Software* (JSSOFTWARE-D-26-01485).

Hy-LIN addresses structural fracture with learnable graph augmentation, and side-information imbalance with explicit/implicit propagation and frequency-aware fusion. Frozen text representations propose candidate support; the learned valve and dual paths determine how it contributes to developer rankings.

The **[accepted-r2 release](https://github.com/lunisolar0/Hy-LIN/releases/tag/accepted-r2)** fixes the code/results correspondence to the accepted revision. It includes the complete 30-epoch TriagerX comparison, training-only encoder diagnostics, deterministic node2vec control, query-paired statistics, and supporting numerical tables. The archived main Hy-LIN rankings and the processed datasets are retained.

## Start here

The following check needs only Python 3.10+ and does not train models:

```bash
git clone https://github.com/lunisolar0/Hy-LIN.git
cd Hy-LIN
git checkout accepted-r2
python scripts/verify_artifacts.py
```

It verifies file checksums, reconstructs the full-precision main/encoder/decay tables from per-run records, checks all nine TriagerX selection histories, and checks the published gradient traces.

For execution, use **Linux, Python 3.10**, and the recorded dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python scripts/prepare_data.py
python scripts/fetch_models.py --models minilm
export HF_HOME="$PWD/.hf_cache"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
python scripts/run_experiments.py --kind main --datasets mf --seeds 42
```

The launcher reads `configs/locked_model.json`, writes to `results/`, runs cells serially, and stops on failures. No machine-specific interpreter, external monitor, baseline-wait loop, or mailer is required. Use `--dry-run` to inspect commands.

## Recompute analyses or train comparisons

```bash
# Paired intervals/tests directly from published per-query reciprocal ranks (CPU).
python scripts/secondre/query_statistics.py --rr-dir artifacts/accepted/query_statistics

# Exact archived ranking inputs; each score archive contains all seven methods / three seeds.
python scripts/fetch_artifacts.py --assets scores-gc scores-mc scores-mf checkpoints
python scripts/verify_scores.py
python scripts/evaluate_checkpoints.py

# Final baseline and diagnostic training protocols.
python scripts/fetch_models.py --models minilm bert roberta deberta
python scripts/fetch_artifacts.py --assets auxiliary-text
python scripts/run_experiments.py --kind baselines
python scripts/run_experiments.py --kind gradient node2vec temporal encoders
python scripts/run_experiments.py --kind ablations transfer
```

Archive retrieval and fresh training should use separate checkouts or result roots: `fetch_artifacts.py` refuses to overwrite differing files. `--results /path/to/fresh-results` redirects the main/baseline/diagnostic launcher outputs. Transfer and older grid scripts use the repository's `results/`.

## Find the evidence

| Material | Location |
|---|---|
| Locked model / frozen model revisions | `configs/locked_model.json`, `configs/model_revisions.json` |
| Final full-precision ranking table | `tables/round2_main_numeric.csv` |
| Additional tables and supplementary-table mapping | [docs/RESULTS_INDEX.md](docs/RESULTS_INDEX.md) |
| Per-run records, query RR, gradient traces, timing and input audits | `artifacts/accepted/` |
| Archived test scores, labels, train counts, checkpoints, auxiliary text | [release assets](https://github.com/lunisolar0/Hy-LIN/releases/tag/accepted-r2), indexed in `artifacts/release_assets.json` |
| Protocol, commands, resource requirements, validation scope | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| Dataset and model provenance | [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md) |

The split is contiguous **80/10/10 in delivered file order**, followed by removal of validation/test records whose owner never occurs in training. Reliable timestamps and linkable tracker IDs are unavailable. The legacy API value `chronological` names this file-order split. Frequencies and eligibility windows are measured in record order.
