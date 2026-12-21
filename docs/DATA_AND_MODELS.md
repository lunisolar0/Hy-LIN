# Dataset and model provenance

The three processed inputs derive from the public bug-triage benchmark introduced by Mani, Sankaran and Aralikatte, [DeepTriage: Exploring the Effectiveness of Deep Learning for Bug Triaging](https://arxiv.org/abs/1801.01275). GC denotes Google Chromium, MC Mozilla Core and MF Mozilla Firefox. Processed byte hashes are fixed in `scripts/prepare_data.py`; cleaning counts are in `data/processed/*_stats.json`.

The published processed files are the exact input snapshots used for the accepted comparison. Records use a report title, up to 1,500 description characters, and the recorded owner account. Account IDs are not independently resolved person identities. The split preserves delivered file order and filters training-unseen validation/test owners. No verified calendar chronology is inferred. See the manuscript for duplicate-text handling, owner-account scope and dataset limitations.

The release's `hylin-accepted-auxiliary-text.zip` contains the exact **cleaned text lists** used by the DeepTriage implementation for auxiliary representation learning, not new labels. They load as `results/d1_paper_{gc,mc,mf}.json`. Their provenance is the benchmark's auxiliary dumps. The auxiliary-text audit compares actual `clean_text` inputs after lowercasing and whitespace normalization, publishes query exclusion masks, and evaluates all seven methods on the same retained queries. Text matches do not establish issue identity, and missing timestamps prevent a chronology guarantee. The cleaned lists are provided so the baseline can run without the original server path.

| Frozen model | Purpose | Recorded revision |
|---|---|---|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Main semantic support | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| [bert-base-uncased](https://huggingface.co/bert-base-uncased) | Encoder diagnostic / SCL-BT | `86b5e0934494bd15c9632b12f734a8a67f723594` |
| [roberta-base](https://huggingface.co/FacebookAI/roberta-base) | Encoder diagnostic / TriagerX | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` |
| [deberta-base](https://huggingface.co/microsoft/deberta-base) | TriagerX | `0d1b43ccf21b5acd9f4e5f7b077fa698f05cf195` |

Model weight/config hashes from the experiment cache are recorded in `artifacts/accepted/environment.json`. `scripts/fetch_models.py` retrieves pinned snapshots; weights are obtained from their model providers rather than bundled into Git. Credits and terms attached to those upstream models and benchmark data remain with their respective sources.
