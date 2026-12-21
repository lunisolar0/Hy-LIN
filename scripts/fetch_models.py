"""Populate an isolated Hugging Face cache with the recorded model revisions."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        nargs="+",
        choices=["minilm", "bert", "roberta", "deberta"],
        default=["minilm"],
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=ROOT / ".hf_cache",
        help="HF_HOME; use the same HF_HOME when training",
    )
    a = p.parse_args()
    # Set before importing huggingface_hub (its constants are read at import time).
    os.environ["HF_HOME"] = str(a.cache.resolve())
    from huggingface_hub import snapshot_download

    revisions = json.loads((ROOT / "configs/model_revisions.json").read_text())
    names = {
        "minilm": "sentence-transformers/all-MiniLM-L6-v2",
        "bert": "bert-base-uncased",
        "roberta": "FacebookAI/roberta-base",
        "deberta": "microsoft/deberta-base",
    }
    for key in a.models:
        model = names[key]
        rev = revisions[model]
        folder = Path(
            snapshot_download(
                model,
                revision=rev,
                ignore_patterns=["*.h5", "*.ot", "*.onnx", "onnx/*", "openvino/*"],
            )
        )
        # Existing offline loaders resolve `main`; make that local reference explicitly
        # point at the recorded immutable snapshot, including after a revision download.
        refs = folder.parent.parent / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(rev)
        print(model, rev, folder)
    print("Train with HF_HOME=" + str(a.cache.resolve()) + " and HF_HUB_OFFLINE=1")


if __name__ == "__main__":
    main()
