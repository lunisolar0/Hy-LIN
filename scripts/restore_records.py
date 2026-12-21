"""Copy published per-run records into an empty analysis result tree, preserving existing files."""

import argparse
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def digest(p):
    return hashlib.sha256(p.read_bytes()).digest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results")
    a = p.parse_args()
    source = ROOT / "artifacts/accepted"
    trees = {
        "baselines",
        "hylin_runs",
        "gradient",
        "node2vec",
        "temporal_1.0",
        "temporal_2.0",
        "encoder_trainonly",
        "query_statistics",
        "auxiliary_sensitivity",
        "recency_proxy",
        "operational",
        "duty",
        "sensitivity_grid",
        "layer_grid",
        "factor_design",
        "mechanism",
        "final_audit",
        "cost_clean",
        "cost_session",
    }
    files = {
        "catalog.json",
        "gradient_summary.json",
        "extra_summaries.json",
        "encoder_preprocessing_invariance.json",
    }
    selected = [
        x
        for x in source.rglob("*")
        if x.is_file() and (x.relative_to(source).parts[0] in trees or x.name in files)
    ]
    # Preflight all conflicts before any write.
    for x in selected:
        dest = a.output / x.relative_to(source)
        if dest.exists() and digest(dest) != digest(x):
            raise RuntimeError(
                f"Existing output differs: {dest}; choose a fresh --output directory"
            )
    for x in selected:
        dest = a.output / x.relative_to(source)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(x, dest)
    print("Restored", len(selected), "archived records; original results retained.")


if __name__ == "__main__":
    main()
