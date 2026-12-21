"""Audit normalized auxiliary/classifier text matches and recompute sensitivity."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/baselines"), str(ROOT / "code")]
from run_deeptriage_strict import clean_text
from hy_lin.data import load_records


def canon(s):
    return hashlib.sha256(re.sub(r"\s+", " ", s).strip().lower().encode()).digest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument(
        "--rr-dir", type=Path, default=ROOT / "artifacts/accepted/query_statistics"
    )
    p.add_argument("--out", type=Path, default=ROOT / "results/auxiliary_sensitivity")
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = []
    for ds in ["gc", "mc", "mf"]:
        d1 = json.loads((a.results / f"d1_paper_{ds}.json").read_text())
        aux = {canon(v) for v in d1}
        owners, texts = load_records(ROOT / "data/processed" / f"{ds}.json")
        mask = np.array([canon(clean_text(t)) in aux for t in texts])
        n = round(0.1 * len(mask))
        nt = len(mask) - 2 * n
        known = set(owners[:nt])
        test_ix = np.array([i for i in range(nt + n, len(mask)) if owners[i] in known])
        test_match = mask[test_ix]
        np.save(a.out / f"{ds}_test_duplicate_mask.npy", test_match)
        summary.append(
            {
                "dataset": ds,
                "auxiliary_texts": len(d1),
                "normalized_input_duplicates_train": int(mask[:nt].sum()),
                "normalized_input_duplicates_validation": int(mask[nt : nt + n].sum()),
                "normalized_input_duplicates_test": int(mask[nt + n :].sum()),
                "retained_test_duplicates": int(test_match.sum()),
                "retained_test_queries": len(test_match),
                "canonicalization": "actual DeepTriage clean_text; lowercase and collapse whitespace; no claim of physical issue identity",
            }
        )
        if not a.audit_only:
            for method in [
                "hylin",
                "tfidf_svm",
                "deeptriage",
                "triagerx",
                "lightgcn",
                "cbtmf",
                "sclbt",
            ]:
                rr = np.load(a.rr_dir / f"{ds}_{method}_rr.npy")
                assert len(rr) == len(test_match)
                rows.append(
                    {
                        "dataset": ds,
                        "method": method,
                        "full_mrr": float(rr.mean()),
                        "nonduplicate_mrr": float(rr[~test_match].mean()),
                        "excluded": int(test_match.sum()),
                        "kept": int((~test_match).sum()),
                    }
                )
    (a.out / ("audit.json" if a.audit_only else "final.json")).write_text(
        json.dumps({"input_audit": summary, "sensitivity": rows}, indent=2) + "\n"
    )
    print("Auxiliary-text audit complete.")


if __name__ == "__main__":
    main()
