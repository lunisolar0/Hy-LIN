"""Fast checks of published evidence; no training, pretrained models, or GPU needed."""

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def compare_csv(expected, actual):
    with expected.open(newline="") as f:
        e = list(csv.DictReader(f))
    with actual.open(newline="") as f:
        a = list(csv.DictReader(f))
    assert len(e) == len(a), (expected.name, len(e), len(a))
    for left, right in zip(e, a):
        assert left.keys() == right.keys(), expected.name
        for key, x in left.items():
            y = right[key]
            if x == y:
                continue
            assert math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12), (
                expected.name,
                key,
                x,
                y,
            )
    return len(e)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--skip-manifest",
        action="store_true",
        help="For development before generating SHA256SUMS.json",
    )
    a = p.parse_args()
    art = ROOT / "artifacts/accepted"
    report = {}
    sources = (
        list((ROOT / "code").rglob("*.py"))
        + list((ROOT / "scripts").rglob("*.py"))
        + list((ROOT / "tests").rglob("*.py"))
    )
    for source in sources:
        ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    report["python_files_parsed"] = len(sources)
    if not a.skip_manifest:
        manifest = read(ROOT / "artifacts/SHA256SUMS.json")
        for name, h in manifest.items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h, name
        report["checksums_verified"] = len(manifest)
    with tempfile.TemporaryDirectory(prefix="hylin-tables-") as tmp:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/summarize_results.py"), "--out", tmp],
            check=True,
        )
        report["rebuilt_table_rows"] = {
            name: compare_csv(ROOT / "tables" / name, Path(tmp) / name)
            for name in [
                "round2_main_numeric.csv",
                "round2_temporal.csv",
                "round2_encoder_runs.csv",
                "round2_encoder_aggregate.csv",
            ]
        }
    for ds in ["gc", "mc", "mf"]:
        for seed in [42, 43, 44]:
            d = read(art / "triagerx_full30" / ds / f"seed{seed}/triagerx.json")
            assert d["epochs_ran"] == len(d["history"]) == 30
            best = d["history"][0]
            for h in d["history"][1:]:
                if h["val_mrr"] > best["val_mrr"] + 1e-8:
                    best = h
            assert best["epoch"] == d["best_epoch"]
            assert math.isclose(
                d["test"]["MRR"],
                read(art / "baselines" / ds / f"seed{seed}/triagerx.json")["test"][
                    "MRR"
                ],
                abs_tol=1e-12,
            )
    report["triagerx_full30_validation_selected_runs"] = 9
    trace_steps = 0
    trace_paths = sorted((art / "gradient").glob("*/gradient_trace.jsonl"))
    assert len(trace_paths) == 9
    for path in trace_paths:
        trace = [json.loads(x) for x in path.read_text().splitlines()]
        assert trace
        for r in trace:
            assert r["finite"] and math.isfinite(r["total_pre_clip_norm"])
            assert all(
                math.isfinite(v)
                for v in [*r["valve_pre"].values(), *r["valve_post"].values()]
            )
        trace_steps += len(trace)
    report["finite_gradient_steps"] = trace_steps
    with (ROOT / "tables/round2_hardnegative_pool_audit.csv").open(newline="") as f:
        pools = list(csv.DictReader(f))
    assert len(pools) == 18
    for row in pools:
        size = int(row["negative_count"]) + 1
        for key in [
            "candidates_including_gold",
            "minimum_text_pool_candidates",
            "maximum_text_pool_candidates",
            "minimum_owner_pool_candidates",
            "maximum_owner_pool_candidates",
        ]:
            assert int(row[key]) == size
    report["exact_hardnegative_pool_audit_rows"] = len(pools)
    report["archived_diagnostic_cells"] = {
        kind: len(list((art / kind).glob("*/metrics.json")))
        for kind in [
            "gradient",
            "node2vec",
            "temporal_1.0",
            "temporal_2.0",
            "encoder_trainonly",
        ]
    }
    assert list(report["archived_diagnostic_cells"].values()) == [9, 9, 9, 9, 18]
    report["scope"] = (
        "Published provenance, checksums, table arithmetic, selection histories, finite gradient logs; no retraining"
    )
    report["passed"] = True
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
