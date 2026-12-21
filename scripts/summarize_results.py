"""Rebuild full-precision accepted summary tables from per-run JSON records."""

import argparse
import csv
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["gc", "mc", "mf"]
SEEDS = [42, 43, 44]
METHODS = ["tfidf_svm", "deeptriage", "triagerx", "lightgcn", "cbtmf", "sclbt", "hylin"]
COLS = ["MRR", "HR@1", "HR@3", "HR@5", "HR@10", "NDCG@3", "NDCG@5", "NDCG@10"]


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(out, name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "artifacts/accepted")
    p.add_argument("--out", type=Path, default=ROOT / "results/recomputed_tables")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in DATASETS:
        for method in METHODS:
            cells = [
                read(a.source / "baselines" / ds / f"seed{s}/{method}.json")["test"]
                for s in SEEDS
            ]
            row = {"dataset": ds, "method": method, "n": 3}
            for col in COLS:
                v = [c[col] for c in cells]
                row[col] = st.mean(v)
                row[col + "_SD_population"] = st.pstdev(v)
            rows.append(row)
    write(a.out, "round2_main_numeric.csv", rows)
    temporal = []
    encoder = []
    aggregates = []
    for ds in DATASETS:
        for k in [0.0, 1.0, 2.0]:
            cells = [
                read(
                    a.source
                    / ("gradient" if k == 0 else f"temporal_{k}")
                    / f"{ds}_s{s}/metrics.json"
                )
                for s in SEEDS
            ]
            temporal.append(
                {
                    "dataset": ds,
                    "kappa": k,
                    "n": 3,
                    "val_mrr": st.mean(c["val"]["all"]["MRR"] for c in cells),
                    "test_mrr": st.mean(c["test"]["all"]["MRR"] for c in cells),
                    "test_sd_population": st.pstdev(
                        c["test"]["all"]["MRR"] for c in cells
                    ),
                }
            )
        selected = max(
            [r for r in temporal if r["dataset"] == ds], key=lambda x: x["val_mrr"]
        )["kappa"]
        for row in temporal:
            if row["dataset"] == ds:
                row["selected_on_validation"] = row["kappa"] == selected
        for enc in ["minilm", "bert", "roberta"]:
            for seed in SEEDS:
                rel = (
                    Path("gradient" if enc == "minilm" else "encoder_trainonly")
                    / (f"{ds}_s{seed}" if enc == "minilm" else f"{ds}_{enc}_s{seed}")
                    / "metrics.json"
                )
                d = read(a.source / rel)
                assert d["config"]["hidden"] == 384 and d["config"]["encoder"] == enc
                encoder.append(
                    {
                        "dataset": ds,
                        "encoder": enc,
                        "seed": seed,
                        "hidden": 384,
                        "MRR": d["test"]["all"]["MRR"],
                        "val_MRR": d["val"]["all"]["MRR"],
                        "best_epoch": d["best_epoch"],
                        "epochs_ran": len(d["history"]),
                        "preprocessing": "none beyond frozen normalized MiniLM"
                        if enc == "minilm"
                        else "training-only centered leading-component removal",
                        "source": str(Path("results") / rel).replace("\\", "/"),
                    }
                )
            sub = [v for v in encoder if v["dataset"] == ds and v["encoder"] == enc]
            aggregates.append(
                {
                    "dataset": ds,
                    "encoder": enc,
                    "n": 3,
                    "test_mrr": st.mean(v["MRR"] for v in sub),
                    "test_sd_population": st.pstdev(v["MRR"] for v in sub),
                    "val_mrr": st.mean(v["val_MRR"] for v in sub),
                }
            )
    write(a.out, "round2_temporal.csv", temporal)
    write(a.out, "round2_encoder_runs.csv", encoder)
    write(a.out, "round2_encoder_aggregate.csv", aggregates)
    print("Rebuilt 21 main rows, 9 matched temporal rows, and 27 encoder rows.")


if __name__ == "__main__":
    main()
