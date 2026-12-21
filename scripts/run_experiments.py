"""Portable accepted-version experiment launcher. Run from any working directory."""

from __future__ import annotations
import argparse
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KINDS = (
    "main",
    "baselines",
    "gradient",
    "node2vec",
    "temporal",
    "encoders",
    "ablations",
    "transfer",
)
ABLATIONS = {
    "explicit_only": ["--force-gate", "explicit"],
    "implicit_only": ["--force-gate", "implicit"],
    "valve_none": ["--valve", "none"],
    "fusion_repr": ["--fusion", "repr"],
    "imp_query_text": ["--imp-query", "text"],
    "gate_mode_free": ["--gate-mode", "free"],
    "dev_graph_overlap": ["--dev-graph", "overlap"],
    "bug_graph_random": ["--bug-graph", "random"],
    "bug_graph_node2vec": ["--bug-graph", "node2vec"],
}
BASELINES = {
    "tfidf_svm": "run_tfidf_svm.py",
    "deeptriage": "run_deeptriage_strict.py",
    "lightgcn": "run_lightgcn.py",
    "cbtmf": "run_cbtmf_strict.py",
    "sclbt": "run_sclbt_strict.py",
}


def locked_arguments(config):
    args = []
    for key, value in config.items():
        if isinstance(value, bool):
            if value:
                args.append("--" + key.replace("_", "-"))
        else:
            args.extend(["--" + key.replace("_", "-"), str(value)])
    return args


def export_hylin(out, results, ds, seed):
    d = results / "baselines" / ds / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    m = json.loads((out / "metrics.json").read_text())
    cost = m["cost"]
    record = {
        "method": "hylin",
        "dataset": ds,
        "seed": seed,
        "n_dev": m["n_dev"],
        "test": m["test"]["all"],
        "val": m["val"]["all"],
        "extra": {"locked": True},
        "cost": {
            "wall_s": cost["wall_seconds"],
            "params": cost["parameter_count"],
            "gpu_peak_mib": cost["gpu_max_allocated_mib"],
            "device_name": cost["device_name"],
        },
    }
    for name in ("test_scores.npy", "test_labels.npy", "train_counts.npy"):
        shutil.copy2(out / name, d / ("hylin_" + name))
    (d / "hylin.json").write_text(json.dumps(record, indent=2) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", nargs="+", choices=KINDS, default=["main"])
    p.add_argument(
        "--datasets", nargs="+", choices=["gc", "mc", "mf"], default=["gc", "mc", "mf"]
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument(
        "--methods",
        nargs="+",
        choices=[*BASELINES, "triagerx"],
        default=[*BASELINES, "triagerx"],
    )
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without ML imports or output writes",
    )
    a = p.parse_args(argv)
    a.results = a.results.resolve()
    config = json.loads((ROOT / "configs/locked_model.json").read_text())
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "code"),
        HXL_ROOT=str(ROOT),
        HXL_BASELINE_OUT=str(a.results),
        TOKENIZERS_PARALLELISM="false",
    )
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "4"
    for kind, ds, seed in itertools.product(a.kind, a.datasets, a.seeds):
        if not a.dry_run and not (ROOT / "data/processed" / f"{ds}.json").is_file():
            p.error(f"Missing data: run python scripts/prepare_data.py --datasets {ds}")
        if kind == "transfer":
            for mode in ["text", "valve"]:
                cmd = [
                    sys.executable,
                    str(ROOT / "scripts/duty/run_lightgcn_transfer.py"),
                    ds,
                    str(seed),
                    mode,
                ]
                print("COMMAND", json.dumps(cmd), flush=True)
                if not a.dry_run:
                    if a.results != ROOT / "results":
                        p.error("Transfer uses repository results/; omit --results")
                    if not (
                        a.results / "duty/transfer" / f"{mode}_{ds}_s{seed}.json"
                    ).exists():
                        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            continue
        if kind == "baselines":
            for method in a.methods:
                marker = a.results / "baselines" / ds / f"seed{seed}" / f"{method}.json"
                if marker.exists():
                    print("EXISTS", marker)
                    continue
                if method == "triagerx":
                    cmd = [
                        sys.executable,
                        str(ROOT / "scripts/secondre/triagerx_full30.py"),
                        "--datasets",
                        ds,
                        "--seeds",
                        str(seed),
                        "--results",
                        str(a.results),
                    ]
                else:
                    cmd = [
                        sys.executable,
                        str(ROOT / "scripts/baselines" / BASELINES[method]),
                        ds,
                        str(seed),
                    ]
                print("COMMAND", json.dumps(cmd), flush=True)
                if not a.dry_run:
                    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            continue
        controls = [("minilm", 0.0)]
        if kind == "encoders":
            controls = [("bert", 0.0), ("roberta", 0.0)]
        elif kind == "temporal":
            controls = [("minilm", 1.0), ("minilm", 2.0)]
        controls = [(enc, decay, None, []) for enc, decay in controls]
        if kind == "ablations":
            controls = [
                ("minilm", 0.0, name, flags) for name, flags in ABLATIONS.items()
            ]
        for encoder, decay, variant, extra in controls:
            folder = {"main": "hylin_runs", "encoders": "encoder_trainonly"}.get(
                kind, kind
            )
            if kind == "temporal":
                folder = f"temporal_{decay}"
            cell = f"{ds}_{encoder}_s{seed}" if kind == "encoders" else f"{ds}_s{seed}"
            if variant:
                folder = "duty/hylin"
                cell = f"{variant}_{ds}_s{seed}"
            out = a.results / folder / cell
            cfg = dict(config, encoder=encoder, hidden=384)
            cache = (
                ROOT
                / "code/cache"
                / f"graph_{ds}_{encoder}_s{seed}_kb20_kd15_centroid.pt"
            )
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "hy_lin.train",
                "--data",
                str(ROOT / "data/processed" / f"{ds}.json"),
                "--cache",
                str(cache),
                "--out",
                str(out),
                "--seed",
                str(seed),
                "--save-scores",
                *locked_arguments(cfg),
                *extra,
            ]
            if kind == "node2vec":
                cmd.extend(["--bug-graph", "node2vec"])
            if decay:
                cmd.extend(["--gate-decay", str(decay)])
            print("COMMAND", json.dumps(cmd), flush=True)
            if a.dry_run:
                continue
            if (out / "metrics.json").exists():
                print("EXISTS", out)
            else:
                out.mkdir(parents=True, exist_ok=True)
                lock = out / ".run.lock"
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                try:
                    os.write(fd, str(os.getpid()).encode())
                    task_env = env.copy()
                    if kind == "gradient":
                        task_env["HXL_GRAD_TRACE"] = str(out / "gradient_trace.jsonl")
                        if (out / "gradient_trace.jsonl").exists():
                            raise RuntimeError(
                                "Incomplete trace exists; select a fresh --results directory"
                            )
                    with (out / "run.log").open("w") as log:
                        subprocess.run(
                            cmd,
                            cwd=ROOT,
                            env=task_env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )
                finally:
                    os.close(fd)
                    lock.unlink()
            if kind == "main":
                export_hylin(out, a.results, ds, seed)


if __name__ == "__main__":
    main()
