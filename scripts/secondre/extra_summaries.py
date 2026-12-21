def main():
    from pathlib import Path
    import json, csv, statistics, sys, math
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gradient-only", action="store_true")
    args = parser.parse_args()
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "scripts/analysis"))
    from figstyle import apply

    apply()
    TAB = ROOT / "tables"
    FIG = ROOT / "docs/figures"
    FIG.mkdir(parents=True, exist_ok=True)

    def write_csv(name, rows):
        with (TAB / name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

    grad = []
    params = []
    fig, axes = plt.subplots(3, 3, figsize=(8.1, 6.6), sharey=True)
    colors = ["#1B4F72", "#C47B2B", "#2A9D8F", "#8C5A93"]
    for di, ds in enumerate(["gc", "mc", "mf"]):
        for si, seed in enumerate([42, 43, 44]):
            p = ROOT / "results/gradient" / f"{ds}_s{seed}"
            trace = [
                json.loads(l)
                for l in (p / "gradient_trace.jsonl").read_text().splitlines()
            ]
            assert trace and all(
                set(x["valve_pre"])
                == set(x["valve_post"])
                == {"valve.0.weight", "valve.0.bias", "valve.2.weight", "valve.2.bias"}
                for x in trace
            )
            m = json.load((p / "metrics.json").open())
            finite = all(
                x["finite"]
                and math.isfinite(x["total_pre_clip_norm"])
                and all(math.isfinite(v) for v in x["valve_post"].values())
                for x in trace
            )
            clip = sum(x["total_pre_clip_norm"] > 5 for x in trace)
            norm = [
                math.sqrt(sum(v * v for v in x["valve_pre"].values())) for x in trace
            ]
            grad.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "steps": len(trace),
                    "finite": finite,
                    "clipped_steps": clip,
                    "clip_fraction": clip / len(trace),
                    "valve_pre_median": statistics.median(norm),
                    "valve_pre_max": max(norm),
                    "test_mrr_diagnostic": m["test"]["all"]["MRR"],
                    "epochs": len(m["history"]),
                }
            )
            ax = axes[di, si]
            for pi, name in enumerate(trace[0]["valve_pre"]):
                a = np.array([x["valve_pre"][name] for x in trace])
                b = np.array([x["valve_post"][name] for x in trace])
                params.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "parameter": name,
                        "pre_min": float(a.min()),
                        "pre_median": float(np.median(a)),
                        "pre_max": float(a.max()),
                        "post_median": float(np.median(b)),
                        "post_max": float(b.max()),
                        "zero_steps": int((a == 0).sum()),
                    }
                )
                epochs = sorted({x["epoch"] for x in trace})
                med = []
                lo = []
                hi = []
                for ep in epochs:
                    v = [x["valve_pre"][name] for x in trace if x["epoch"] == ep]
                    l, q, h = np.quantile(v, [0.1, 0.5, 0.9])
                    lo.append(max(l, 1e-10))
                    med.append(max(q, 1e-10))
                    hi.append(max(h, 1e-10))
                ax.plot(
                    epochs,
                    med,
                    color=colors[pi],
                    label=["$W_1$", "$b_1$", "$W_2$", "$b_2$"][pi],
                    linewidth=1.3,
                )
                ax.fill_between(epochs, lo, hi, color=colors[pi], alpha=0.10)
            ax.set_yscale("log")
            from matplotlib.ticker import FuncFormatter, NullFormatter

            ax.yaxis.set_major_formatter(
                FuncFormatter(
                    lambda v, pos: r"$10^{%d}$" % round(math.log10(v)) if v > 0 else ""
                )
            )
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f"{ds.upper()}, seed {seed}")
            ax.set_xlabel("Epoch")
            ax.text(
                0.98,
                0.05,
                f"Global clip: {clip}/{len(trace)}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9,
            )
            if si == 0:
                ax.set_ylabel("Pre-clipping gradient norm")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "rq2_gradient_norms.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG / "rq2_gradient_norms.pdf", bbox_inches="tight")
    plt.close(fig)
    write_csv("round2_gradient_runs.csv", grad)
    write_csv("round2_gradient_parameters.csv", params)
    (ROOT / "results/gradient_summary.json").write_text(
        json.dumps({"gradient": grad, "parameters": params}, indent=2)
    )
    if args.gradient_only:
        print("GRADIENT SUMMARY COMPLETE", flush=True)
        raise SystemExit(0)
    # All raw controls and all decays are fresh, same-device diagnostic runs.
    temporal = []
    for ds in ["gc", "mc", "mf"]:
        for k in [0.0, 1.0, 2.0]:
            cells = [
                json.load(
                    (
                        ROOT
                        / "results"
                        / ("gradient" if k == 0 else "temporal_" + str(k))
                        / f"{ds}_s{s}"
                        / "metrics.json"
                    ).open()
                )
                for s in [42, 43, 44]
            ]
            vals = [v["val"]["all"]["MRR"] for v in cells]
            tests = [v["test"]["all"]["MRR"] for v in cells]
            temporal.append(
                {
                    "dataset": ds,
                    "kappa": k,
                    "n": 3,
                    "val_mrr": statistics.mean(vals),
                    "test_mrr": statistics.mean(tests),
                    "test_sd_population": statistics.pstdev(tests),
                }
            )
    for ds in ["gc", "mc", "mf"]:
        selected = max(
            [r for r in temporal if r["dataset"] == ds], key=lambda x: x["val_mrr"]
        )["kappa"]
        for row in temporal:
            if row["dataset"] == ds:
                row["selected_on_validation"] = row["kappa"] == selected
    write_csv("round2_temporal.csv", temporal)
    (ROOT / "results/extra_summaries.json").write_text(
        json.dumps(
            {"gradient": grad, "parameters": params, "temporal": temporal}, indent=2
        )
    )
    print("Wrote gradient plots and matched temporal summary", flush=True)


if __name__ == "__main__":
    main()
