def main():
    from pathlib import Path
    import numpy as np, json, csv, torch

    ROOT = Path(__file__).resolve().parents[2]
    OLD = ROOT / "results/baselines"
    rows = []
    for ds in ["gc", "mc", "mf"]:
        raw = json.load(open(ROOT / "data/processed" / f"{ds}.json"))
        n = round(0.1 * len(raw))
        tr = raw[: -2 * n]
        names = sorted({x["owner"] for x in tr})
        lookup = {v: i for i, v in enumerate(names)}
        last = np.full(len(names), -1)
        for i, v in enumerate(tr):
            last[lookup[v["owner"]]] = i
        for seed in [42, 43, 44]:
            for method in ["hylin", "tfidf_svm"]:
                d = OLD / ds / f"seed{seed}"
                scores = np.load(d / f"{method}_test_scores.npy", mmap_mode="r")
                y = np.load(d / f"{method}_test_labels.npy")
                train_counts = np.load(d / "hylin_train_counts.npy")
                low = train_counts[y] < 5
                assert scores.shape[1] == len(names)
                for window in [0.1, 0.25, 0.5, 1.0]:
                    eligible = last >= int(len(tr) * (1 - window))
                    gold_kept = eligible[y]
                    z = np.array(scores)
                    z[:, ~eligible] = -np.inf
                    gold = z[np.arange(len(y)), y]
                    u = torch.rand(
                        len(y), generator=torch.Generator().manual_seed(12345)
                    ).numpy()
                    r = (
                        1
                        + (z > gold[:, None]).sum(1)
                        + np.floor(u * (z == gold[:, None]).sum(1))
                    )
                    rr = np.where(gold_kept, 1 / r, 0)
                    hit = gold_kept & (r <= 10)
                    rows.append(
                        {
                            "dataset": ds,
                            "seed": seed,
                            "method": method,
                            "window_fraction": window,
                            "eligible_candidates": int(eligible.sum()),
                            "candidate_fraction": float(eligible.mean()),
                            "gold_coverage": float(gold_kept.mean()),
                            "low_gold_coverage": float(gold_kept[low].mean()),
                            "low_mrr": float(rr[low].mean()),
                            "low_hr10": float(hit[low].mean()),
                            "low_queries": int(low.sum()),
                            "mrr_all_queries": float(rr.mean()),
                            "hr10_all_queries": float(hit.mean()),
                            "queries": len(y),
                            "no_eligible_candidates": int(not eligible.any()),
                        }
                    )
    OUT = ROOT / "results/recency_proxy"
    OUT.mkdir(exist_ok=True)
    json.dump(
        {
            "protocol": "static eligibility at training cutoff; last owner appearance in final10/25/50/100 percent of training record order; descriptive fixed-grid diagnostic; no removed queries; excluded gold receives RR0 and hit0; fixed torch CPU tie RNG12345 as metrics implementation; not calendar recency or verified churn",
            "rows": rows,
        },
        open(OUT / "results.json", "w"),
        indent=2,
    )
    with (OUT / "results.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("COMPLETE", len(rows), "recency proxy cells")


if __name__ == "__main__":
    main()
