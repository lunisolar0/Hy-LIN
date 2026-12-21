"""Raw-text warm-service timing with a separate, absent-cache preprocessing pass.

Run on an idle GPU for comparable measurements. Shared-resource smoke runs are
explicitly marked. Archived measurements and their hardware remain in artifacts/.
"""

import os

for _key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[_key] = "4"
from pathlib import Path
import argparse
import gc
import json
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import joblib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from hy_lin import data as hd
from hy_lin.model import HyLIN
from hy_lin.metrics import ranking_metrics


def gpu_snapshot(device, allow_shared):
    gpu = str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    raw = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = [x.strip().split(",") for x in raw.splitlines() if x.strip()]
    other = [
        int(r[1])
        for r in rows
        if r[0].strip().removeprefix("GPU-") == gpu and int(r[1]) != os.getpid()
    ]
    if other and not allow_shared:
        raise RuntimeError(
            "Selected GPU is shared; choose an idle GPU for timing or --allow-shared-gpu for smoke checks"
        )
    return {
        "gpu": gpu,
        "process_pid": os.getpid(),
        "other_pids": other,
        "shared_observed": bool(other),
        "processes": raw,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--datasets", nargs="+", choices=["gc", "mc", "mf"], default=["mf", "gc", "mc"]
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "code/cache")
    p.add_argument("--out", type=Path, default=ROOT / "results/timing_fresh")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--single-queries", type=int, default=32)
    p.add_argument("--batch-repeats", type=int, default=3)
    p.add_argument("--include-preprocessing", action="store_true")
    p.add_argument("--allow-shared-gpu", action="store_true")
    p.add_argument(
        "--mc-lexical-checkpoint",
        type=Path,
        help="Optional archived seed42 classifier; otherwise fit an isolated train-only timing comparator",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "online_rows.json").exists():
        p.error("Use a fresh --out directory to preserve prior timing records")
    device = torch.device(a.device)
    torch.set_num_threads(4)
    from sentence_transformers import SentenceTransformer

    def sync():
        torch.cuda.synchronize(device)

    def measured(fn):
        sync()
        t = time.perf_counter()
        v = fn()
        sync()
        return v, (time.perf_counter() - t) * 1000

    rows = []
    checks = []
    snapshots = []
    snapshots.append(gpu_snapshot(device, a.allow_shared_gpu))
    for ds in a.datasets:
        texts = hd.load_records(ROOT / "data/processed" / f"{ds}.json")[1]
        for seed in a.seeds:
            b = hd.prepare(
                ROOT / "data/processed" / f"{ds}.json",
                a.cache_dir / f"graph_{ds}_minilm_s{seed}_kb20_kd15_centroid.pt",
                seed,
                20,
                15,
                device,
            )
            start = time.perf_counter()
            enc = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device=str(device),
                local_files_only=True,
            )
            enc.max_seq_length = 256
            m = HyLIN(
                n_dev=int(b["n_dev"]),
                text_dim=384,
                hidden=384,
                n_exp=2,
                n_imp=2,
                dropout=0.1,
                fusion="zscore",
            )
            m.gate_mode = "freq"
            m.valve_type = "bug"
            m.imp_query = "prop"
            ck = torch.load(
                a.results / "hylin_runs" / f"{ds}_s{seed}/best.pt",
                map_location="cpu",
                weights_only=False,
            )
            m.load_state_dict(ck.get("model", ck))
            m.to(device).eval()
            ix = b["train_idx"]
            train = b["emb"][ix].to(device)
            search = F.normalize(train, dim=-1)
            owner = b["owners"][ix].to(device)
            knn = b["train_knn"].to(device)
            dk = b["dev_knn"].to(device)
            dw = b["dev_w"].to(device)
            lf = torch.log1p(b["train_counts"].to(device))
            sync()
            load_ms = (time.perf_counter() - start) * 1000
            test = b["test_idx"].numpy()
            qpos = np.random.default_rng(20261202).choice(
                len(test), size=min(4, len(test)), replace=False
            )
            with torch.no_grad():
                full = m.encode_queries(
                    train,
                    owner,
                    knn,
                    b["emb"][b["test_idx"]].to(device),
                    b["test_knn"].to(device),
                    dk,
                    dw,
                    lf,
                )[0].cpu()
            folder = a.results / "baselines" / ds / f"seed{seed}"
            old = np.load(folder / "hylin_test_scores.npy", mmap_mode="r")
            labels = torch.from_numpy(np.load(folder / "hylin_test_labels.npy"))
            metrics = [
                "MRR",
                "HR@1",
                "HR@3",
                "HR@5",
                "HR@10",
                "NDCG@3",
                "NDCG@5",
                "NDCG@10",
            ]
            restored = ranking_metrics(full, labels)
            expected = ranking_metrics(torch.from_numpy(np.array(old)), labels)
            deltas = {k: restored[k] - expected[k] for k in metrics}
            top1 = float(np.mean(full.numpy().argmax(1) == old.argmax(1)))
            assert top1 == 1.0 and max(abs(x) for x in deltas.values()) <= 1e-4, (
                ds,
                seed,
                top1,
                deltas,
            )
            fresh = enc.encode(
                [texts[int(test[i])] for i in qpos],
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=False,
            ).cpu()
            cached = b["emb"][b["test_idx"][qpos]]
            cos = float(F.cosine_similarity(fresh, cached, dim=-1).min())
            assert cos > 0.9999
            checks.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "top1_agreement": top1,
                    "metric_deltas": deltas,
                    "metric_atol": 1e-4,
                    "cached_logit_max_abs_error": float(
                        np.abs(full.numpy() - old).max()
                    ),
                    "fresh_encoder_min_cosine": cos,
                    "fresh_encoder_max_abs_error": float((fresh - cached).abs().max()),
                }
            )
            del full, old, fresh
            single = np.random.default_rng(20261202).choice(
                test, size=min(a.single_queries, len(test)), replace=False
            )
            enc.encode(
                [texts[int(single[0])]],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            torch.cuda.reset_peak_memory_stats(device)

            def request(ids, mode, rep):
                sync()
                t = time.perf_counter()
                batch = [texts[int(i)] for i in ids]
                q, encode_ms = measured(
                    lambda: enc.encode(
                        batch,
                        batch_size=128,
                        normalize_embeddings=True,
                        convert_to_tensor=True,
                        show_progress_bar=False,
                    )
                )
                neighbors, search_ms = measured(
                    lambda: torch.cat(
                        [
                            torch.topk(q[s : s + 512] @ search.T, 20, dim=-1).indices
                            for s in range(0, len(q), 512)
                        ]
                    )
                )
                with torch.no_grad():
                    logits, model_ms = measured(
                        lambda: m.encode_queries(
                            train, owner, knn, q, neighbors, dk, dw, lf
                        )[0]
                    )
                    ranking, sort_ms = measured(
                        lambda: torch.argsort(logits, dim=1, descending=True)
                    )
                _, transfer_ms = measured(lambda: ranking.cpu().numpy())
                rows.append(
                    {
                        "method": "Hy-LIN",
                        "hardware": torch.cuda.get_device_name(device),
                        "dataset": ds,
                        "seed": seed,
                        "mode": mode,
                        "repeat": rep,
                        "n_query": len(ids),
                        "encode_ms": encode_ms,
                        "knn_ms": search_ms,
                        "model_ms": model_ms,
                        "sort_ms": sort_ms,
                        "return_transfer_ms": transfer_ms,
                        "total_ms": (time.perf_counter() - t) * 1000,
                        "cold_load_ms": load_ms,
                        "full_pipeline_gpu_peak_mib": torch.cuda.max_memory_allocated(
                            device
                        )
                        / 1024**2,
                    }
                )

            for rep, i in enumerate(single):
                request([int(i)], "single", rep)
            for rep in range(a.batch_repeats):
                request(test, "full_test_batch", rep)
            snapshots.append(gpu_snapshot(device, a.allow_shared_gpu))
            (a.out / "online_rows.json").write_text(json.dumps(rows, indent=2))
            (a.out / "prediction_checks.json").write_text(json.dumps(checks, indent=2))
            enc = m = train = search = owner = knn = dk = dw = None
            del ck
            gc.collect()
            torch.cuda.empty_cache()
        # This comparator fit is separate from scientific archived ranking scores.
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC

        modeldir = a.out / "timing_models"
        modeldir.mkdir(exist_ok=True)
        lexical = (
            a.mc_lexical_checkpoint
            if ds == "mc" and a.mc_lexical_checkpoint
            else modeldir / f"{ds}_trainonly.joblib"
        )
        if not lexical.exists():
            t = time.perf_counter()
            vec = TfidfVectorizer(
                max_features=60000, ngram_range=(1, 2), min_df=3, sublinear_tf=True
            )
            X = vec.fit_transform([texts[int(i)] for i in b["train_idx"]])
            clf = LinearSVC(C=1.0, max_iter=3000, random_state=20261203).fit(
                X, b["owners"][b["train_idx"]].numpy()
            )
            joblib.dump(
                {
                    "vectorizer": vec,
                    "clf": clf,
                    "scope": "separate training-only timing fit; not an archived ranking model",
                },
                lexical,
            )
            (a.out / f"{ds}_lexical_timing_fit.json").write_text(
                json.dumps(
                    {
                        "fit_seconds": time.perf_counter() - t,
                        "random_state": 20261203,
                        "scope": "training only; timing comparator",
                    },
                    indent=2,
                )
            )
        test = b["test_idx"].numpy()
        single = np.random.default_rng(20261202).choice(
            len(test), size=min(a.single_queries, len(test)), replace=False
        )
        for seed in a.seeds:
            t = time.perf_counter()
            obj = joblib.load(lexical)
            load_ms = (time.perf_counter() - t) * 1000
            vec = obj["vectorizer"]
            clf = obj["clf"]
            assert np.array_equal(clf.classes_, np.arange(b["n_dev"]))

            def cpu_request(pos, mode, rep):
                t = time.perf_counter()
                batch = [texts[int(test[int(i)])] for i in pos]
                t1 = time.perf_counter()
                X = vec.transform(batch)
                encode_ms = (time.perf_counter() - t1) * 1000
                t1 = time.perf_counter()
                scores = np.asarray(X @ clf.coef_.T + clf.intercept_)
                model_ms = (time.perf_counter() - t1) * 1000
                t1 = time.perf_counter()
                np.argsort(-scores, axis=1)
                sort_ms = (time.perf_counter() - t1) * 1000
                rows.append(
                    {
                        "method": "TF-IDF+SVM",
                        "model_scope": obj.get("scope", "archived seed42 classifier"),
                        "seed_field_scope": "timing replicate; same classifier reused",
                        "hardware": "CPU",
                        "dataset": ds,
                        "seed": seed,
                        "mode": mode,
                        "repeat": rep,
                        "n_query": len(pos),
                        "encode_ms": encode_ms,
                        "knn_ms": 0.0,
                        "model_ms": model_ms,
                        "sort_ms": sort_ms,
                        "return_transfer_ms": 0.0,
                        "total_ms": (time.perf_counter() - t) * 1000,
                        "cold_load_ms": load_ms,
                    }
                )
                return scores

            check = cpu_request(single[:4], "warmup_check", -1)
            native = clf.decision_function(
                vec.transform([texts[int(test[i])] for i in single[:4]])
            )
            assert np.allclose(check, native, atol=1e-10, rtol=1e-10)
            for rep, i in enumerate(single):
                cpu_request([int(i)], "single", rep)
            for rep in range(a.batch_repeats):
                cpu_request(np.arange(len(test)), "full_test_batch", rep)
            (a.out / "online_rows.json").write_text(json.dumps(rows, indent=2))
        if a.include_preprocessing:
            cache = a.out / "cold_preprocessing" / ds / str(time.time_ns()) / "graph.pt"
            assert not cache.parent.exists()
            events = []
            encode = hd._encode_texts
            knn_fn = hd._topk_knn

            def traced_encode(*args, **kw):
                value, ms = measured(lambda: encode(*args, **kw))
                events.append(
                    {"stage": "all_record_encoding_including_encoder_load", "ms": ms}
                )
                return value

            def traced_knn(*args, **kw):
                value, ms = measured(lambda: knn_fn(*args, **kw))
                events.append({"stage": "knn", "ms": ms})
                return value

            hd._encode_texts = traced_encode
            hd._topk_knn = traced_knn
            try:
                _, total = measured(
                    lambda: hd.prepare(
                        ROOT / "data/processed" / f"{ds}.json",
                        cache,
                        42,
                        20,
                        15,
                        device,
                    )
                )
            finally:
                hd._encode_texts = encode
                hd._topk_knn = knn_fn
            assert (
                sum(e["stage"] == "knn" for e in events) == 3
                and sum(e["stage"].startswith("all_record_encoding") for e in events)
                == 1
            )
            (a.out / f"{ds}_offline.json").write_text(
                json.dumps(
                    {
                        "cold_preprocessing_ms": total,
                        "stages": events,
                        "application_cache_absent_before_prepare": True,
                        "os_page_cache": "not flushed",
                        "optimizer_training": "excluded",
                    },
                    indent=2,
                )
            )
    (a.out / "environment.json").write_text(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(device),
                "torch": torch.__version__,
                "cpu_threads": 4,
                "gpu_snapshots": snapshots,
                "allow_shared_gpu": a.allow_shared_gpu,
                "physical_host_cpu_sharing": "not excluded",
                "lexical_scope": "separate training-only timing fits unless explicit MC archived checkpoint supplied",
                "online_scope": "resident encoder and training graph; raw query encoding, exact search, full model propagation, sorting and CPU return",
                "cold_scope": "separate absent application cache; OS page cache not flushed; optimization excluded",
            },
            indent=2,
        )
    )
    (a.out / "complete.json").write_text(
        json.dumps({"complete": True, "rows": len(rows)})
    )
    print(
        "Timing complete:",
        len(rows),
        "request records. Inspect environment.json before comparing costs.",
    )


if __name__ == "__main__":
    main()
