"""R3 TriagerX convergence audit. Frozen features shared across seeds; no test-based selection."""

from pathlib import Path
import os, sys, time, json, copy, gc, math, faulthandler

import argparse
import shutil
import hashlib
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/baselines"), str(ROOT / "code")]
from run_triagerx_strict import CNNHead, tx_clean, build_feat_inram
from common import load_split
from hy_lin.metrics import ranking_metrics, sliced_metrics
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def feature_signature(owners, texts, tr, va, te):
    h = hashlib.sha256()
    for text in texts:
        b = text.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    for arr in (owners, tr, va, te):
        h.update(np.asarray(arr, dtype="<i8").tobytes())
    return {
        "text_split_owner_sha256": h.hexdigest(),
        "revisions": json.loads((ROOT / "configs/model_revisions.json").read_text()),
        "protocol": "frozen eval dual PLM; last3 hidden layers; first64 positions; tx_clean",
    }


def parameter_count(ndev):
    return 3 * (4608 * 256 * 18 + 4 * 256 + 4 * 512 + 1025 * ndev) + 3


def export_result(out, results, ds, seed, ndev, nparams):
    d = results / "baselines" / ds / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    obj = json.loads((out / "triagerx.json").read_text())
    obj["cost"] = {
        "params": nparams,
        "gpu_peak_mib": obj["peak_gpu_mib"],
        "wall_s": obj["training_validation_test_seconds"],
        "scope": "head training, validation, selected checkpoint evaluation; frozen extraction shared separately",
    }
    for name in ("test_scores", "test_labels", "val_scores", "val_labels"):
        shutil.copy2(out / f"triagerx_{name}.npy", d / f"triagerx_{name}.npy")
    (d / "triagerx.json").write_text(json.dumps(obj, indent=2) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--datasets", nargs="+", choices=["gc", "mc", "mf"], default=["mf", "gc", "mc"]
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    args.results = args.results.resolve()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    outroot = args.results / "triagerx_full30"
    outroot.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        if all(
            (outroot / ds / f"seed{s}" / "triagerx.json").exists() for s in args.seeds
        ):
            for seed in args.seeds:
                out = outroot / ds / f"seed{seed}"
                old = json.loads((out / "triagerx.json").read_text())
                export_result(
                    out,
                    args.results,
                    ds,
                    seed,
                    old["n_dev"],
                    parameter_count(old["n_dev"]),
                )
            continue
        owners, texts, dev_names, tr, va, te = load_split(ds, 42)
        texts = [tx_clean(x) for x in texts]
        ndev = len(dev_names)
        counts = torch.bincount(torch.from_numpy(owners[tr]), minlength=ndev)
        torch.manual_seed(20261202)
        start = time.time()
        featuredir = args.results / "triagerx_features_full30" / ds
        featuredir.mkdir(parents=True, exist_ok=True)
        features = {}
        sig = feature_signature(owners, texts, tr, va, te)
        meta = featuredir / "signature.json"
        if any(featuredir.glob("*.npy")):
            if not meta.exists() or json.loads(meta.read_text()) != sig:
                raise RuntimeError(
                    "Feature cache signature differs; select a fresh --results directory"
                )
        meta.write_text(json.dumps(sig, indent=2))
        feature_cache_reused = all(
            (featuredir / (sp + ".npy")).exists() for sp in ["tr", "va", "te"]
        )
        names = ["microsoft/deberta-base", "FacebookAI/roberta-base"]
        models = None
        if not all((featuredir / (sp + ".npy")).exists() for sp in ["tr", "va", "te"]):
            toks = [
                AutoTokenizer.from_pretrained(n, local_files_only=True) for n in names
            ]
            models = [
                AutoModel.from_pretrained(n, local_files_only=True).to(device).eval()
                for n in names
            ]
            for pm in models:
                for p in pm.parameters():
                    p.requires_grad = False
            dims = tuple(3 * pm.config.hidden_size for pm in models)
        for sp, idx in [("tr", tr), ("va", va), ("te", te)]:
            fp = featuredir / (sp + ".npy")
            if not fp.exists():
                print("ENCODING", ds, sp, len(idx), flush=True)
                tensor = build_feat_inram(texts, idx, [models], toks, dims, [device])
                tmp = featuredir / (sp + ".partial.npy")
                np.save(tmp, tensor.numpy())
                os.replace(tmp, fp)
                del tensor
                gc.collect()
                print("ENCODED", ds, sp, flush=True)
            features[sp] = np.load(fp, mmap_mode="r")
            assert features[sp].shape == (len(idx), 64, 4608), (
                ds,
                sp,
                features[sp].shape,
            )
        feature_seconds = time.time() - start
        del models
        gc.collect()
        torch.cuda.empty_cache()
        ytr = torch.from_numpy(owners[tr])
        yv = torch.from_numpy(owners[va])
        yt = torch.from_numpy(owners[te])
        ntr = len(tr)
        bs = 16

        def batch_feature(sp, idx):
            return torch.from_numpy(np.array(features[sp][idx])).float().to(device)

        for seed in args.seeds:
            out = outroot / ds / f"seed{seed}"
            out.mkdir(parents=True, exist_ok=True)
            if (out / "triagerx.json").exists():
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            torch.cuda.manual_seed_all(seed)
            (torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None)
            started = time.time()
            heads = [CNNHead(4608, ndev).to(device) for _ in range(3)]
            cw = torch.nn.Parameter(torch.zeros(3, device=device))
            params = [p for h in heads for p in h.parameters()] + [cw]
            opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.001)
            steps = math.ceil(ntr / bs) * 30
            sch = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)

            def state():
                return {
                    "heads": [
                        {k: v.detach().cpu().clone() for k, v in h.state_dict().items()}
                        for h in heads
                    ],
                    "cw": cw.detach().cpu().clone(),
                }

            def load(st):
                for h, v in zip(heads, st["heads"]):
                    h.load_state_dict(v)
                cw.data.copy_(st["cw"].to(device))

            @torch.no_grad()
            def predict(sp):
                for h in heads:
                    h.eval()
                w = torch.softmax(cw, 0)
                arr = []
                for st in range(0, len(features[sp]), bs):
                    x = batch_feature(sp, slice(st, st + bs))
                    arr.append(sum(wi * h(x) for wi, h in zip(w, heads)).cpu())
                return torch.cat(arr)

            history = []
            best = -1.0
            stall = 0
            best_epoch = 0
            best_state = None
            epoch3_state = None
            for epoch in range(1, 31):
                for h in heads:
                    h.train()
                total = 0.0
                perm = torch.randperm(ntr)
                for st in range(0, ntr, bs):
                    idx = perm[st : st + bs]
                    x = batch_feature("tr", idx.numpy())
                    w = torch.softmax(cw, 0)
                    logits = sum(wi * h(x) for wi, h in zip(w, heads))
                    loss = torch.nn.functional.cross_entropy(
                        logits, ytr[idx].to(device)
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sch.step()
                    total += loss.item() * len(idx)
                    if st % 3200 == 0:
                        print("BATCH", ds, seed, epoch, st, "/", ntr, flush=True)
                scores = predict("va")
                metrics = sliced_metrics(scores, yv, counts)
                vmrr = metrics["all"]["MRR"]
                rec = {
                    "epoch": epoch,
                    "train_ce": total / ntr,
                    "val_mrr": vmrr,
                    "val_low_mrr": metrics.get("low(<5)", {}).get("MRR"),
                    "elapsed_seconds": time.time() - started,
                }
                history.append(rec)
                print(ds, seed, rec, flush=True)
                if epoch == 3:
                    epoch3_state = state()
                if vmrr > best + 1e-8:
                    best = vmrr
                    best_epoch = epoch
                    best_state = state()
                    stall = 0
                else:
                    stall += 1
                (out / "history.json").write_text(json.dumps(history, indent=2))
                # Complete all30 epochs; select by validation only, without patience truncation.
            load(best_state)
            vs = predict("va")
            ts = predict("te")
            test = sliced_metrics(ts, yt, counts)
            np.save(out / "triagerx_test_scores.npy", ts.numpy())
            np.save(out / "triagerx_test_labels.npy", yt.numpy())
            np.save(out / "triagerx_val_scores.npy", vs.numpy())
            np.save(out / "triagerx_val_labels.npy", yv.numpy())
            torch.save(best_state, out / "best.pt")
            selected_seconds = time.time() - started
            epoch3test = None
            if epoch3_state:
                load(epoch3_state)
                epoch3test = sliced_metrics(predict("te"), yt, counts)
            result = {
                "method": "triagerx",
                "dataset": ds,
                "seed": seed,
                "n_dev": ndev,
                "test": test["all"],
                "test_bands": test,
                "val": ranking_metrics(vs, yv),
                "history": history,
                "best_epoch": best_epoch,
                "epochs_ran": len(history),
                "feature_seconds_shared": feature_seconds,
                "feature_cache_reused": feature_cache_reused,
                "feature_time_scope": "cache attachment only if reused; otherwise extraction plus attachment",
                "training_validation_test_seconds": selected_seconds,
                "peak_gpu_mib": torch.cuda.max_memory_allocated() / 1024**2
                if device.type == "cuda"
                else 0.0,
                "epoch3_with_long_schedule_test": epoch3test,
                "selection": "validation MRR only; all30epochs; linear schedule horizon30; eval mode for all prediction",
                "convergence_bound": "cap reached with recent best"
                if len(history) == 30 and best_epoch >= 26
                else "best at least5 epochs before cap; all30epochs completed",
                "features": "same frozen dual PLM, concatenated last3 layers, first64 positions; shared deterministic eval features across seeds",
            }
            (out / "triagerx.json").write_text(json.dumps(result, indent=2))
            export_result(
                out, args.results, ds, seed, ndev, sum(p.numel() for p in params)
            )
            print(
                "FINISHED",
                ds,
                seed,
                "best",
                best_epoch,
                "test",
                test["all"]["MRR"],
                flush=True,
            )
            heads = None
            del params, opt, sch, best_state, epoch3_state
            gc.collect()
            torch.cuda.empty_cache()
        features = None
        gc.collect()


if __name__ == "__main__":
    main()
