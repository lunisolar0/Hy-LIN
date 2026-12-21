"""Functional invariants that protect the accepted evaluation protocol."""

from pathlib import Path
import tempfile
import json
import importlib.util
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "scripts/analysis")]
from hy_lin import data as hd
from hy_lin.guides import _node2vec_vectors
from hy_lin.metrics import _self_check
from reviewer_extras import negative_order, exact_pool, reciprocal_rank


class ProtocolTests(unittest.TestCase):
    def test_gpu_sharing_check_normalizes_uuid_prefix(self):
        spec = importlib.util.spec_from_file_location(
            "timing", ROOT / "scripts/secondre/end_to_end_timing.py"
        )
        timing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(timing)
        other = os.getpid() + 10000
        output = f"GPU-abc, {os.getpid()}, 1024\nGPU-abc, {other}, 2048\nGPU-other, 999, 100\n"
        with (
            patch.object(
                timing.torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(uuid="abc"),
            ),
            patch.object(
                timing.subprocess, "run", return_value=SimpleNamespace(stdout=output)
            ),
        ):
            with self.assertRaises(RuntimeError):
                timing.gpu_snapshot("cuda:0", False)
            self.assertEqual(timing.gpu_snapshot("cuda:0", True)["other_pids"], [other])

    def test_metric_reference(self):
        _self_check()
        # All four candidates tie: the fixed random tie rank stays in 1..4.
        rr = reciprocal_rank(np.zeros((32, 4)), np.arange(32) % 4)
        self.assertTrue(np.isin(1 / rr, [1, 2, 3, 4]).all())

    def test_file_order_and_unseen_owner_filter(self):
        owners = np.array([0, 1, 0, 1, 0, 1, 0, 1, 2, 1])
        new, tr, va, te = hd.build_chronological_split(owners)
        np.testing.assert_array_equal(tr, np.arange(8))
        self.assertEqual(va.tolist(), [])
        self.assertEqual(te.tolist(), [9])
        self.assertEqual(new[8], -1)

    def test_heldout_values_do_not_fit_preprocessing(self):
        a = np.array(
            [
                [1.0, 2.0, 3.0],
                [2.0, -1.0, 2.0],
                [-2.0, 1.0, 4.0],
                [3.0, 1.0, -1.0],
                [10.0, 2.0, 1.0],
                [4.0, 5.0, 6.0],
            ]
        )
        b = a.copy()
        b[4:] = [[1e6, -2e6, 3e6], [-4e6, 5e6, -6e6]]
        za, ma, pa = hd.fit_training_component(a, np.arange(4), "cpu")
        zb, mb, pb = hd.fit_training_component(b, np.arange(4), "cpu")
        self.assertTrue(torch.equal(ma, mb) and torch.equal(pa @ pa.T, pb @ pb.T))
        np.testing.assert_array_equal(za[:4], zb[:4])

    def test_old_encoder_embedding_cache_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "toy.json"
            cache = tmp / "graph.pt"
            rows = [{"owner": str(i % 4), "issue_title": str(i)} for i in range(100)]
            data.write_text(json.dumps(rows))
            sig = {
                "data": str(data.resolve()),
                "mtime": data.stat().st_mtime,
                "encoder": "bert",
                "version": 2,
            }
            torch.save(
                {"signature": sig, "emb": torch.zeros(100, 6)}, tmp / "emb_toy_bert.pt"
            )
            raw = np.random.default_rng(9).normal(size=(100, 6)).astype("float32")
            with patch.object(hd, "_encode_hf", return_value=raw) as encode:
                b = hd.prepare(data, cache, 42, 2, 2, torch.device("cpu"), "bert")
                self.assertEqual(encode.call_count, 1)
            self.assertEqual(b["signature"]["version"], 4)
            self.assertEqual(b["preprocessing"]["fitted_rows"], 80)
            self.assertGreater(float(b["emb"].abs().sum()), 0)

    def test_hardnegative_pool_excludes_gold_and_has_exact_size(self):
        values = np.ones((4, 25))
        gold = np.array([0, 2, 7, 24])
        negatives = negative_order(values, gold, 20)
        self.assertFalse((negatives == gold[:, None]).any())
        for m in [5, 20]:
            pool = exact_pool(negatives[:, :m], gold, 25)
            self.assertEqual(pool.shape, (4, 25))
            self.assertTrue((pool.sum(1) == m + 1).all())
            self.assertTrue(pool[np.arange(4), gold].all())

    def test_node2vec_is_deterministic(self):
        src = np.arange(12)
        dst = src % 3
        a = _node2vec_vectors(
            src, dst, 12, dim=8, walk_length=5, walks_per_node=2, seed=42
        )
        b = _node2vec_vectors(
            src, dst, 12, dim=8, walk_length=5, walks_per_node=2, seed=42
        )
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())


if __name__ == "__main__":
    unittest.main()
