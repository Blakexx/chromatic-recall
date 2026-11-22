"""Generation checks of the task modules against upstream zoology: each task builds a small segment through zoology's
`DataSegmentConfig.build`, is deterministic in its seed, and presence recall's and graph recall's realized union graph has
the chromatic number the construction names, certified by `graph_chi`."""
import unittest

import numpy as np

from chromatic_recall.data import cue_consistency, graph_chi, graph_recall, presence_recall


class PresenceRecall(unittest.TestCase):
    def config(self, **kw):
        return presence_recall.PresenceRecallConfig(num_examples=64, input_seq_len=64, vocab_size=256, **kw)

    def test_segment_shape_and_labels(self):
        seg = self.config(demand=8).build(seed=0)
        self.assertEqual(tuple(seg.inputs.shape), (64, 64))
        self.assertEqual(tuple(seg.labels.shape), (64, 64))
        present, absent = presence_recall.label_tokens(256)
        labelled = seg.labels[seg.labels != -100]
        self.assertTrue(set(labelled.unique().tolist()) <= {present, absent})

    def test_deterministic_in_the_seed(self):
        a, b, c = (self.config(demand=8).build(seed=s) for s in (0, 0, 1))
        self.assertTrue((a.inputs == b.inputs).all())
        self.assertFalse((a.inputs == c.inputs).all())

    def test_chi_is_the_demand(self):
        for demand in (4, 8, 12):
            ep = presence_recall.build_episodes(vocab_size=256, num_examples=64, input_seq_len=64, seed=0, demand=demand)
            stamp = presence_recall.stamp(ep)
            self.assertTrue(stamp["graph_demand_exact"])
            self.assertEqual((stamp["graph_demand_lower"], stamp["graph_demand_upper"]), (demand, demand))

    def test_labels_match_brute_force(self):
        ep = presence_recall.build_episodes(vocab_size=256, num_examples=64, input_seq_len=64, seed=3, demand=8)
        got = presence_recall.brute_force_labels(ep.key_token, ep.key_pool, ep.pi)
        self.assertTrue((got == ep.label).all())


class GraphRecall(unittest.TestCase):
    def test_complete_construction_chi(self):
        cfg = graph_recall.GraphRecallConfig(num_examples=64, input_seq_len=128, vocab_size=512, construction="complete",
                                             demand=4)
        seg = cfg.build(seed=0)
        self.assertEqual(tuple(seg.inputs.shape), (64, 128))
        ep = graph_recall.build_episodes(vocab_size=512, num_examples=64, input_seq_len=128, seed=0, construction="complete",
                                         demand=4)
        stamp = graph_recall.stamp(ep)
        self.assertTrue(stamp["graph_demand_exact"])
        self.assertEqual(stamp["graph_demand_lower"], 4)


class CueConsistency(unittest.TestCase):
    def test_segment(self):
        cfg = cue_consistency.CueConsistencyConfig(num_examples=64, input_seq_len=64, vocab_size=512, num_kv_pairs=4,
                                                   digit_vocab=16)
        a, b = cfg.build(seed=0), cfg.build(seed=0)
        self.assertEqual(tuple(a.inputs.shape), (64, 64))
        self.assertTrue((a.inputs == b.inputs).all())


class GraphChi(unittest.TestCase):
    def test_solves_known_graphs(self):
        k5 = ~np.eye(5, dtype=bool)
        self.assertEqual(graph_chi.solve_chi(k5)["lower"], 5)
        cycle = np.zeros((5, 5), dtype=bool)
        for i in range(5):
            cycle[i, (i + 1) % 5] = cycle[(i + 1) % 5, i] = True
        got = graph_chi.solve_chi(cycle)
        self.assertEqual((got["lower"], got["upper"]), (3, 3))


class Launch(unittest.TestCase):
    """Our additions around upstream's trainer, on CPU (upstream's LanguageModel builds its embeddings on cuda, so a
    whole run is not a graph test): the best checkpoint, the model stats and the forward-FLOPs probe."""

    def test_save_best_keeps_only_improvements(self):
        import os
        import tempfile
        from types import SimpleNamespace

        import torch

        from chromatic_recall.best_checkpoint import save_best

        trainer = SimpleNamespace(model=torch.nn.Linear(4, 4))
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["BEST_CKPT_PATH"] = os.path.join(tmp, "sub", "best.pt")
            try:
                self.assertTrue(save_best(trainer, {"valid/accuracy": 0.5}, 0))
                self.assertFalse(save_best(trainer, {"valid/accuracy": 0.4}, 1))
                self.assertTrue(save_best(trainer, {"valid/accuracy": 0.6}, 2))
                saved = torch.load(os.environ["BEST_CKPT_PATH"], map_location="cpu")
            finally:
                del os.environ["BEST_CKPT_PATH"]
        self.assertEqual((saved["epoch"], saved["valid_accuracy"]), (2, 0.6))
        self.assertFalse(save_best(trainer, {"valid/accuracy": 0.9}, 3))  # inactive without BEST_CKPT_PATH

    def test_model_stats_and_flops(self):
        import torch
        from zoology.config import DataConfig

        from chromatic_recall import launch

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(8, 8)

            def forward(self, x):
                return self.lin(x.float().unsqueeze(-1).expand(*x.shape, 8))

            def state_size(self, sequence_length=None):
                return 8

        seg = presence_recall.PresenceRecallConfig(num_examples=8, input_seq_len=64, vocab_size=64, demand=4)
        config = SimpleConfig(DataConfig(train_configs=[seg], test_configs=[seg], batch_size=4))
        model = Tiny()
        self.assertEqual(launch.model_stats(model, config), {"num_parameters": 72, "state_size": 8})
        flops = launch.forward_flops(model, config)
        self.assertEqual((flops["batch"], flops["seq_len"]), (4, 64))
        self.assertGreater(flops["forward_flops"], 0)


class SimpleConfig:
    def __init__(self, data):
        self.data = data


class Imports(unittest.TestCase):
    def test_every_module_imports(self):
        import importlib

        for name in ("chromatic_recall.best_checkpoint", "chromatic_recall.mixers.sse"):
            importlib.import_module(name)


if __name__ == "__main__":
    unittest.main()
