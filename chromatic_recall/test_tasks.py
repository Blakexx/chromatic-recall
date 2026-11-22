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


class Imports(unittest.TestCase):
    def test_every_module_imports(self):
        import importlib

        for name in ("chromatic_recall.best_checkpoint", "chromatic_recall.mixers.sse"):
            importlib.import_module(name)


if __name__ == "__main__":
    unittest.main()
