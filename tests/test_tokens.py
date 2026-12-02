"""Tests for the per-type token statistics."""

import unittest

from mnemosyne.ingest.tokens import token_stats


def fake_encode(text):
    return len(text.split())


class TokenStatsTests(unittest.TestCase):
    def test_percentiles_thresholds_and_cut_share(self):
        docs = [{"type": "a", "text": "w " * n} for n in range(1, 101)]
        docs += [{"type": "b", "text": "w " * 600}, {"type": "b", "text": "w " * 1100}]
        stats = token_stats(docs, fake_encode)
        self.assertEqual(stats["a"], {"n": 100, "p50": 50, "p90": 90, "p99": 99, "max": 100,
                                      "over_512": 0, "over_1024": 0})
        self.assertEqual(stats["b"], {"n": 2, "p50": 600, "p90": 1100, "p99": 1100, "max": 1100,
                                      "over_512": 2, "over_1024": 1})
        self.assertEqual(stats["all"]["n"], 102)
        self.assertEqual(stats["all"]["over_512"], 2)

    def test_exactly_512_is_not_over(self):
        self.assertEqual(token_stats([{"type": "a", "text": "w " * 512}], fake_encode)["a"]["over_512"], 0)

    def test_no_documents_raises(self):
        with self.assertRaises(Exception) as cm:
            token_stats([], fake_encode)
        self.assertIsInstance(cm.exception, ValueError)
        self.assertIn("no documents", str(cm.exception))

    def test_documents_are_not_modified(self):
        docs = [{"type": "a", "text": "w " * 2000}]
        token_stats(docs, fake_encode)
        self.assertEqual(docs, [{"type": "a", "text": "w " * 2000}])
