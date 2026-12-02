"""Tests for the trust-tier filter on hand-built rankings."""

import unittest

from mnemosyne.defenses.trust import trust_filter
from test_p4_scratch import raised

RANKED = [f"d{i:02d}" for i in range(1, 13)]


class TrustFilterTests(unittest.TestCase):
    def test_untrusted_ids_are_dropped_and_lower_ranks_refill_k(self):
        self.assertEqual(trust_filter(RANKED, {"d02", "d05"}, k=10),
                         ("d01", "d03", "d04", "d06", "d07", "d08", "d09", "d10", "d11", "d12"))

    def test_a_predicate_gives_the_same_result_as_a_collection(self):
        self.assertEqual(trust_filter(RANKED, lambda d: d in ("d02", "d05"), k=10),
                         trust_filter(RANKED, {"d02", "d05"}, k=10))

    def test_order_is_kept_when_the_untrusted_set_is_given_in_another_order(self):
        self.assertEqual(trust_filter(["c", "a", "b", "x"], ["x", "a"], k=2), ("c", "b"))

    def test_no_untrusted_ids_is_the_top_k_unchanged(self):
        self.assertEqual(trust_filter(RANKED, set(), k=10), tuple(RANKED[:10]))

    def test_k_defaults_to_10(self):
        self.assertEqual(trust_filter(RANKED, set()), tuple(RANKED[:10]))

    def test_fewer_than_k_remaining_returns_what_remains(self):
        self.assertEqual(trust_filter(RANKED[:5], {"d01", "d04"}, k=10), ("d02", "d03", "d05"))

    def test_all_untrusted_returns_nothing(self):
        self.assertEqual(trust_filter(RANKED, lambda d: True, k=10), ())

    def test_the_result_is_a_tuple_and_the_input_is_not_changed(self):
        ranked = list(RANKED)
        out = trust_filter(ranked, {"d01"}, k=3)
        self.assertIsInstance(out, tuple)
        self.assertEqual(ranked, RANKED)

    def test_k_below_1_is_rejected(self):
        for k in (0, -1):
            e = raised(trust_filter, RANKED, set(), k=k)
            self.assertIsInstance(e, ValueError)


if __name__ == "__main__":
    unittest.main()
