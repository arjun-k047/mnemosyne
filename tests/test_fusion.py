"""Tests for reciprocal rank fusion with pinned exact-id documents, on hand-computed rankings."""

import unittest

from mnemosyne.retrieval.fusion import fuse

# k0=60: a 1/61, b 1/62, c 1/63+1/62, d 1/64+1/61, e 1/63, so d > c > a > b > e, unlike either input.
A, B = ["a", "b", "c", "d"], ["d", "c", "e"]


class ScoreTests(unittest.TestCase):
    def test_two_lists_with_k0_60(self):
        self.assertEqual(fuse([], [A, B]), ["d", "c", "a", "b", "e"])

    def test_ranks_are_one_based(self):
        # k0=1, 1-based: y 1/3+1/4 > x 1/2 = z 1/2 > u 1/3. 0-based would give x 1 = z 1 > y 1/2+1/3 > u.
        self.assertEqual(fuse([], [["x", "y"], ["z", "u", "y"]], k0=1), ["y", "x", "z", "u"])

    def test_k0_changes_the_order(self):
        lists = [["x", "p", "y"], ["q", "r", "s", "y"]]
        # k0=60: y 1/63+1/64 beats q = x 1/61. k0=1: q = x 1/2 beat y 1/4+1/5.
        self.assertEqual(fuse([], lists), ["y", "q", "x", "p", "r", "s"])
        self.assertEqual(fuse([], lists, k0=1), ["q", "x", "y", "p", "r", "s"])

    def test_default_k0_is_60(self):
        # At k0=60, y at rank 62 in two lists ties x at rank 1 in one (2/122 = 1/61), so doc_id decides; k0=59
        # puts x ahead (1/60 > 2/121) and k0=61 puts y ahead (2/123 > 1/62).
        fill = [f"f{i:02}" for i in range(61)]
        for y, want in (("a", ["a", "x"]), ("z", ["x", "z"])):
            got = fuse([], [["x"], fill + [y], fill + [y]])
            self.assertEqual([d for d in got if d in ("x", y)], want)

    def test_document_in_one_list_only(self):
        self.assertEqual(fuse([], [["a", "b"], ["b"]]), ["b", "a"])

    def test_equal_scores_by_doc_id_ascending(self):
        self.assertEqual(fuse([], [["b"], ["a"]]), ["a", "b"])
        self.assertEqual(fuse([], [["c", "b"], ["a", "d"]]), ["a", "c", "b", "d"])


class PinnedTests(unittest.TestCase):
    def test_pinned_first_in_given_order_and_not_repeated(self):
        self.assertEqual(fuse(["z", "y"], [["a", "y", "b"]]), ["z", "y", "a", "b"])

    def test_pinned_order_by_score_stays_inside_the_pinned_block(self):
        # x 1/61, y 1/62, w and z 0 so by doc_id; a 1/61 outscores y but stays after the pinned block.
        got = fuse(["z", "y", "x", "w"], [["a", "y"], ["x", "b"]], order_pinned_by_score=True)
        self.assertEqual(got, ["x", "y", "w", "z", "a", "b"])

    def test_pinned_order_is_given_order_by_default(self):
        self.assertEqual(fuse(["z", "y", "x", "w"], [["a", "y"], ["x", "b"]]), ["z", "y", "x", "w", "a", "b"])


class LimitTests(unittest.TestCase):
    def test_depth_cut(self):
        self.assertEqual(fuse([], [A, B], depth=3), ["d", "c", "a"])
        self.assertEqual(fuse(["p"], [A, B], depth=1), ["p"])

    def test_depth_smaller_than_pinned_count(self):
        self.assertEqual(fuse(["p3", "p1", "p2"], [A], depth=2), ["p3", "p1"])

    def test_default_depth_is_100(self):
        self.assertEqual(len(fuse([], [[f"d{i:03}" for i in range(150)]])), 100)

    def test_duplicate_in_an_input_list_raises(self):
        for pinned, lists in (([], [["a", "b", "a"]]), ([], [["a"], ["b", "b"]]), (["p", "p"], [["a"]])):
            with self.subTest(pinned=pinned, lists=lists), self.assertRaisesRegex(ValueError, "duplicate"):
                fuse(pinned, lists)

    def test_empty_inputs(self):
        self.assertEqual(fuse([], []), [])
        self.assertEqual(fuse([], [[], ["a"]]), ["a"])
        self.assertEqual(fuse(["p"], []), ["p"])

    def test_non_positive_k0_raises(self):
        for k0 in (0, -1):
            with self.subTest(k0=k0), self.assertRaisesRegex(ValueError, "k0"):
                fuse([], [A], k0=k0)

    def test_result_never_repeats_a_doc_id(self):
        got = fuse(["c", "e", "q"], [A, B, ["e", "a", "q"]])
        self.assertEqual(sorted(got), ["a", "b", "c", "d", "e", "q"])
        self.assertEqual(got[:3], ["c", "e", "q"])


if __name__ == "__main__":
    unittest.main()
